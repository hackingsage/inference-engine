//! The whole single-sequence decode forward pass on the GPU, and `engine gpu-generate`.
//! Book, Part V: "Designing the Backend Seam" and "The Whole Forward Pass on the GPU".
//!
//! This is a second implementation of `Model::forward`, not a change to it: the CPU code is untouched
//! and is used here as the reference the GPU logits are checked against.

use std::path::Path;
use std::time::{Duration, Instant};

use ash::vk;

use super::{
    ADD_SPV, ATTENTION_SPV, Buffer, Gpu, MATVEC_Q4_K_SPV, MATVEC_Q6_K_SPV, MATVEC_Q8_0_SPV, RMSNORM_SPV, ROPE_SPV,
    SILU_MUL_SPV, Timing, barrier, grid, upload,
};
use crate::gguf::{DType, Gguf, Result};
use crate::model::{Config, Model, State};
use crate::ops::{Weight, dequant_row, dot, dot_row, rmsnorm, silu, softmax};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use rayon::prelude::*;

// ANCHOR: program
/// One compiled shader, shared by every dispatch that runs it. Part V's `Kernel` was a shader *and*
/// its buffers; a forward pass runs the same shader hundreds of times on different buffers, so here
/// the two are split: one `Program` per shader, one descriptor set per dispatch.
struct Program<'g> {
    gpu: &'g Gpu,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// The shaders of the forward pass: (SPIR-V, storage-buffer bindings, push-constant words).
/// `Op as usize` indexes this table and `GpuModel::programs`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    MatVecQ8_0,
    MatVecQ4K,
    MatVecQ6K,
    RmsNorm,
    Rope,
    Attention,
    Add,
    SiluMul,
}
const PROGRAMS: [(&[u8], u32, u32); 8] = [
    (MATVEC_Q8_0_SPV, 4, 2),
    (MATVEC_Q4_K_SPV, 3, 2),
    (MATVEC_Q6_K_SPV, 4, 2),
    (RMSNORM_SPV, 3, 2),
    (ROPE_SPV, 7, 3),
    (ATTENTION_SPV, 5, 4),
    (ADD_SPV, 3, 1),
    (SILU_MUL_SPV, 2, 1),
];
// ANCHOR_END: program

impl<'g> Program<'g> {
    fn new(gpu: &'g Gpu, spirv: &[u8], n_bindings: u32, push_words: u32) -> Result<Program<'g>> {
        let d = &gpu.device;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))?;
        let bindings: Vec<_> = (0..n_bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // Null handles first: if a step fails, Drop destroys only what was created.
        let mut p = Program {
            gpu,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        // SAFETY: every create-info points at locals that outlive the call; all handles are from `d`.
        unsafe {
            p.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let ranges =
                [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_words * 4)];
            let set_layouts = [p.set_layout];
            p.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges),
                None,
            )?;
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let made = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(p.layout)],
                None,
            );
            d.destroy_shader_module(module, None);
            p.pipeline = made.map_err(|(_, e)| e)?[0];
        }
        Ok(p)
    }
}

impl Drop for Program<'_> {
    fn drop(&mut self) {
        // SAFETY: handles from this device (or null, which vkDestroy* ignores); GpuModel's Drop has
        // waited for the device, so no command buffer using the pipeline is executing.
        unsafe {
            let d = &self.gpu.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

// ANCHOR: step
/// One dispatch of the forward pass, described before anything is recorded. `bufs` are indexes
/// into `GpuModel::bufs`, in binding order. `wait`: a barrier goes before it (see `GpuModel::new`).
struct Step {
    op: Op,
    bufs: Vec<usize>,
    groups: [u32; 2],
    push: Vec<u32>,
    wait: bool,
}
// ANCHOR_END: step

// ANCHOR: gpu_model
/// A Llama model living on the GPU: every weight uploaded once, a KV cache and activations in GPU
/// buffers, and ONE command buffer that runs a whole token, recorded once and resubmitted per token.
pub struct GpuModel<'g, 'a> {
    gpu: &'g Gpu,
    pub cfg: Config,
    pub ctx: usize,
    /// The embedding table stays in the mmap: the CPU dequantizes one row per token (see `forward`).
    embd: Weight<'a>,
    rope_inv_freq: Vec<f32>,
    cmd: vk::CommandBuffer,
    pool: vk::DescriptorPool,
    programs: Vec<Program<'g>>,
    bufs: Vec<Buffer<'g>>,
    /// The buffers the CPU touches every token: residual stream in, position, RoPE table, logits out.
    x: usize,
    pos: usize,
    rope_cs: usize,
    logits: usize,
    pub weight_bytes: usize,
    pub dispatches: usize,
    pub barriers: usize,
}
// ANCHOR_END: gpu_model

impl<'g, 'a> GpuModel<'g, 'a> {
    pub fn new(gpu: &'g Gpu, model: &Model<'a>, ctx: usize) -> Result<GpuModel<'g, 'a>> {
        let c = model.cfg.clone();
        let ctx = ctx.min(c.max_ctx);
        let (hd, q_dim, kv_dim) = (c.head_dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        if hd % 64 != 0 || hd > 256 {
            return Err(format!("attention.comp needs head_dim = 64, 128, 192 or 256, not {hd}").into());
        }
        let max_x = gpu.props.limits.max_compute_work_group_count[0];

        let mut bufs: Vec<Buffer<'g>> = Vec::new();
        let mut add = |b: Buffer<'g>| {
            bufs.push(b);
            bufs.len() - 1
        };
        // ANCHOR: buffers
        // Activations: the same scratch vectors as model.rs's State, as GPU buffers.
        let x = add(gpu.buffer(c.dim * 4)?);
        let xb = add(gpu.buffer(c.dim * 4)?);
        let q = add(gpu.buffer(q_dim * 4)?);
        let k = add(gpu.buffer(kv_dim * 4)?);
        let v = add(gpu.buffer(kv_dim * 4)?);
        let att = add(gpu.buffer(q_dim * 4)?);
        let hb = add(gpu.buffer(c.hidden_dim * 4)?);
        let hb2 = add(gpu.buffer(c.hidden_dim * 4)?);
        let logits = add(gpu.buffer(c.vocab_size * 4)?);
        let pos = add(gpu.buffer(4)?); // u32, written by the CPU before every submit
        let rope_cs = add(gpu.buffer(hd * 4)?); // (cos, sin) per pair, likewise
        // ANCHOR_END: buffers
        drop(add);

        let mut weight_bytes = 0;
        let mut steps: Vec<Step> = Vec::new();
        // `vector` and `matvec` take `bufs` as an argument instead of capturing it: a closure that
        // held `&mut bufs` would block every other use of `bufs` (like the K/V cache pushes below).
        fn vector<'g>(gpu: &'g Gpu, bufs: &mut Vec<Buffer<'g>>, v: &[f32]) -> Result<usize> {
            let mut b = gpu.buffer(v.len() * 4)?;
            b.write_f32(v);
            bufs.push(b);
            Ok(bufs.len() - 1)
        }
        // ANCHOR: matvec_step
        // Upload `w` and describe `out = w @ input`.
        let mut matvec =
            |bufs: &mut Vec<Buffer<'g>>, w: &Weight, input: usize, out: usize, wait: bool| -> Result<Step> {
                let op = match w.dtype {
                    DType::Q8_0 => Op::MatVecQ8_0,
                    DType::Q4_K => Op::MatVecQ4K,
                    DType::Q6_K => Op::MatVecQ6K,
                    other => return Err(format!("no GPU mat-vec for {other:?}").into()),
                };
                let (wbufs, _) = upload(gpu, w)?;
                weight_bytes += w.data.len();
                let mut ids: Vec<usize> = wbufs
                    .into_iter()
                    .map(|b| {
                        bufs.push(b);
                        bufs.len() - 1
                    })
                    .collect();
                ids.extend([input, out]);
                Ok(Step { op, bufs: ids, groups: grid(w.rows, max_x), push: vec![w.rows as u32, w.cols as u32], wait })
            };
        // ANCHOR_END: matvec_step
        let eps = c.norm_eps.to_bits(); // push constants are raw 32-bit words; the shader sees a float
        let norm = |x: usize, w: usize, out: usize| Step {
            op: Op::RmsNorm,
            bufs: vec![x, w, out],
            groups: [1, 1],
            push: vec![c.dim as u32, eps],
            wait: true,
        };
        let elementwise = |n: usize| [n.div_ceil(64) as u32, 1];

        // ANCHOR: record_layer
        for layer in &model.layers {
            let attn_norm = vector(gpu, &mut bufs, &layer.attn_norm)?;
            let ffn_norm = vector(gpu, &mut bufs, &layer.ffn_norm)?;
            let kc = bufs.len();
            bufs.push(gpu.buffer(ctx * kv_dim * 4)?); // this layer's K cache: [ctx][kv_dim] f32
            bufs.push(gpu.buffer(ctx * kv_dim * 4)?); // and V cache
            let vc = kc + 1;

            // ---- attention ----                           wait = "needs the previous step's output"
            steps.push(norm(x, attn_norm, xb));
            steps.push(matvec(&mut bufs, &layer.wq, xb, q, true)?);
            steps.push(matvec(&mut bufs, &layer.wk, xb, k, false)?); // q, k, v only read xb:
            steps.push(matvec(&mut bufs, &layer.wv, xb, v, false)?); // no barrier between them
            steps.push(Step {
                op: Op::Rope,
                bufs: vec![pos, rope_cs, q, k, v, kc, vc],
                groups: elementwise((q_dim + kv_dim) / 2),
                push: vec![(q_dim / 2) as u32, (kv_dim / 2) as u32, (hd / 2) as u32],
                wait: true,
            });
            steps.push(Step {
                op: Op::Attention,
                bufs: vec![pos, q, kc, vc, att],
                groups: [c.n_heads as u32, 1], // one workgroup per query head
                push: vec![
                    (c.n_heads / c.n_kv_heads) as u32,
                    hd as u32,
                    kv_dim as u32,
                    (1.0 / (hd as f32).sqrt()).to_bits(),
                ],
                wait: true,
            });
            steps.push(matvec(&mut bufs, &layer.wo, att, xb, true)?);
            steps.push(Step {
                op: Op::Add,
                bufs: vec![x, xb, x],
                groups: elementwise(c.dim),
                push: vec![c.dim as u32],
                wait: true,
            });

            // ---- feed-forward (SwiGLU) ----
            steps.push(norm(x, ffn_norm, xb));
            steps.push(matvec(&mut bufs, &layer.w_gate, xb, hb, true)?);
            steps.push(matvec(&mut bufs, &layer.w_up, xb, hb2, false)?);
            steps.push(Step {
                op: Op::SiluMul,
                bufs: vec![hb, hb2],
                groups: elementwise(c.hidden_dim),
                push: vec![c.hidden_dim as u32],
                wait: true,
            });
            steps.push(matvec(&mut bufs, &layer.w_down, hb, xb, true)?);
            steps.push(Step {
                op: Op::Add,
                bufs: vec![x, xb, x],
                groups: elementwise(c.dim),
                push: vec![c.dim as u32],
                wait: true,
            });
        }
        let out_norm = vector(gpu, &mut bufs, &model.out_norm)?;
        steps.push(norm(x, out_norm, xb));
        steps.push(matvec(&mut bufs, &model.output, xb, logits, true)?);
        // ANCHOR_END: record_layer

        let programs =
            PROGRAMS.iter().map(|&(spv, nb, pw)| Program::new(gpu, spv, nb, pw)).collect::<Result<Vec<_>>>()?;
        let mut gm = GpuModel {
            gpu,
            ctx,
            embd: model.tok_embd,
            rope_inv_freq: model.rope_inv_freq.clone(),
            cmd: vk::CommandBuffer::null(),
            pool: vk::DescriptorPool::null(),
            programs,
            bufs,
            x,
            pos,
            rope_cs,
            logits,
            weight_bytes,
            dispatches: steps.len(),
            barriers: steps.iter().filter(|s| s.wait).count(),
            cfg: c,
        };
        gm.record(&steps)?;
        Ok(gm)
    }

    // ANCHOR: record
    /// Give every step its descriptor set, then record all of them into one command buffer. Nothing
    /// in it depends on the token or the position (those live in buffers the shaders read), so this
    /// runs once, and every token resubmits the same commands.
    fn record(&mut self, steps: &[Step]) -> Result<()> {
        let gpu = self.gpu;
        let d = &gpu.device;
        let n_desc: u32 = steps.iter().map(|s| s.bufs.len() as u32).sum();
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: n_desc }];
        let layouts: Vec<_> = steps.iter().map(|s| self.programs[s.op as usize].set_layout).collect();
        let ts = gpu.timestamps != vk::QueryPool::null();
        // SAFETY: every handle is from `d`; create-infos point at locals. Handles stored in `self`
        // are destroyed by Drop even if a later step fails. The command buffer is new, so not in use.
        unsafe {
            self.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(steps.len() as u32).pool_sizes(&sizes),
                None,
            )?;
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts),
            )?;
            let infos: Vec<Vec<[vk::DescriptorBufferInfo; 1]>> = steps
                .iter()
                .map(|s| {
                    s.bufs
                        .iter()
                        .map(|&b| {
                            [vk::DescriptorBufferInfo { buffer: self.bufs[b].buf, offset: 0, range: vk::WHOLE_SIZE }]
                        })
                        .collect()
                })
                .collect();
            let mut writes = Vec::new();
            for (set, step_infos) in sets.iter().zip(&infos) {
                for (i, info) in step_infos.iter().enumerate() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(*set)
                            .dst_binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(info),
                    );
                }
            }
            d.update_descriptor_sets(&writes, &[]);

            self.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(gpu.pool).command_buffer_count(1),
            )?[0];
            let cmd = self.cmd;
            // No ONE_TIME_SUBMIT: this buffer is submitted once per token, for the model's lifetime.
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            if ts {
                d.cmd_reset_query_pool(cmd, gpu.timestamps, 0, 2);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, gpu.timestamps, 0);
            }
            for (s, set) in steps.iter().zip(&sets) {
                if s.wait {
                    barrier(
                        d,
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                let p = &self.programs[s.op as usize];
                let push: Vec<u8> = s.push.iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[*set], &[]);
                d.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, s.groups[0], s.groups[1], 1);
            }
            if ts {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, gpu.timestamps, 1);
            }
            barrier(d, cmd, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
            d.end_command_buffer(cmd)?;
        }
        Ok(())
    }
    // ANCHOR_END: record

    // ANCHOR: forward
    /// The GPU's `Model::forward`: run `token` at position `pos`, return the logits and the timing.
    /// The CPU's part is small: one embedding row, the position, and this position's RoPE angles.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<(Vec<f32>, Timing)> {
        assert!(pos < self.ctx, "position {pos} beyond allocated context {}", self.ctx);
        let mut row = vec![0f32; self.cfg.dim];
        dequant_row(self.embd.dtype, self.embd.row(token as usize), &mut row);
        // Same f32 expression as Model::rope, so both backends rotate by bit-identical angles.
        let cs: Vec<f32> = self
            .rope_inv_freq
            .iter()
            .flat_map(|&inv| {
                let (sin, cos) = (pos as f32 * inv).sin_cos();
                [cos, sin]
            })
            .collect();
        // The previous submit has finished (submit waits for its fence), so the GPU isn't using these.
        self.bufs[self.x].write_f32(&row);
        self.bufs[self.pos].write(&(pos as u32).to_le_bytes());
        self.bufs[self.rope_cs].write_f32(&cs);
        // SAFETY: `cmd` was fully recorded by `record`, belongs to this device, isn't in use (every
        // submit waits), and writes timestamps 0 and 1 whenever the query pool exists.
        let t = unsafe { self.gpu.submit(self.cmd)? };
        Ok((self.bufs[self.logits].read_f32(self.cfg.vocab_size), t))
    }
    // ANCHOR_END: forward
}

impl Drop for GpuModel<'_, '_> {
    fn drop(&mut self) {
        // SAFETY: wait until the GPU is done with our command buffer, then free it and the descriptor
        // pool (which frees every set). The programs and buffers are dropped after this, as fields.
        unsafe {
            let d = &self.gpu.device;
            let _ = d.device_wait_idle();
            if self.cmd != vk::CommandBuffer::null() {
                d.free_command_buffers(self.gpu.pool, &[self.cmd]);
            }
            d.destroy_descriptor_pool(self.pool, None);
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// What a greedy GPU run produced: every token fed in (prompt, then generated), the logits after
/// each, and per-token timings.
struct Run {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    prompt_len: usize,
    prefill: Duration,
    decode: Duration,
    gpu_times: Vec<Duration>,
}

// ANCHOR: greedy
/// Greedy generation on the GPU. Prefill is just the decode step, token by token.
fn run_gpu(
    gm: &mut GpuModel,
    tok: &Tokenizer,
    prompt: &[u32],
    max_tokens: usize,
    keep_logits: bool,
    mut on_text: impl FnMut(&str),
) -> Result<Run> {
    let mut run = Run {
        tokens: Vec::new(),
        logits: Vec::new(),
        prompt_len: prompt.len(),
        prefill: Duration::ZERO,
        decode: Duration::ZERO,
        gpu_times: Vec::new(),
    };
    let mut utf8 = Utf8Stream::default();
    let t0 = Instant::now();
    let mut id = prompt[0];
    for pos in 0..gm.ctx {
        if pos == prompt.len() {
            run.prefill = t0.elapsed();
        }
        if pos >= prompt.len() {
            // `id` is a generated token: stop, or show it and feed it back in.
            if tok.eog.contains(&id) || pos - prompt.len() >= max_tokens {
                break;
            }
            on_text(&utf8.push(&tok.decode_bytes(id)));
        }
        let (logits, t) = gm.forward(id, pos)?;
        if pos >= prompt.len() {
            run.gpu_times.extend(t.gpu);
        }
        run.tokens.push(id);
        id = if pos + 1 < prompt.len() { prompt[pos + 1] } else { argmax(&logits) };
        if keep_logits {
            run.logits.push(logits);
        }
    }
    run.decode = t0.elapsed() - run.prefill;
    Ok(run)
}
// ANCHOR_END: greedy

// ANCHOR: reference
/// `Model::forward` with f32 activations everywhere: Part I's `dot_row` instead of the int8 kernels.
/// It does the math the GPU does, so comparing the two backends with it says *whose* rounding a
/// logit difference comes from. Slow, and only used for checking.
struct Reference<'m, 'a> {
    model: &'m Model<'a>,
    ctx: usize,
    k: Vec<f32>, // [layer][pos][kv_dim]
    v: Vec<f32>,
}

impl<'m, 'a> Reference<'m, 'a> {
    fn new(model: &'m Model<'a>, ctx: usize) -> Self {
        let n = model.cfg.n_layers * ctx * model.cfg.n_kv_heads * model.cfg.head_dim;
        Reference { model, ctx, k: vec![0.0; n], v: vec![0.0; n] }
    }

    fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        let (m, c) = (self.model, &self.model.cfg);
        let (hd, kv_dim) = (c.head_dim, c.n_kv_heads * c.head_dim);
        let mv = |w: &Weight, x: &[f32]| -> Vec<f32> {
            (0..w.rows).into_par_iter().map(|r| dot_row(w.dtype, w.row(r), x)).collect()
        };
        let norm = |x: &[f32], w: &[f32]| {
            let mut out = vec![0.0; x.len()];
            rmsnorm(&mut out, x, w, c.norm_eps);
            out
        };
        let mut x = vec![0.0; c.dim];
        dequant_row(m.tok_embd.dtype, m.tok_embd.row(token as usize), &mut x);
        for (l, layer) in m.layers.iter().enumerate() {
            let xb = norm(&x, &layer.attn_norm);
            let (mut q, mut k, v) = (mv(&layer.wq, &xb), mv(&layer.wk, &xb), mv(&layer.wv, &xb));
            m.rope(&mut q, pos);
            m.rope(&mut k, pos);
            let base = l * self.ctx * kv_dim;
            self.k[base + pos * kv_dim..][..kv_dim].copy_from_slice(&k);
            self.v[base + pos * kv_dim..][..kv_dim].copy_from_slice(&v);
            let mut att = vec![0.0; q.len()];
            for (h, out) in att.chunks_mut(hd).enumerate() {
                let off = base + (h / (c.n_heads / c.n_kv_heads)) * hd;
                let qh = &q[h * hd..][..hd];
                let mut sc: Vec<f32> =
                    (0..=pos).map(|t| dot(qh, &self.k[off + t * kv_dim..][..hd]) / (hd as f32).sqrt()).collect();
                softmax(&mut sc);
                for (t, a) in sc.iter().enumerate() {
                    out.iter_mut().zip(&self.v[off + t * kv_dim..][..hd]).for_each(|(o, v)| *o += a * v);
                }
            }
            x.iter_mut().zip(mv(&layer.wo, &att)).for_each(|(x, d)| *x += d);
            let xb = norm(&x, &layer.ffn_norm);
            let h: Vec<f32> =
                mv(&layer.w_gate, &xb).iter().zip(mv(&layer.w_up, &xb)).map(|(g, u)| silu(*g) * u).collect();
            x.iter_mut().zip(mv(&layer.w_down, &h)).for_each(|(x, d)| *x += d);
        }
        mv(&m.output, &norm(&x, &m.out_norm))
    }
}
// ANCHOR_END: reference

/// max |a - b| relative to max |b|: per-element relative error is meaningless for logits near zero.
fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    abs / b.iter().fold(0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE)
}

/// How far apart three sets of logits are, over a run's tokens. "ref" = the f32 `Reference`.
#[derive(Debug, Default)]
struct Check {
    steps: usize,
    max_abs_gpu_cpu: f32,
    max_rel_gpu_cpu: f32,
    max_rel_gpu_ref: f32,
    max_rel_cpu_ref: f32,
    argmax_gpu_cpu: usize,
    argmax_gpu_ref: usize,
}

// ANCHOR: check
/// Feed the GPU run's exact token sequence through the CPU's `Model::forward` (and the f32
/// `Reference`) and compare logits step by step. Also returns the CPU's time for the generated
/// (decode) positions, measured on `Model::forward` alone.
fn check_against_cpu(model: &Model, ctx: usize, run: &Run, verbose: bool) -> (Check, Duration) {
    let mut s = State::new(&model.cfg, ctx);
    let mut reference = Reference::new(model, ctx);
    let mut ck = Check::default();
    let mut decode = Duration::ZERO;
    for (pos, (&id, gpu)) in run.tokens.iter().zip(&run.logits).enumerate() {
        let t = Instant::now();
        let cpu = model.forward(&mut s, id, pos);
        if pos >= run.prompt_len {
            decode += t.elapsed();
        }
        let exact = reference.forward(id, pos);
        let abs = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let (gc, gr, cr) = (rel_err(gpu, cpu), rel_err(gpu, &exact), rel_err(cpu, &exact));
        let (a_cpu, a_gpu, a_ref) = (argmax(cpu), argmax(gpu), argmax(&exact));
        if verbose {
            let mark = if a_cpu == a_gpu { "" } else { "  <- argmax differs" };
            println!(
                "  pos {pos:3}: gpu-cpu abs {abs:.2e} rel {gc:.2e} | gpu-ref rel {gr:.2e} | cpu-ref rel {cr:.2e} | argmax cpu {a_cpu} gpu {a_gpu} ref {a_ref}{mark}"
            );
        }
        ck.steps += 1;
        ck.max_abs_gpu_cpu = ck.max_abs_gpu_cpu.max(abs);
        ck.max_rel_gpu_cpu = ck.max_rel_gpu_cpu.max(gc);
        ck.max_rel_gpu_ref = ck.max_rel_gpu_ref.max(gr);
        ck.max_rel_cpu_ref = ck.max_rel_cpu_ref.max(cr);
        ck.argmax_gpu_cpu += (a_cpu == a_gpu) as usize;
        ck.argmax_gpu_ref += (a_ref == a_gpu) as usize;
    }
    (ck, decode)
}
// ANCHOR_END: check

fn per_s(n: usize, t: Duration) -> f64 {
    n as f64 / t.as_secs_f64().max(1e-9)
}

/// `engine gpu-generate --model m.gguf --prompt "..." [--max-tokens N] [--ctx N] [--check 1]`.
/// With `check`, the CPU then runs the same tokens: logits are compared and its decode is timed.
pub fn generate(path: &Path, prompt: &str, max_tokens: usize, ctx: usize, check: bool) -> Result<()> {
    let gpu = Gpu::new()?;
    let g = Gguf::open(path)?;
    let model = Model::load(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let t = Instant::now();
    let mut gm = GpuModel::new(&gpu, &model, ctx)?;
    eprintln!(
        "{}: uploaded {:.0} MB of weights in {:.0} ms | ctx {} | {} dispatches, {} barriers, 1 submit per token",
        gpu.name(),
        gm.weight_bytes as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3,
        gm.ctx,
        gm.dispatches,
        gm.barriers
    );
    let ids = tok.encode(prompt);
    if ids.is_empty() || ids.len() >= gm.ctx {
        return Err(format!("prompt is {} tokens, context is {}", ids.len(), gm.ctx).into());
    }
    use std::io::Write;
    let run = run_gpu(&mut gm, &tok, &ids, max_tokens, check, |s| {
        print!("{s}");
        let _ = std::io::stdout().flush();
    })?;
    let n_gen = run.tokens.len() - run.prompt_len;
    let mut gpu_ms: Vec<f64> = run.gpu_times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    gpu_ms.sort_by(f64::total_cmp);
    let median = gpu_ms.get(gpu_ms.len() / 2).map_or("n/a".into(), |m| format!("{m:.2} ms"));
    println!();
    println!(
        "GPU: prompt {} tokens in {:.0} ms ({:.1} tok/s) | decode {n_gen} tokens at {:.1} tok/s | GPU time per token: median {median}",
        run.prompt_len,
        run.prefill.as_secs_f64() * 1e3,
        per_s(run.prompt_len, run.prefill),
        per_s(n_gen, run.decode),
    );
    if check {
        println!("CPU Model::forward on the same {} tokens:", run.tokens.len());
        let (ck, cpu_decode) = check_against_cpu(&model, gm.ctx, &run, true);
        println!(
            "CPU: decode {n_gen} tokens at {:.1} tok/s ({} threads, {} kernels)",
            per_s(n_gen, cpu_decode),
            rayon::current_num_threads(),
            crate::ops::kernels().name
        );
        println!(
            "check over {} steps: GPU vs CPU max |diff| {:.3e}, max rel {:.3e}, argmax agrees {}/{} | \
             GPU vs f32 ref max rel {:.3e}, argmax agrees {}/{} | CPU vs f32 ref max rel {:.3e}",
            ck.steps,
            ck.max_abs_gpu_cpu,
            ck.max_rel_gpu_cpu,
            ck.argmax_gpu_cpu,
            ck.steps,
            ck.max_rel_gpu_ref,
            ck.argmax_gpu_ref,
            ck.steps,
            ck.max_rel_cpu_ref
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ANCHOR: test
    /// GPU logits vs CPU logits over ~20 steps on both real models. Needs a Vulkan device and the
    /// model files: `cargo test --release --features vulkan -- --ignored`. Skips without either.
    #[test]
    #[ignore]
    fn gpu_forward_matches_cpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => return eprintln!("skipping: {e}"),
        };
        for file in ["smollm2-360m-instruct-q8_0.gguf", "smollm2-1.7b-instruct-q4_k_m.gguf"] {
            let path = Path::new("../models").join(file);
            if !path.exists() {
                eprintln!("skipping {file}: not found");
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            let model = Model::load(&g).unwrap();
            let tok = Tokenizer::from_gguf(&g).unwrap();
            let mut gm = GpuModel::new(&gpu, &model, 256).unwrap();
            let ids = tok.encode("Once upon a time, a small robot"); // no early end-of-text on either model
            let run = run_gpu(&mut gm, &tok, &ids, 22 - ids.len(), true, |_| {}).unwrap();
            let (ck, _) = check_against_cpu(&model, 256, &run, false);
            eprintln!("{file}: {ck:?}");
            // The CPU rounds activations to int8 before every mat-vec; the GPU keeps them f32 (see
            // the book). That costs ~1% of the largest logit, not more, and rarely flips the argmax.
            assert!(ck.max_rel_gpu_ref < 1e-3, "{file}: {ck:?}");
            assert!(ck.max_rel_gpu_cpu < 0.2, "{file}: {ck:?}");
            assert_eq!(ck.argmax_gpu_ref, ck.steps, "{file}: {ck:?}");
        }
    }
    // ANCHOR_END: test
}
