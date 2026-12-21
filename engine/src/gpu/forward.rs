//! The whole single-sequence decode forward pass on the GPU, and `engine gpu-generate`.
//! Book, Part V: "Designing the Backend Seam" and "The Whole Forward Pass on the GPU".
//!
//! This is a second implementation of `Model::forward`, not a change to it: the CPU code is untouched
//! and is used here as the reference the GPU logits are checked against.

use std::path::Path;
use std::time::{Duration, Instant};

use ash::vk;

use super::{
    ADD_SPV, ATTENTION_SPLIT_F16_SPV, ATTENTION_SPLIT_SPV, ATTENTION_SPV, ATTN_MERGE_SPV, Buffer, GELU_MUL_SPV, Gpu, MATMAT_INT_Q4_K_SPV,
    MATMAT_INT_Q6_K_SPV, MATMAT_INT_Q8_0_SPV, MATMAT_Q4_K_SPV, QUANTIZE_SPV,
    MATMAT_Q6_K_SPV, MATMAT_Q8_0_SPV, MATVEC_Q4_K_SPV, MATVEC_Q6_K_SPV, MATVEC_Q8_0_SPV, RMSNORM_SPV, ROPE_BATCH_F16_SPV,
    ROPE_BATCH_SPV, ROPE_SPV, SILU_MUL_SPV, Timing, barrier, grid, upload,
};
use crate::gguf::{DType, Gguf, Result};
use crate::model::{Config, Model, State};
use crate::ops::{Weight, dequant_row, dot, dot_row, gelu, rmsnorm, silu, softmax};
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
    // "Making the GPU Win": batched prefill, split attention, f16 KV cache.
    RopeBatch,
    RopeBatchF16,
    AttnSplit,
    AttnSplitF16,
    AttnMerge,
    MatMatQ8_0,
    MatMatQ4K,
    MatMatQ6K,
    // "Integers on the GPU": int8 activations and the integer dot product instruction.
    Quantize,
    MatMatIntQ8_0,
    MatMatIntQ4K,
    MatMatIntQ6K,
    // Gemma's feed-forward.
    GeluMul,
}
const PROGRAMS: [(&[u8], u32, u32); 21] = [
    (MATVEC_Q8_0_SPV, 4, 2),
    (MATVEC_Q4_K_SPV, 3, 2),
    (MATVEC_Q6_K_SPV, 4, 2),
    (RMSNORM_SPV, 3, 2),
    (ROPE_SPV, 7, 4), // these two don't read their last word (`neox`, `window`);
    (ATTENTION_SPV, 5, 5), // the versions that replace them do
    (ADD_SPV, 3, 1),
    (SILU_MUL_SPV, 2, 1),
    (ROPE_BATCH_SPV, 7, 4),
    (ROPE_BATCH_F16_SPV, 7, 4),
    (ATTENTION_SPLIT_SPV, 6, 6),
    (ATTENTION_SPLIT_F16_SPV, 6, 6),
    (ATTN_MERGE_SPV, 4, 2),
    (MATMAT_Q8_0_SPV, 5, 2),
    (MATMAT_Q4_K_SPV, 4, 2),
    (MATMAT_Q6_K_SPV, 5, 2),
    (QUANTIZE_SPV, 4, 1),
    (MATMAT_INT_Q8_0_SPV, 6, 2),
    (MATMAT_INT_Q4_K_SPV, 5, 2),
    (MATMAT_INT_Q6_K_SPV, 6, 2),
    (GELU_MUL_SPV, 2, 1),
];
// ANCHOR_END: program

// ANCHOR: cut
/// How many of `steps` go into the next command buffer: at least `n`, then on to a step that starts with a
/// barrier. That barrier also covers what the previous submit wrote; without one, a step could read old data.
fn cut(steps: &[Step], n: usize) -> usize {
    (n..steps.len()).find(|&i| steps[i].wait).unwrap_or(steps.len())
}
// ANCHOR_END: cut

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

// ANCHOR: opts
/// How to build a `GpuModel`. `Opts::CLASSIC` is "The Whole Forward Pass on the GPU" exactly; the
/// other fields switch on "Making the GPU Win: Batched Prefill and Tiled Attention".
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// Decode attention: split each head's positions across this many workgroups
    /// (attention_split.comp + attn_merge.comp). 0 = attention.comp, one workgroup per head;
    /// Gemma then gets 1, because only the split shaders know its attention.
    pub splits: u32,
    /// Store K and V as f16 (half the bytes and bandwidth of f32). Needs `splits > 0`.
    pub kv_f16: bool,
    /// Tokens per batched-prefill chunk (0 = no batched prefill: `prefill` is unavailable).
    pub chunk: usize,
    /// Batched prefill rounds activations to int8 and uses the integer dot product instruction.
    /// Ignored (f32 is used) on a GPU without it.
    pub int8: bool,
    /// The CPU will copy K and V out (`engine serve --gpu 1`): keep them in memory it reads fast.
    pub cpu_reads_kv: bool,
}

impl Opts {
    pub const CLASSIC: Opts = Opts { splits: 0, kv_f16: false, chunk: 0, int8: false, cpu_reads_kv: false };
    /// The defaults `gpu-generate` uses, picked by `engine gpu-bench` on the author's laptop.
    pub const FAST: Opts = Opts { splits: 16, kv_f16: true, chunk: 128, int8: true, cpu_reads_kv: false };
}

/// Splits per (token, head) in prefill attention. A chunk already has chunk x n_heads independent
/// rows, so a few splits are enough to even out the long rows at the end of the chunk.
const PREFILL_SPLITS: u32 = 4;
/// Command buffers per prefill chunk. Windows resets a GPU that spends about 2 s on one submit, and an 8B
/// model needs longer than that for 128 tokens late in a long chat. Short submits also let games in between.
const PREFILL_SUBMITS: usize = 8;
// ANCHOR_END: opts

// ANCHOR: gpu_model
/// A Llama model living on the GPU: every weight uploaded once, a KV cache and activations in GPU
/// buffers, and ONE command buffer that runs a whole token, recorded once and resubmitted per token.
pub struct GpuModel<'g, 'a> {
    gpu: &'g Gpu,
    pub cfg: Config,
    pub ctx: usize,
    /// The embedding table stays in the mmap: the CPU dequantizes one row per token (see `forward`).
    embd: Weight<'a>,
    /// RoPE frequencies of the ordinary layers, and of those with a sliding window.
    rope_inv_freq: [Vec<f32>; 2],
    /// Recorded command buffers (decode, then batched prefill's parts if `opts.chunk > 0`) and their pools.
    cmds: Vec<vk::CommandBuffer>,
    pools: Vec<vk::DescriptorPool>,
    programs: Vec<Program<'g>>,
    bufs: Vec<Buffer<'g>>,
    /// The buffers the CPU touches every token: residual stream in, position, RoPE tables, logits out.
    x: usize,
    pos: usize,
    rope_cs: [usize; 2],
    logits: usize,
    /// Each layer's K cache buffer; its V cache is the next one.
    kcs: Vec<usize>,
    /// Batched prefill's input rows ([chunk][dim]) and RoPE tables ([chunk][head_dim / 2] pairs).
    px: usize,
    pcs: [usize; 2],
    pub opts: Opts,
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    pub dispatches: usize,
    pub barriers: usize,
    pub prefill_dispatches: usize,
}
// ANCHOR_END: gpu_model

impl<'g, 'a> GpuModel<'g, 'a> {
    pub fn new(gpu: &'g Gpu, model: &Model<'a>, ctx: usize, mut opts: Opts) -> Result<GpuModel<'g, 'a>> {
        // shortcut: no shaders for Q/K/V biases, experts or latent attention yet; those models run on the CPU only.
        if model.layers.iter().any(|l| l.qkv_bias.is_some() || l.router.is_some() || l.mla.is_some()) {
            return Err("the GPU backend supports Llama and Gemma 3 models only (no Qwen2, Granite MoE or MiniCPM3); use the CPU".into());
        }
        let c = model.cfg.clone();
        let ctx = ctx.min(c.max_ctx);
        let (hd, q_dim, kv_dim) = (c.head_dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        if hd % 64 != 0 || hd > 256 {
            return Err(format!("attention.comp needs head_dim = 64, 128, 192 or 256, not {hd}").into());
        }
        if opts.kv_f16 && opts.splits == 0 {
            return Err("an f16 KV cache needs the split attention shader (splits > 0)".into());
        }
        if c.neox || c.window > 0 {
            opts.splits = opts.splits.max(1);
        }
        opts.int8 &= gpu.int_dot;
        let kv_elem = if opts.kv_f16 { 2 } else { 4 }; // bytes per cached K or V value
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
        let pos = add(gpu.buffer(8)?); // u32 position (and a token count, 1), written before every submit
        // (cos, sin) per pair, likewise. The second table is for layers with a sliding window (Gemma).
        let rope_cs = [add(gpu.buffer(hd * 4)?), add(gpu.buffer(hd * 4)?)];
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
        let norm_rows = |x: usize, w: usize, out: usize, rows: usize, width: usize| Step {
            op: Op::RmsNorm,
            bufs: vec![x, w, out],
            groups: [rows as u32, 1],
            push: vec![width as u32, eps],
            wait: true,
        };
        let norm = |x, w, out| norm_rows(x, w, out, 1, c.dim);
        let elementwise = |n: usize| [n.div_ceil(64) as u32, 1];

        // ANCHOR: record_layer
        let mut kcs = Vec::new();
        for (l, layer) in model.layers.iter().enumerate() {
            let windowed = c.windowed(l);
            let attn_norm = vector(gpu, &mut bufs, &layer.attn_norm)?;
            let ffn_norm = vector(gpu, &mut bufs, &layer.ffn_norm)?;
            let kc = bufs.len();
            bufs.push(gpu.buffer_in(ctx * kv_dim * kv_elem, opts.cpu_reads_kv)?); // this layer's K cache: [ctx][kv_dim] f32 (or f16)
            bufs.push(gpu.buffer_in(ctx * kv_dim * kv_elem, opts.cpu_reads_kv)?); // and V cache
            let vc = kc + 1;
            kcs.push(kc);

            // ---- attention ----                           wait = "needs the previous step's output"
            steps.push(norm(x, attn_norm, xb));
            steps.push(matvec(&mut bufs, &layer.wq, xb, q, true)?);
            steps.push(matvec(&mut bufs, &layer.wk, xb, k, false)?); // q, k, v only read xb:
            steps.push(matvec(&mut bufs, &layer.wv, xb, v, false)?); // no barrier between them
            if let Some([q_norm, k_norm]) = &layer.qk_norm {
                // Gemma: every head's q and k, in place. The two don't touch each other's data.
                let (qn, kn) = (vector(gpu, &mut bufs, q_norm)?, vector(gpu, &mut bufs, k_norm)?);
                steps.push(norm_rows(q, qn, q, c.n_heads, hd));
                steps.push(Step { wait: false, ..norm_rows(k, kn, k, c.n_kv_heads, hd) });
            }
            steps.push(Step {
                op: Op::Rope,
                bufs: vec![pos, rope_cs[windowed as usize], q, k, v, kc, vc],
                groups: elementwise((q_dim + kv_dim) / 2),
                push: vec![(q_dim / 2) as u32, (kv_dim / 2) as u32, (hd / 2) as u32, c.neox as u32],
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
                    c.att_scale.to_bits(),
                    if windowed { c.window as u32 } else { u32::MAX },
                ],
                wait: true,
            });
            steps.push(matvec(&mut bufs, &layer.wo, att, xb, true)?);
            if let Some([w, _]) = &layer.post_norm {
                steps.push(norm(xb, vector(gpu, &mut bufs, w)?, xb));
            }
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
                op: if c.gelu { Op::GeluMul } else { Op::SiluMul },
                bufs: vec![hb, hb2],
                groups: elementwise(c.hidden_dim),
                push: vec![c.hidden_dim as u32],
                wait: true,
            });
            steps.push(matvec(&mut bufs, &layer.w_down, hb, xb, true)?);
            if let Some([_, w]) = &layer.post_norm {
                steps.push(norm(xb, vector(gpu, &mut bufs, w)?, xb));
            }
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

        // ANCHOR: rewrite
        // The steps above are the previous chapter's decode graph. Batched prefill is the same graph
        // with a chunk of tokens instead of one, so it's built by rewriting those steps; and with
        // `splits > 0`, decode's attention step is rewritten into split + merge too.
        let chunk = opts.chunk;
        let splits_max = (opts.splits as usize).max(PREFILL_SPLITS as usize * chunk);
        let ml = bufs.len();
        bufs.push(gpu.buffer(c.n_heads * splits_max * 8)?); // partial (m, l) per (token, head, split)
        bufs.push(gpu.buffer(c.n_heads * splits_max * hd * 4)?); // partial acc
        let pacc = ml + 1;
        let kv_bytes = 2 * c.n_layers * ctx * kv_dim * kv_elem;
        let (rope_op, split_op) =
            if opts.kv_f16 { (Op::RopeBatchF16, Op::AttnSplitF16) } else { (Op::RopeBatch, Op::AttnSplit) };
        // ANCHOR: split_steps
        // `split`: an Attention step (bufs pos, q, kc, vc, out) as split + merge for `n` tokens.
        let split = |st: &Step, q: usize, out: usize, n: usize, s: u32| -> [Step; 2] {
            let (kc, vc) = (st.bufs[2], st.bufs[3]);
            let mut push = st.push.clone();
            push.push(s);
            [
                Step {
                    op: split_op,
                    bufs: vec![pos, q, kc, vc, ml, pacc],
                    groups: [s * c.n_heads as u32, n as u32],
                    push,
                    wait: true,
                },
                Step {
                    op: Op::AttnMerge,
                    bufs: vec![pos, ml, pacc, out],
                    groups: [c.n_heads as u32, n as u32],
                    push: vec![hd as u32, s],
                    wait: true,
                },
            ]
        };

        // ANCHOR_END: split_steps

        // ANCHOR: prefill_graph
        let mut prefill = Vec::new();
        let (mut px, mut pcs) = (0, [0; 2]);
        if chunk > 0 {
            // Chunk-sized twins of the decode activations: [chunk][width], token-major.
            let mut twin = std::collections::HashMap::new();
            for (b, width) in [(x, c.dim), (xb, c.dim), (q, q_dim), (k, kv_dim), (v, kv_dim), (att, q_dim), (hb, c.hidden_dim), (hb2, c.hidden_dim), (rope_cs[0], hd), (rope_cs[1], hd)] {
                bufs.push(gpu.buffer(chunk * width * 4)?);
                twin.insert(b, bufs.len() - 1);
            }
            (px, pcs) = (twin[&x], rope_cs.map(|b| twin[&b]));
            // int8 twins of whichever activation is being multiplied right now, and their block scales.
            let xq = bufs.len();
            if opts.int8 {
                let widest = c.dim.max(q_dim).max(c.hidden_dim);
                bufs.push(gpu.buffer(chunk * widest)?);
                bufs.push(gpu.buffer(chunk * widest / 32 * 8)?);
            }
            let tw = |b: usize| twin.get(&b).copied().unwrap_or(b); // weights, norms, caches: shared
            let rows_wide = |n: usize| [n.div_ceil(64) as u32, 1];
            // Every step but the last two (final norm, output head): prefill only fills the KV cache.
            for st in &steps[..steps.len() - 2] {
                let mut bufs: Vec<usize> = st.bufs.iter().map(|&b| tw(b)).collect();
                // ANCHOR: quantize_step
                let matvec = matches!(st.op, Op::MatVecQ8_0 | Op::MatVecQ4K | Op::MatVecQ6K);
                if opts.int8 && matvec {
                    let cols = st.push[1];
                    let input = bufs.len() - 2;
                    // `wait` marks the first mat-vec to read a new input, so that is when to convert it:
                    // wk and wv reuse wq's int8 activations, w_up reuses w_gate's.
                    if st.wait {
                        prefill.push(Step {
                            op: Op::Quantize,
                            bufs: vec![bufs[input], xq, xq + 1, pos],
                            groups: rows_wide(chunk * cols as usize / 32),
                            push: vec![cols],
                            wait: true,
                        });
                    }
                    bufs.splice(input..=input, [xq, xq + 1]);
                }
                // ANCHOR_END: quantize_step
                let mut next = Step { op: st.op, bufs, groups: st.groups, push: st.push.clone(), wait: st.wait };
                match st.op {
                    Op::RmsNorm => next.groups[0] *= chunk as u32, // one workgroup per row
                    Op::MatVecQ8_0 | Op::MatVecQ4K | Op::MatVecQ6K => {
                        next.op = match st.op {
                            Op::MatVecQ8_0 if opts.int8 => Op::MatMatIntQ8_0,
                            Op::MatVecQ4K if opts.int8 => Op::MatMatIntQ4K,
                            Op::MatVecQ6K if opts.int8 => Op::MatMatIntQ6K,
                            Op::MatVecQ8_0 => Op::MatMatQ8_0,
                            Op::MatVecQ4K => Op::MatMatQ4K,
                            _ => Op::MatMatQ6K,
                        };
                        next.bufs.push(pos); // the token count lives next to the position
                        next.groups = [st.push[0].div_ceil(128), chunk.div_ceil(64) as u32];
                    }
                    Op::Rope => {
                        next.op = rope_op;
                        next.groups = rows_wide(chunk * (q_dim + kv_dim) / 2);
                    }
                    Op::Attention => {
                        prefill.extend(split(st, tw(q), tw(att), chunk, PREFILL_SPLITS));
                        continue;
                    }
                    Op::Add | Op::SiluMul | Op::GeluMul => {
                        next.push[0] *= chunk as u32;
                        next.groups = rows_wide(next.push[0] as usize);
                    }
                    other => unreachable!("{other:?} in the decode graph"),
                }
                prefill.push(next);
            }
            if prefill.iter().any(|s| s.groups[0] > max_x) {
                return Err(format!("chunk {chunk} needs more than {max_x} workgroups in one dimension").into());
            }
        }
        // ANCHOR_END: prefill_graph
        // ANCHOR: decode_split
        if opts.splits > 0 {
            let old = std::mem::take(&mut steps);
            for st in old {
                match st.op {
                    Op::Rope => steps.push(Step { op: rope_op, ..st }),
                    Op::Attention => steps.extend(split(&st, q, att, 1, opts.splits)),
                    _ => steps.push(st),
                }
            }
        }
        // ANCHOR_END: decode_split
        // ANCHOR_END: rewrite

        let programs =
            PROGRAMS.iter().map(|&(spv, nb, pw)| Program::new(gpu, spv, nb, pw)).collect::<Result<Vec<_>>>()?;
        let mut gm = GpuModel {
            gpu,
            ctx,
            embd: model.tok_embd,
            rope_inv_freq: [model.rope_inv_freq.clone(), model.rope_inv_freq_window.clone()],
            cmds: Vec::new(),
            pools: Vec::new(),
            programs,
            bufs,
            x,
            pos,
            rope_cs,
            logits,
            kcs,
            px,
            pcs,
            opts,
            weight_bytes,
            kv_bytes,
            dispatches: steps.len(),
            barriers: steps.iter().filter(|s| s.wait).count(),
            prefill_dispatches: prefill.len(),
            cfg: c,
        };
        gm.record(&steps)?;
        if chunk > 0 {
            let mut rest = &prefill[..];
            while !rest.is_empty() {
                let (part, later) = rest.split_at(cut(rest, prefill.len().div_ceil(PREFILL_SUBMITS)));
                gm.record(part)?;
                rest = later;
            }
        }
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
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(steps.len() as u32).pool_sizes(&sizes),
                None,
            )?;
            self.pools.push(pool);
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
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

            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(gpu.pool).command_buffer_count(1),
            )?[0];
            self.cmds.push(cmd);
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
        self.embed(token, &mut row);
        // The previous submit has finished (submit waits for its fence), so the GPU isn't using these.
        self.bufs[self.x].write_f32(&row);
        self.bufs[self.pos].write(&[pos as u32, 1].map(u32::to_le_bytes).concat()); // position, 1 token
        for (freqs, &buf) in self.rope_inv_freq.iter().zip(&self.rope_cs) {
            self.bufs[buf].write_f32(&rope_cs(freqs, pos));
        }
        // SAFETY: `cmds[0]` was fully recorded by `record`, belongs to this device, isn't in use
        // (every submit waits), and writes timestamps 0 and 1 whenever the query pool exists.
        let t = unsafe { self.gpu.submit(self.cmds[0])? };
        Ok((self.bufs[self.logits].read_f32(self.cfg.vocab_size), t))
    }
    // ANCHOR_END: forward

    /// One token's row of the embedding table (Gemma multiplies it by a constant).
    fn embed(&self, token: u32, row: &mut [f32]) {
        dequant_row(self.embd.dtype, self.embd.row(token as usize), row);
        row.iter_mut().for_each(|v| *v *= self.cfg.embd_scale);
    }

    // ANCHOR: prefill
    /// Batched prefill: put `tokens` (at positions start..) into the KV cache, `opts.chunk` tokens
    /// per round of submits. No logits: run the prompt's last token through `forward` for those. Returns the
    /// GPU time (timestamps) summed over the submits.
    pub fn prefill(&mut self, tokens: &[u32], start: usize) -> Result<Duration> {
        let (chunk, dim) = (self.opts.chunk, self.cfg.dim);
        assert!(chunk > 0, "built without a batched-prefill command buffer (opts.chunk = 0)");
        assert!(start + tokens.len() <= self.ctx, "prefill beyond allocated context {}", self.ctx);
        let mut gpu_time = Duration::ZERO;
        for (i, part) in tokens.chunks(chunk).enumerate() {
            let p0 = start + i * chunk;
            let mut rows = vec![0f32; part.len() * dim];
            for (t, &tok) in part.iter().enumerate() {
                self.embed(tok, &mut rows[t * dim..][..dim]);
            }
            self.bufs[self.px].write_f32(&rows);
            self.bufs[self.pos].write(&[p0 as u32, part.len() as u32].map(u32::to_le_bytes).concat());
            for (freqs, &buf) in self.rope_inv_freq.iter().zip(&self.pcs) {
                let cs: Vec<f32> = (0..part.len()).flat_map(|t| rope_cs(freqs, p0 + t)).collect();
                self.bufs[buf].write_f32(&cs);
            }
            for &cmd in &self.cmds[1..] {
                // SAFETY: as in `forward`: every one of `cmds` is recorded, and each submit waits for the last.
                let t = unsafe { self.gpu.submit(cmd)? };
                gpu_time += t.gpu.unwrap_or(t.wall);
            }
        }
        Ok(gpu_time)
    }
    // ANCHOR_END: prefill

    /// Put one position's K and V into the cache, as if the GPU had computed them (f32 cache only).
    pub fn write_kv(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(!self.opts.kv_f16 && pos < self.ctx);
        let b = self.kcs[layer];
        self.bufs[b].write_f32_at(pos * k.len(), k);
        self.bufs[b + 1].write_f32_at(pos * v.len(), v);
    }

    /// Read K and V from position `pos` on, as many positions as `k` and `v` hold (f32 cache only).
    pub fn read_kv(&self, layer: usize, pos: usize, k: &mut [f32], v: &mut [f32]) {
        assert!(!self.opts.kv_f16);
        let at = pos * self.cfg.n_kv_heads * self.cfg.head_dim;
        self.bufs[self.kcs[layer]].read_f32_at(at, k);
        self.bufs[self.kcs[layer] + 1].read_f32_at(at, v);
    }
}

/// RoPE's (cos, sin) for every pair of a head at `pos`. Same f32 expression as Model::rope, so
/// both backends rotate by bit-identical angles.
fn rope_cs(inv_freq: &[f32], pos: usize) -> Vec<f32> {
    inv_freq
        .iter()
        .flat_map(|&inv| {
            let (sin, cos) = (pos as f32 * inv).sin_cos();
            [cos, sin]
        })
        .collect()
}

impl Drop for GpuModel<'_, '_> {
    fn drop(&mut self) {
        // SAFETY: wait until the GPU is done with our command buffer, then free it and the descriptor
        // pool (which frees every set). The programs and buffers are dropped after this, as fields.
        unsafe {
            let d = &self.gpu.device;
            let _ = d.device_wait_idle();
            if !self.cmds.is_empty() {
                d.free_command_buffers(self.gpu.pool, &self.cmds);
            }
            for &pool in &self.pools {
                d.destroy_descriptor_pool(pool, None);
            }
        }
    }
}

pub(super) fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// What a greedy GPU run produced: every token fed in (prompt, then generated), the logits after
/// each, and per-token timings.
struct Run {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    /// The position `logits[0]` belongs to: 0, or the prompt's last token after a batched prefill.
    first_logits: usize,
    prompt_len: usize,
    prefill: Duration,
    decode: Duration,
    gpu_times: Vec<Duration>,
}

// ANCHOR: greedy
/// Greedy generation on the GPU. Prefill is just the decode step, token by token (unless the model
/// was built with a prefill chunk: then all prompt tokens but the last go through `prefill`).
fn run_gpu(
    gm: &mut GpuModel,
    tok: &Tokenizer,
    prompt: &[u32],
    max_tokens: usize,
    keep_logits: bool,
    mut on_text: impl FnMut(&str),
) -> Result<Run> {
    let batched = gm.opts.chunk > 0 && prompt.len() > 1;
    let first = if batched { prompt.len() - 1 } else { 0 };
    let mut run = Run {
        tokens: Vec::new(),
        logits: Vec::new(),
        first_logits: first,
        prompt_len: prompt.len(),
        prefill: Duration::ZERO,
        decode: Duration::ZERO,
        gpu_times: Vec::new(),
    };
    let mut utf8 = Utf8Stream::default();
    let t0 = Instant::now();
    if batched {
        gm.prefill(&prompt[..first], 0)?;
        run.tokens.extend_from_slice(&prompt[..first]);
    }
    let mut id = prompt[first];
    for pos in first..gm.ctx {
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
        x.iter_mut().for_each(|v| *v *= c.embd_scale);
        // Gemma's extra norms; other models have none, and pass through.
        let maybe_norm = |x: Vec<f32>, w: Option<&Vec<f32>>| match w {
            Some(w) => x.chunks(w.len()).flat_map(|row| norm(row, w)).collect(),
            None => x,
        };
        for (l, layer) in m.layers.iter().enumerate() {
            let (freqs, first) = match c.windowed(l) {
                true => (&m.rope_inv_freq_window, (pos + 1).saturating_sub(c.window)),
                false => (&m.rope_inv_freq, 0),
            };
            let [q_norm, k_norm] = layer.qk_norm.as_ref().map_or([None; 2], |n| n.each_ref().map(Some));
            let [att_norm, ffn_norm] = layer.post_norm.as_ref().map_or([None; 2], |n| n.each_ref().map(Some));
            let xb = norm(&x, &layer.attn_norm);
            let (q, k, v) = (mv(&layer.wq, &xb), mv(&layer.wk, &xb), mv(&layer.wv, &xb));
            let (mut q, mut k) = (maybe_norm(q, q_norm), maybe_norm(k, k_norm));
            m.rope_with(freqs, &mut q, pos);
            m.rope_with(freqs, &mut k, pos);
            let base = l * self.ctx * kv_dim;
            self.k[base + pos * kv_dim..][..kv_dim].copy_from_slice(&k);
            self.v[base + pos * kv_dim..][..kv_dim].copy_from_slice(&v);
            let mut att = vec![0.0; q.len()];
            for (h, out) in att.chunks_mut(hd).enumerate() {
                let off = base + (h / (c.n_heads / c.n_kv_heads)) * hd;
                let qh = &q[h * hd..][..hd];
                let mut sc: Vec<f32> =
                    (first..=pos).map(|t| dot(qh, &self.k[off + t * kv_dim..][..hd]) * c.att_scale).collect();
                softmax(&mut sc);
                for (t, a) in (first..).zip(&sc) {
                    out.iter_mut().zip(&self.v[off + t * kv_dim..][..hd]).for_each(|(o, v)| *o += a * v);
                }
            }
            x.iter_mut().zip(maybe_norm(mv(&layer.wo, &att), att_norm)).for_each(|(x, d)| *x += d);
            let xb = norm(&x, &layer.ffn_norm);
            let act = if c.gelu { gelu } else { silu };
            let h: Vec<f32> =
                mv(&layer.w_gate, &xb).iter().zip(mv(&layer.w_up, &xb)).map(|(g, u)| act(*g) * u).collect();
            x.iter_mut().zip(maybe_norm(mv(&layer.w_down, &h), ffn_norm)).for_each(|(x, d)| *x += d);
        }
        mv(&m.output, &norm(&x, &m.out_norm))
    }
}
// ANCHOR_END: reference

/// max |a - b| relative to max |b|: per-element relative error is meaningless for logits near zero.
pub(super) fn rel_err(a: &[f32], b: &[f32]) -> f32 {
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
    for (pos, &id) in run.tokens.iter().enumerate() {
        let t = Instant::now();
        let cpu = model.forward(&mut s, id, pos);
        if pos >= run.prompt_len {
            decode += t.elapsed();
        }
        let exact = reference.forward(id, pos);
        // After a batched prefill the GPU has no logits for the prompt (but the caches are filled).
        let Some(gpu) = pos.checked_sub(run.first_logits).and_then(|i| run.logits.get(i)) else { continue };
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

/// `engine gpu-generate --model m.gguf --prompt "..." [--max-tokens N] [--ctx N] [--check 1]`
/// `[--splits S --kv-f16 0|1 --chunk N]` (see `Opts`). With `check`, the CPU then runs the same
/// tokens: logits are compared and its decode is timed.
pub fn generate(path: &Path, prompt: &str, max_tokens: usize, ctx: usize, check: bool, opts: Opts) -> Result<()> {
    let gpu = Gpu::new()?;
    let g = Gguf::open(path)?;
    let model = Model::load(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let t = Instant::now();
    let mut gm = GpuModel::new(&gpu, &model, ctx, opts)?;
    eprintln!(
        "{}: uploaded {:.0} MB of weights in {:.0} ms | ctx {} | {} dispatches, {} barriers, 1 submit per token",
        gpu.name(),
        gm.weight_bytes as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3,
        gm.ctx,
        gm.dispatches,
        gm.barriers
    );
    eprintln!("{:?} | KV cache {:.0} MB | prefill: {} dispatches per chunk", gm.opts, gm.kv_bytes as f64 / 1e6, gm.prefill_dispatches);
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

    const FILES: [&str; 4] = [
        "smollm2-360m-instruct-q8_0.gguf",
        "smollm2-1.7b-instruct-q4_k_m.gguf",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "gemma-3-4b-it-Q4_K_M.gguf",
    ];

    #[test]
    fn prefill_is_cut_only_at_barriers() {
        let steps: Vec<Step> = [1, 1, 0, 0, 1, 1, 0]
            .map(|w| Step { op: Op::Add, bufs: vec![], groups: [1, 1], push: vec![], wait: w == 1 })
            .into();
        assert_eq!([1, 2, 4, 6, 7, 9].map(|n| cut(&steps, n)), [1, 4, 4, 7, 7, 7]);
    }

    // ANCHOR: test
    /// GPU logits vs CPU logits over ~20 steps on real models. Needs a Vulkan device and the
    /// model files: `cargo test --release --features vulkan -- --ignored`. Skips without either.
    #[test]
    #[ignore]
    fn gpu_forward_matches_cpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => return eprintln!("skipping: {e}"),
        };
        for file in FILES {
            let path = Path::new("../models").join(file);
            if !path.exists() {
                eprintln!("skipping {file}: not found");
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            let mut model = Model::load(&g).unwrap();
            model.cfg.window = model.cfg.window.min(24); // Gemma: short enough for these prompts to cross it
            let tok = Tokenizer::from_gguf(&g).unwrap();
            let mut gm = GpuModel::new(&gpu, &model, 256, Opts::CLASSIC).unwrap();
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

    // ANCHOR: test_fast
    /// Batched prefill (three chunks of 16, the last one partial), split attention, and both KV
    /// cache types, against the f32 reference. Same requirements and skips as the test above.
    #[test]
    #[ignore]
    fn gpu_batched_prefill_and_split_attention_match_reference() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => return eprintln!("skipping: {e}"),
        };
        for file in FILES {
            let path = Path::new("../models").join(file);
            if !path.exists() {
                eprintln!("skipping {file}: not found");
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            let mut model = Model::load(&g).unwrap();
            model.cfg.window = model.cfg.window.min(24); // Gemma: short enough for these prompts to cross it
            let tok = Tokenizer::from_gguf(&g).unwrap();
            let ids = tok.encode(
                "Once upon a time, in a quiet town by the sea, there lived a small robot who loved to \
                 collect shells. Every single morning it walked slowly along the beach and",
            );
            assert!(ids.len() > 32 && ids.len() < 48, "{} prompt tokens: want 3 chunks of 16", ids.len());
            // f16 rounds every cached K and V value (~3 decimal digits): the error vs the f32
            // reference grows from ~1e-6 to ~4e-4 (measured), still 50x below the CPU's int8 error.
            // int8 activations round like the CPU's kernels do, so they get the CPU's kind of tolerance.
            for (kv_f16, int8, tol) in [(false, false, 1e-3), (true, false, 3e-3), (true, true, 5e-2)] {
                let opts = Opts { splits: 8, kv_f16, chunk: 16, int8, cpu_reads_kv: false };
                let mut gm = GpuModel::new(&gpu, &model, 256, opts).unwrap();
                let run = run_gpu(&mut gm, &tok, &ids, 6, true, |_| {}).unwrap();
                let (ck, _) = check_against_cpu(&model, 256, &run, false);
                eprintln!("{file} {opts:?}: {ck:?}");
                assert_eq!(ck.steps, 7, "{file}: logits for the last prompt token + 6 generated");
                assert!(ck.max_rel_gpu_ref < tol, "{file} {opts:?}: {ck:?}");
                assert!(ck.max_rel_gpu_cpu < 0.2, "{file} {opts:?}: {ck:?}");
                assert_eq!(ck.argmax_gpu_ref, ck.steps, "{file} {opts:?}: {ck:?}");
            }
        }
    }
    // ANCHOR_END: test_fast
}
