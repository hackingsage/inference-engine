//! `engine gpu-info` and `engine gpu-test`: look at the device, then check and time the shaders.

use std::path::Path;
use std::time::{Duration, Instant};

use ash::vk;

use super::{Gpu, Kernel, MatVec, Timing, grid};
use crate::gguf::{DType, Gguf, Result};
use crate::ops::{self, Weight};
use crate::quant::QVec;

// ANCHOR: info
pub fn info() -> Result<()> {
    let gpu = Gpu::new()?;
    let inst = &gpu.instance;
    // SAFETY: the instance is valid for as long as `gpu` lives; every handle comes from it.
    let pdevs = unsafe { inst.enumerate_physical_devices()? };
    for (n, &pd) in pdevs.iter().enumerate() {
        // SAFETY: `pd` came from this instance.
        let (p, mem, families) = unsafe {
            (
                inst.get_physical_device_properties(pd),
                inst.get_physical_device_memory_properties(pd),
                inst.get_physical_device_queue_family_properties(pd),
            )
        };
        let v = p.api_version;
        let name = p.device_name_as_c_str().map(|s| s.to_string_lossy()).unwrap_or_default();
        let chosen = if pd == gpu.pdev { "  <- the engine uses this one" } else { "" };
        println!("device {n}: {name} ({:?}){chosen}", p.device_type);
        println!(
            "  Vulkan {}.{}.{} | driver 0x{:x} | vendor 0x{:04x} device 0x{:04x}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v),
            p.driver_version,
            p.vendor_id,
            p.device_id
        );

        println!("  queue families:");
        for (i, f) in families.iter().enumerate() {
            println!("    {i}: {} queue(s), {:?}, timestamp bits {}", f.queue_count, f.queue_flags, f.timestamp_valid_bits);
        }
        println!("  memory heaps:");
        for (i, h) in mem.memory_heaps_as_slice().iter().enumerate() {
            println!("    {i}: {:.1} GiB {:?}", h.size as f64 / (1u64 << 30) as f64, h.flags);
        }
        println!("  memory types:");
        let shared = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        for (i, t) in mem.memory_types_as_slice().iter().enumerate() {
            let note = if t.property_flags.contains(shared) { "  <- DEVICE_LOCAL + HOST_VISIBLE: CPU and GPU share it" } else { "" };
            println!("    {i}: heap {} {:?}{note}", t.heap_index, t.property_flags);
        }

        let l = &p.limits;
        println!("  compute limits:");
        println!("    maxComputeWorkGroupSize        {:?}", l.max_compute_work_group_size);
        println!("    maxComputeWorkGroupInvocations {}", l.max_compute_work_group_invocations);
        println!("    maxComputeWorkGroupCount       {:?}", l.max_compute_work_group_count);
        println!("    maxComputeSharedMemorySize     {} KiB", l.max_compute_shared_memory_size / 1024);
        println!("    maxStorageBufferRange          {} MiB", l.max_storage_buffer_range / (1 << 20));
        println!("    maxPushConstantsSize           {} bytes", l.max_push_constants_size);
        println!("    timestampPeriod                {} ns", l.timestamp_period);

        // Subgroup facts live in extension structs, chained behind PhysicalDeviceProperties2 (1.1+).
        if v >= vk::API_VERSION_1_1 {
            let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sz = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
            if v >= vk::API_VERSION_1_3 {
                p2 = p2.push_next(&mut sz); // core in 1.3; chaining it on older devices is invalid
            }
            // SAFETY: `pd` is valid and the chain points at live structs.
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
            println!("  subgroups:");
            println!("    subgroupSize (default)         {}", sg.subgroup_size);
            if v >= vk::API_VERSION_1_3 {
                println!("    min/max subgroup size          {} / {}", sz.min_subgroup_size, sz.max_subgroup_size);
            }
            println!("    supported operations           {:?}", sg.supported_operations);
        }
        println!();
    }
    Ok(())
}
// ANCHOR_END: info

// ANCHOR: vector_add
/// Run the add shader on `n` elements and return the largest |gpu - cpu| difference.
pub fn vector_add(gpu: &Gpu, n: usize) -> Result<f32> {
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 0.5 - i as f32 * 2.0).collect();
    let (mut ba, mut bb, bc) = (gpu.buffer(n * 4)?, gpu.buffer(n * 4)?, gpu.buffer(n * 4)?);
    ba.write_f32(&a);
    bb.write_f32(&b);
    let k = Kernel::new(gpu, super::ADD_SPV, &[&ba, &bb, &bc], 1)?;
    let groups = n.div_ceil(64) as u32; // 64 = local_size_x in add.comp
    gpu.run(&k, [groups, 1], &[n as u32], 1)?;
    let c = bc.read_f32(n);
    Ok((0..n).map(|i| (c[i] - (a[i] + b[i])).abs()).fold(0.0, f32::max))
}
// ANCHOR_END: vector_add

/// Matrices to try, small to large. Whichever exist in the file with a supported type are tested.
const CANDIDATES: [&str; 6] = [
    "blk.0.attn_q.weight",
    "blk.0.attn_v.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "output.weight",
    "token_embd.weight",
];

pub fn test(path: &Path) -> Result<()> {
    let gpu = Gpu::new()?;
    let kind = if gpu.compute_only { "compute-only" } else { "graphics + compute" };
    println!("device: {}, queue family {} ({kind})", gpu.name(), gpu.family);
    println!("timestampPeriod {} ns\n", gpu.props.limits.timestamp_period);
    let n = 1_000_003; // deliberately not a multiple of 64
    let err = vector_add(&gpu, n)?;
    println!("vector add, n = {n}: max abs error {err:e}  [{}]\n", if err == 0.0 { "ok" } else { "FAIL" });

    let g = Gguf::open(path)?;
    for name in CANDIDATES {
        let Some(w) = weight(&g, name)? else { continue };
        match w.dtype {
            DType::Q8_0 | DType::Q4_K | DType::Q6_K => matvec(&gpu, name, &w)?,
            other => println!("{name}: {other:?}, no GPU shader yet, skipped\n"),
        }
    }
    layer(&gpu, &g, 0)
}

/// A 2-D tensor as a `Weight`, if the file has it with a type the engine knows.
fn weight<'a>(g: &'a Gguf, name: &str) -> Result<Option<Weight<'a>>> {
    let Some(t) = g.tensor(name) else { return Ok(None) };
    let Ok(dtype) = DType::from_ggml(t.ggml_type) else { return Ok(None) };
    if t.dims.len() != 2 {
        return Ok(None);
    }
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    Ok(Some(Weight { dtype, rows, cols, row_bytes: dtype.bytes_for(cols)?, data: g.tensor_bytes(t)? }))
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

/// The GPU time of a run (timestamps), or "n/a" if the queue family has none.
fn gpu_ms(t: Option<Duration>) -> String {
    t.map_or("n/a".into(), |t| format!("{:.3} ms", ms(t)))
}

// ANCHOR: matvec_check
fn matvec(gpu: &Gpu, name: &str, w: &Weight) -> Result<()> {
    let (rows, cols) = (w.rows, w.cols);
    println!("{name}: {:?}, {rows} x {cols}, {:.2} MB of weights", w.dtype, w.data.len() as f64 / 1e6);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();

    // Upload. On this iGPU it's a memcpy into memory the GPU reads directly.
    let mut bx = gpu.buffer(cols * 4)?;
    bx.write_f32(&x);
    let out = gpu.buffer(rows * 4)?;
    let mv = match MatVec::new(gpu, w, &bx, &out) {
        Ok(mv) => mv,
        Err(e) => {
            println!("  skipped: {e}\n");
            return Ok(());
        }
    };
    gpu.run_seq(&[mv.dispatch(false)])?;
    let got = out.read_f32(rows);
    // The same work on a deliberately narrow grid (1000 workgroups wide), so the 2-D wrap-around
    // that matrices taller than 65,536 rows need gets tested on every matrix.
    gpu.run(&mv.kernel, grid(rows, 1000), &mv.push, 1)?;
    let wrapped = out.read_f32(rows) == got;

    // Two CPU references: exact (dequantize, f64 sum) and the engine's own int8 kernels.
    let mut row = vec![0f32; cols];
    let exact: Vec<f32> = (0..rows)
        .map(|r| {
            ops::dequant_row(w.dtype, w.row(r), &mut row);
            row.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
        })
        .collect();
    let mut xq = QVec::default();
    xq.quantize(&x);
    let mut engine = vec![0f32; rows];
    ops::matmul(&mut engine, w, &x, &xq);
    report("vs exact f32/f64 reference", &got, &exact);
    report(&format!("vs ops::matmul ({}, int8 x)", ops::kernels().name), &got, &engine);
    println!("  2-D grid, 1000 workgroups wide       {}", if wrapped { "identical [ok]" } else { "DIFFERENT [FAIL]" });

    // Timing. Weights are already resident. Wall = submit -> fence; GPU = timestamp difference.
    let gbs = |t: Duration| w.data.len() as f64 / t.as_secs_f64() / 1e9;
    let mut single: Vec<Timing> = (0..20).map(|_| gpu.run_seq(&[mv.dispatch(false)])).collect::<Result<_>>()?;
    single.sort_by_key(|t| t.wall);
    let gpu_best = single.iter().filter_map(|t| t.gpu).min();
    let reps = 20;
    let batched = gpu.run(&mv.kernel, mv.groups, &mv.push, reps)?;
    let cpu = (0..5)
        .map(|_| {
            let t = Instant::now();
            ops::matmul(&mut engine, w, &x, &xq);
            t.elapsed()
        })
        .min()
        .unwrap_or_default();
    println!(
        "  GPU, 1 dispatch per submit:    wall best {:.3} ms, median {:.3} ms | GPU {} -> {:.1} GB/s",
        ms(single[0].wall),
        ms(single[10].wall),
        gpu_ms(gpu_best),
        gbs(gpu_best.unwrap_or(single[0].wall))
    );
    let each = batched.gpu.map(|t| t / reps);
    println!(
        "  GPU, {reps} dispatches per submit: wall {:.3} ms each           | GPU {} each -> {:.1} GB/s",
        ms(batched.wall / reps),
        gpu_ms(each),
        gbs(each.unwrap_or(batched.wall / reps))
    );
    println!("  CPU ops::matmul, {} threads:   best {:.3} ms -> {:.1} GB/s\n", rayon::current_num_threads(), ms(cpu), gbs(cpu));
    Ok(())
}
// ANCHOR_END: matvec_check

// ANCHOR: layer
/// The seven mat-vecs of one transformer layer, in the order decode runs them, and whether each must
/// wait for the ones before it: q, k, v all read the same x; o reads the attention output (after
/// q, k, v); gate and up read the normalised residual (after o); down reads silu(gate) * up.
const LAYER: [(&str, bool); 7] = [
    ("attn_q", false),
    ("attn_k", false),
    ("attn_v", false),
    ("attn_output", true),
    ("ffn_gate", true),
    ("ffn_up", false),
    ("ffn_down", true),
];

/// Record one layer's mat-vecs into ONE command buffer (barriers where decode has a dependency),
/// time it with timestamps, and compare with the CPU doing the same seven `ops::matmul`s.
fn layer(gpu: &Gpu, g: &Gguf, blk: usize) -> Result<()> {
    let mut ws = Vec::new();
    for (name, _) in LAYER {
        match weight(g, &format!("blk.{blk}.{name}.weight"))? {
            Some(w) => ws.push(w),
            None => return Ok(println!("layer {blk}: no {name} matrix, one-layer benchmark skipped")),
        }
    }
    let bytes: usize = ws.iter().map(|w| w.data.len()).sum();
    let types: Vec<String> = LAYER.iter().zip(&ws).map(|((n, _), w)| format!("{n} {:?} {}x{}", w.dtype, w.rows, w.cols)).collect();
    println!("one layer (blk.{blk}), {:.2} MB of weights: {}", bytes as f64 / 1e6, types.join(", "));

    // One x long enough for every matrix (ffn_down reads 8192); each reads its first `cols` values.
    let max_cols = ws.iter().map(|w| w.cols).max().unwrap_or(0);
    let x: Vec<f32> = (0..max_cols).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut bx = gpu.buffer(max_cols * 4)?;
    bx.write_f32(&x);
    let outs: Vec<_> = ws.iter().map(|w| gpu.buffer(w.rows * 4)).collect::<Result<_>>()?;
    let mvs: Vec<_> = ws.iter().zip(&outs).map(|(w, o)| MatVec::new(gpu, w, &bx, o)).collect::<Result<_>>()?;
    let steps: Vec<_> = mvs.iter().zip(LAYER).map(|(m, (_, wait))| m.dispatch(wait)).collect();

    // Check every output against the CPU path, then time both.
    gpu.run_seq(&steps)?;
    let xqs: Vec<QVec> = ws
        .iter()
        .map(|w| {
            let mut q = QVec::default();
            q.quantize(&x[..w.cols]);
            q
        })
        .collect();
    let mut cpu_outs: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; w.rows]).collect();
    let cpu_layer = |cpu_outs: &mut Vec<Vec<f32>>| {
        for ((w, xq), out) in ws.iter().zip(&xqs).zip(cpu_outs.iter_mut()) {
            ops::matmul(out, w, &x[..w.cols], xq);
        }
    };
    cpu_layer(&mut cpu_outs);
    let worst = outs
        .iter()
        .zip(&cpu_outs)
        .map(|(o, c)| {
            let got = o.read_f32(c.len());
            let abs = got.iter().zip(c).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            abs / c.iter().fold(0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE)
        })
        .fold(0.0, f32::max);
    println!("  all 7 outputs vs ops::matmul: worst rel err {worst:.3e} (the CPU's int8 x, as above)");

    let mut runs: Vec<Timing> = (0..20).map(|_| gpu.run_seq(&steps)).collect::<Result<_>>()?;
    runs.sort_by_key(|t| t.wall);
    let gpu_best = runs.iter().filter_map(|t| t.gpu).min();
    let mut gpu_all: Vec<Duration> = runs.iter().filter_map(|t| t.gpu).collect();
    gpu_all.sort();
    let cpu = (0..5)
        .map(|_| {
            let t = Instant::now();
            cpu_layer(&mut cpu_outs);
            t.elapsed()
        })
        .min()
        .unwrap_or_default();
    let gbs = |t: Duration| bytes as f64 / t.as_secs_f64() / 1e9;
    println!("  GPU, 7 dispatches + 3 barriers in one submit (20 submits):");
    println!("    wall (submit -> fence): best {:.3} ms, median {:.3} ms", ms(runs[0].wall), ms(runs[10].wall));
    if let Some(best) = gpu_best {
        println!("    GPU time (timestamps):  best {:.3} ms, median {:.3} ms -> {:.1} GB/s", ms(best), ms(gpu_all[gpu_all.len() / 2]), gbs(best));
    }
    println!("  CPU, the same 7 ops::matmul, {} threads: best {:.3} ms -> {:.1} GB/s", rayon::current_num_threads(), ms(cpu), gbs(cpu));
    Ok(())
}
// ANCHOR_END: layer

/// Max abs error, and that error relative to the largest |reference| value (per-element relative
/// error is meaningless for outputs near zero).
fn report(label: &str, got: &[f32], want: &[f32]) {
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    println!("  {label:34} max abs err {abs:.3e}, rel {:.3e} (max |ref| {scale:.2})", abs / scale.max(f32::MIN_POSITIVE));
}
