//! `engine gpu-info` and `engine gpu-test`: look at the device, then check and time the shaders.

use std::path::Path;
use std::time::{Duration, Instant};

use ash::vk;

use super::{Gpu, Kernel, repack_q8_0};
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
    gpu.run(&k, groups, &[n as u32], 1)?;
    let c = bc.read_f32(n);
    Ok((0..n).map(|i| (c[i] - (a[i] + b[i])).abs()).fold(0.0, f32::max))
}
// ANCHOR_END: vector_add

/// Matrices to try, small to large. Whichever exist in the file with a supported type are tested.
const CANDIDATES: [&str; 5] =
    ["blk.0.attn_q.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "output.weight", "token_embd.weight"];

pub fn test(path: &Path) -> Result<()> {
    let gpu = Gpu::new()?;
    println!("device: {}\n", gpu.name());
    let n = 1_000_003; // deliberately not a multiple of 64
    let err = vector_add(&gpu, n)?;
    println!("vector add, n = {n}: max abs error {err:e}  [{}]\n", if err == 0.0 { "ok" } else { "FAIL" });

    let g = Gguf::open(path)?;
    for name in CANDIDATES {
        let Some(t) = g.tensor(name) else { continue };
        let Ok(dtype) = DType::from_ggml(t.ggml_type) else { continue };
        if t.dims.len() != 2 {
            continue;
        }
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = Weight { dtype, rows, cols, row_bytes: dtype.bytes_for(cols)?, data: g.tensor_bytes(t)? };
        match dtype {
            DType::Q8_0 | DType::Q4_K => matvec(&gpu, name, &w)?,
            other => println!("{name}: {other:?}, no GPU shader yet, skipped\n"),
        }
    }
    Ok(())
}

// ANCHOR: matvec_check
fn matvec(gpu: &Gpu, name: &str, w: &Weight) -> Result<()> {
    let (rows, cols) = (w.rows, w.cols);
    println!("{name}: {:?}, {rows} x {cols}, {:.2} MB of weights", w.dtype, w.data.len() as f64 / 1e6);
    let lim = &gpu.props.limits;
    if rows > lim.max_compute_work_group_count[0] as usize || w.data.len() > lim.max_storage_buffer_range as usize {
        println!("  too big for one dispatch / one buffer on this device, skipped\n");
        return Ok(());
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();

    // Upload. On this iGPU it's a memcpy into memory the GPU reads directly.
    let mut bx = gpu.buffer(cols * 4)?;
    bx.write_f32(&x);
    let out = gpu.buffer(rows * 4)?;
    let mut weights = Vec::new(); // keeps the weight buffers alive as long as the kernel
    let spv = match w.dtype {
        DType::Q8_0 => {
            let (qs, ds) = repack_q8_0(w.data);
            for bytes in [qs, ds] {
                let mut b = gpu.buffer(bytes.len())?;
                b.write(&bytes);
                weights.push(b);
            }
            super::MATVEC_Q8_0_SPV
        }
        _ => {
            let mut b = gpu.buffer(w.data.len())?;
            b.write(w.data);
            weights.push(b);
            super::MATVEC_Q4_K_SPV
        }
    };
    let mut bufs: Vec<_> = weights.iter().collect();
    bufs.extend([&bx, &out]);
    let k = Kernel::new(gpu, spv, &bufs, 2)?;
    let push = [rows as u32, cols as u32];
    gpu.run(&k, rows as u32, &push, 1)?; // one workgroup per row
    let got = out.read_f32(rows);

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

    // Timing. Weights are already resident; we time submit -> fence only.
    let gbs = |t: Duration| w.data.len() as f64 / t.as_secs_f64() / 1e9;
    let mut single: Vec<Duration> = (0..20).map(|_| gpu.run(&k, rows as u32, &push, 1)).collect::<Result<_>>()?;
    single.sort();
    let reps = 20;
    let batched = gpu.run(&k, rows as u32, &push, reps)? / reps;
    let cpu = (0..5)
        .map(|_| {
            let t = Instant::now();
            ops::matmul(&mut engine, w, &x, &xq);
            t.elapsed()
        })
        .min()
        .unwrap_or_default();
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    println!("  GPU, 1 dispatch per submit:   best {:.3} ms, median {:.3} ms -> {:.1} GB/s (best)", ms(single[0]), ms(single[10]), gbs(single[0]));
    println!("  GPU, {reps} dispatches per submit: {:.3} ms each -> {:.1} GB/s", ms(batched), gbs(batched));
    println!("  CPU ops::matmul, {} threads: best {:.3} ms -> {:.1} GB/s\n", rayon::current_num_threads(), ms(cpu), gbs(cpu));
    Ok(())
}
// ANCHOR_END: matvec_check

/// Max abs error, and that error relative to the largest |reference| value (per-element relative
/// error is meaningless for outputs near zero).
fn report(label: &str, got: &[f32], want: &[f32]) {
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    println!("  {label:34} max abs err {abs:.3e}, rel {:.3e} (max |ref| {scale:.2})", abs / scale.max(f32::MIN_POSITIVE));
}
