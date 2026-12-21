//! A Vulkan compute prototype (only built with `--features vulkan`). Book, Part V.
//!
//! The groundwork: create a device, allocate buffers, build compute pipelines from the SPIR-V that
//! build.rs compiled, and run a dispatch.
//! `engine gpu-info` and `engine gpu-test` (cmd.rs) use it, and forward.rs builds the whole
//! decode forward pass from it (`engine gpu-generate`).
//!
//! Ownership: `Gpu` owns the instance and device. `Buffer` and `Kernel` borrow the `Gpu`, so the
//! borrow checker guarantees they are dropped (and their Vulkan objects destroyed) before it is.

mod bench;
mod cmd;
mod forward;
mod serve;
pub use bench::bench;
pub use cmd::{info, test};
pub use forward::{Opts, generate};
pub use serve::GpuPrefill;

use std::time::{Duration, Instant};

use ash::vk;

use crate::gguf::{DType, Result};
use crate::ops::Weight;

/// SPIR-V compiled from src/gpu/shaders/*.comp by build.rs.
pub const ADD_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add.spv"));
pub const MATVEC_Q8_0_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8_0.spv"));
pub const MATVEC_Q4_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_k.spv"));
pub const MATVEC_Q6_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q6_k.spv"));
pub const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
pub const ROPE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv"));
pub const ATTENTION_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv"));
pub const SILU_MUL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silu_mul.spv"));
pub const GELU_MUL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gelu_mul.spv"));
pub const ROPE_BATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope_batch.spv"));
pub const ROPE_BATCH_F16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope_batch_f16.spv"));
pub const ATTENTION_SPLIT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention_split.spv"));
pub const ATTENTION_SPLIT_F16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention_split_f16.spv"));
pub const ATTN_MERGE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_merge.spv"));
pub const MATMAT_Q8_0_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_q8_0.spv"));
pub const MATMAT_Q4_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_q4_k.spv"));
pub const MATMAT_Q6_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_q6_k.spv"));
pub const QUANTIZE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quantize.spv"));
pub const MATMAT_INT_Q8_0_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_int_q8_0.spv"));
pub const MATMAT_INT_Q4_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_int_q4_k.spv"));
pub const MATMAT_INT_Q6_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmat_int_q6_k.spv"));

// ANCHOR: gpu
/// One Vulkan device with one compute queue: everything needed to run a compute shader.
pub struct Gpu {
    _entry: ash::Entry, // the loaded vulkan-1.dll; must outlive the instance
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub props: vk::PhysicalDeviceProperties,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// The queue family we submit to, and whether it is compute-only (see `pick_queue_family`).
    pub family: u32,
    pub compute_only: bool,
    /// The integer dot product instruction (VK_KHR_shader_integer_dot_product) is available and enabled.
    pub int_dot: bool,
    /// Which bits of a timestamp are valid (0 = this queue family has no timestamps).
    timestamp_mask: u64,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    timestamps: vk::QueryPool, // 2 queries: before and after the work; null if unsupported
}
// ANCHOR_END: gpu

/// What one submission cost. `wall`: CPU clock from vkQueueSubmit to the fence. `gpu`: the GPU's own
/// clock between the first and the last command (timestamp queries), None if the queue can't do that.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub wall: Duration,
    pub gpu: Option<Duration>,
}

/// One dispatch to record: `kernel` with a 2-D grid of `groups` workgroups and these push constants.
/// `wait`: put a pipeline barrier before it, so it sees everything earlier dispatches wrote.
#[derive(Clone, Copy)]
pub struct Dispatch<'a> {
    pub kernel: &'a Kernel<'a>,
    pub groups: [u32; 2],
    pub push: &'a [u32],
    pub wait: bool,
}

impl Gpu {
    // ANCHOR: gpu_new
    pub fn new() -> Result<Gpu> {
        // SAFETY: loads the system Vulkan loader (vulkan-1.dll / libvulkan.so). Its initialisation
        // code runs in our process; that is the deal with any driver.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"engine").api_version(vk::API_VERSION_1_1);
        // SAFETY: `app` and the create-info live until the call returns.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        // Until the device exists, errors must destroy the instance: `Partial` does it unless disarmed.
        let partial = Partial(&instance);

        // Pick a GPU: prefer a real one (discrete or integrated) over a CPU emulation like llvmpipe.
        // SAFETY: valid instance.
        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let rank = |p: &vk::PhysicalDevice| {
            // SAFETY: `p` came from this instance.
            match unsafe { instance.get_physical_device_properties(*p) }.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                _ => 2,
            }
        };
        let pdev = *pdevs.iter().min_by_key(|p| rank(p)).ok_or("no Vulkan device found")?;
        // SAFETY: `pdev` came from this instance.
        let (props, mem_props, families) = unsafe {
            (
                instance.get_physical_device_properties(pdev),
                instance.get_physical_device_memory_properties(pdev),
                instance.get_physical_device_queue_family_properties(pdev),
            )
        };
        let flags: Vec<_> = families.iter().map(|f| f.queue_flags).collect();
        let family = pick_queue_family(&flags).ok_or("device has no compute queue")?;
        let bits = families[family as usize].timestamp_valid_bits;

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        // ANCHOR: int_dot_feature
        // Optional features must be asked for twice: does the GPU have it, then "enable it, please".
        let ext = ash::khr::shader_integer_dot_product::NAME;
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        // SAFETY: valid `pdev`; `dot` outlives the query that fills it in. We only query the feature
        // struct when the extension it belongs to exists.
        let int_dot = unsafe {
            let exts = instance.enumerate_device_extension_properties(pdev)?;
            exts.iter().any(|e| e.extension_name_as_c_str() == Ok(ext)) && {
                instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut dot));
                dot.shader_integer_dot_product == vk::TRUE
            }
        };
        let names = [ext.as_ptr()];
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo);
        if int_dot {
            info = info.enabled_extension_names(&names).push_next(&mut dot);
        }
        // SAFETY: `info` points at live data; `family` is a valid index for `pdev`.
        let device = unsafe { instance.create_device(pdev, &info, None)? };
        // ANCHOR_END: int_dot_feature
        std::mem::forget(partial);

        // From here on, `Drop for Gpu` cleans up after any error: it destroys the device and instance,
        // and vkDestroy* ignores the null handles of whatever wasn't created yet.
        let mut gpu = Gpu {
            _entry: entry,
            instance,
            pdev,
            props,
            mem_props,
            family,
            compute_only: !flags[family as usize].contains(vk::QueueFlags::GRAPHICS),
            int_dot,
            timestamp_mask: if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 },
            device,
            queue: vk::Queue::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            timestamps: vk::QueryPool::null(),
        };
        let d = &gpu.device;
        // SAFETY: valid device; we asked for exactly one queue in `family`; create-infos are locals.
        unsafe {
            gpu.queue = d.get_device_queue(family, 0);
            gpu.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            gpu.cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(gpu.pool).command_buffer_count(1))?[0];
            gpu.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            if bits > 0 {
                let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
                gpu.timestamps = d.create_query_pool(&info, None)?;
            }
        }
        Ok(gpu)
    }
    // ANCHOR_END: gpu_new

    pub fn name(&self) -> String {
        self.props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    }

    // ANCHOR: run
    /// Record `steps` into the command buffer, submit it, wait, and say how long it took.
    pub fn run_seq(&self, steps: &[Dispatch]) -> Result<Timing> {
        let d = &self.device;
        let ts = self.timestamps != vk::QueryPool::null();
        // SAFETY: the command buffer, fence, query pool and kernel objects belong to this device, and
        // the previous submission has completed (every `run_seq` waits for its fence before
        // returning), so the command buffer is not in use and may be reset and re-recorded.
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if ts {
                // Timestamp 0 is written when the GPU starts on the commands after it...
                d.cmd_reset_query_pool(self.cmd, self.timestamps, 0, 2);
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.timestamps, 0);
            }
            for s in steps {
                if s.wait {
                    // Make this dispatch wait for the previous ones' writes (read-after-write, and
                    // write-after-write when they share an output buffer).
                    barrier(d, self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                }
                let k = s.kernel;
                let push: Vec<u8> = s.push.iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                d.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[k.set], &[]);
                d.cmd_push_constants(self.cmd, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(self.cmd, s.groups[0], s.groups[1], 1);
            }
            if ts {
                // ...and timestamp 1 once everything before it has completely finished.
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.timestamps, 1);
            }
            // Make the shaders' writes visible to the CPU, which reads them through the mapping.
            barrier(d, self.cmd, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
            d.end_command_buffer(self.cmd)?;
            self.submit(self.cmd)
        }
    }

    /// Submit a recorded command buffer, wait for it, and read the timestamps if it wrote them.
    ///
    /// # Safety
    /// `cmd` must be a fully recorded command buffer of this device that is not in use, and if
    /// `self.timestamps` is not null it must write queries 0 and 1 of it.
    unsafe fn submit(&self, cmd: vk::CommandBuffer) -> Result<Timing> {
        let d = &self.device;
        // SAFETY: forwarded to the caller; the fence is unsignalled (every submit resets it).
        unsafe {
            let cmds = [cmd];
            let t = Instant::now();
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence)?;
            let waited = d.wait_for_fences(&[self.fence], true, 10_000_000_000); // 10 s, in ns
            let wall = t.elapsed();
            // A timeout here means the GPU is still running our commands. Then the fence must not
            // be reset and the command buffer not reused: wait for the device before erroring.
            if let Err(e) = waited {
                let _ = d.device_wait_idle();
                d.reset_fences(&[self.fence])?;
                return Err(format!("waiting for the GPU: {e}").into());
            }
            d.reset_fences(&[self.fence])?;

            let mut gpu = None;
            if self.timestamps != vk::QueryPool::null() {
                let mut t = [0u64; 2];
                d.get_query_pool_results(self.timestamps, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
                // Ticks -> ns. Only the low `timestamp_valid_bits` count, and the counter may wrap.
                let ticks = t[1].wrapping_sub(t[0]) & self.timestamp_mask;
                gpu = Some(Duration::from_nanos((ticks as f64 * self.props.limits.timestamp_period as f64) as u64));
            }
            Ok(Timing { wall, gpu })
        }
    }

    /// `reps` dispatches of one kernel, each waiting for the previous one (they share an output).
    pub fn run(&self, k: &Kernel, groups: [u32; 2], push: &[u32], reps: u32) -> Result<Timing> {
        let steps: Vec<_> = (0..reps).map(|i| Dispatch { kernel: k, groups, push, wait: i > 0 }).collect();
        self.run_seq(&steps)
    }
    // ANCHOR_END: run

    // ANCHOR: memory_type
    /// Allocate a buffer that both the GPU and the CPU can access (see `pick_memory_type`).
    pub fn buffer(&self, size: usize) -> Result<Buffer<'_>> {
        self.buffer_in(size, false)
    }

    /// `cpu_reads`: prefer memory the CPU caches. Copying K and V out of uncached memory cost
    /// ~110 ms per 128-token chunk on the 1.7B model, nearly half as long as computing them.
    pub fn buffer_in(&self, size: usize, cpu_reads: bool) -> Result<Buffer<'_>> {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4) as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create-info. Each later failure frees what was created before it.
        unsafe {
            let buf = d.create_buffer(&info, None)?;
            let req = d.get_buffer_memory_requirements(buf);
            let types: Vec<_> = self.mem_props.memory_types_as_slice().iter().map(|t| t.property_flags).collect();
            let cached: u32 = (0..types.len()).filter(|&i| types[i].contains(vk::MemoryPropertyFlags::HOST_CACHED)).map(|i| 1 << i).sum();
            let fast = if cpu_reads { pick_memory_type(&types, req.memory_type_bits & cached) } else { None };
            let Some(ty) = fast.or_else(|| pick_memory_type(&types, req.memory_type_bits)) else {
                d.destroy_buffer(buf, None);
                return Err("no host-visible, host-coherent memory type".into());
            };
            let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    return Err(format!("allocating {size} bytes: {e}").into());
                }
            };
            let ptr = d
                .bind_buffer_memory(buf, mem, 0)
                .and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            match ptr {
                Ok(ptr) => Ok(Buffer { gpu: self, buf, mem, ptr: ptr.cast(), size }),
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    d.free_memory(mem, None);
                    Err(e.into())
                }
            }
        }
    }
    // ANCHOR_END: memory_type
}

/// A global memory barrier: everything the compute shaders wrote before it is visible to
/// `dst_access` in `dst_stage` after it.
///
/// # Safety
/// `cmd` must be a command buffer of `d` in the recording state.
unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, dst_stage: vk::PipelineStageFlags, dst_access: vk::AccessFlags) {
    let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(dst_access)];
    // SAFETY: forwarded to the caller.
    unsafe {
        d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, dst_stage, vk::DependencyFlags::empty(), &mb, &[], &[])
    };
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: Buffers and Kernels borrow the Gpu, so they are already gone. Wait for any work in
        // flight, then destroy children before parents. Handles `Gpu::new` didn't get to are null,
        // which vkDestroy* ignores.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_query_pool(self.timestamps, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Destroys an instance on early return from `Gpu::new` (disarmed with `mem::forget`).
struct Partial<'a>(&'a ash::Instance);
impl Drop for Partial<'_> {
    fn drop(&mut self) {
        // SAFETY: only alive while nothing has been created from the instance yet.
        unsafe { self.0.destroy_instance(None) };
    }
}

// ANCHOR: pick_queue_family
/// Prefer a compute-only queue family (no GRAPHICS): on many GPUs it maps to hardware that runs
/// compute alongside whatever the desktop is drawing. Fall back to any family that can compute.
pub fn pick_queue_family(families: &[vk::QueueFlags]) -> Option<u32> {
    let compute = |f: &&vk::QueueFlags| f.contains(vk::QueueFlags::COMPUTE);
    let only = families.iter().position(|f| compute(&f) && !f.contains(vk::QueueFlags::GRAPHICS));
    only.or_else(|| families.iter().position(|f| compute(&f))).map(|i| i as u32)
}
// ANCHOR_END: pick_queue_family

// ANCHOR: pick_memory_type
/// Choose a memory type for a buffer the CPU writes and the GPU reads. On an integrated GPU, CPU and
/// GPU share the same RAM, and drivers expose memory that is DEVICE_LOCAL *and* HOST_VISIBLE: the
/// best of both, no copies. A discrete GPU may only offer HOST_VISIBLE system memory (read over
/// PCIe), which works but is slow; a real backend would then copy into DEVICE_LOCAL VRAM.
/// `allowed` is the bitmask from vkGetBufferMemoryRequirements (bit i set = type i is allowed).
pub fn pick_memory_type(types: &[vk::MemoryPropertyFlags], allowed: u32) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    for want in [host | F::DEVICE_LOCAL, host] {
        if let Some(i) = (0..types.len()).find(|&i| allowed & (1 << i) != 0 && types[i].contains(want)) {
            return Some(i as u32);
        }
    }
    None
}
// ANCHOR_END: pick_memory_type

// ANCHOR: buffer
/// A storage buffer whose memory stays mapped: the CPU reads and writes it through `ptr`.
pub struct Buffer<'g> {
    gpu: &'g Gpu,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: usize,
}

impl Buffer<'_> {
    /// Copy `data` into the start of the buffer. Call only while no GPU work uses the buffer.
    pub fn write(&mut self, data: &[u8]) {
        assert!(data.len() <= self.size, "write of {} bytes into a {}-byte buffer", data.len(), self.size);
        // SAFETY: `ptr` maps at least `size` bytes; the memory is HOST_COHERENT, so no flush is
        // needed, and vkQueueSubmit makes host writes made before it visible to the GPU. `&mut self`
        // prevents aliasing from Rust; `Gpu::run` waits for completion, so the GPU isn't using it.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, data.len()) };
    }

    pub fn write_f32(&mut self, data: &[f32]) {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write(&bytes);
    }

    /// Copy f32s in, starting at element `at`. Same rule as `write`: only while the GPU is idle.
    fn write_f32_at(&mut self, at: usize, data: &[f32]) {
        assert!((at + data.len()) * 4 <= self.size);
        // SAFETY: in bounds (checked above); otherwise as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.ptr.add(at * 4), data.len() * 4) };
    }

    /// Copy f32s out, starting at element `at`.
    fn read_f32_at(&self, at: usize, out: &mut [f32]) {
        assert!((at + out.len()) * 4 <= self.size);
        // SAFETY: in bounds (checked above); otherwise as in `read_f32`.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(at * 4), out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
    }

    /// Read `n` f32s from the start of the buffer (after a `Gpu::run` has completed).
    pub fn read_f32(&self, n: usize) -> Vec<f32> {
        assert!(n * 4 <= self.size);
        let mut out = vec![0f32; n];
        // SAFETY: in bounds (checked above); the GPU's writes were made host-visible by the HOST
        // barrier in `Gpu::run` and the fence wait. Byte copy, so alignment doesn't matter.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr().cast::<u8>(), n * 4) };
        out
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // SAFETY: created by this device; `Gpu::run` always waits for completion, so the GPU is
        // not using the buffer. Freeing mapped memory unmaps it implicitly.
        unsafe {
            self.gpu.device.destroy_buffer(self.buf, None);
            self.gpu.device.free_memory(self.mem, None);
        }
    }
}
// ANCHOR_END: buffer

// ANCHOR: kernel
/// A compute pipeline plus one descriptor set: "this shader, reading and writing these buffers".
pub struct Kernel<'g> {
    gpu: &'g Gpu,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl<'g> Kernel<'g> {
    /// `buffers[i]` is bound to `layout(binding = i)`; `push_words` = size of the push constants.
    pub fn new(gpu: &'g Gpu, spirv: &[u8], buffers: &[&Buffer], push_words: u32) -> Result<Kernel<'g>> {
        let d = &gpu.device;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))?; // bytes -> aligned u32 words
        let bindings: Vec<_> = (0..buffers.len() as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // Start with null handles: if a step fails, dropping `k` destroys only what was created.
        let mut k = Kernel {
            gpu,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
        };
        // SAFETY: every create-info points at locals that outlive the call; all handles are from `d`.
        unsafe {
            k.set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_words * 4)];
            let set_layouts = [k.set_layout];
            k.layout = d.create_pipeline_layout(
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
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(k.layout)],
                None,
            );
            d.destroy_shader_module(module, None); // the pipeline keeps its own compiled copy
            k.pipeline = made.map_err(|(_, e)| e)?[0];

            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: buffers.len() as u32 }];
            k.pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)?;
            k.set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(k.pool).set_layouts(&set_layouts))?[0];

            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                buffers.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: vk::WHOLE_SIZE }]).collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(k.set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
        }
        Ok(k)
    }
}

impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        // SAFETY: all handles are from this device (or null, which vkDestroy* ignores) and no GPU work
        // is in flight (`Gpu::run` waits). Destroying the pool frees its descriptor set.
        unsafe {
            let d = &self.gpu.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
// ANCHOR_END: kernel

// ANCHOR: repack
/// Q8_0 blocks are 34 bytes (f16 scale + 32 int8), Q6_K super-blocks 210 (208 bytes of weights and
/// scales, then an f16), so most blocks start at an address that isn't a multiple of 4, and GLSL can
/// only load whole 32-bit uints. Split the matrix into two arrays the shader can index directly:
/// every block minus its 2-byte f16 at offset `d_at` (32 or 208 bytes, both whole uints), then all
/// the f16s. Same total bytes as the file, so bandwidth numbers stay comparable.
pub fn repack(data: &[u8], block: usize, d_at: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(data.len() % block, 0, "data must be whole {block}-byte blocks");
    assert_eq!((block - 2) % 4, 0, "the rest of a block must be whole uints");
    let nb = data.len() / block;
    let mut qs = Vec::with_capacity(nb * (block - 2));
    let mut ds = Vec::with_capacity(nb * 2 + 2);
    for blk in data.chunks_exact(block) {
        qs.extend_from_slice(&blk[..d_at]);
        ds.extend_from_slice(&blk[d_at..d_at + 2]);
        qs.extend_from_slice(&blk[d_at + 2..]);
    }
    ds.resize(ds.len().next_multiple_of(4), 0); // whole uints
    (qs, ds)
}
// ANCHOR_END: repack

// ANCHOR: grid
/// Workgroups for `rows` rows, one per row, as a 2-D grid: one dimension holds at most `max_x`
/// (maxComputeWorkGroupCount[0], 65,536 here), so taller matrices wrap into more grid rows. The
/// shaders compute `row = y * width + x` and skip the few slots past the end.
pub fn grid(rows: usize, max_x: u32) -> [u32; 2] {
    let x = rows.clamp(1, max_x as usize);
    [x as u32, rows.div_ceil(x) as u32]
}
// ANCHOR_END: grid

// ANCHOR: matvec
/// A quantized matrix uploaded to the GPU, bound to an input `x` and an output buffer: ready to
/// dispatch `out = W @ x`.
pub struct MatVec<'g> {
    pub kernel: Kernel<'g>, // declared first: dropped before the buffers it points at
    _weights: Vec<Buffer<'g>>,
    pub push: [u32; 2],
    pub groups: [u32; 2],
}

/// Upload a quantized matrix in the layout its mat-vec shader reads (repacked for Q8_0 and Q6_K,
/// as is for Q4_K). Returns the weight buffers, in binding order, and that shader's SPIR-V.
pub fn upload<'g>(gpu: &'g Gpu, w: &Weight) -> Result<(Vec<Buffer<'g>>, &'static [u8])> {
    let (parts, spv) = match w.dtype {
        DType::Q8_0 => {
            let (qs, ds) = repack(w.data, 34, 0);
            (vec![qs, ds], MATVEC_Q8_0_SPV)
        }
        DType::Q6_K => {
            let (qs, ds) = repack(w.data, 210, 208);
            (vec![qs, ds], MATVEC_Q6_K_SPV)
        }
        DType::Q4_K => (vec![w.data.to_vec()], MATVEC_Q4_K_SPV), // 144-byte blocks: already aligned
        other => return Err(format!("no GPU mat-vec shader for {other:?}").into()),
    };
    let max = gpu.props.limits.max_storage_buffer_range as usize;
    if let Some(p) = parts.iter().find(|p| p.len() > max) {
        return Err(format!("{} bytes in one binding, more than maxStorageBufferRange ({max})", p.len()).into());
    }
    let mut weights = Vec::new();
    for p in &parts {
        let mut b = gpu.buffer(p.len())?;
        b.write(p);
        weights.push(b);
    }
    Ok((weights, spv))
}

impl<'g> MatVec<'g> {
    pub fn new(gpu: &'g Gpu, w: &Weight, x: &Buffer, out: &Buffer) -> Result<MatVec<'g>> {
        let (weights, spv) = upload(gpu, w)?;
        let mut bufs: Vec<_> = weights.iter().collect();
        bufs.extend([x, out]);
        let kernel = Kernel::new(gpu, spv, &bufs, 2)?;
        let groups = grid(w.rows, gpu.props.limits.max_compute_work_group_count[0]);
        Ok(MatVec { kernel, _weights: weights, push: [w.rows as u32, w.cols as u32], groups })
    }

    pub fn dispatch(&self, wait: bool) -> Dispatch<'_> {
        Dispatch { kernel: &self.kernel, groups: self.groups, push: &self.push, wait }
    }
}
// ANCHOR_END: matvec

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{dequant_row, f16_to_f32};

    #[test]
    fn repack_q8_0_keeps_every_weight() {
        // Three blocks (an odd count, so the scales need padding to a whole uint).
        let mut data = Vec::new();
        for (scale, base) in [(0x3800u16, 0i32), (0x4000, 50), (0xbc00, -20)] {
            data.extend_from_slice(&scale.to_le_bytes());
            data.extend((0..32).map(|j| (base - j * 3) as i8 as u8));
        }
        let (qs, ds) = repack(&data, 34, 0);
        assert_eq!((qs.len(), ds.len()), (96, 8));
        // Rebuild what the shader computes for weight i, and compare with the CPU dequantizer.
        let mut want = vec![0f32; 96];
        dequant_row(DType::Q8_0, &data, &mut want);
        for i in 0..96 {
            let b = i / 32;
            let d = f16_to_f32(u16::from_le_bytes([ds[2 * b], ds[2 * b + 1]]));
            assert_eq!(d * qs[i] as i8 as f32, want[i], "weight {i}");
        }
    }

    /// Two Q6_K super-blocks of pseudo-random bytes (with sane f16 scales), repacked, then decoded the
    /// way matvec_q6_k.comp does it (same index arithmetic, unit by unit) and compared with the CPU's
    /// dequantizer. This checks the shader's indexing on the CPU, where a mistake is easy to debug.
    #[test]
    fn repack_q6_k_matches_shader_indexing() {
        let mut data = Vec::new();
        let mut seed = 12345u32;
        for d in [0x2e66u16, 0xa400] {
            for _ in 0..208 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                data.push((seed >> 24) as u8);
            }
            data.extend_from_slice(&d.to_le_bytes());
        }
        let (qs, ds) = repack(&data, 210, 208);
        assert_eq!((qs.len(), ds.len()), (416, 4));
        let w: Vec<u32> = qs.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let dsu: Vec<u32> = ds.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut want = vec![0f32; 512];
        dequant_row(DType::Q6_K, &data, &mut want);

        let scale = |base: usize, s: usize| (w[base + 48 + s / 4] >> (8 * (s % 4))) as u8 as i8 as f32;
        let six = |lo: u32, hi: u32| {
            let q = (lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4);
            [q & 0xff, (q >> 8) & 0xff, (q >> 16) & 0xff, q >> 24].map(|v| v as f32 - 32.0)
        };
        let mut got = vec![f32::NAN; 512];
        for u in 0..32 {
            // Exactly the shader's loop body for row 0, with nsb = 2.
            let (sb, j) = (u / 16, u % 16);
            let (n, l) = (j / 8, (j % 8) * 4);
            let (b, base) = (sb, sb * 52);
            let (ql0, ql1, qh) = (w[base + 16 * n + j % 8], w[base + 16 * n + j % 8 + 8], w[base + 32 + j]);
            let d = f16_to_f32((dsu[b / 2] >> (16 * (b % 2))) as u16);
            let first = sb * 256 + 128 * n + l;
            let s = 8 * n + l / 16;
            for (k, (lo, hi)) in [(ql0, qh), (ql1, qh >> 2), (ql0 >> 4, qh >> 4), (ql1 >> 4, qh >> 6)].into_iter().enumerate() {
                for (i, q) in six(lo, hi).into_iter().enumerate() {
                    got[first + 32 * k + i] = d * scale(base, s + 2 * k) * q;
                }
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn grid_wraps_rows_into_a_second_dimension() {
        assert_eq!(grid(49152, 65536), [49152, 1]);
        assert_eq!(grid(150_000, 65536), [65536, 3]); // 196,608 slots; the shader skips the last 46,608
        assert_eq!(grid(1001, 1000), [1000, 2]);
    }

    #[test]
    fn queue_family_prefers_compute_only() {
        use vk::QueueFlags as Q;
        let intel = [Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER, Q::COMPUTE, Q::TRANSFER];
        assert_eq!(pick_queue_family(&intel), Some(1));
        assert_eq!(pick_queue_family(&[Q::TRANSFER, Q::GRAPHICS | Q::COMPUTE]), Some(1));
        assert_eq!(pick_queue_family(&[Q::GRAPHICS]), None);
    }

    #[test]
    fn memory_type_prefers_shared_then_host() {
        use vk::MemoryPropertyFlags as F;
        let types = [F::DEVICE_LOCAL, F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT];
        assert_eq!(pick_memory_type(&types, 0b111), Some(2)); // integrated-GPU style: shared memory
        assert_eq!(pick_memory_type(&types, 0b011), Some(1)); // only plain host memory allowed
        assert_eq!(pick_memory_type(&types, 0b001), None); // device-only: we can't map it
    }

    /// Needs a Vulkan device: `cargo test --release --features vulkan -- --ignored`.
    #[test]
    #[ignore]
    fn vector_add_on_gpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => return eprintln!("skipping: {e}"),
        };
        assert_eq!(cmd::vector_add(&gpu, 1000).unwrap(), 0.0);
    }
}
