//! A Vulkan compute prototype (only built with `--features vulkan`). Book, Part V.
//!
//! This is groundwork for a GPU backend, not the backend itself: it can create a device, allocate
//! buffers, build compute pipelines from the SPIR-V that build.rs compiled, and run a dispatch.
//! `engine gpu-info` and `engine gpu-test` (cmd.rs) use it. Nothing in the forward pass does yet.
//!
//! Ownership: `Gpu` owns the instance and device. `Buffer` and `Kernel` borrow the `Gpu`, so the
//! borrow checker guarantees they are dropped (and their Vulkan objects destroyed) before it is.

mod cmd;
pub use cmd::{info, test};

use std::time::{Duration, Instant};

use ash::vk;

use crate::gguf::Result;

/// SPIR-V compiled from src/gpu/shaders/*.comp by build.rs.
pub const ADD_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add.spv"));
pub const MATVEC_Q8_0_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q8_0.spv"));
pub const MATVEC_Q4_K_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_q4_k.spv"));

// ANCHOR: gpu
/// One Vulkan device with one compute queue: everything needed to run a compute shader.
pub struct Gpu {
    _entry: ash::Entry, // the loaded vulkan-1.dll; must outlive the instance
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub props: vk::PhysicalDeviceProperties,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}
// ANCHOR_END: gpu

impl Gpu {
    // ANCHOR: gpu_new
    pub fn new() -> Result<Gpu> {
        // SAFETY: loads the system Vulkan loader (vulkan-1.dll / libvulkan.so). Its initialisation
        // code runs in our process; that is the deal with any driver.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"engine").api_version(vk::API_VERSION_1_1);
        // SAFETY: `app` and the create-info live until the call returns.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        // From here on, errors must destroy the instance: `Partial` does it unless we disarm it.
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
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or("device has no compute queue")? as u32;

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        // SAFETY: `qinfo` points at live data; `family` is a valid index for `pdev`.
        let device = unsafe { instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo), None)? };
        // SAFETY: valid device; we asked for exactly one queue in `family`. If any of the creations
        // below fails we destroy what exists so far (null handles are ignored by vkDestroy*).
        let made = unsafe {
            let queue = device.get_device_queue(family, 0);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            );
            match pool {
                Ok(pool) => {
                    let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                    match (device.allocate_command_buffers(&alloc), device.create_fence(&vk::FenceCreateInfo::default(), None)) {
                        (Ok(cmd), Ok(fence)) => Ok((queue, pool, cmd[0], fence)),
                        (cmd, fence) => {
                            if let Ok(f) = fence {
                                device.destroy_fence(f, None);
                            }
                            device.destroy_command_pool(pool, None); // frees its command buffers too
                            Err(cmd.err().or(fence.err()).unwrap_or(vk::Result::ERROR_UNKNOWN))
                        }
                    }
                }
                Err(e) => Err(e),
            }
        };
        let (queue, pool, cmd, fence) = match made {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: nothing else was created on this device.
                unsafe { device.destroy_device(None) };
                return Err(e.into());
            }
        };
        std::mem::forget(partial);
        Ok(Gpu { _entry: entry, instance, pdev, props, mem_props, device, queue, pool, cmd, fence })
    }
    // ANCHOR_END: gpu_new

    pub fn name(&self) -> String {
        self.props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    }

    // ANCHOR: run
    /// Record `reps` dispatches of `k` (with `groups` workgroups each), submit them, and wait.
    /// Returns the wall time from submit to fence signal.
    pub fn run(&self, k: &Kernel, groups: u32, push: &[u32], reps: u32) -> Result<Duration> {
        let push: Vec<u8> = push.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d = &self.device;
        // SAFETY: the command buffer, fence and kernel objects belong to this device, and the
        // previous submission has completed (every `run` waits for its fence before returning), so
        // the command buffer is not in use and may be reset and re-recorded.
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[k.set], &[]);
            d.cmd_push_constants(self.cmd, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            for i in 0..reps {
                if i > 0 {
                    // Every repetition writes the same output buffer: make the next dispatch wait
                    // for the previous one's writes (a write-after-write hazard otherwise).
                    barrier(d, self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                }
                d.cmd_dispatch(self.cmd, groups, 1, 1);
            }
            // Make the shader's writes visible to the CPU, which reads them through the mapping.
            barrier(d, self.cmd, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
            d.end_command_buffer(self.cmd)?;

            let cmds = [self.cmd];
            let t = Instant::now();
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence)?;
            let waited = d.wait_for_fences(&[self.fence], true, 10_000_000_000); // 10 s, in ns
            let dt = t.elapsed();
            // A timeout here means the GPU is still running our commands. Then the fence must not
            // be reset and the command buffer not reused: wait for the device before erroring.
            if let Err(e) = waited {
                let _ = d.device_wait_idle();
                d.reset_fences(&[self.fence])?;
                return Err(format!("waiting for the GPU: {e}").into());
            }
            d.reset_fences(&[self.fence])?;
            Ok(dt)
        }
    }
    // ANCHOR_END: run

    // ANCHOR: memory_type
    /// Allocate a buffer that both the GPU and the CPU can access (see `pick_memory_type`).
    pub fn buffer(&self, size: usize) -> Result<Buffer<'_>> {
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
            let Some(ty) = pick_memory_type(&types, req.memory_type_bits) else {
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
        // flight, then destroy children before parents.
        unsafe {
            let _ = self.device.device_wait_idle();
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
        // SAFETY: only alive while nothing else has been created from the instance... except a
        // device, which `Gpu::new` destroys itself before returning an error.
        unsafe { self.0.destroy_instance(None) };
    }
}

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

// ANCHOR: repack_q8_0
/// Q8_0 blocks are 34 bytes (f16 scale + 32 int8), so most blocks start at an address that isn't a
/// multiple of 4, and GLSL can only load whole 32-bit uints. Split the matrix into two arrays the
/// shader can index directly: all the int8 weights (row-major), then all the f16 scales.
/// Same total bytes as the file, so bandwidth numbers stay comparable.
pub fn repack_q8_0(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(data.len() % 34, 0, "Q8_0 data must be whole 34-byte blocks");
    let nb = data.len() / 34;
    let mut qs = Vec::with_capacity(nb * 32);
    let mut ds = Vec::with_capacity(nb * 2 + 2);
    for blk in data.chunks_exact(34) {
        ds.extend_from_slice(&blk[..2]);
        qs.extend_from_slice(&blk[2..]);
    }
    ds.resize(ds.len().next_multiple_of(4), 0); // whole uints
    (qs, ds)
}
// ANCHOR_END: repack_q8_0

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::DType;
    use crate::ops::dequant_row;

    #[test]
    fn repack_q8_0_keeps_every_weight() {
        // Three blocks (an odd count, so the scales need padding to a whole uint).
        let mut data = Vec::new();
        for (scale, base) in [(0x3800u16, 0i32), (0x4000, 50), (0xbc00, -20)] {
            data.extend_from_slice(&scale.to_le_bytes());
            data.extend((0..32).map(|j| (base - j * 3) as i8 as u8));
        }
        let (qs, ds) = repack_q8_0(&data);
        assert_eq!((qs.len(), ds.len()), (96, 8));
        // Rebuild what the shader computes for weight i, and compare with the CPU dequantizer.
        let mut want = vec![0f32; 96];
        dequant_row(DType::Q8_0, &data, &mut want);
        for i in 0..96 {
            let b = i / 32;
            let d = crate::ops::f16_to_f32(u16::from_le_bytes([ds[2 * b], ds[2 * b + 1]]));
            assert_eq!(d * qs[i] as i8 as f32, want[i], "weight {i}");
        }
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
