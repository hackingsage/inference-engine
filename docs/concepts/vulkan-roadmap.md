# Vulkan roadmap (milestone M10)

## Your GPU
Intel Arc Graphics (Meteor Lake Xe-LPG, 8 Xe-cores = 128 EUs), Vulkan 1.4 driver, **shared system
RAM**. Two consequences:
- No PCIe copy. With the right memory type (`HOST_VISIBLE | DEVICE_LOCAL`, or mapping the mmap'd file
  via `VK_EXT_external_memory_host`), the GPU can read the weights in place.
- Same memory bandwidth as the CPU. Single-token decode (memory-bound once M4 is done) won't get much
  faster; **prefill and batched decode (compute-bound) will**. Predict the speedup with the roofline
  model before measuring.

## Choose an API layer

| Option | Shaders | You learn | Cost |
|---|---|---|---|
| `ash` (raw Vulkan bindings) | GLSL → SPIR-V (`glslc`) | instances, devices, queues, memory types, descriptor sets, pipelines, barriers | most boilerplate (~500 lines before the first dispatch); needs the Vulkan SDK |
| `vulkano` | GLSL, compiled at build time | Vulkan concepts with safe types | less control, a heavier crate |
| `wgpu` | WGSL | portable GPU compute | hides Vulkan; limited subgroup/int8 features |

Recommendation for learning: **`ash`**. llama.cpp's Vulkan backend (`ggml/src/ggml-vulkan/`) is a
real-world reference with the same choice.

Setup: install the LunarG Vulkan SDK (provides `glslc`, validation layers, `vulkaninfo`). Always run
with validation layers on while developing: they catch most bugs before they become silent garbage.

## Steps
1. **Hello compute**: vector add of 1M floats. Learn buffers, memory types, descriptor sets, a compute
   pipeline, a command buffer, a fence. Verify against the CPU.
2. **f32 mat-vec**: one workgroup per output row; subgroup reduction (`subgroupAdd`) for the dot product.
3. **Q8_0 mat-vec**: upload blocks as raw bytes (a storage buffer of `uint`), unpack in the shader.
   **Diff against `ops::matmul`**, using the CPU as the oracle.
4. **The seam**: now, with two real backends, design the abstraction. Probably a `Backend` trait with
   `matmul(out, weight_handle, x)` and buffers that live on the device, so activations stop round-tripping.
5. **The whole layer on the GPU**: rmsnorm, rope, attention, silu as shaders; KV cache in device memory.
   Only logits come back.
6. **Measure**: decode and prefill tok/s, CPU vs GPU, at several prompt lengths. Explain the numbers.

## Things that will bite you
- Synchronization: pipeline barriers between dispatches that read what the previous one wrote.
- Alignment: `minStorageBufferOffsetAlignment`, std430 layout rules.
- Float differences: GPU FMA and reduction order differ, so compare with a tolerance (1e-3 relative), not equality.
- iGPU memory limits: check `maxStorageBufferRange` and heap sizes in `vulkaninfo`.
