# Vulkan From Zero: Your First Compute Shader

> **Source:** `engine/src/gpu/mod.rs`, `engine/src/gpu/shaders/add.comp`, `engine/build.rs` ·
> **You'll learn:** what Vulkan is and why it's so verbose, the dozen objects every compute program
> needs, how a shader becomes SPIR-V without installing an SDK, how the CPU and GPU take turns safely
> (fences and barriers), and how Rust's ownership makes cleanup automatic.

Our goal for this chapter is humble: add two arrays of a million floats on the GPU, and check every
element. It will take a surprising amount of code. That's not because adding is hard. It's because
Vulkan makes you say *everything* the driver would otherwise guess, and the first program is where
you pay for all of it at once. The second shader (the mat-vec, next chapter) reuses every line.

## What Vulkan is

**Vulkan** is a standard API (from the Khronos group, who also do OpenGL) for talking to GPUs. Intel,
AMD, NVIDIA, Qualcomm, ARM and Apple (through MoltenVK) all ship drivers for it, so code written
against it runs on almost any GPU. It's *low-level*: no hidden memory management, no hidden
synchronization. If two operations must happen in order, you say so. If you don't, they may not.

We call it from Rust through **`ash`**, a thin crate that exposes the C API one function at a time.
Every Vulkan call is `unsafe` in ash, because the driver trusts you completely: pass a destroyed
handle and you get undefined behaviour, not an error. That's why every `unsafe` block in
`gpu/mod.rs` carries a `// SAFETY:` comment saying why it's fine.

> [!TIP]
> The feature is off by default, so the normal build doesn't need Vulkan at all:
>
> ```powershell
> cargo build --release                    # CPU engine, no Vulkan, unchanged
> cargo build --release --features vulkan  # adds gpu-info and gpu-test
> ```
>
> `ash` loads `vulkan-1.dll` at runtime (it ships with every GPU driver), so building doesn't need
> anything Vulkan-related installed either.

## The cast of objects

Here is everything a compute program needs, in the order you create it. Don't memorise it; come back
to this table while reading the code.

| Object | What it is | Analogy |
|---|---|---|
| `Entry` | the loaded Vulkan library | opening the phone book |
| `Instance` | your connection to Vulkan | logging in |
| `PhysicalDevice` | one GPU in the machine (read-only info) | a product listing |
| `Device` | your session with that GPU | an open file handle |
| `Queue` | where you submit work | a mailbox |
| `CommandPool` / `CommandBuffer` | a recorded list of GPU commands | a letter you write, then post |
| `Fence` | a flag the GPU raises when submitted work is done | "delivered" notification |
| `Buffer` + `DeviceMemory` | a chunk of memory and the handle the shader sees | an array |
| `ShaderModule` | compiled shader code (SPIR-V) | an executable |
| `DescriptorSetLayout` / `DescriptorSet` | "binding 0 is *this* buffer" | function arguments |
| `PipelineLayout` + `Pipeline` | shader + its argument layout, compiled for this GPU | a linked program |

## Step 1: a shader

Here's the shader, written in **GLSL**, the C-like shading language Vulkan grew up with:

```glsl
{{#include ../../../engine/src/gpu/shaders/add.comp:add}}
```

Each invocation handles one element. `gl_GlobalInvocationID.x` is its index across the whole
dispatch: workgroup number × 64 + its position in the workgroup. The three `buffer` blocks are the
arrays; `set = 0, binding = N` is how the CPU side will say which buffer is which. `std430` fixes the
memory layout (a `float[]` is tightly packed, 4 bytes apart). `push_constant` is a tiny block of
values (up to 256 bytes here) that we can send with each dispatch without any buffer: perfect for
sizes.

> [!IMPORTANT]
> **Pause and predict**
>
> We'll launch `ceil(n / 64)` workgroups. Why does the shader need `if (i < p.n)`?

Because `n` (1,000,003 in our test) isn't a multiple of 64. The last workgroup has 64 invocations
but only 3 elements left. Without the check, 61 invocations write past the end of `c`. On a CPU
that's a crash if you're lucky; on a GPU it's usually silent corruption of whatever lives next door.

## Step 2: GLSL to SPIR-V, at build time, in pure Rust

GPUs don't run GLSL. Vulkan drivers accept **SPIR-V**, a binary intermediate language (think "LLVM
IR for GPUs"). The usual tool to compile GLSL to SPIR-V is `glslc` from the LunarG Vulkan SDK. We
don't want to make every reader install an SDK, so `build.rs` does it with **naga**, the pure-Rust
shader translator that powers `wgpu`:

```rust,ignore
{{#include ../../../engine/build.rs:compile}}
```

A **build script** (`build.rs`) is a Rust program Cargo compiles and runs *before* compiling your
crate. Ours reads each `.comp` file, writes `OUT_DIR/name.spv`, and prints `rerun-if-changed` lines
so Cargo re-runs it only when a shader changes. The crate then embeds the bytes:

```rust,ignore
pub const ADD_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/add.spv"));
```

A shader syntax error is now a *compile* error of the engine, with a caret pointing at the GLSL line.
That's much nicer than finding out at runtime.

### A bug we had to work around

naga's GLSL support is a subset, and it has rough edges. The sharpest one: GLSL's `barrier()` (which
the next chapter's reductions depend on) comes out of naga 31 as a barrier whose *execution scope is
a subgroup*. It would only make the 8-32 invocations of one subgroup wait for each other, not the 64
of the workgroup. So the build script rewrites every barrier in naga's intermediate representation
before generating SPIR-V:

```rust,ignore
{{#include ../../../engine/build.rs:barrier_fix}}
```

> [!CAUTION]
> When I disabled this fix, all the mat-vec checks in the next chapter *still passed* on this
> machine. That's what makes synchronization bugs so dangerous: the driver happened to be generous,
> a different GPU, driver version or workgroup size may not be. "It worked when I ran it" is not
> evidence that a barrier is correct. Reading the spec (or the generated SPIR-V) is.

We also turn off three safety features naga adds by default: an injected counter in every loop (to
make loops provably finite), divide-by-zero guards on integer division, and zero-filling shared
memory. They're useful for running untrusted web shaders (naga's home in `wgpu`); our shaders are
ours, and they sit in the hottest loop we have.

> [!NOTE]
> **What could be different**
>
> - **`glslc` / `glslangValidator`** (Vulkan SDK): the reference compilers, full GLSL support
>   including 8-bit types and every subgroup operation. Needs the SDK on every build machine.
> - **`shaderc` crate**: wraps glslang, but builds it from C++ source (needs CMake and a C++
>   toolchain) unless an SDK is installed.
> - **WGSL** (WebGPU's language): naga's best-supported input. We stay with GLSL because it's what
>   Vulkan tutorials, llama.cpp's Vulkan backend and most GPU references use.
> - **rust-gpu**: write shaders *in Rust*. Elegant, but it needs a pinned nightly toolchain.
>
> We chose naga because `cargo build --features vulkan` should just work.

## Step 3: instance, device, queue

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:gpu}}
```

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:gpu_new}}
```

Read it as a sequence of questions to the driver. *Is there a Vulkan library?* (`Entry::load`).
*Let me in* (`create_instance`; we ask for API 1.1). *What GPUs are there?* We prefer a real GPU over
a software emulation (Linux's `llvmpipe` shows up as a CPU-type device). *Which of its queue families
can run compute?* (A compute-only one if possible: `pick_queue_family`.) Then we create a `Device`
with one queue from that family, a command pool, one command buffer, one fence, and a small
**query pool** for timestamps, which the Q6_K chapter uses to time the GPU's own work.

Most of the length is error handling. If creating the command pool fails, the device must still be
destroyed, and then the instance. Two tricks keep that short. Until the device exists, the little
`Partial` guard destroys the instance on any early return, and `mem::forget` disarms it. Right after
that we build the `Gpu` itself with *null* handles for the pool, fence and query pool, and fill them
in one by one. If one creation fails, `?` returns, the half-built `Gpu` is dropped, and its `Drop`
destroys everything, skipping the null handles (Vulkan's destroy functions ignore them). It's the
same pattern `Kernel::new` uses below.

> [!WARNING]
> **Common mistake: `unwrap()` on every Vulkan call**
>
> It's tempting in a prototype. But a GPU can genuinely fail: out of memory, device lost (the driver
> reset the GPU after a hang), no driver installed. With `?` the user sees
> `error: no Vulkan loader: ...` instead of a panic and a leaked device.

## Step 4: buffers the CPU and GPU share

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:memory_type}}
```

Three steps: create a `Buffer` (just a handle and a size, no memory yet), ask what memory it needs
(`get_buffer_memory_requirements` gives a size, an alignment and a bitmask of allowed memory types),
then allocate `DeviceMemory` of a chosen type and bind it. Last, we **map** it: Vulkan gives us a
CPU pointer into the memory, and we keep it for the buffer's whole life.

On this iGPU, that pointer and the GPU's view of the buffer are the *same RAM* (memory type 1 from
`gpu-info`). Writing input is `copy_nonoverlapping` into the pointer; reading output is a copy out.

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:buffer}}
```

Notice the lifetime: `Buffer<'g>` holds `&'g Gpu`. Rust therefore won't let you drop the `Gpu`
while a `Buffer` exists, so a buffer can never outlive the device it was allocated from. In C, that
ordering is a comment and a prayer; here it's a compile error.

## Step 5: a pipeline and its arguments

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:kernel}}
```

A **descriptor set layout** declares the shader's arguments: "bindings 0..N are storage buffers".
The **pipeline layout** adds the push-constant range. The **pipeline** is the shader compiled by the
driver into this GPU's machine code (that's where the real compiler runs; SPIR-V is only the
input). The **descriptor set** fills the arguments in: "binding 0 is buffer `a`".

`Kernel::new` starts from null handles and fills them in one at a time. If step 4 of 6 fails, `?`
returns, `k` is dropped, and `Drop` destroys what exists: Vulkan's destroy functions ignore null
handles, so the half-built objects need no special case.

## Step 6: record, submit, wait

Now the heart of it:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:run}}
```

(Ignore the `ts` / timestamp lines for now; the Q6_K chapter explains them. `run_seq` records a list
of dispatches, each with its own kernel; `run` is the shortcut for "the same kernel `reps` times".)

GPU work isn't a function call. You **record** commands into a command buffer (bind this pipeline,
bind these arguments, set these push constants, dispatch N workgroups), then **submit** the whole
buffer to a queue. `queue_submit` returns immediately; the GPU runs the commands later, in parallel
with the CPU. To know when it's done, we pass a **fence** to the submit and **wait** on it.

> [!IMPORTANT]
> **Pause and predict**
>
> After `wait_for_fences` returns, the GPU has finished. Why do we *also* need the
> `barrier(..., HOST, HOST_READ)` command at the end of the command buffer?

Because "finished executing" and "its writes are visible to you" are different things. GPUs have
caches that the CPU can't see into. A **pipeline barrier** is a command that says: everything before
me that wrote with `SHADER_WRITE` must be made available to whatever comes after me that reads with
`HOST_READ`. The fence then orders "after" in time. Together they're the GPU equivalent of
releasing and acquiring a lock. The same barrier type, with `COMPUTE_SHADER` as destination, sits
between repeated dispatches: each one writes the same output buffer, and without the barrier two
dispatches could overlap.

What about the other direction, CPU writes before the GPU reads? The memory is `HOST_COHERENT`, and
the Vulkan spec guarantees that `vkQueueSubmit` makes host writes done *before* the submit visible to
the submitted work. So no barrier is needed there, only the right order in our code.

> [!WARNING]
> **Common mistake: reusing a command buffer that's still running**
>
> A command buffer can't be reset while the GPU is executing it. Our `run_seq` always waits for the
> fence before returning, so the next call can reset safely. If the wait times out (10 s), the GPU is
> *still* using it, so we `device_wait_idle` before returning the error rather than leaving a trap
> for the next call.

## Step 7: put it together

```rust,ignore
{{#include ../../../engine/src/gpu/cmd.rs:vector_add}}
```

> [!TIP]
> **Try it**
>
> ```powershell
> .\target\release\engine gpu-test --model ..\models\smollm2-360m-instruct-q8_0.gguf
> ```
>
> The first line is the vector add (the rest is the next chapter). On the author's laptop:
>
> ```text
> device: Intel(R) Arc(TM) Graphics
>
> vector add, n = 1000003: max abs error 0e0  [ok]
> ```
>
> The unit test runs the same check: `cargo test --release --features vulkan -- --ignored`.
> It's `#[ignore]`d by default because CI machines usually have no GPU.

An error of exactly zero is the right answer: the GPU and CPU both do one IEEE `f32` addition per
element, and IEEE addition is exactly specified.

## Cleanup

Every Vulkan object we created is destroyed by a `Drop` impl: `Buffer` frees its memory, `Kernel`
its pipeline objects, and `Gpu` waits for the device to go idle and then destroys the fence, pool,
device and instance, children before parents. Because `Buffer` and `Kernel` borrow the `Gpu`, Rust
drops them first. There's no `cleanup()` function to forget to call.

> [!NOTE]
> **What could be different**
>
> - **`wgpu`**: a safe, portable Rust API over Vulkan, Metal, DX12 and WebGPU. A tenth of the code,
>   no `unsafe`. The price: it hides memory types (you can't ask for "device-local *and*
>   host-visible" directly) and it's a few years behind on features like subgroup operations and
>   int8 dot products, which matter for quantized kernels.
> - **`vulkano`**: safe Rust wrappers that track resource lifetimes and insert barriers for you.
>   Safer than ash, more opinionated, and heavier.
> - **CUDA**: NVIDIA-only, but with far less ceremony (`kernel<<<blocks, threads>>>(args)`) and the
>   best tools and libraries. Most production inference runs on it.
> - **SYCL / oneAPI**: Intel's single-source C++ model; kernels are C++ lambdas. Runs on this iGPU
>   through Level Zero, and it's how llama.cpp's SYCL backend targets Intel GPUs.
> - **Metal**: Apple's API; similar concepts with friendlier names.
>
> We use raw Vulkan because it runs on this laptop's Intel GPU, on AMD and NVIDIA, and on Linux and
> Windows; and because every concept it forces you to spell out exists, hidden, in all the others.

## Exercises

1. Change the workgroup size in `add.comp` to 256 and the `div_ceil(64)` to match. Then *forget* to
   change the Rust side. What does the test report, and why?
2. Remove the `if (i < p.n)` guard and run the test. Did it fail? Should you trust that?
3. Make `Kernel::new` fail on purpose (pass the wrong SPIR-V bytes) and confirm the error is
   propagated cleanly rather than panicking.
4. Wall time from submit to fence includes the driver and the OS. Vulkan also offers **timestamp
   queries** (`timestampPeriod` in `gpu-info`) that time the GPU work alone. Before reading how
   `run_seq` does it, sketch it yourself: which Vulkan calls, and where in the command buffer?

<details>
<summary><b>Solution hints</b></summary>

1. With 256 in the shader but `n.div_ceil(64)` workgroups, you launch 4× more invocations than
   needed. The guard keeps it correct, just wasteful. The opposite mismatch (shader 64, Rust 256)
   leaves 3/4 of the array unwritten, and the test catches it.
2. It may well pass: allocations are often rounded up (to the `size` from
   `get_buffer_memory_requirements`), so stray writes can land in padding. That's luck, not correctness. Out-of-bounds writes are undefined behaviour in Vulkan
   unless the `robustBufferAccess` feature is enabled.
3. `ash::util::read_spv` rejects a length that isn't a multiple of 4; garbage of the right length is
   rejected by `create_shader_module` or pipeline creation, which return `vk::Result` errors that
   `?` turns into `error: ...`.
4. Create a query pool of type `TIMESTAMP` with 2 queries, `cmd_reset_query_pool`, then
   `cmd_write_timestamp` before and after the dispatch, and read them with `get_query_pool_results`.
   Multiply the difference by `timestampPeriod` (52.08 ns per tick here). The difference from the
   wall time is the submission overhead. `run_seq` does exactly this; the Q6_K chapter has numbers.

</details>

**Next:** the real thing, quantized weights and all:
[Matrix-Vector on the GPU](matvec.md).
