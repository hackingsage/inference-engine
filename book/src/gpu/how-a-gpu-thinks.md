# How a GPU Thinks

> **Source:** `engine/src/gpu/cmd.rs` (`gpu-info`), `engine/src/gpu/mod.rs` · **You'll learn:** what
> a GPU is good at and why, invocations, subgroups and workgroups, the GPU's memory hierarchy, what
> an *integrated* GPU sharing your RAM changes, and why that matters differently for decode and
> prefill.

So far every multiply in this book has run on the CPU. Your laptop has a second processor sitting
right next to it, built for exactly the kind of work a matrix-vector product is: the GPU. Part V
is about putting it to work. This chapter has almost no code. It builds the mental model you need
before the first line of Vulkan makes any sense, and it ends by asking your own GPU to describe
itself.

## Two kinds of processor

A CPU core is built to run **one stream of instructions as fast as possible**. It spends most of
its transistors on cleverness: guessing which way branches go, running instructions out of order,
big caches so it almost never waits for memory. Your Core Ultra 9 185H has 16 such cores (22
hardware threads).

A GPU makes the opposite bet. It assumes you have **the same small program to run on millions of
pieces of data**, and it spends its transistors on *many* simple arithmetic units instead of
cleverness. When one group of them has to wait for memory, it doesn't predict or reorder: it just
switches to another group that's ready. Waiting is hidden by having lots of other work, not by
being smart.

> [!IMPORTANT]
> **Pause and predict**
>
> Look at `ops::matmul` from Part I: one dot product per output row, 960 to 49,152 rows, all
> independent. Which of the two bets does that workload fit?

The GPU's, perfectly. Every row runs the same code on different data, no row depends on another,
and there are thousands of them. That's why every serious inference stack runs on GPUs. It's also
why the *first* GPU kernel we'll write in this part is the mat-vec.

## The vocabulary: invocations, subgroups, workgroups

When you run a program on a GPU (a **shader** or **kernel**; Vulkan says *shader*, CUDA says
*kernel*), you don't call it once. You launch a grid of copies of it, and each copy finds out *which*
copy it is from built-in variables. Vulkan has three levels:

```text
dispatch (one "launch")
├── workgroup 0                       <- you choose the size (we use 64)
│   ├── subgroup 0: invocations 0..31  <- the hardware's choice (8, 16 or 32 on this GPU)
│   └── subgroup 1: invocations 32..63
├── workgroup 1
│   └── ...
└── workgroup N-1
```

- An **invocation** is one copy of your shader, like one thread. It has its own variables.
  In GLSL it knows its index as `gl_LocalInvocationID` (within its workgroup) and
  `gl_GlobalInvocationID` (across the dispatch).
- A **subgroup** is a bundle of invocations that the hardware runs *in lockstep*, executing the
  same instruction at the same time on different data. This is SIMD again, exactly like the AVX2
  registers from Part II, just hidden behind a "many threads" programming model. NVIDIA calls it a
  *warp* (32), AMD a *wavefront* (32 or 64).
- A **workgroup** is a team of invocations you choose the size of. Members of one workgroup run on
  the same piece of hardware, can share a small fast scratch memory, and can wait for each other
  with a **barrier**. Different workgroups can't do either: they may run in any order, or at the
  same time, or one after the other.

You launch a dispatch by saying how many *workgroups* you want: `vkCmdDispatch(cmd, 960, 1, 1)`
means 960 workgroups. The workgroup size is written into the shader itself
(`layout(local_size_x = 64) in;`).

> [!WARNING]
> **Common mistake: if/else inside a subgroup**
>
> Because a subgroup runs one instruction at a time for all its invocations, an `if` where half the
> invocations go one way and half the other doesn't run in parallel. The hardware runs the `if`
> side with half the lanes switched off, then the `else` side with the other half. This is called
> **divergence**, and it can halve (or worse) your speed. Branches that go the *same* way for a
> whole workgroup (like `if (row >= rows) return;` in our mat-vec, where `row` is the workgroup's
> number) cost nothing.

## Memory, from fast and tiny to big and slow

A GPU has its own memory hierarchy, and it looks a lot like the CPU's:

| Level | GLSL name | Who can see it | Size on this GPU |
|---|---|---|---|
| registers | local variables | one invocation | (not reported) |
| shared memory | `shared float partial[64];` | one workgroup | 32 KiB per workgroup (`maxComputeSharedMemorySize`) |
| caches | (automatic) | everyone | (not reported by Vulkan) |
| global memory | `buffer { ... }` | every invocation, and the CPU if mapped | 17.9 GiB heap |

Shared memory is the GPU's answer to "the invocations of a workgroup need to combine their
results". In the mat-vec, 64 invocations each compute a partial sum of one row, write it into
`shared` memory, wait at a `barrier()`, and add the partials together. You'll write that in two
chapters.

## The big twist on this laptop: an integrated GPU

Gaming PCs and servers have a **discrete** GPU: a separate card with its own memory (VRAM), joined
to the CPU by a PCIe bus. Before the GPU can use a weight, it has to be *copied* across that bus
into VRAM. VRAM is fast (hundreds of GB/s to a few TB/s), PCIe is comparatively slow, so the rule
is: upload once, then never move data again.

Your Intel Arc graphics is an **integrated** GPU (iGPU). It's on the same chip package as the CPU
and it has no memory of its own. It uses *your system RAM*, the same RAM sticks the CPU reads.

> [!IMPORTANT]
> **Pause and predict**
>
> Two consequences. One is good news, one is bad news. What are they?

- **Good:** no copies. The CPU can write a buffer and the GPU can read the *same bytes*. Uploading
  the model is a `memcpy` into memory both sides see. Even the mmap'd GGUF could in principle be
  handed to the GPU without a copy.
- **Bad:** the GPU's bandwidth is the *same* RAM bandwidth the CPU already has. A discrete GPU
  brings its own, much faster memory. An iGPU brings more arithmetic units, but the same pipe to
  memory.

Vulkan tells you this through **memory types**. Every allocation picks one, and each type has flags:

- `DEVICE_LOCAL`: fast for the GPU.
- `HOST_VISIBLE`: the CPU can map it and read/write it with ordinary pointers.
- `HOST_COHERENT`: CPU writes are visible to the GPU without explicit flush calls.
- `HOST_CACHED`: CPU reads go through the CPU's caches (good for reading results back).

On a discrete GPU, `DEVICE_LOCAL` and `HOST_VISIBLE` mostly come apart: VRAM is device-local but
the CPU can't map most of it, and system RAM is host-visible but slow for the GPU. On an iGPU, they
come together. Here's how our code chooses:

```rust,ignore
{{#include ../../../engine/src/gpu/mod.rs:pick_memory_type}}
```

> [!TIP]
> **Try it**
>
> ```powershell
> cd engine
> cargo build --release --features vulkan
> .\target\release\engine gpu-info
> ```

Here's what it printed on the author's laptop (measured, Intel driver with Vulkan 1.4.325):

```text
device 0: Intel(R) Arc(TM) Graphics (INTEGRATED_GPU)  <- the engine uses this one
  Vulkan 1.4.325 | driver 0x195fc4 | vendor 0x8086 device 0x7d55
  queue families:
    0: 1 queue(s), GRAPHICS | COMPUTE | TRANSFER | SPARSE_BINDING, timestamp bits 36
    1: 4 queue(s), COMPUTE, timestamp bits 36
    2: 1 queue(s), TRANSFER | SPARSE_BINDING, timestamp bits 36
    3: 2 queue(s), VIDEO_DECODE_KHR, timestamp bits 36
  memory heaps:
    0: 17.9 GiB DEVICE_LOCAL
  memory types:
    0: heap 0 DEVICE_LOCAL
    1: heap 0 DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT  <- DEVICE_LOCAL + HOST_VISIBLE: CPU and GPU share it
    2: heap 0 DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED  <- DEVICE_LOCAL + HOST_VISIBLE: CPU and GPU share it
  compute limits:
    maxComputeWorkGroupSize        [1024, 1024, 64]
    maxComputeWorkGroupInvocations 1024
    maxComputeWorkGroupCount       [65536, 65536, 65536]
    maxComputeSharedMemorySize     32 KiB
    maxStorageBufferRange          1023 MiB
    maxPushConstantsSize           256 bytes
    timestampPeriod                52.083332 ns
  subgroups:
    subgroupSize (default)         32
    min/max subgroup size          8 / 32
    supported operations           BASIC | VOTE | ARITHMETIC | BALLOT | SHUFFLE | SHUFFLE_RELATIVE | CLUSTERED | QUAD | ROTATE_KHR | ROTATE_CLUSTERED_KHR
```

Let's read it together, line by line, because every line matters later.

- **One heap, 17.9 GiB, `DEVICE_LOCAL`.** There's no separate VRAM: it's a slice of the laptop's
  32 GB of RAM that the driver lets the GPU use. A discrete card would show two heaps (VRAM and
  system memory).
- **Memory types 1 and 2 are `DEVICE_LOCAL | HOST_VISIBLE`.** That's the shared-memory situation in
  one line. `pick_memory_type` will choose type 1. (Type 2's `HOST_CACHED` matters
  when the CPU reads a lot *back*, as [the server](../advanced/gpu-batched.md#putting-it-in-the-server) does.)
- **Queue family 1 is compute-only, with 4 queues.** A *queue* is where you submit work. A
  compute-only family hints at hardware that can run compute work alongside graphics. Our
  prototype prefers a compute-only family when there is one, so it uses family 1 here (see
  `pick_queue_family`).
- **`maxComputeWorkGroupInvocations 1024`**: a workgroup may have up to 1024 invocations. We use 64.
- **`maxComputeWorkGroupCount 65536`**: one dispatch can have up to 65,536 workgroups along x. Our
  mat-vec uses one workgroup per output row, and the largest matrix we'll meet has 49,152 rows. It
  fits, but notice how close that is. A 128k-vocabulary model would not, which is why our
  mat-vec dispatches a 2-D grid (exercise 2 below, and the Q6_K chapter).
- **`maxStorageBufferRange 1023 MiB`**: one buffer binding can cover at most ~1 GiB. Fine for any
  single matrix of a small model, not for the whole model in one buffer.
- **`subgroupSize 32`, min/max 8/32**: Intel's hardware can run a shader 8, 16 or 32 wide, and the
  compiler picks. This is why you should never hard-code "a subgroup is 32" in a shader unless you
  *request* a size (Vulkan 1.3's subgroup size control lets you).

> [!WARNING]
> **Common mistake: "GPU memory" means "big and fast"**
>
> 17.9 GiB looks generous, but it's not *extra* memory: it's the same RAM your CPU, your browser and
> the model's mmap already use. And it isn't faster RAM. On an iGPU, "putting the model on the GPU"
> buys you arithmetic units, not bandwidth.

## So will the GPU make our engine faster?

This is the most important question of the chapter, and the answer is "it depends which phase".
Recall from Part I that a forward pass reads every weight once.

**Decode** (generating one token at a time) is a matrix-*vector* product. Each weight byte is read
once and used for about 2 FLOPs. As we computed in Part I, that's far below what any modern
processor can compute per byte, so decode speed is set by **memory bandwidth**: roughly
`bandwidth / bytes of weights`.

> [!IMPORTANT]
> **Pause and predict**
>
> On this laptop, CPU and GPU read the same RAM. If decode is bandwidth-bound, how much faster can
> the iGPU make decode, at best?

At best, about as fast as the CPU *already could* if the CPU reached full bandwidth. The iGPU can't
read RAM faster than the RAM delivers. In the matrix-vector chapter we'll measure exactly this: on
the largest matrix (50 MB), the GPU kernel and the CPU's `ops::matmul` reached about the same
bandwidth on this machine. The iGPU can still help decode in practice: it may reach bandwidth with
less effort than 22 CPU threads, and it frees the CPU for other work. But it won't multiply the
speed.

**Prefill** (processing the prompt) is different. With a prompt of N tokens, each weight byte is
used for N tokens, so it's about 2N FLOPs per byte. At N = 200 that's hundreds of FLOPs per byte,
and now the limit is **arithmetic**, not memory. That's the GPU's home ground: many more arithmetic
units than the CPU. So on an iGPU, prefill is where a GPU backend should pay off, and decode is
where it mostly has to match the CPU.

```text
               FLOPs per byte of weights
decode  (1 token)   ~2    -> limited by RAM bandwidth (CPU and iGPU share it)
prefill (N tokens)  ~2N   -> limited by arithmetic    (the GPU has more of it)
```

We haven't measured this GPU's peak arithmetic rate yet, so I won't quote a number. That's the
first exercise.

> [!NOTE]
> **What could be different**
>
> - **A discrete GPU** (NVIDIA, AMD, Intel Arc A-series cards): separate VRAM with several times the
>   bandwidth of system RAM, so decode *does* get much faster. The price is copying the model over
>   PCIe once, and fitting it in VRAM.
> - **Apple Silicon**: also unified memory like our iGPU, but with a much wider memory bus, which is
>   why Macs decode quickly. Same architecture idea, more bandwidth.
> - **The NPU** in this same chip (Meteor Lake has one): a third processor specialised for low-power
>   matrix math. It's reached through vendor stacks (OpenVINO, DirectML), not Vulkan.
> - **CUDA's names**: thread = invocation, warp = subgroup, thread block = workgroup, shared memory =
>   shared memory. Once you know one model you know them all.

## Exercises

1. Run `engine gpu-info` on your machine. Which memory type will `pick_memory_type` choose, and is
   it `DEVICE_LOCAL`? If you have a discrete GPU, how many heaps do you see?
2. Using `maxComputeWorkGroupCount` from your output, what's the largest vocabulary our
   one-workgroup-per-row mat-vec could handle? How would you lift the limit?
3. The README says the CPU decodes ~16 tok/s with SmolLM2-360M (386 MB of weights). What bandwidth
   does that imply the CPU is achieving? Compare it with the GPU numbers in the matrix-vector
   chapter.
4. (Harder) Design a compute shader that measures peak FLOP/s: what must it avoid so that memory
   isn't the bottleneck?

<details>
<summary><b>Solution hints</b></summary>

1. On an iGPU you'll see one heap and a type with `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`;
   that's the one picked. A discrete GPU typically shows two heaps (VRAM and system RAM), and the
   host-visible types may be in the system-RAM heap (or a small 256 MiB "BAR" window of VRAM).
2. 65,536 rows here. Use a 2-D dispatch (`row = gl_WorkGroupID.y * gl_NumWorkGroups.x +
   gl_WorkGroupID.x`; that's what `gpu::grid` and our shaders do), or
   let each workgroup handle several rows. The second also cuts the number of workgroups, which
   helps small matrices.
3. ~16 × 386 MB ≈ 6 GB/s. Part I's README calls decode compute-bound for this reason: that's far
   below what the RAM can deliver, as the 50 MB measurement in the matrix-vector chapter shows.
4. Load a few values once, then do a long chain of FMAs in registers (with several independent
   accumulators, exactly like `ops::dot`), write one result at the end so the compiler can't delete
   the work, and launch many workgroups. FLOPs = invocations × loop length × 2.

</details>

**Next:** time to talk to the GPU for real:
[Vulkan From Zero: Your First Compute Shader](vulkan-first-shader.md).
