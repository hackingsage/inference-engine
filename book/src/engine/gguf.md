# Bytes on Disk: The GGUF Format

> **Source:** `engine/src/gguf.rs` · **You'll learn:** binary file formats, little-endian
> encoding, alignment, memory-mapped files, and how to parse input you don't trust.

A model file is just bytes. Before we can do any AI, we have to turn 386 million bytes into
something meaningful: "this is the vocabulary", "these 921,600 bytes are layer 3's query matrix".
That's the job of a **parser**, and writing one well teaches lessons that apply to every binary
format you'll ever meet: network packets, executables, images, databases.

## Look before you parse

Always look at the raw bytes of a format before reading its spec. Let's dump the first 64 bytes:

> [!TIP]
> **Try it**
>
> ```powershell
> Format-Hex -Path models\smollm2-360m-instruct-q8_0.gguf -Count 64
> ```
> (Linux/macOS: `xxd models/smollm2-360m-instruct-q8_0.gguf | head -4`)

```text
00000000   47 47 55 46 03 00 00 00 22 01 00 00 00 00 00 00  GGUF...."......
00000010   21 00 00 00 00 00 00 00 14 00 00 00 00 00 00 00  !...............
00000020   67 65 6E 65 72 61 6C 2E 61 72 63 68 69 74 65 63  general.architec
00000030   74 75 72 65 08 00 00 00 05 00 00 00 00 00 00 00  ture............
```

> [!IMPORTANT]
> **Pause and predict**
>
> The first four bytes spell `GGUF`. The next four are `03 00 00 00`. Is that the number 3, or the
> number 50,331,648? What about `22 01 00 00 00 00 00 00` after it?

It's **3**, the format version. GGUF is **little-endian**: the *least* significant byte comes
first. So `03 00 00 00` is 3, and `22 01 00 00 00 00 00 00` is 0x0122 = **290**, which (as we'll
confirm) is the number of tensors in this file. The next 8 bytes, `21 00 …`, are 0x21 = **33**
metadata entries.

Then the first metadata entry begins: `14 00 00 00 00 00 00 00` is a length (20), followed by 20 bytes
of text, `general.architecture`. Then `08 00 00 00` says "the value is type 8, a string", and the
string `05 00 …` has length 5 (it's `llama`, just past the bytes shown).

You just parsed GGUF by hand. The code does exactly this, just faster.

> [!NOTE]
> **Why little-endian?**
>
> x86 and ARM CPUs are little-endian, so a little-endian file can be read with no byte swapping. Network
> protocols are traditionally **big**-endian ("network byte order"), which is why C has `htonl`. Every
> binary format has to pick one, and getting it wrong is a classic bug.

## The layout

```text
┌──────────────────────────────────────────────┐
│ magic "GGUF" │ version u32 │ n_tensors u64 │ n_kv u64 │   header
├──────────────────────────────────────────────┤
│ n_kv × (key: string, type: u32, value)       │   metadata: config, vocabulary, chat template...
├──────────────────────────────────────────────┤
│ n_tensors × (name, n_dims, dims[], type, offset) │   tensor table: names, shapes, where the data is
├──────────────────────────────────────────────┤
│ padding to a multiple of 32                  │
├──────────────────────────────────────────────┤
│ tensor data ............................. │   ~99.9% of the file
└──────────────────────────────────────────────┘
```

A string is a `u64` length followed by that many bytes of UTF-8 (no terminating zero, unlike C).

Notice the design: everything you need to *understand* the file comes first, in a few hundred KB,
and the huge blob of numbers comes last. A program can read the header, decide what it needs, and
jump straight to it. That's what makes the next trick possible.

## Memory mapping: how we "load" 386 MB in 32 ms

Remember the puzzle from setup: the engine reported loading the model in 32 ms. Here's the line
responsible:

```rust,ignore
{{#include ../../../engine/src/gguf.rs:open}}
```

Look at `Mmap::map(&file)`. We never *read* the file. We ask the operating system to **map** it into
our address space: the OS sets up page-table entries saying "virtual addresses X..X+386MB correspond
to this file", and returns immediately. No bytes have moved yet.

When our code later touches an address in that range, the CPU finds no physical page there and
raises a **page fault**. The OS catches it, reads that 4 KB page from disk (or finds it already in
the **page cache** from a previous run), maps it, and resumes our code as if nothing happened.

```mermaid
sequenceDiagram
    participant P as our program
    participant CPU
    participant OS
    participant D as disk / page cache
    P->>OS: mmap(file)
    OS-->>P: address 0x7f00... (nothing read yet)
    P->>CPU: read byte at 0x7f00...+500
    CPU->>OS: page fault!
    OS->>D: fetch 4 KB page
    D-->>OS: bytes
    OS-->>CPU: page mapped
    CPU-->>P: the byte (program never noticed)
```

Three wins:

1. **Instant startup**: we only pay for pages we touch, when we touch them.
2. **No double memory**: reading into a `Vec<u8>` would put the bytes in the page cache *and* in our
   heap. With mmap there's one copy, shared with every other process using the same file. Run two
   engines and they share the weights.
3. **The OS manages memory**: under memory pressure, it can drop clean pages and re-read them later.

> [!WARNING]
> **The price of mmap**
>
> `Mmap::map` is `unsafe` in Rust. If another process truncates the file while we're using it,
> touching a now-missing page crashes the program (SIGBUS on Linux, an access violation on Windows),
> and the compiler can't protect us from that. The `// SAFETY:` comment in the code records why we
> accept that risk. Writing that kind of comment next to every `unsafe` block is a habit worth having.

## A cursor that can't read out of bounds

Now the parsing itself. We walk through the bytes with a tiny struct:

```rust,ignore
{{#include ../../../engine/src/gguf.rs:cursor}}
```

```rust,ignore
{{#include ../../../engine/src/gguf.rs:cursor_impl}}
```

Read `bytes()` carefully, because it's the foundation everything else stands on.

```rust,ignore
let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or("unexpected end of file")?;
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why `checked_add` instead of `self.pos + n`? What value of `n` would break the simple version?

`n` comes *from the file*. A string length field is a `u64`, so a malicious (or corrupt) file can
say a string is 18,446,744,073,709,551,615 bytes long. `pos + n` would overflow: a panic in debug
builds, and a silent wrap-around to a small number in release builds, which would then pass the
bounds check! `checked_add` returns `None` on overflow, and we turn that into an error.

This is the central lesson of this chapter:

> **A file is input from a stranger.** Every length, count and offset in it is a claim, not a fact.
> Check each one before you use it.

Model files really are shared by strangers: people download GGUFs from Hugging Face by the
thousands. Parsers of model files have had real security bugs (llama.cpp has fixed several
GGUF-parsing CVEs). Our parser is written so that no input can make it read out of bounds, allocate
unbounded memory, or recurse forever.

### The array-allocation trap

Here's the subtlest guard in the file, from `value()`:

```rust,ignore
let count = self.u64()? as usize;
if count > self.buf.len() - self.pos {
    return Err("metadata array length exceeds file size".into());
}
let mut v = Vec::with_capacity(count);
```

> [!IMPORTANT]
> **Pause and predict**
>
> Remove the `if` check. Every individual *read* is still bounds-checked, so we'd still get an error
> eventually. What goes wrong *before* that error?

`Vec::with_capacity(count)` runs **before** any element is read. A file claiming an array of 2⁶⁰
elements makes us try to allocate exabytes, and the process aborts on the spot. The fix is a
simple observation: every element takes at least one byte, so an honest count can never exceed the
bytes left in the file. Cheap check, attack closed.

The `depth` parameter is the same idea for recursion: arrays can contain arrays, and without a
limit a crafted file could nest them deep enough to overflow the stack.

## Types of values, types of tensors

Metadata values come in 13 types (`u8` up to `f64`, `bool`, `string`, `array`). We keep them all in
an enum so the `info` command can print anything.

Tensors have their own type system, the **ggml type**, which says how the numbers are encoded:

```rust,ignore
{{#include ../../../engine/src/gguf.rs:dtype}}
```

Most of our weights are `Q8_0`: 8-bit integers in blocks of 32, with one 16-bit scale per block. We'll
take that apart in [The Math Kernels](kernels.md). For now, just note that `bytes_for(n)` can compute
a tensor's size from its element count, and that it *rejects* element counts that aren't a
multiple of the block size, because we don't trust the file's dimensions either.

## Alignment

After the tensor table, the data section starts at the next multiple of `general.alignment`
(default 32):

```rust,ignore
let data_start = c.pos.div_ceil(align) * align;
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why would a file format waste up to 31 bytes on padding?

Because CPUs (and GPUs) load data fastest when it starts at an address that's a multiple of the load
size. A 32-byte AVX2 load from a 32-aligned address never straddles two cache lines. Since our mmap
starts page-aligned (4096), aligning offsets *within* the file makes the in-memory addresses aligned
too. It also lets a GPU map the file's memory directly, with no copy. File layout is a performance
decision.

## Inspecting a real file

> [!TIP]
> **Try it**
>
> ```powershell
> .\engine\target\release\engine info --model models\smollm2-360m-instruct-q8_0.gguf
> ```

```text
GGUF v3  |  33 metadata keys  |  290 tensors

general.architecture                          Str("llama")
llama.attention.head_count                    U32(15)
llama.attention.head_count_kv                 U32(5)
llama.block_count                             U32(32)
llama.embedding_length                        U32(960)
...
token_embd.weight                Q8_0     [960, 49152]
blk.0.attn_norm.weight           F32      [960]
blk.0.attn_q.weight              Q8_0     [960, 960]
blk.0.attn_k.weight              Q8_0     [960, 320]
...
361.8 M parameters
```

Every number the engine needs is here: 32 layers, 960-wide vectors, 15 attention heads but only 5
key/value heads (we'll see why in [the transformer chapter](transformer.md)), a 49,152-token
vocabulary.

> [!WARNING]
> **Common mistake: dimension order**
>
> GGUF lists dimensions **fastest-varying first**. `token_embd.weight [960, 49152]` means 49,152
> rows of 960 numbers each: one 960-number vector per token. NumPy and PyTorch print shapes the other
> way round (`(49152, 960)`). Mixing the two conventions up is the #1 bug when people write GGUF
> loaders.

## What could be different

> [!NOTE]
> **What could be different**
>
> - **Read the whole file into a `Vec<u8>`** (`std::fs::read`): simpler and no `unsafe`, but it costs
>   2× memory (page cache + heap) and seconds of startup for big models.
> - **safetensors** (Hugging Face's format): a JSON header plus raw tensors. Simpler, but the config
>   and tokenizer live in separate files, and it has no built-in block quantization.
> - **A parser-combinator crate** (`nom`, `binrw`): less hand-written code. But for a format this
>   small, the explicit cursor is easier to audit, and auditability is what you want for untrusted input.
> - **Zero-copy everywhere**: we copy metadata strings into `String`s. The vocabulary could instead be
>   `&str` slices into the mmap, which avoids ~49k allocations. It isn't worth the lifetime complexity
>   at this size.

## Exercises

1. **Hand-decode.** Using `Format-Hex`, find the bytes of `llama.block_count` in the file and decode
   its value by hand. (Hint: search for the key's text in the hex dump; the value type comes right after.)
2. **Fuzz it.** Write a small loop (a Rust test or a Python script) that truncates the model file at
   100 random offsets and runs `engine info` on each copy. Every run must print an error, never panic
   or hang.
3. **Find the waste.** How many bytes of padding are there between the end of the tensor table and
   the start of the data? Print `c.pos` and `data_start` to check.
4. **Break it on purpose.** Remove the `count > remaining` check and craft a 40-byte file whose single
   metadata entry is an array claiming 2⁶⁰ elements. What happens?

<details>
<summary><b>Solution hints</b></summary>

1. Search the ASCII column for `block_count`. Right after the key come 4 bytes of type
   (`04 00 00 00` = u32), then 4 bytes of value: `20 00 00 00` = 32.
2. In Python: `data = open(path,'rb').read()`, then for each offset write `data[:off]` to a temp file
   and run the binary with `subprocess.run(..., timeout=10)`. Assert that `returncode == 1` and that
   stderr starts with `error:`. A hang shows up as `TimeoutExpired`, and a panic as exit code 101.
3. It's at most 31 bytes, and often a few. The exact number depends on the header size modulo 32.
4. Build the file with `struct.pack('<4sIQQ', b'GGUF', 3, 0, 1)`, then a key string, type `9`
   (array), element type `0`, and count `2**60`. Without the check, the process aborts with
   "memory allocation failed" (or Windows' equivalent) *before* any read fails.

</details>

**Next:** we have the vocabulary as a list of strings. How does text become those token ids?
[Tokenization](tokenizer.md).
