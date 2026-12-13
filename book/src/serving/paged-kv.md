# A Paged KV Cache

> **Source:** `engine/src/kv.rs` · **You'll learn:** memory fragmentation, paging and block tables,
> allocators with free lists and reference counts, content-addressed sharing with hash chains, and
> LRU eviction: the memory ideas behind vLLM.

To serve many users at once, every one of them needs a KV cache. That's where the memory goes. For
SmolLM2-1.7B (24 layers, 32 KV heads × 64 = 2,048 numbers each for K and V):

```text
bytes per token = 2 (K and V) × 24 layers × 2,048 × 4 bytes (f32) = 393,216 bytes ≈ 384 KiB
```

A 4,096-token context is **1.5 GiB per user**. Eight users would need 12 GiB, on a laptop.

## The problem with one big buffer per user

Part I's `State` allocated the cache for the *maximum* context up front, one contiguous array per
sequence. That's simple, and it's what you want for one user. For many users it fails three ways:

1. **Internal fragmentation.** A 50-token chat reserves room for 4,096 and uses about 1% of it.
2. **External fragmentation.** Even if we sized buffers to fit, they'd come and go at different sizes,
   leaving holes of free memory too small for the next request.
3. **No sharing.** Ten users with the same 500-token system prompt compute and store the same K/V ten
   times.

> [!IMPORTANT]
> **Pause and predict**
>
> Operating systems faced exactly this problem with process memory in the 1960s. What was their
> solution?

**Paging.** Cut memory into fixed-size pages; give each process a *page table* mapping its virtual
addresses to whichever physical pages happen to be free. Pages don't need to be contiguous, nobody
reserves more than a page beyond what they use, and two processes can map the same physical page.
The vLLM paper (Kwon et al., 2023) applied this idea to the KV cache, and called the result
PagedAttention.

## Blocks and block tables

```rust,ignore
{{#include ../../../engine/src/kv.rs:paged_kv}}
```

The pool is one big allocation cut into blocks of 16 positions. A sequence owns a **block table**,
`blocks: Vec<u32>`, where `blocks[i]` is the physical block holding positions `16i..16i+15`. To find
position `p`:

```text
block = blocks[p / 16]        slot = p % 16
```

```rust,ignore
{{#include ../../../engine/src/kv.rs:lookup}}
```

This is the only change attention needs. Instead of indexing one contiguous array, each position
does one table lookup first (see `forward_batch` in the [Continuous Batching](continuous-batching.md)
chapter).

> [!IMPORTANT]
> **Pause and predict**
>
> Why is the layout `[block][layer][slot][kv_dim]` and not `[layer][block][slot][kv_dim]`?

Either works. Ours keeps all of a block's data together, so freeing or sharing a block is one
contiguous range. vLLM uses one pool *per layer* (the second layout), which keeps each layer's
attention reads closer together. It's a cache-locality trade-off you could measure (exercise 3).

Waste is now at most 15 positions per sequence, the unfilled end of its last block. With a 2 GiB
budget the engine reports:

```text
KV pool 5456 tokens (2046 MiB)
```

That's enough for, say, eight conversations of ~680 tokens, or one of 5,000. It all comes from the
same pool, assigned on demand.

## Allocating and freeing

```rust,ignore
{{#include ../../../engine/src/kv.rs:alloc}}
```

A **free list** (a stack of unused block ids) makes allocation O(1). `refs` counts how many sequences
use each block. That's always 1 for a block being written, but possibly more for shared blocks,
which come next.

## Sharing: automatic prefix caching

Two requests that start with the same tokens produce the same K/V for those tokens. (Each position's
K/V depends only on the tokens up to it.) So once a block is **full**, it never changes, and anyone
with the same prefix may read it.

How do we recognise "the same prefix"? Hash it. But a block's K/V depends on *every* token before
it, not just its own 16, so each block's identity is a **hash chain**:

```text
h0 = hash(0,  tokens[0..16])
h1 = hash(h0, tokens[16..32])
h2 = hash(h1, tokens[32..48])
```

Equal `h2` means equal tokens 0..48 (barring a 64-bit hash collision), so equal K/V. Git identifies
commits the same way, and so do blockchains.

```rust,ignore
{{#include ../../../engine/src/kv.rs:prefix}}
```

When a new request arrives, `match_prefix` walks its prompt one block at a time, following the
chain, and stops at the first block nobody has cached. Matched blocks are *shared*: we bump their
reference count and start computing after them.

Three rules keep sharing safe:

1. **Only full blocks are registered.** A partly filled block will still be written to.
2. **Shared blocks are never written.** `write` has a `debug_assert!` for exactly this.
3. **Always compute the last prompt token**, even if its block is cached. We need its logits to sample
   the first new token, and logits aren't cached. (`admit` drops the last matched block if the
   whole prompt matched.)

> [!WARNING]
> **Common mistake: hashing each block on its own**
>
> If block 1 were identified by `hash(tokens[16..32])` alone, two prompts that differ in their *first*
> 16 tokens but share tokens 16..32 would share block 1, and its K/V would be wrong for one of them
> (attention at those positions saw different earlier tokens). The model doesn't crash; it quietly
> produces subtly worse text. The chain hash makes this impossible. The unit test checks that
> changing token 0 changes every later hash.

## Keeping the cache warm: LRU eviction

When a sequence finishes, what happens to its blocks? Unhashed ones (the partial last block) go
straight back to the free list. **Hashed ones stay cached**, still holding valid K/V, in an
`evictable` queue. If the same conversation comes back one turn later (that's every agent step), its
prefix is still there.

When the free list runs dry, `alloc` takes the *oldest* evictable block (least recently used),
removes its hash from the map, and reuses it. A cache entry is always safe to drop: the worst case is
recomputing it.

> [!NOTE]
> **What could be different**
>
> - **Lazy allocation + preemption** (vLLM): allocate blocks as tokens are generated instead of
>   reserving `prompt + max_tokens` up front. That packs more sequences into memory; when memory
>   runs out, pause a sequence and recompute (or swap) its KV later. We reserve up front: simpler,
>   never stuck, but less dense.
> - **f16 or int8 KV**: halves or quarters every number above. llama.cpp defaults to f16 KV.
> - **A radix tree** (SGLang's RadixAttention): share *any* common prefix at token granularity, not just
>   whole blocks, and evict with smarter policies.
> - **A cryptographic hash** (SHA-256) if collisions must be impossible in practice, e.g. when users
>   could craft prompts to collide on purpose with someone else's cached prefix.

## Exercises

1. With `--kv-mb 2048`, how many tokens fit for SmolLM2-360M (32 layers, 5 KV heads × 64)? Check your
   answer against the engine's startup line.
2. Change `BLOCK` to 4 and to 64. Which tests still pass, and what changes in waste and in prefix hit
   rates?
3. Try the per-layer layout (`[layer][block][slot][kv_dim]`) and measure decode speed at 8 concurrent
   sequences.
4. Store K/V as f16 (`half`-style manual conversion, as in Part I). How much bigger does the pool get
   for the same `--kv-mb`, and how much does the output change?

<details>
<summary><b>Solution hints</b></summary>

1. Per token: 2 × 32 × 320 × 4 = 81,920 bytes. 2,048 MiB / 81,920 B ≈ 26,214 tokens, rounded down to a
   multiple of 16.
2. Everything still passes, because 16 is never hard-coded elsewhere. Smaller blocks waste less but hash
   more often and match at finer granularity. Larger blocks waste more per sequence and only share
   prefixes in 64-token steps.
3. Measure with loadgen at `-concurrency 8`. Differences are usually small on a CPU; on GPUs the
   layout matters more.
4. Twice the tokens. The logits typically change in the 3rd-4th significant digit; check greedy
   outputs on a few prompts.

</details>
