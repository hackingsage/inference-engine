# The Llama forward pass, explained against `model.rs`

A language model is a function: `tokens so far → one score (logit) per vocabulary entry for the next
token`. Generation is calling it in a loop and picking a token each time.

## Shapes for SmolLM2-360M (from `engine info`)

| Name | Value | Meaning |
|---|---|---|
| `dim` | 960 | width of the residual stream: each token is a 960-float vector |
| `n_layers` | 32 | transformer blocks |
| `n_heads` | 15 | query heads; `head_dim` = 960 / 15 = 64 |
| `n_kv_heads` | 5 | key/value heads (GQA: 3 query heads share each KV head) |
| `hidden_dim` | 2560 | FFN inner width |
| `vocab` | 49152 | output scores per step |

## The steps

```
x = token_embd[token]                                 # lookup: one row of a [vocab × dim] table
for each layer:
    h = rmsnorm(x) * attn_norm
    q, k, v = Wq·h, Wk·h, Wv·h                        # 960 → 960, 320, 320
    rotate q, k by position (RoPE)
    append k, v to the KV cache at this position
    per head: scores = softmax(q·kᵗ / √64) over all past positions; out = Σ scores · v
    x = x + Wo·out                                    # residual connection
    h = rmsnorm(x) * ffn_norm
    x = x + Wdown·(silu(Wgate·h) ⊙ Wup·h)            # SwiGLU feed-forward
logits = Wout · (rmsnorm(x) * output_norm)
```

### Why each piece exists

- **Residual stream** (`x = x + ...`): each layer *adds* a refinement instead of replacing x. Gradients
  flow straight through during training, which is why 32+ layers can be trained at all.
- **RMSNorm**: keeps activations at a stable scale. It's cheaper than LayerNorm: no mean subtraction.
- **Attention**: the only place tokens exchange information. q asks "what am I looking for?", k says
  "what do I contain?", v is "what I hand over if you pick me".
- **Scaling by 1/√head_dim**: dot products of random 64-d vectors grow like √64; without scaling,
  softmax saturates to one-hot and gradients vanish.
- **RoPE**: rotates q and k pairs by angle `pos × θᵢ`. Since rotations compose, `q(m)·k(n)` depends only
  on `m − n`: relative position for free, with no learned position table.
  (`rope.freq_base` = 100000 for SmolLM2: a larger base gives slower rotation, which helps long context.)
- **GQA**: K and V are what we *cache*, so fewer KV heads means a smaller cache and less memory traffic.
  Quality barely drops. MQA (1 KV head) is the extreme case.
- **SwiGLU**: a gated MLP: `silu(gate)` decides, per feature, how much of `up` passes. It empirically
  beats ReLU/GELU MLPs at equal parameter count.
- **Tied embeddings**: SmolLM2 has no `output.weight`; it reuses `token_embd`. That saves 47M params,
  which is significant at 360M.

## The KV cache

Without it, generating token n means recomputing K and V for all n previous tokens: O(n²) total.
With it, each step computes K and V for *one* token and reads the rest from the cache. The cache is
the main memory cost of long contexts, and managing it well is most of what serving systems do
(prefix reuse in `generate.rs`, paging in vLLM).

## Exercises

1. Count the FLOPs per token: ≈ 2 × parameters. Then compute the bytes read per token ≈ the model
   size. FLOPs per byte ≈ 2. Compare with your CPU's FLOP/s and GB/s. Which limit should we hit first?
2. Disable RoPE and run generation. What happens, and why?
3. Set `n_kv_heads` usage wrong on purpose (use h instead of h / kv_mul). What does the output look like?
4. Print the attention weights of the last layer for a prompt. Which tokens does it look at?
