# Choosing the Next Token: Sampling

> **Source:** `engine/src/generate.rs` (the `Sampler`) · **You'll learn:** greedy decoding,
> temperature, nucleus (top-p) sampling, how to sample from a distribution, and why reproducible
> randomness matters for testing.

The transformer handed us 49,152 numbers, the **logits**. Now we have to commit to one token. The
choice sounds minor, but it decides whether the model sounds dull, creative, or unhinged.

## See it first

Same prompt, "Write one sentence about the sea.", with different **temperatures** and seeds:

```text
T=0   seed=1: The sea, a vast and mysterious expanse of water, where the sun's rays dance across the waves...
T=0   seed=2: The sea, a vast and mysterious expanse of water, where the sun's rays dance across the waves...
T=0.7 seed=1: The sea, a vast, mysterious expanse of water that stretches out before you, its waves crashing...
T=0.7 seed=2: The sea, a vast and mysterious expanse, is a place where the sun rises and sets every day...
T=1.5 seed=1: The gushing of the mayty paint  furious cats onto the secretionic motion to keep room...
T=3.0 seed=1: Mary outright Captinite no speculated goodness organically device bedroom calculus crack...
```

> [!IMPORTANT]
> **Pause and predict**
>
> At `T=0`, the seed made no difference at all. At `T=0.7` it did. What do you think "temperature 0"
> means?

## Greedy: always take the best

The simplest strategy: pick the token with the highest logit (`argmax`). That's temperature 0, and
it's fully deterministic, which explains why the seed didn't matter.

Greedy is great for testing (same input, same output) and for short factual answers. For longer
text it tends to get stuck in loops ("I think that I think that I think…"), because the single most
likely continuation of a repetitive text is more repetition.

## From scores to probabilities

To *sample*, we need probabilities. Softmax turns logits into them:

```text
p_i = exp(logit_i / T) / Σ_j exp(logit_j / T)
```

Look at the `/ T`. That's **temperature**, a single knob that reshapes the whole distribution:

| T | Effect on the distribution | Feel |
|---|---|---|
| → 0 | the max token gets all the probability | greedy, deterministic |
| 1 | the model's own distribution | as trained |
| > 1 | flattened towards uniform | random, then nonsense |

> [!IMPORTANT]
> **Pause and predict**
>
> Two tokens have logits 2.0 and 1.0. What's the probability of the first at T = 1? At T = 0.5? At T = 2?

At T = 1: `e² / (e² + e¹)` ≈ **0.73**. At T = 0.5 the gap doubles (4 vs 2): ≈ **0.88**. At T = 2 it
halves (1 vs 0.5): ≈ **0.62**. Dividing by T multiplies every gap between logits by 1/T, and softmax
is very sensitive to gaps.

With 49,152 tokens, the long **tail** matters: tens of thousands of tokens each have a tiny
probability, but *together* they can hold a lot. At T = 1.5 that tail got enough mass that we drew
garbage like `secretionic` almost every step.

## Top-p (nucleus) sampling: cut off the tail

**Top-p** sorts tokens by probability, keeps the smallest set whose probabilities add up to `p`
(0.9 by default), renormalizes, and samples only from that set. When the model is confident, the
nucleus might be 2 tokens; when it's unsure, 200. It adapts, which is why it beat the older fixed
**top-k** (always keep the k best).

```rust,ignore
{{#include ../../../engine/src/generate.rs:sampler}}
```

> [!IMPORTANT]
> **Pause and predict**
>
> Our T=1.5 example *had* top-p 0.9 applied, and it still produced garbage. Why didn't top-p save it?

Order of operations: temperature is applied **first**. At T = 1.5 the distribution is already so
flat that the top 90% of probability mass includes thousands of junk tokens, and top-p faithfully
keeps all of them. Temperature and top-p interact. That's why API docs often say "change one or the
other, not both".

## How to draw a sample

Given probabilities, how do we pick one? Imagine all the probabilities laid end to end on a line
from 0 to 1. Throw a dart (a uniform random number `r`), and see whose segment it lands in:

```text
  token:   A        B     C   D ...
         |--------|-----|---|-|...|
         0       0.4   0.65 ...    1
                  ↑ r = 0.52 → B
```

That's `sample_cdf`: walk the cumulative sum until it passes `r`. For top-p we draw `r` in
`[0, cum)` instead of `[0, 1)`, which renormalizes without dividing anything.

> [!WARNING]
> **Common mistake: floating-point sums don't reach exactly 1**
>
> Add up 49,152 float probabilities and you'll get something like 0.99999994. If `r` happens to be
> 0.99999997, the loop finishes without ever passing it. That's why `sample_cdf` returns the last
> token as a fallback instead of panicking or returning garbage. Any time you compare against a
> floating-point sum, ask what happens at the very edge.

## Randomness you can replay

We need random numbers, and we need them to be *reproducible*: a bug report that says "with seed 42
it outputs nonsense" is only useful if seed 42 reproduces it. So we use a tiny deterministic
pseudo-random generator, **xorshift64\***: three shifts and XORs to scramble the state, then a
multiply to mix the bits.

```rust,ignore
self.state ^= self.state >> 12;
self.state ^= self.state << 25;
self.state ^= self.state >> 27;
let r = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
(r >> 40) as f32 / (1u64 << 24) as f32   // top 24 bits -> [0, 1)
```

> [!IMPORTANT]
> **Pause and predict**
>
> Why take exactly **24** bits to make a float in [0, 1)?

An `f32` has a 24-bit significand (23 stored bits plus the implicit 1). Any 24-bit integer divided
by 2²⁴ is *exactly* representable, so we get evenly spaced values and never round up to 1.0, which
would break `r < cum`.

It's not cryptographically secure, and it doesn't need to be: nobody gains anything by predicting
our next token. Seed 0 is avoided (`seed.max(1)`) because xorshift's all-zero state maps to zero
forever.

## Testing randomness

Testing random code sounds impossible. It isn't. The three tests in `generate.rs` show the
standard patterns:

1. **Degenerate cases are deterministic**: T = 0 must give the argmax, and tiny top-p must too.
2. **Same seed, same output**: the whole sequence must replay exactly.
3. **Statistics converge**: with logits `[0, ln 3]` the probabilities are ¼ and ¾. Draw 2,000
   samples and check the frequency is within ±0.05 of 0.75. Choose the tolerance so a correct
   implementation essentially never fails (here it's about 5 standard deviations).

> [!NOTE]
> **What could be different**
>
> - **min-p**: keep tokens with probability ≥ `min_p × p_max`. It's simple and has become popular
>   because it scales with the model's confidence better than top-p does.
> - **Repetition / frequency penalties**: lower the logits of tokens already generated, to break loops.
> - **Beam search**: track the k best *sequences*, not tokens. Good for translation, and mostly unused
>   for chat because it produces bland text.
> - **Constrained sampling**: zero out tokens that would break a grammar (like JSON). That's a whole
>   chapter in Part IV.
> - **Faster top-p**: we sort the whole vocabulary (O(V log V)) every step. Partial sorting or a
>   pre-filter would be faster, but sampling is microseconds next to a 60 ms forward pass. *Measure
>   before you optimize.*

## Exercises

1. Implement **top-k** as an option. With k = 1 it must match greedy exactly; write that test.
2. Implement **min-p** and compare outputs at T = 1.2 with top-p 0.9 vs min-p 0.1.
3. Add a **repetition penalty**: divide positive logits (and multiply negative ones) by 1.1 for any
   token in the last 64. Why must positive and negative logits be treated differently?
4. Measure the time `sample()` takes per call with top-p enabled vs. greedy. Is it worth optimizing?

<details>
<summary><b>Solution hints</b></summary>

1. Sort descending, truncate to k, then reuse `sample_cdf` with `r * cum`, just like top-p.
2. min-p: `threshold = min_p * max(p)`; keep tokens with `p >= threshold`. At high temperature
   it trims the tail much harder than top-p does.
3. Dividing a *negative* logit by 1.1 moves it toward zero, which *raises* its probability, the
   opposite of a penalty. So multiply negative logits instead.
4. Expect tens of microseconds for top-p (a sort of ~50k floats) vs. ~1 µs for argmax, against
   ~60,000 µs per forward pass. Not worth optimizing yet.

</details>

**Next:** we can produce one token. Let's put the loop around it, and make it fast with caching:
[The Generation Loop and the KV Cache](generation.md).
