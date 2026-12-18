# How Good Is It? Measuring Against llama.cpp

> **Source:** `engine/tests/check_llamacpp.py`, the `logits` command in `engine/src/main.rs` ·
> **You'll learn:** how to check an engine against a trusted one, how to benchmark fairly, and how to
> find out *why* you lost.

Every speed-up so far was measured against our own older code. That tells you you're improving. It
doesn't tell you whether you're any good. [llama.cpp](https://github.com/ggml-org/llama.cpp) is the
standard engine for GGUF files, so it's the one to measure against: same laptop, same model files.

## First: are our answers right?

Speed is worthless if the output is wrong. The script sends 12 prompts (2 to 70 tokens) through both
engines on the CPU and compares the token ids and the probabilities of the next token.

```powershell
python engine/tests/check_llamacpp.py path\to\llama-server.exe models\qwen2.5-1.5b-instruct-q4_k_m.gguf
```

| Model | Token ids | Same top token | Probability difference (mean / max) |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 12/12 | 11/12 | 0.0025 / 0.018 |
| SmolLM2-1.7B Q4_K_M | 12/12 | 11/12 | 0.0091 / 0.133 |
| Qwen2.5-1.5B Q4_K_M | 12/12 | 12/12 | 0.0062 / 0.094 |
| Llama-3.2-3B Q4_K_M | 12/12 | 12/12 | 0.0017 / 0.017 |

The 360M's mismatch was a near-tie. The 1.7B's wasn't: llama.cpp's favourite led by more than 0.1, and
ours was a different token. (The script exits with an error for that model because of it.)

> [!IMPORTANT]
> **Pause and predict**
>
> Two engines disagree on a token. How would you find out which one is off?

Ask a referee. Our engine still has its slow path (`IE_KERNELS=float`), which doesn't round activations
to int8 at all. On the 1.7B, over the same 12 prompts, the average worst-case probability error against it was:

| | Error vs the float path |
|---|---|
| Our int8 kernels | 0.011 |
| llama.cpp | 0.045 |

On the disputed prompt, the float path picks our token. The likely reason is rounding: for K-quants,
llama.cpp uses one activation scale per 256 values and we use one per 32, so a single large value spoils
fewer neighbours. One caution: the referee is our own code, so it can't reveal a mistake shared by both of
our paths. The close match with llama.cpp on the other models is what makes such a mistake unlikely.

## Second: how fast?

These numbers are from *before* the GPU fix at the end of this chapter.

The rules that keep this fair:

- **Same work:** a 201-token prompt, then 64 generated tokens.
- **Take turns:** the engines alternate within one session and the order rotates each round, because a
  laptop slows down as it heats up.
- **Report the median** of three rounds.
- **Let the opponent play its best.** More on this one below.

llama.cpp is official build b13435 (the Vulkan download, which also contains the CPU code). Tokens per second:

| Model | Phase | Our CPU | llama.cpp CPU | Our GPU | llama.cpp GPU |
|---|---|---|---|---|---|
| SmolLM2-360M Q8_0 | prompt | 364 | **665** | 994 | **1445** |
| | generate | 123 | 119 | 91 | **100** |
| SmolLM2-1.7B Q4_K_M | prompt | 101 | **341** | 233 | **622** |
| | generate | 44 | 40 | 36 | **49** |
| Llama-3.2-3B Q4_K_M | prompt | 61 | **179** | 131 | **382** |
| | generate | 24 | 22 | 24 | **27** |

We used 14 CPU threads and llama.cpp 16, each engine's default. At 14 threads llama.cpp wasn't faster
overall. These runs were on a cool, idle laptop, so compare within the table, not with other chapters.

It reads prompts 1.8 to 3.4 times faster than we do on the CPU, and 1.5 to 2.9 times faster on the GPU. But
look at CPU generation: we win on all three models!

> [!WARNING]
> **We don't, really**
>
> That win is against llama.cpp's *default* settings. By default it rearranges ("repacks") the weights so
> that several rows sit side by side, which helps prompts. Switch that off (`--repack 0`) and it
> generates faster. A second head-to-head, medians of four alternating rounds:
>
> | Generate, tok/s | Ours | llama.cpp, no repacking |
> |---|---|---|
> | SmolLM2-360M | 116 | 118 |
> | SmolLM2-1.7B | 40 | **45** |
> | Llama-3.2-3B | 21 | **25** |
>
> So: a tie on the small model, and about 15% behind on the bigger two. Had we stopped at the first
> table, this chapter would have claimed a win that a single flag takes away.

## Third: why do we lose?

Guessing is easy, so test the guess: switch off one feature in the *faster* engine and see if it falls to your speed.

**On the GPU, we found it.** llama.cpp's shaders use the GPU's integer dot product instruction. Ours convert
everything to floats first. Reading a prompt on the 1.7B:

| | tok/s |
|---|---|
| llama.cpp | 602-609 |
| llama.cpp, integer dot product off | 240-251 |
| Ours | 233 |

That one instruction looks like nearly the whole gap. It's the [same lesson as on the CPU](../perf/simd.md),
where moving from floats to int8 was our biggest win. We had never carried it over to the shaders.

So we did: see [Integers on the GPU](gpu-batched.md#integers-on-the-gpu). Prompt reading on our GPU, before and after:

| tok/s | Before | After | llama.cpp |
|---|---|---|---|
| SmolLM2-360M | 991 | **1453** | 1445 |
| SmolLM2-1.7B | 223 | **411** | 622 |
| Llama-3.2-3B | 131 | **248** | 382 |

The small model now ties. On the larger two llama.cpp is still about 1.5 times faster, so the instruction wasn't
the *whole* story: we don't know yet what the rest is. (The llama.cpp column is from the earlier session. Our
"before" numbers came out within 5% of that session's, so the comparison is fair, but not exact.)

**On the CPU, we only found part of it.** Without repacking, llama.cpp still reads the 1.7B's prompt about 2.4
times faster than we do (208 against 86 tok/s). Our best *untested* suspect is the finer scale that makes us
more accurate: with one scale per 32 values we convert to float eight times as often as with one per 256.

## What could be different

- One activation scale per 256 values on the CPU: probably faster, less accurate. Now you can measure both.
- This is one laptop and one build. On an NVIDIA card or a server CPU, expect different gaps.

So why build your own? Not to beat llama.cpp. You now know what each of those numbers is made of, and how to
find the instruction behind a 2.5× gap.

## Exercises

1. Rerun the speed comparison. Ours: `engine generate` and `engine gpu-generate` with a ~200-token prompt and
   `--max-tokens 64`. Theirs: `llama-bench -dev none -p 201 -n 0`, then `-p 0 -n 64 -d 201`.
2. Turn off the GPU instruction yourself: set `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` and `GGML_VK_DISABLE_COOPMAT=1`.
3. Test the CPU suspect: change the K-quant kernels to one activation scale per 256 values. Measure the speed
   *and* the error against `IE_KERNELS=float`.

<details>
<summary><b>Solution hints</b></summary>

1. Alternate the two engines, and repeat at least three times. If your rounds disagree by more than 10%, let
   the laptop cool down.
2. `llama-bench -dev Vulkan0 -v` prints `int dot: 1` if your GPU supports it.
3. Start at the activation struct (`QVec`) in `quant.rs`. The block sums have to follow the new block size.

</details>
