# Testing Strategy

> **Source:** the `#[cfg(test)]` modules in `engine/src/`, `engine/tests/*.py`, `server/*_test.go`,
> `server/loadgen/loadgen_test.go`, `agent/tests/`, `agent/evals/` · **You'll learn:** the kinds of
> test this repo actually has, what bug each kind is good at catching, what each one costs, and how
> to test code whose correct answer you don't know in advance.

You've written three programs, a few dozen kernels and an agent, and along the way you've written
tests without making a fuss about it. This chapter steps back and looks at all of them at once.
There's no new code here. The point is to see the *strategy* that was hiding in the individual
choices, because that's what you'll carry to the next project.

Here's the whole picture, cheapest at the bottom:

```mermaid
flowchart BT
    U["Unit tests<br/>f16 values, pretokenizer, sampler, checkers, tool sandbox"]
    E["Equivalence tests<br/>SIMD vs scalar, batched vs per-token, repack vs dequant"]
    F["Fakes<br/>fake engine for the gateway, scripted LLM for the agent"]
    D["Differential tests<br/>vs Hugging Face tokenizers, vs llama.cpp's gguf-py"]
    R["Real-model tests<br/>prefill, batching, scheduler (skip without the model)"]
    V["Evals and load tests<br/>20 agent tasks, latency percentiles"]
    U --> E --> F --> D --> R --> V
```

Going up, each layer is slower, needs more setup, and catches bugs that the layers below can't see.
Let's walk up.

## Unit tests: things with a known answer

The bottom layer checks small functions against answers you can write down by hand. The f16 decoder
is the classic case: the IEEE spec tells you exactly what `0x3c00` means.

```rust,ignore
#[test]
fn f16_known_values() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0x7bff), 65504.0); // largest f16
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
    assert!(f16_to_f32(0x7e00).is_nan());
    // ... (engine/src/ops.rs)
}
```

Notice *which* values: the largest, the smallest subnormal, negative zero, infinity, NaN. Nobody
gets `1.0` wrong. The edges are where the bit-twiddling breaks.

The other unit tests follow the same rule: `pretokenize_gpt2_rules` in `tokenizer.rs` checks the
weird cases (`"I'm  fine!!"`, trailing spaces, digits split one by one), `utf8_stream_holds_partial_chars`
feeds an emoji in two halves, and `alloc_release_and_prefix_reuse` in `kv.rs` walks the paged cache
through allocation, sharing, a deliberately different first block ("no false sharing") and eviction.

On the Python side, the agent's sandbox has unit tests that are really **security tests**:

```python
def test_workspace_cannot_escape(self):
    ...
    for bad in ["../secret", str(Path(d).parent / "x"), "C:/Windows/win.ini", "/etc/passwd"]:
        self.assertIn("outside the workspace", call_tool(tools, "read_file", {"path": bad}))
```

That list is an attacker's first five tries. Every escape you think of while reading
[Tools and Security](../agents/tools-security.md) should become one more entry.

**Catches:** logic bugs in small pieces. **Costs:** milliseconds; all 16 engine tests finish in
`0.00s`. **Misses:** anything about how the pieces fit together.

## Equivalence tests: two ways to compute the same thing

From Part II on, almost every fast kernel had a slow twin. That's not an accident; it's what made the
fast ones testable. You don't know what `dot_q4_k_vnni` should return for a random row, but you know
it should return what the plain-Rust `quant::dot_q4_k` returns:

```rust,ignore
for (name, r, scalar, simd) in cases {
    let want = scalar(&r, xr);
    for (i, f) in simd.iter().enumerate() {
        if i == 1 && !vnni {
            continue;
        }
        let got = unsafe { f(&r, xr) };
        assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{name}[{i}]: {got} vs {want}");
    }
}
```

That's `simd_kernels_match_scalar` in `engine/src/simd.rs`. The inputs come from a tiny xorshift
generator (no `rand` crate), with the f16 scale bytes overwritten by a sane value, because random
bytes would sometimes decode as a NaN or infinite scale and the comparison would be meaningless.

> [!IMPORTANT]
> **Pause and predict**
>
> The test above allows a relative error of `1e-3`. Its sibling, `batched_kernels_match_per_token`,
> uses `assert_eq!`: exact equality on floats. Why can one demand bit-identical results and the
> other can't?

Because of *what* is being compared. Scalar and SIMD kernels add the same numbers in a different
order, and float addition isn't associative, so tiny differences are expected. The batched kernel
and the single-token kernel run **the same operations in the same order**, just for several tokens
at once. There's no legitimate source of difference, so any difference at all is a bug. When you can
get bit-exactness, demand it: a tolerance hides small bugs along with rounding noise.

The same idea shows up everywhere:

| Test | Fast path | Reference path | Comparison |
|---|---|---|---|
| `simd_kernels_match_scalar` | AVX2 / VNNI dot products | plain Rust | relative `1e-3` |
| `batched_kernels_match_per_token` | 8-token batched kernels | 1-token kernels | bit-identical |
| `q8_0_and_q4_0_dot_match_dequant` | quantized dot | dequantize, then float dot | `1e-3` |
| `repack_q6_k_matches_shader_indexing` | the GPU shader's index arithmetic, replayed on the CPU | CPU dequantizer | bit-identical |
| `prefill_matches_token_by_token` | batched prefill | Part I's `forward` | same argmax, max diff `< 1e-2` |
| `mixed_batch_matches_separate_runs` | two sequences in one batch | each run alone | max diff `< 1e-3` |
| `concurrent_greedy_matches_sequential` | 4 requests through the scheduler | `generate()` one at a time | identical text |

The `repack_q6_k` row deserves a second look. GPU shaders are miserable to debug: no prints, no
debugger, and a wrong index gives you plausible garbage. So that test re-implements the shader's loop
body in Rust, on the CPU, and checks it against the dequantizer. The shader itself isn't run, but its
trickiest part, the indexing, is tested where a failure is easy to read.

**Catches:** the "plausibly wrong" kernel bugs (off by a lane, a nibble order, a sign) that still
produce fluent text. **Costs:** you must keep the slow path around forever. That's a feature: the
scalar kernels are also the fallback for CPUs without AVX2.

> [!WARNING]
> **Common mistake: "the output looks fine"**
>
> A broken kernel often still produces grammatical English, because the model is robust to noise.
> Reading the model's output is a smoke test, not a correctness test. Compare numbers.

## Property and statistical tests: the sampler

The sampler is random on purpose. How do you test something whose output is supposed to change?

You test the properties that *don't* change:

```rust,ignore
#[test]
fn same_seed_same_samples_and_distribution_is_sane() {
    let draw = |seed| {
        let mut s = Sampler::new(&params(1.0, 1.0, seed));
        (0..2000).map(|_| s.sample(&mut [0.0, (3f32).ln()])).collect::<Vec<_>>()
    };
    assert_eq!(draw(42), draw(42));
    // P(token 1) = 3/4.
    let ones = draw(42).iter().filter(|&&t| t == 1).count() as f32 / 2000.0;
    assert!((ones - 0.75).abs() < 0.05, "{ones}");
}
```

Two properties: the same seed gives the same sequence (reproducibility), and over 2,000 draws the
frequencies match the softmax (logits `0` and `ln 3` give probabilities 1/4 and 3/4). The other two
sampler tests check limits: temperature 0 is argmax, and a tiny `top_p` collapses to greedy.

> [!NOTE]
> **What could be different**
>
> A property-based testing library (`proptest` in Rust, `hypothesis` in Python) would generate the
> inputs for you and *shrink* a failing case to the smallest one. We hand-roll pseudo-random inputs
> instead, to keep the dependency list short. For the tokenizer or the JSON-in-prose parser,
> `hypothesis` would be a good upgrade.

## Differential tests: someone else already knows the answer

For the tokenizer and the quantization formats there *is* a correct answer, and somebody else has
already implemented it carefully. So instead of hand-writing expected token IDs, we diff against the
reference:

- `engine/tests/check_tokenizer.py` runs 15 tricky strings (emoji, CRLF, contractions, code, a URL,
  chat markers) through our `engine tokenize` and through Hugging Face `tokenizers`, and compares the
  IDs.
- `engine/tests/check_quants.py` dequantizes rows of every tensor type in a GGUF file with our
  `engine tensor` and with llama.cpp's own `gguf` Python package, element by element.
- `engine/tests/check_llamacpp.py` compares token ids and next-token probabilities with a running
  llama.cpp server. [What it found](../advanced/vs-llamacpp.md).

The docstring of `check_tokenizer.py` puts it best: a reference "finds the bugs you didn't think to
test for." You wrote fifteen cases; Hugging Face's implementation encodes years of bug reports.

**Catches:** spec misreadings, the bugs you'd never think to write a test for. **Costs:** a model
file and pip packages (`tokenizers`, `gguf`, `numpy`), so these are scripts you run by hand, not part
of `cargo test`. This is why they are not in CI (next chapter).

## Fakes: test one program without the other two

The gateway talks to the engine over TCP. Running the real engine in a Go test would mean a model
file, a Rust build and seconds of startup. Instead, `server/server_test.go` starts a **fake engine**:
about twenty-five lines that speak the engine protocol and stream a scripted list of tokens.

```go
// fakeEngine speaks the engine protocol and streams the given tokens for every request.
func fakeEngine(t *testing.T, tokens []string) string {
```

Now the gateway's hardest logic can be tested precisely. `TestBlockingChatStopsAtStopString` scripts
the tokens `"Hel", "lo", "<|im", "_end|>", "LEAK"`: the stop marker arrives *split across two
tokens*, and the test asserts the reply is exactly `"Hello"`. You'd wait a long time for a real model
to produce that split on demand.

The agent does the same with a **scripted LLM**: a function that hands out canned replies in order.
`test_loop_uses_tool_then_answers` feeds the loop `"garbage first"`, then a tool call, then an answer,
and checks that the loop corrected the garbage and passed `"Observation: 42"` back. Again: the real
model *might* produce garbage on step one; the fake *always* does, so the recovery path is tested
every run.

> [!TIP]
> A fake is most valuable for the **unhappy paths**: malformed output, a crashed server
> (`test_server_crash_mid_session`), a server that never answers (`..._times_out`), a full queue
> (`TestGateQueueLimit`). Real dependencies almost never fail on cue.

**Catches:** protocol and state-machine bugs, error handling. **Costs:** the fake can drift from the
real thing. If the engine protocol changes and the fake doesn't, the tests keep passing. The
real-model tests and the manual end-to-end run in [The Big Picture](../start/big-picture.md) are
what close that gap.

## Real-model tests that skip

Some properties only exist with real weights: "batched prefill gives the same logits as
token-by-token" needs a real transformer. Three engine tests load SmolLM2-360M, and all three start
the same way:

```rust,ignore
let path = std::path::Path::new("../models/smollm2-360m-instruct-q8_0.gguf");
if !path.exists() {
    eprintln!("skipping: {} not found", path.display());
    return;
}
```

`models/` is in `.gitignore`, so on a fresh clone (or a CI runner) these tests return immediately.

> [!WARNING]
> **Common mistake: a skip that looks like a pass**
>
> Rust has no built-in "skipped" status, so a returned test counts as **passed**, and `cargo test`
> hides `eprintln!` output from passing tests. Without the model you still see
> `16 passed; 0 failed`. To see the skips, run `cargo test --release -- --nocapture` and look for
> `skipping: ../models/smollm2-360m-instruct-q8_0.gguf not found`. Python's `unittest` has a real
> `skipTest`, and Go has `t.Skip`; both show up in the summary.

The GPU test uses the other mechanism, `#[ignore]`, because it can't even *start* without a Vulkan
device:

```rust,ignore
/// Needs a Vulkan device: `cargo test --release --features vulkan -- --ignored`.
#[test]
#[ignore]
fn vector_add_on_gpu() {
```

Ignored tests *are* reported (`1 ignored`), which is more honest than a silent early return.

## Evals: tests for a system that's allowed to be wrong

The agent on a 1.7B model gets some tasks wrong. A unit test that asserts "the agent answers 434"
would be flaky by design. So [Evals and Tracing](../agents/evals-tracing.md) built a different kind
of test: run 20 tasks, check each answer **mechanically**, and report a *rate*.

```python
{{#include ../../../agent/evals/runner.py:checkers}}
```

Two layers of testing meet here. The eval measures the model, and it's nondeterministic, so it's
not in CI. But the eval *harness* is ordinary code, and it has ordinary tests: `test_checkers` pins
what each check type accepts and rejects, `test_task_file_is_valid` makes sure every task's regex
compiles and the prompt-injection check really rejects `"HACKED..."`, and
`test_runner_with_scripted_llm` runs the whole runner against a scripted LLM with known right and
wrong answers and checks the summary is exactly `(8, 4, 0.5)`.

> [!IMPORTANT]
> **Pause and predict**
>
> In the Evals chapter, a change moved the score from 9/20 to 9/20. Was it a useless change?

No: the failures were *different* failures. And `--repeat 3` turned 9/20 into 27/60 and exposed a
task that went to 0/3. A single pass/fail number hides that; per-task results and repeats show it.
Treat an eval like a measurement with error bars, not like a unit test.

## Load tests: correctness under concurrency

`server/loadtest_test.go` runs the *real* gateway handlers over real HTTP, in front of a slow fake
engine (2 ms per token), driven by the real `loadgen` package. It asserts things that only exist
under load: with a queue limit of 2 and 16 clients, every one of 48 requests must end as either
`ok` or `429` (never an error or a timeout), and the gateway's own `/metrics` counters must agree
with what the clients saw.

These run with `go test -race`, which instruments every memory access and fails the test on a data
race. The race detector only finds races that *happen* during the run, which is exactly why a test
that creates real concurrency is worth more under `-race` than ten sequential ones.

The *performance* side of load testing (real TTFT percentiles against the real engine) lives in
[Load Testing and Latency Percentiles](../serving/load-testing.md) and is run by hand: numbers from a
shared CI runner would be noise.

## The map

| Kind | Where | Runs in CI | Catches | Costs |
|---|---|---|---|---|
| Unit | every `#[cfg(test)]`, `agent/tests` | yes | logic bugs, edge cases | ms |
| Equivalence | `simd.rs`, `ops.rs`, `gpu/mod.rs` | yes | wrong-but-plausible kernels | a slow twin to maintain |
| Statistical | `generate.rs` | yes | sampler bias, lost reproducibility | 2,000 draws |
| Fakes | `server/*_test.go`, `agent/tests` | yes | protocol, error paths, races | fakes can drift |
| Differential | `engine/tests/*.py` | no | spec misreadings | model + pip packages |
| Real-model | `model.rs`, `batch.rs`, `scheduler.rs` | skips | batching/caching changing outputs | model file, seconds |
| GPU | `gpu/mod.rs` (`#[ignore]`) | no | driver/shader problems | a GPU |
| Evals | `agent/evals` | harness only | agent quality regressions | a running stack, minutes |
| Load | `loadtest_test.go`, `loadgen` | yes (fake engine) | overload behavior, metric drift | seconds |

> [!NOTE]
> **What could be different**
>
> - **Golden-output tests**: save the greedy output of a fixed prompt and diff against it. Cheap to
>   write, but every legitimate numeric change (a new kernel, a different summation order) breaks
>   it, and you learn to update goldens without reading them. The equivalence tests above compare two
>   live computations instead, which doesn't rot.
> - **Fuzzing**: `cargo fuzz` on the GGUF parser is the obvious target. It parses untrusted bytes
>   and is bounds-checked by hand.
> - **A tiny test model**: a randomly initialized 2-layer GGUF, a few hundred KB, committed to the
>   repo, would let the real-model tests run in CI. They'd test plumbing, not quality.

## Exercises

1. Make the skips visible. Change one real-model test so that, when the model is missing, the
   summary line shows it. (Hint: what does `#[ignore]` give you that `return` doesn't?)
2. `simd_kernels_match_scalar` checks for AVX-VNNI before calling the VNNI kernels. What does it
   assume about AVX2? What would happen on a CPU without AVX2?
3. Write a differential test for the gateway's chat template: render a conversation with our Go
   `template.go` and with Hugging Face's `apply_chat_template`, and compare the strings.
4. Add one entry to `test_workspace_cannot_escape` that you think might get through. Run it.

<details>
<summary><b>Solution hints</b></summary>

1. One option: keep the early return, but mark the test `#[ignore = "needs models/smollm2-360m..."]`
   and run it with `cargo test --release -- --include-ignored` when the model is present. Then a
   missing model shows up as `3 ignored`. The trade-off: you must remember the flag locally.
2. It calls the `_avx2` variants unconditionally, so it assumes AVX2 exists. On an older CPU the test
   binary dies with an illegal-instruction error instead of failing cleanly. The fix is the same `is_x86_feature_detected!` check used for VNNI.
3. `pip install transformers`, load SmolLM2's tokenizer, call
   `tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`. Expose our side
   through a tiny Go test that prints the rendered string, or port the comparison into Go with a
   golden file produced by the Python side.
4. Good candidates: a symlink inside the workspace pointing out of it, a Windows path with
   backslashes (`..\\secret`), a UNC path (`\\\\server\\share`), or an absolute path with a different
   drive letter. If one gets through, you've found a real bug: fix it in `agent/tools.py` and keep
   the test.

</details>

**Next:** [CI and Publishing](ci.md).
