# Teaching It to See

> **Source:** `engine/src/vision.rs`, `server/image.go` · **You'll learn:** how a picture becomes something a
> language model can read, why that needs so few changes, and what to watch for when strangers send you files.

A language model never sees text. It sees vectors: one per token, looked up in a table. So here's the trick
behind every model that can look at pictures: **if something else produces vectors of the same kind, the model
will read those too.**

That something is a second, smaller model, the **vision encoder**. It comes in its own file (llama.cpp calls
it `mmproj`). We use SmolVLM-500M, whose language half is SmolLM2 360M: the very model this book started with.

```mermaid
flowchart LR
    P[512 x 512 pixels] --> C[1024 patches]
    C --> V[12 transformer layers]
    V --> M[64 vectors]
    M --> L[language model]
    T[your question's tokens] --> L
```

## From pixels to vectors

```rust,ignore
{{#include ../../../engine/src/vision.rs:encode_image}}
```

1. **Patches.** The picture is cut into 16 × 16 squares. Each becomes one vector: this is the picture's version
   of tokenization. A learned vector for its place in the picture is added, since nothing else says where it was.
2. **Transformer layers.** You know these. One difference: there's no "earlier" and "later" in a picture, so every
   patch looks at every other patch. No causal mask and no KV cache.
3. **Merging.** 1024 vectors would be a very long prompt. Groups of 4 × 4 neighbours are joined into one long
   vector, and a matrix turns each into a vector of the language model's size. That leaves 64.

> [!IMPORTANT]
> **Pause and predict**
>
> In step 2 every patch attends to all 1024. How many dot products is that per layer, with 12 heads? And what
> happens if you double the picture's width and height?

1024 × 1024 × 12, about 12.6 million. Doubling both sides gives 4 times the patches and *16* times the dot
products. That's why models cut large pictures into tiles instead of feeding them in whole.

## Putting a picture in a sentence

The prompt contains a marker, `<image>`, and the engine swaps it for 64 positions:

```rust,ignore
{{#include ../../../engine/src/vision.rs:splice}}
```

The only change in the forward pass is at the very start: these positions take the picture's vectors instead of
looking a token up in the table. After that, nobody can tell the difference.

> [!WARNING]
> **Common mistake: giving every picture the same token id**
>
> Our [prefix cache](../serving/paged-kv.md) recognizes a prompt by its token ids. If every picture used the id
> of `<image>`, then "what is this?" about a cat would find the cache entry of "what is this?" about someone
> else's passport. So each position gets an id made from a hash of the pixels. The same picture is recognized
> and reused, and a different one never matches.

## Checking it

"It said *circle*" proves little. llama.cpp has a debugging tool that runs only the encoder on a known pattern
and prints the numbers. Our test draws the same pattern, a colour wheel, and compares:

```rust,ignore
{{#include ../../../engine/src/vision.rs:vision_test}}
```

Why a colour wheel? It's different in every direction. On a white square, swapping x and y, or red and blue,
changes nothing, and the bug would survive the test.

The largest difference is 0.32 on values up to 12, because we round the weights to int8 and the reference
uses 16-bit floats.

## From the browser to the engine

The gateway accepts pictures the way OpenAI's API does: as a part of the message's content, in a `data:` URL.

```go
{{#include ../../../server/image.go:content_parts}}
```

Decoding is Go's job. Its standard library reads PNG, JPEG and GIF, so the Rust engine only ever gets raw
pixels of one fixed size, and needs no image library at all.

```go
{{#include ../../../server/image.go:decode_image}}
```

A picture is a file from a stranger, so two attacks are ruled out here:

- **Decompression bombs.** A few kilobytes of PNG can claim to be 100,000 × 100,000 pixels. We read the size from
  the header and refuse before unpacking anything.
- **Fetching addresses.** OpenAI's API also takes `https://` URLs. Ours doesn't. A server that fetches any address
  a client names can be pointed at things only the server can reach, such as a cloud provider's secret
  settings page. That attack is called SSRF.

In the chat page you can attach, paste or drop a picture. The button only appears if the model can see.

> [!TIP]
> **Try it**
>
> ```powershell
> .\engine\target\release\engine serve --model models\SmolVLM-500M-Instruct-Q8_0.gguf --mmproj models\mmproj-SmolVLM-500M-Instruct-f16.gguf
> ```
>
> And in `server/`: `go run . -template smolvlm`. Then open <http://127.0.0.1:8080/>.

## Results

Reading a picture takes about **1.25 s** on the author's laptop. A follow-up question about the same picture
skips that: the encoder's output is kept for the last 16 pictures, and the prefix cache keeps the rest.

Keep your expectations modest. This is a 500M model. It names simple shapes, colours and scenes. It called our
own chat page "a chat window with a question about the use of a computer", which is fair. Asked for shapes *and*
colours, it sometimes answers only with colours.

## A bigger model, with awkward sizes

SmolVLM2 2.2B works the same way, but its sizes broke two assumptions in our code:

- Its pictures are 384 pixels wide and its patches 14. That's 27.4 patches, so 27 are used and the last 6 pixels are
  ignored. Our check divided *pixels* and refused the model. It should have divided patches.
- One of its layers is 4304 numbers wide, and Q8_0 packs 32 numbers per block. `widen` fills each row up to 4320 with
  zeros, in the weights and in the input. Zero times zero adds nothing, so the result is the same.

The colour wheel test covers this model too: the largest difference from llama.cpp is 0.09, on values up to 5.6.

It's a lot better. Shown our chat page, it answered "The app on this screen is Local Chat, and the user can write a
message to start a new chat". It read the name off a screenshot squeezed to 384 pixels.

### Sharing the work with the GPU

With `--gpu 1`, the [GPU reads prompts](gpu-batched.md#putting-it-in-the-server), but it gets token ids and has no way to
receive a picture. So the prompt is split: the GPU reads the text before the picture, the CPU reads the picture's
positions, and the GPU goes on with the text behind it.

> [!IMPORTANT]
> **Pause and predict**
>
> Before the GPU can continue behind the picture, what does it need that it doesn't have?

The picture's keys and values, which the CPU computed. The GPU's side already copies in whatever it's missing, for prompts
whose beginning was cached on the CPU. So this case came for free. The test `gpu_carries_on_after_a_picture` checks it.

Time to the first word, median of three runs each. The laptop was *not* idle: a browser and another program were using two
to four of its cores.

| | CPU only | `--gpu 1` |
|---|---|---|
| A picture and a short question | 6.2 s | 6.3 s |
| A picture and a 350-token text | 12.1 s | **6.9 s** |
| Another question about the same picture | 0.4 s | 0.4 s |

The GPU helps with the text, not with the picture. Reading that is still the CPU's job, and it's slow: 2.7 s on a cool, quiet
laptop, and 4 to 7 s on a hot, busy one.

> [!WARNING]
> **Common mistake: timing on a cool machine and promising that number**
>
> I first measured this encoder at 2.6 s, and the full program then took almost twice as long. Nothing was wrong with
> either number. A laptop slows down when it's hot, and a program that watches a game will never run on an idle machine.
> Measure under the conditions you'll really have.

> [!NOTE]
> **What could be different**
>
> - **Tiles.** The original also cuts a large picture into up to 16 zoomed-in tiles, so it can read small text.
>   Each one is another run of the encoder: up to 20 seconds per picture here. We use only the overall view.
> - **The encoder on the GPU.** It's all big matrix products, exactly what a GPU is good at. In the same busy conditions,
>   llama.cpp needed about 3.1 s per picture for the 2.2B model on the CPU and **0.7 to 1.1 s** on this laptop's GPU. It's the
>   best improvement left in this chapter.
> - **Other encoders.** Gemma 3's larger models average neighbouring patches instead of joining them. Qwen2.5-VL
>   takes pictures in any shape.

## Exercises

1. Break something on purpose: swap x and y in the patch loop. Does the model still recognize a red circle? Does
   the test notice?
2. Time the encoder's steps. Which is slowest: attention, or the matrix products?
3. Add tiles: send the overall view plus a 2 × 2 grid, with the `<row_1_col_1>` markers the model was trained on.

<details>
<summary><b>Solution hints</b></summary>

1. A centred circle looks the same with x and y swapped, so the model won't notice. That's the argument for the
   colour wheel.
2. Put an `Instant` around `attention` and around the two `Linear` calls, summed over the layers.
3. In the original format each tile is `<fake_token_around_image><row_R_col_C>` followed by its 64 positions, each
   row of tiles ends with a newline, and the overall view comes last.

</details>
