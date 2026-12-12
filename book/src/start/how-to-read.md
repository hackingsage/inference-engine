# How to Read This Book

Imagine I'm sitting next to you with the code open on a shared screen. That's the tone of the
whole book. I'll show you something, ask you what you think happens next, *then* explain. Those
pauses are deliberate. Please actually stop and think when you see one: the moment of predicting
(and sometimes being wrong) is where most of the learning happens.

## The boxes you'll see

> [!IMPORTANT]
> **Pause and predict**
>
> A question for *you*, before I give the answer. Try to answer out loud or on paper. The answer
> usually follows in the next paragraph.

> [!TIP]
> A practical shortcut or habit worth stealing.

> [!WARNING]
> **Common mistake**
>
> Something that bites almost everyone the first time. I've made most of these mistakes myself.

> [!NOTE]
> **What could be different**
>
> Every design decision has alternatives. These boxes say what else we could have done and why we
> didn't. In interviews and design reviews, this is the part people actually care about.

> [!TIP]
> **Try it**
>
> A command to run *right now*. Reading about a KV cache is good; watching your cache hit rate
> change is better.

Each chapter ends with **exercises**. Their solutions are folded away like this:

<details>
<summary><b>Solution (click to expand)</b></summary>

Try the exercise for at least 15 minutes before opening these. Struggling a bit is
the point: it's what makes the answer stick when you read it.

</details>

## The order of the book

The parts build on each other:

1. **Getting started**: set up your machine and see the whole system run once.
2. **Part I, the engine**: the core. A slow but *correct* transformer, built from the file format up.
3. **Part II, making it fast**: profile, then optimize. We make the engine several times faster.
4. **Part III, serving**: from one user to many: the gateway, batching, paging, load tests.
5. **Part IV, agents**: make a small model do useful work reliably.
6. **Part V, the GPU**: Vulkan, from "what is a queue" to the whole forward pass on the GPU.
7. **Part VI, shipping**: testing, CI, and what to learn next.

If you only have time for one part, do Part I. Everything else is built on top of it.

## How to work through a chapter

1. Read the chapter with the source file open in your editor next to it.
2. Run every "Try it" box.
3. Do the exercises. At least the first two.
4. Write three sentences in your own words: what you learned, and one thing you're still unsure about.

> [!TIP]
> **Break things on purpose**
>
> The fastest way to understand why a line exists is to delete it and see what happens. The repository
> is under git, so `git checkout -- .` undoes anything. Comment out the RoPE call and watch the model
> lose its sense of word order. Remove the `- max` in softmax and watch numbers turn into `NaN`.

## Conventions

- Shell commands are written for **PowerShell on Windows**. Linux and macOS readers: swap `\` for `/`
  and `.exe` for nothing. Where it matters, I'll say so.
- "The model" means SmolLM2-360M-Instruct unless I say otherwise: a small, open model from Hugging
  Face that's ideal for learning.
- Numbers like "16 tok/s" are measurements from the author's laptop, not promises.
