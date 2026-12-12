# Reading List

Primary sources first: papers, official docs and real source code. Blog posts are great for
intuition, but when they disagree with the source, the source wins.

## Transformers and Llama

- Vaswani et al., 2017, *Attention Is All You Need*: the original Transformer.
- Zhang & Sennrich, 2019, *Root Mean Square Layer Normalization*: RMSNorm.
- Su et al., 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding*: RoPE.
- Shazeer, 2020, *GLU Variants Improve Transformer*: SwiGLU.
- Ainslie et al., 2023, *GQA: Training Generalized Multi-Query Transformer Models*.
- Touvron et al., 2023, *LLaMA* and *Llama 2*: the architecture we implement.
- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (video), and the
  [`llama2.c`](https://github.com/karpathy/llama2.c) repository: the closest cousin of our engine.

## Tokenization

- Sennrich et al., 2016, *Neural Machine Translation of Rare Words with Subword Units*: BPE for NLP.
- Radford et al., 2019, *Language Models are Unsupervised Multitask Learners*: GPT-2, byte-level BPE.
- Kudo & Richardson, 2018, *SentencePiece*.
- Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers) and OpenAI
  [`tiktoken`](https://github.com/openai/tiktoken) source code.

## Formats and quantization

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
- llama.cpp `ggml/src/ggml-quants.c`: every quantization format, dequantization and dot product.
- Dettmers et al., 2022, *LLM.int8()*; Frantar et al., 2022, *GPTQ*; Lin et al., 2023, *AWQ*.

## Performance

- Bryant & O'Hallaron, *Computer Systems: A Programmer's Perspective*, chapters 5-6 (optimizing
  programs, the memory hierarchy).
- Ulrich Drepper, *What Every Programmer Should Know About Memory*.
- Williams, Waterman & Patterson, 2009, *Roofline: An Insightful Visual Performance Model*.
- The [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/).

## Serving

- Kwon et al., 2023, *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*: vLLM.
- Yu et al., 2022, *Orca: A Distributed Serving System for Transformer-Based Generative Models*:
  continuous batching.
- Leviathan et al., 2023, *Fast Inference from Transformers via Speculative Decoding*.

## Go

- Donovan & Kernighan, *The Go Programming Language*.
- The Go blog: *Go Concurrency Patterns: Context* and *Go Concurrency Patterns: Pipelines and cancellation*.

## Agents

- Yao et al., 2022, *ReAct: Synergizing Reasoning and Acting in Language Models*.
- Anthropic, *Building effective agents*.
- OWASP, *Top 10 for LLM Applications* (prompt injection).
- The [Model Context Protocol specification](https://modelcontextprotocol.io).

## GPUs and Vulkan

- Kirk & Hwu, *Programming Massively Parallel Processors*.
- [vulkan-tutorial.com](https://vulkan-tutorial.com) (and its compute-shader chapter).
- The Vulkan specification, chapter on synchronization.
- llama.cpp `ggml/src/ggml-vulkan/`: a production Vulkan inference backend.
