# Glossary

Terms in the order you'll usually meet them. The chapter where each is explained is in brackets.

| Term | Meaning |
|---|---|
| **Token** | A chunk of text (often part of a word) with an integer id. Models read and write tokens, not characters. [Tokenization] |
| **Vocabulary** | The fixed list of all tokens a model knows: 49,152 for SmolLM2. [Tokenization] |
| **BPE** | Byte-Pair Encoding: builds a vocabulary by repeatedly merging the most frequent adjacent pair. [Tokenization] |
| **Special token** | A control token like `<\|im_start\|>` marking structure rather than text. [Tokenization] |
| **GGUF** | llama.cpp's single-file model format: metadata, tensor table, tensor data. [GGUF] |
| **mmap** | Mapping a file into memory so the OS loads pages on demand. [GGUF] |
| **Little-endian** | Byte order with the least significant byte first. [GGUF] |
| **Tensor** | An n-dimensional array of numbers. Here, always a flat slice plus a shape. [Kernels] |
| **Weights / parameters** | The numbers learned during training. [Kernels] |
| **f16 / bf16** | 16-bit float formats. f16 favours precision, bf16 favours range. [Kernels] |
| **Quantization** | Storing weights in fewer bits (e.g. 8-bit ints plus scales). [Kernels] |
| **Q8_0 / Q4_0** | Block quantization formats: 32 weights share one f16 scale. [Kernels] |
| **Dot product** | Σ aᵢ·bᵢ. The core operation of matrix multiplication. [Kernels] |
| **Mat-vec** | Matrix × vector: what decoding one token mostly consists of. [Kernels] |
| **Arithmetic intensity** | FLOPs per byte of memory traffic. Low intensity means memory-bound. [Kernels] |
| **Memory-bound / compute-bound** | Limited by memory bandwidth vs. by arithmetic throughput. [Kernels] |
| **SIMD** | Single Instruction, Multiple Data: one instruction operating on a vector of values (e.g. AVX2). [Kernels, Part II] |
| **FMA** | Fused multiply-add: `a*b + c` in one instruction with one rounding. [Kernels] |
| **Embedding** | The vector representing a token: one row of the embedding table. [Transformer] |
| **Residual stream** | The vector `x` that every layer reads and adds to. [Transformer] |
| **RMSNorm** | Rescales a vector to unit root-mean-square, times learned weights. [Kernels, Transformer] |
| **Attention** | Each token mixes in information from earlier tokens, weighted by query·key relevance. [Transformer] |
| **Query / key / value** | What a token looks for / what it offers for matching / what it hands over. [Transformer] |
| **Head** | One independent attention computation on a slice of the vector. [Transformer] |
| **GQA** | Grouped-query attention: several query heads share one key/value head. [Transformer] |
| **RoPE** | Rotary position embedding: encode position by rotating q and k. [Transformer] |
| **Causal mask** | Prevents attending to future tokens. Implicit in token-by-token decoding. [Transformer] |
| **FFN / SwiGLU** | The per-token feed-forward network with a gated SiLU activation. [Transformer] |
| **Logits** | Raw scores for every vocabulary token, before softmax. [Transformer, Sampling] |
| **Mixture of experts (MoE)** | Many small FFNs per layer; a router picks a few for each token. [Mixture of Experts] |
| **Sliding-window attention** | A layer sees only the most recent positions. [Attention That Scales] |
| **MLA** | Multi-head latent attention: cache one short vector per token instead of every head's K and V. [Attention That Scales] |
| **Vision encoder** | A transformer that turns a picture into vectors the language model can read. [Teaching It to See] |
| **Tied embeddings** | Reusing the input embedding table as the output matrix. [Transformer] |
| **Softmax** | Turns scores into probabilities: exp, then normalize. [Kernels] |
| **Greedy decoding** | Always pick the highest-scoring token (temperature 0). [Sampling] |
| **Temperature** | Divides logits before softmax: low = focused, high = random. [Sampling] |
| **Top-p (nucleus)** | Sample only from the smallest set of tokens covering probability p. [Sampling] |
| **Prefill** | Processing the prompt tokens. Determines time to first token. [Generation] |
| **Decode** | Generating new tokens one at a time. Determines tokens per second. [Generation] |
| **KV cache** | Stored keys and values of past tokens, so each step only computes the new token. [Generation] |
| **Prefix caching** | Reusing cached K/V for the part of a prompt seen before. [Generation] |
| **TTFT** | Time to first token. [Generation] |
| **EOS / EOG** | End of sequence / end of generation: tokens that tell us to stop. [Generation] |
| **Context length** | The maximum number of tokens (prompt + output) the cache can hold. [Generation] |
