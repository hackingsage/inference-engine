# Tokenization: text → ids → text

Models don't see characters; they see integers from a fixed vocabulary (49152 for SmolLM2).

## Why byte-level BPE

- **Characters** as tokens: sequences get long (attention is O(n²)), and there are ~150k Unicode characters.
- **Words** as tokens: infinite vocabulary, and typos become unknown tokens.
- **BPE (Byte Pair Encoding)**: start from bytes; repeatedly merge the most frequent adjacent pair in the
  training corpus into a new token. Common words become 1 token, rare words several, and *any* byte
  sequence is representable because the 256 bytes are in the vocabulary. No unknown token, ever.

## The pipeline in `tokenizer.rs`

1. **Special tokens first.** `<|im_start|>` must become id 1, not `<`, `|`, `im`, ... So we split the
   text on special-token strings before anything else. Security consequence: if user text can contain
   them, users can forge chat turns. That's why the gateway rejects them (`template.go`).
2. **Pre-tokenize** with GPT-2's regex: split into words, numbers, punctuation and whitespace, so merges
   never cross word boundaries. A leading space sticks to the word (`" world"`), which is why
   `"Hello world"` → `Hello`, `Ġworld`. SmolLM2 additionally splits every digit (`2024` → `2 0 2 4`),
   which helps arithmetic.
3. **Byte → unicode mapping.** BPE vocabularies are stored as strings, but control bytes and spaces
   are awkward in strings. GPT-2 maps each byte to a visible character (`' '` → `Ġ`, `'\n'` → `Ċ`).
4. **BPE merges.** Merge ranks come from `tokenizer.ggml.merges`; lower rank = learned earlier = applied
   first. Greedy: repeatedly merge the lowest-ranked adjacent pair.

## Decoding and the UTF-8 trap

One token's bytes may be *half* a character (an emoji is 4 bytes and may span 2 tokens). Printing each
token as a string would produce garbage. `Utf8Stream` buffers incomplete sequences until they're
whole. The Go `stopFilter` has the same concern (`utf8.RuneStart`).

## Verification

`engine/tests/check_tokenizer.py` diffs our ids against Hugging Face's Rust `tokenizers` library.
**Differential testing** is the right tool whenever a trusted reference exists.

## Known gaps (exercises)

- `is_alphabetic()` ≠ `\p{L}`: Indic combining marks split differently. Fix: generate a `\p{L}` table.
- SentencePiece (`tokenizer.ggml.model = "llama"`, used by Llama 2/TinyLlama): score-based merges, `▁` for space.
- Llama 3's pre-tokenizer: case-insensitive contractions, numbers in groups of 1-3.

## What could be different

`tiktoken` (OpenAI) uses a fast rank-based merge with a single regex pass. HF `tokenizers` uses a
priority queue. SentencePiece can also do *unigram* tokenization (a probabilistic model rather than merges).
