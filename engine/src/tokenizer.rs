//! Byte-level BPE tokenizer (the GPT-2 family: SmolLM2, Llama 3, Qwen, ...), loaded from GGUF metadata.
//!
//! Encoding has four stages:
//!   1. Split out special tokens ("<|im_start|>") so they become single ids, never BPE'd.
//!   2. Pre-tokenize: split text into "words" with GPT-2's regex rules (re-implemented by hand below).
//!   3. Map each UTF-8 byte to a printable unicode char (GPT-2's `bytes_to_unicode`), so every
//!      possible byte sequence has a spelling in the vocabulary and there is no "unknown" token.
//!   4. BPE: repeatedly merge the adjacent pair with the lowest merge rank until none applies.
//!
//! SentencePiece vocabularies (`tokenizer.ggml.model == "llama"`: Gemma, MiniCPM3, Llama 2) work
//! differently after step 1: see `sentencepiece`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::gguf::{Gguf, Result, Value};

pub struct Tokenizer {
    vocab: Vec<String>,
    ids: HashMap<String, u32>,
    /// (left id, right id) -> (rank, merged id). Lower rank = learned earlier = merged first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Control / user-defined tokens matched literally in the input text.
    special: Vec<(String, u32)>,
    is_control: Vec<bool>,
    is_special: Vec<bool>,
    /// SentencePiece only: a score per token (higher = merge earlier).
    scores: Option<Vec<f32>>,
    /// SentencePiece only: put a space before the text, and after every special token.
    space_prefix: bool,
    pub bos: Option<u32>,
    pub add_bos: bool,
    /// Tokens that end generation (EOS plus chat "end of turn" markers).
    pub eog: Vec<u32>,
    split_digits: bool,
    /// Llama 3 / Qwen2 pre-tokenizer: Some(max digits per number group: 3 for Llama 3, 1 for Qwen2).
    llama3_digits: Option<usize>,
    /// Llama 3's `ignore_merges`: a word that is itself a vocabulary entry is one token, no BPE.
    whole_word_first: bool,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
}

/// GPT-2's byte -> unicode table. Printable Latin-1 bytes map to themselves; the other 68
/// (control chars, space, ...) are shifted to U+0100 and up. So ' ' becomes 'Ġ' and '\n' becomes 'Ċ'.
// ANCHOR: byte_encoder
fn byte_encoder() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    map
}
// ANCHOR_END: byte_encoder

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("?");
        if model != "gpt2" && model != "llama" {
            return Err(format!("tokenizer model '{model}' not supported (only 'gpt2' and 'llama')").into());
        }
        let spm = model == "llama";
        let strs = |key: &str| -> Result<Vec<String>> {
            let arr = g.get(key).and_then(Value::as_arr).ok_or_else(|| format!("missing {key}"))?;
            Ok(arr.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect())
        };
        let vocab = strs("tokenizer.ggml.tokens")?;
        let ids: HashMap<String, u32> = vocab.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let scores = if spm {
            let arr = g.get("tokenizer.ggml.scores").and_then(Value::as_arr).ok_or("missing tokenizer.ggml.scores")?;
            if arr.len() != vocab.len() {
                return Err("tokenizer.ggml.scores has the wrong length".into());
            }
            Some(arr.iter().map(|v| v.as_f32().unwrap_or(f32::NEG_INFINITY)).collect())
        } else {
            None
        };
        let mut merges = HashMap::new();
        for (rank, m) in if spm { Vec::new() } else { strs("tokenizer.ggml.merges")? }.iter().enumerate() {
            let Some((a, b)) = m.split_once(' ') else { continue };
            if let (Some(&ia), Some(&ib), Some(&im)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                merges.insert((ia, ib), (rank as u32, im));
            }
        }

        // token_type: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_arr)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; vocab.len()]);
        let is_control: Vec<bool> = (0..vocab.len()).map(|i| types.get(i) == Some(&3)).collect();
        let mut special: Vec<(String, u32)> = vocab
            .iter()
            .enumerate()
            .filter(|&(i, t)| matches!(types.get(i), Some(3 | 4)) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        special.sort_by_key(|(s, _)| std::cmp::Reverse(s.len())); // longest match wins
        let mut is_special = is_control.clone();
        special.iter().for_each(|&(_, id)| is_special[id as usize] = true);

        let id_of = |key: &str| g.get(key).and_then(Value::as_u64).map(|v| v as u32);
        let eos = id_of("tokenizer.ggml.eos_token_id").ok_or("missing eos_token_id")?;
        let mut eog = vec![eos];
        if let Some(e) = id_of("tokenizer.ggml.eot_token_id") {
            eog.push(e);
        }
        // Chat models end a turn with these even when EOS is something else.
        for marker in ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "<end_of_turn>", "<end_of_utterance>"] {
            if let Some(&id) = ids.get(marker) {
                eog.push(id);
            }
        }

        let byte_enc = byte_encoder();
        let pre = g.get("tokenizer.ggml.pre").and_then(Value::as_str);
        Ok(Tokenizer {
            bos: id_of("tokenizer.ggml.bos_token_id"),
            // Llama 3 GGUFs often omit the key; llama.cpp and HF both prepend BOS for that family.
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(matches!(
                g.get("tokenizer.ggml.pre").and_then(Value::as_str),
                Some("llama-bpe" | "llama3" | "smaug-bpe")
            ) || spm),
            split_digits: pre == Some("smollm"),
            llama3_digits: match pre {
                Some("llama-bpe" | "llama3" | "smaug-bpe") => Some(3),
                Some("qwen2") => Some(1),
                _ => None,
            },
            whole_word_first: matches!(pre, Some("llama-bpe" | "llama3" | "smaug-bpe")),
            byte_dec: byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect(),
            byte_enc,
            vocab,
            ids,
            merges,
            special,
            is_control,
            is_special,
            scores,
            space_prefix: spm && g.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool).unwrap_or(true),
            eog,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Control or user-defined token (chat markers like <|im_end|>): never part of normal text.
    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize) == Some(&true)
    }

    /// The id of a control or user-defined token, by its exact text.
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special.iter().find(|(s, _)| s == text).map(|&(_, id)| id)
    }

    pub fn token_text(&self, id: u32) -> &str {
        self.vocab.get(id as usize).map(String::as_str).unwrap_or("")
    }

    // ANCHOR: encode
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos {
                if !self.special.iter().any(|(s, id)| *id == b && text.starts_with(s.as_str())) {
                    out.push(b);
                }
            }
        }
        // Gemma has over 6,000 special tokens: search for the few that occur at all, not for each every time.
        let present: Vec<&(String, u32)> = self.special.iter().filter(|(s, _)| text.contains(s.as_str())).collect();
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest special token in the remaining text (ties: the longest, thanks to the sort).
            let next = present
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|pos| (pos, *id, s.len())))
                .min_by_key(|&(pos, _, _)| pos);
            match next {
                Some((pos, id, len)) => {
                    self.encode_plain(&rest[..pos], &mut out);
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }
    // ANCHOR_END: encode

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.scores.is_some() {
            return self.sentencepiece(text, out);
        }
        let words = match self.llama3_digits {
            Some(d) => pretokenize_llama3(text, d),
            None => pretokenize(text, self.split_digits),
        };
        for word in words {
            let mapped: String = word.bytes().map(|b| self.byte_enc[b as usize]).collect();
            self.bpe(&mapped, out);
        }
    }

    /// Greedy BPE over token ids. O(n^2) per word, fine because words are short.
    /// (Faster: a priority queue over pairs + linked list of symbols, as in tiktoken/HF tokenizers.)
    // ANCHOR: bpe
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        if self.whole_word_first {
            if let Some(&id) = self.ids.get(word) {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<u32> =
            word.chars().filter_map(|c| self.ids.get(c.encode_utf8(&mut [0; 4]) as &str).copied()).collect();
        loop {
            let best = syms
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(rank, id)| (rank, i, id)))
                .min();
            let Some((_, i, id)) = best else { break };
            syms[i] = id;
            syms.remove(i + 1);
        }
        out.extend(syms);
    }
    // ANCHOR_END: bpe

    // ANCHOR: sentencepiece
    /// SentencePiece: no words and no byte alphabet. Spaces become '▁' and the whole text starts as single
    /// characters. Then, again and again, the neighbours whose combination has the best score merge. A
    /// heap keeps the candidates in order, so a long text takes n log n steps instead of n^2.
    fn sentencepiece(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let scores = self.scores.as_ref().expect("checked by encode_plain");
        let text = format!("{}{}", if self.space_prefix { "▁" } else { "" }, text.replace(' ', "▁"));
        // A linked list of pieces: piece i is text[start..end]; a merged-away piece has start == end.
        let mut piece: Vec<(usize, usize)> = text.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
        const NONE: usize = usize::MAX;
        let n = piece.len();
        let mut next: Vec<usize> = (1..n).chain([NONE]).collect();
        let mut prev: Vec<usize> = [NONE].into_iter().chain(0..n - 1).collect();

        let mut heap = BinaryHeap::new();
        let candidate = |piece: &[(usize, usize)], l: usize, r: usize| {
            let (start, end) = (piece[l].0, piece[r].1);
            let id = *self.ids.get(&text[start..end])?;
            Some(Merge { score: scores[id as usize], left: l, right: r, len: end - start })
        };
        heap.extend((1..n).filter_map(|r| candidate(&piece, r - 1, r)));
        while let Some(m) = heap.pop() {
            let (l, r) = (piece[m.left], piece[m.right]);
            if l.0 == l.1 || r.0 == r.1 || r.1 - l.0 != m.len {
                continue; // one side has merged with something else since
            }
            piece[m.left].1 = r.1;
            piece[m.right].0 = r.1;
            next[m.left] = next[m.right];
            if next[m.left] != NONE {
                prev[next[m.left]] = m.left;
                heap.extend(candidate(&piece, m.left, next[m.left]));
            }
            if prev[m.left] != NONE {
                heap.extend(candidate(&piece, prev[m.left], m.left));
            }
        }
        let mut i = 0;
        while i != NONE {
            let s = &text[piece[i].0..piece[i].1];
            match self.ids.get(s) {
                Some(&id) => out.push(id),
                // Not in the vocabulary (a rare character): one token per byte, spelled "<0xE2>".
                None => out.extend(s.bytes().filter_map(|b| self.ids.get(&format!("<0x{b:02X}>")))),
            }
            i = next[i];
        }
    }
    // ANCHOR_END: sentencepiece

    /// Raw bytes of one token. Bytes, not a String: a multi-byte character (emoji, Hindi) is often
    /// split across tokens, so a single token's bytes may not be valid UTF-8 on their own.
    // ANCHOR: decode_bytes
    pub fn decode_bytes(&self, id: u32) -> Vec<u8> {
        let text = self.token_text(id);
        if self.is_control.get(id as usize) == Some(&true) {
            return text.as_bytes().to_vec();
        }
        if self.scores.is_some() {
            let byte = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')).filter(|t| t.len() == 2);
            return match byte.and_then(|t| u8::from_str_radix(t, 16).ok()) {
                Some(b) => vec![b],
                None => text.replace('▁', " ").into_bytes(),
            };
        }
        let mut out = Vec::with_capacity(text.len());
        for c in text.chars() {
            match self.byte_dec.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
        out
    }
    // ANCHOR_END: decode_bytes
}

/// Two neighbouring pieces that could become one token. Best score first; ties: leftmost first.
struct Merge {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}
impl Ord for Merge {
    fn cmp(&self, o: &Merge) -> Ordering {
        self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
    }
}
impl PartialOrd for Merge {
    fn partial_cmp(&self, o: &Merge) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for Merge {
    fn eq(&self, o: &Merge) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Merge {}

/// Turns a stream of token bytes into valid UTF-8 text chunks, holding back incomplete characters.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

// ANCHOR: utf8_stream
impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                    match e.error_len() {
                        None => {
                            // Incomplete character at the end: keep it for the next token.
                            self.pending.drain(..valid);
                            return out;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }
}
// ANCHOR_END: utf8_stream

/// GPT-2's pre-tokenizer, written as a scanner instead of a regex. The original regex is
///   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
/// Rust's `regex` crate has no lookahead (`(?!\S)`), which is one reason to hand-write it.
/// `split_digits` (SmolLM2) first isolates every digit, as HF's `Digits(individual_digits=true)` does.
// ANCHOR: pretokenize
pub fn pretokenize(text: &str, split_digits: bool) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs.get(i).map(|&(_, c)| c);
    let byte = |i: usize| cs.get(i).map_or(text.len(), |&(b, _)| b);
    // shortcut: is_alphabetic() is Unicode "Alphabetic" (letters + some combining marks), not exactly
    // \p{L}; Indic vowel signs split differently than HF. Upgrade with a \p{L} table if you need exact ids.
    let letter = |c: char| c.is_alphabetic();
    let number = |c: char| c.is_numeric();
    let other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = cs[i].1;
        let sp = (c == ' ') as usize; // the optional leading space in " ?X+"
        if c == '\'' {
            let rest = &text[byte(i + 1)..];
            if let Some(s) = ["re", "ve", "ll", "s", "t", "m", "d"].iter().find(|s| rest.starts_with(**s)) {
                i += 1 + s.len();
                out.push(&text[byte(start)..byte(i)]);
                continue;
            }
        }
        if at(i + sp).is_some_and(letter) {
            i += sp;
            while at(i).is_some_and(letter) {
                i += 1;
            }
        } else if split_digits && number(c) {
            i += 1;
        } else if !split_digits && at(i + sp).is_some_and(number) {
            i += sp;
            while at(i).is_some_and(number) {
                i += 1;
            }
        } else if at(i + sp).is_some_and(other) {
            i += sp;
            while at(i).is_some_and(other) {
                i += 1;
            }
        } else {
            // Whitespace run. `\s+(?!\S)`: if more text follows, leave the last whitespace char so it
            // can attach to the next word (" world"). With split_digits, a digit ends the segment.
            while at(i).is_some_and(char::is_whitespace) {
                i += 1;
            }
            let followed_by_text = i < n && !(split_digits && number(cs[i].1));
            if followed_by_text && i - start > 1 {
                i -= 1;
            }
        }
        out.push(&text[byte(start)..byte(i)]);
    }
    out
}
// ANCHOR_END: pretokenize

// ANCHOR: pretokenize_llama3
/// Llama 3's and Qwen2's pre-tokenizer, as a scanner. The regex (Qwen2 has \p{N} instead of \p{N}{1,3}):
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// Differences from GPT-2's: contractions are case-insensitive, ANY single non-letter, non-digit,
/// non-newline character (not just a space) can lead a word ("(hello" is one piece), numbers come in
/// groups of at most `max_digits`, and runs of whitespace ending in a newline stay together.
pub fn pretokenize_llama3(text: &str, max_digits: usize) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs.get(i).map(|&(_, c)| c);
    let byte = |i: usize| cs.get(i).map_or(text.len(), |&(b, _)| b);
    let letter = |c: char| c.is_alphabetic();
    let number = |c: char| c.is_numeric();
    let newline = |c: char| c == '\r' || c == '\n';
    let other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = cs[i].1;
        if c == '\'' {
            let rest = text[byte(i + 1)..].to_ascii_lowercase();
            if let Some(s) = ["re", "ve", "ll", "s", "t", "m", "d"].iter().find(|s| rest.starts_with(**s)) {
                i += 1 + s.len();
                out.push(&text[byte(start)..byte(i)]);
                continue;
            }
        }
        let lead = !newline(c) && !letter(c) && !number(c); // the optional [^\r\n\p{L}\p{N}]
        if letter(c) || (lead && at(i + 1).is_some_and(letter)) {
            i += 1;
            while at(i).is_some_and(letter) {
                i += 1;
            }
        } else if number(c) {
            while i - start < max_digits && at(i).is_some_and(number) {
                i += 1;
            }
        } else if other(c) || (c == ' ' && at(i + 1).is_some_and(other)) {
            i += (c == ' ') as usize;
            while at(i).is_some_and(other) {
                i += 1;
            }
            while at(i).is_some_and(newline) {
                i += 1;
            }
        } else {
            // Whitespace. \s*[\r\n]+ : if the run contains a newline, it ends after the last newline.
            let mut j = i;
            while at(j).is_some_and(char::is_whitespace) {
                j += 1;
            }
            if let Some(k) = (i..j).rev().find(|&k| newline(cs[k].1)) {
                i = k + 1;
            } else {
                // \s+(?!\S) then \s+, exactly as in GPT-2's rules.
                i = if j < n && j - i > 1 { j - 1 } else { j };
            }
        }
        out.push(&text[byte(start)..byte(i)]);
    }
    out
}
// ANCHOR_END: pretokenize_llama3

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_llama3_rules() {
        assert_eq!(pretokenize_llama3("Hello world", 3), ["Hello", " world"]);
        assert_eq!(pretokenize_llama3("(hello) I'M", 3), ["(hello", ")", " I", "'M"]);
        assert_eq!(pretokenize_llama3("year 20245", 3), ["year", " ", "202", "45"]);
        assert_eq!(pretokenize_llama3("year 20245", 1), ["year", " ", "2", "0", "2", "4", "5"]);
        assert_eq!(pretokenize_llama3("a  \n\n  b", 3), ["a", "  \n\n", " ", " b"]);
        assert_eq!(pretokenize_llama3("x!!\n\ny", 3), ["x", "!!\n\n", "y"]);
    }

    #[test]
    fn pretokenize_gpt2_rules() {
        assert_eq!(pretokenize("Hello world", false), ["Hello", " world"]);
        assert_eq!(pretokenize("I'm  fine!!", false), ["I", "'m", " ", " fine", "!!"]);
        assert_eq!(pretokenize("a\n\nb", false), ["a", "\n", "\n", "b"]);
        assert_eq!(pretokenize("x   ", false), ["x", "   "]);
        assert_eq!(pretokenize("year 2024", false), ["year", " 2024"]);
        assert_eq!(pretokenize("year 2024", true), ["year", " ", "2", "0", "2", "4"]);
    }

    #[test]
    fn byte_encoder_is_a_bijection() {
        let enc = byte_encoder();
        let unique: std::collections::HashSet<char> = enc.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(enc[b' ' as usize], 'Ġ');
        assert_eq!(enc[b'\n' as usize], 'Ċ');
        assert_eq!(enc[b'a' as usize], 'a');
    }

    #[test]
    fn utf8_stream_holds_partial_chars() {
        let mut s = Utf8Stream::default();
        let snake = "🐍".as_bytes(); // 4 bytes
        assert_eq!(s.push(&snake[..2]), "");
        assert_eq!(s.push(&snake[2..]), "🐍");
        assert_eq!(s.push(&[0xff, b'a']), "\u{FFFD}a");
    }

    /// A made-up SentencePiece vocabulary, small enough to merge by hand.
    #[test]
    fn sentencepiece_merges_by_score() {
        let vocab = ["<0xC3>", "<0xA9>", "\u{2581}", "a", "b", "c", "ab", "bc", "\u{2581}a", "abc"].map(String::from).to_vec();
        let scores = vec![0.0, 0.0, -9.0, -9.0, -9.0, -9.0, -2.0, -1.0, -3.0, -4.0];
        let byte_enc = byte_encoder();
        let t = Tokenizer {
            ids: vocab.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect(),
            is_control: vec![false; vocab.len()],
            is_special: vec![false; vocab.len()],
            vocab,
            merges: HashMap::new(),
            special: Vec::new(),
            scores: Some(scores),
            space_prefix: false,
            bos: None,
            add_bos: false,
            eog: Vec::new(),
            split_digits: false,
            llama3_digits: None,
            whole_word_first: false,
            byte_dec: HashMap::new(),
            byte_enc,
        };
        assert_eq!(t.encode("abc"), [9]); // "bc" (-1) wins over "ab" (-2), then "a" + "bc" = "abc"
        assert_eq!(t.encode("ab a"), [6, 8]); // "ab", then " a" as one token
        assert_eq!(t.encode("\u{e9}b"), [0, 1, 4]); // unknown character: its two UTF-8 bytes
        assert!(t.encode("").is_empty());
        let bytes: Vec<u8> = [6, 8, 0, 1].iter().flat_map(|&i| t.decode_bytes(i)).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), "ab a\u{e9}");
    }
}
