//! Constrained decoding: a byte-level JSON recognizer and a logit mask built from it.
//!
//! At every step, before sampling, we ask for each of the ~49k tokens: "if the model emitted this
//! token next, would the output still be the start of a valid JSON object?" Tokens that would break it
//! get a logit of -inf, so the sampler can never pick them. The model can't produce invalid JSON, not
//! because it learned not to, but because we never let it. That's the idea behind llama.cpp
//! grammars, Outlines, and OpenAI's JSON mode.
//!
//! The recognizer is a pushdown automaton (a state machine plus a stack for nested {} and []), kept
//! tiny and `Copy` because the mask clones it ~49k times per step.

use rayon::prelude::*;

use crate::tokenizer::Tokenizer;

const MAX_DEPTH: u8 = 32;
/// Whitespace runs longer than this are refused: without a cap, a small model can loop on "\n\n\n…"
/// forever while staying perfectly valid JSON.
const MAX_WS: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Nothing yet: the document must start with `{`.
    Start,
    /// Expecting any value (after `:`, or `,` inside an array).
    Value,
    /// Just after `[`: a value or `]`.
    ArrayFirst,
    /// Just after `{`: a key string or `}`.
    ObjectFirst,
    /// After `,` inside an object: a key string.
    Key,
    /// Inside a string. `key` says what follows the closing quote (`:` or the next item).
    Str { key: bool, esc: Esc },
    /// After a key: `:`.
    Colon,
    /// After a value inside a container: `,` or the closing bracket.
    AfterValue,
    Num(Num),
    /// Partway through `true`, `false` or `null`.
    Lit { word: &'static [u8], i: u8 },
    /// The top-level object is closed. Only end-of-generation may follow.
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Esc {
    None,
    /// Just saw a backslash.
    Backslash,
    /// Inside \uXXXX: hex digits still to come.
    Hex(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Num {
    Minus,   // "-": need a digit
    Zero,    // "0" or "-0": no more integer digits allowed
    Int,     // integer digits
    Dot,     // ".": need a digit
    Frac,    // fraction digits
    Exp,     // "e": sign or digit
    ExpSign, // "e+": need a digit
    ExpInt,  // exponent digits
}

// ANCHOR: state
/// Where we are in the JSON grammar. The stack of open containers is a bitmask (1 = array,
/// 0 = object) so the whole state is a few bytes and copies for free.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct JsonState {
    mode: Mode,
    stack: u32,
    depth: u8,
    ws: u8,
}
// ANCHOR_END: state

impl Default for JsonState {
    fn default() -> Self {
        JsonState { mode: Mode::Start, stack: 0, depth: 0, ws: 0 }
    }
}

impl JsonState {
    pub fn done(&self) -> bool {
        self.mode == Mode::Done
    }

    fn in_array(&self) -> bool {
        self.stack >> (self.depth - 1) & 1 == 1
    }

    fn push(&mut self, array: bool) -> bool {
        if self.depth == MAX_DEPTH {
            return false;
        }
        self.stack = (self.stack & !(1 << self.depth)) | ((array as u32) << self.depth);
        self.depth += 1;
        self.mode = if array { Mode::ArrayFirst } else { Mode::ObjectFirst };
        true
    }

    /// Close `}` or `]` if it matches the innermost open container.
    fn pop(&mut self, array: bool) -> bool {
        if self.depth == 0 || self.in_array() != array {
            return false;
        }
        self.depth -= 1;
        self.value_done();
        true
    }

    fn value_done(&mut self) {
        self.mode = if self.depth == 0 { Mode::Done } else { Mode::AfterValue };
    }

    /// Begin a value with byte `b` (string, number, literal, object or array).
    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'"' => self.mode = Mode::Str { key: false, esc: Esc::None },
            b'{' => return self.push(false),
            b'[' => return self.push(true),
            b'-' => self.mode = Mode::Num(Num::Minus),
            b'0' => self.mode = Mode::Num(Num::Zero),
            b'1'..=b'9' => self.mode = Mode::Num(Num::Int),
            b't' => self.mode = Mode::Lit { word: b"true", i: 1 },
            b'f' => self.mode = Mode::Lit { word: b"false", i: 1 },
            b'n' => self.mode = Mode::Lit { word: b"null", i: 1 },
            _ => return false,
        }
        true
    }

    // ANCHOR: feed
    /// Advance by one byte. Returns false if the byte can't continue a valid JSON object.
    /// (On false the state is garbage; callers work on a copy.)
    pub fn feed(&mut self, b: u8) -> bool {
        let ws = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
        match self.mode {
            Mode::Str { key, esc } => {
                self.mode = Mode::Str {
                    key,
                    esc: match esc {
                        Esc::None => match b {
                            b'"' => {
                                if key {
                                    self.mode = Mode::Colon;
                                } else {
                                    self.value_done();
                                }
                                return true;
                            }
                            b'\\' => Esc::Backslash,
                            0..=0x1f => return false, // raw control characters aren't allowed in strings
                            _ => Esc::None,           // includes UTF-8 continuation bytes
                        },
                        Esc::Backslash => match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Esc::None,
                            b'u' => Esc::Hex(4),
                            _ => return false,
                        },
                        Esc::Hex(n) => {
                            if !b.is_ascii_hexdigit() {
                                return false;
                            }
                            if n == 1 { Esc::None } else { Esc::Hex(n - 1) }
                        }
                    },
                };
                return true;
            }
            Mode::Num(n) => {
                let next = match (n, b) {
                    (Num::Minus, b'0') => Some(Num::Zero),
                    (Num::Minus, b'1'..=b'9') => Some(Num::Int),
                    (Num::Int, b'0'..=b'9') => Some(Num::Int),
                    (Num::Zero | Num::Int, b'.') => Some(Num::Dot),
                    (Num::Dot | Num::Frac, b'0'..=b'9') => Some(Num::Frac),
                    (Num::Zero | Num::Int | Num::Frac, b'e' | b'E') => Some(Num::Exp),
                    (Num::Exp, b'+' | b'-') => Some(Num::ExpSign),
                    (Num::Exp | Num::ExpSign | Num::ExpInt, b'0'..=b'9') => Some(Num::ExpInt),
                    _ => None,
                };
                if let Some(n) = next {
                    self.mode = Mode::Num(n);
                    return true;
                }
                // A number has no closing delimiter: it ends at the first byte that can't extend it,
                // if it's complete at that point. Then that byte is processed as what comes next.
                if !matches!(n, Num::Zero | Num::Int | Num::Frac | Num::ExpInt) {
                    return false;
                }
                self.value_done();
                return self.feed(b);
            }
            Mode::Lit { word, i } => {
                if word[i as usize] != b {
                    return false;
                }
                if i as usize + 1 == word.len() {
                    self.value_done();
                } else {
                    self.mode = Mode::Lit { word, i: i + 1 };
                }
                return true;
            }
            _ => {}
        }
        // Between tokens: whitespace is allowed (except before the first `{` and after the end), capped.
        if ws {
            if matches!(self.mode, Mode::Start | Mode::Done) || self.ws >= MAX_WS {
                return false;
            }
            self.ws += 1;
            return true;
        }
        self.ws = 0;
        match self.mode {
            Mode::Start => b == b'{' && self.push(false),
            Mode::Value => self.start_value(b),
            Mode::ArrayFirst => (b == b']' && self.pop(true)) || self.start_value(b),
            Mode::ObjectFirst => match b {
                b'}' => self.pop(false),
                b'"' => {
                    self.mode = Mode::Str { key: true, esc: Esc::None };
                    true
                }
                _ => false,
            },
            Mode::Key => {
                self.mode = Mode::Str { key: true, esc: Esc::None };
                b == b'"'
            }
            Mode::Colon => {
                self.mode = Mode::Value;
                b == b':'
            }
            Mode::AfterValue => match b {
                b',' => {
                    self.mode = if self.in_array() { Mode::Value } else { Mode::Key };
                    true
                }
                b'}' => self.pop(false),
                b']' => self.pop(true),
                _ => false,
            },
            Mode::Done => false,
            Mode::Str { .. } | Mode::Num(_) | Mode::Lit { .. } => unreachable!("handled above"),
        }
    }
    // ANCHOR_END: feed

    /// The state after `bytes`, or None if they'd make the document invalid.
    pub fn after(mut self, bytes: &[u8]) -> Option<JsonState> {
        bytes.iter().all(|&b| self.feed(b)).then_some(self)
    }
}

// ANCHOR: mask
/// Every token's bytes, decoded once at startup (the mask needs them ~49k times per step).
pub struct TokenTable {
    bytes: Vec<Vec<u8>>,
    special: Vec<bool>,
}

impl TokenTable {
    pub fn new(tok: &Tokenizer) -> TokenTable {
        let n = tok.vocab_len();
        TokenTable {
            bytes: (0..n as u32).map(|id| tok.decode_bytes(id)).collect(),
            special: (0..n as u32).map(|id| tok.is_special(id)).collect(),
        }
    }

    /// Set every logit whose token can't legally come next to -inf.
    /// Special tokens (chat markers) are never JSON; end-of-generation is allowed only when the object is
    /// complete, and once it is, end-of-generation is the *only* choice.
    pub fn mask(&self, state: JsonState, eog: &[u32], logits: &mut [f32]) {
        let done = state.done();
        logits.par_iter_mut().with_min_len(1024).enumerate().for_each(|(id, l)| {
            let ok = if self.special[id] || self.bytes[id].is_empty() {
                done && eog.contains(&(id as u32))
            } else {
                !done && state.after(&self.bytes[id]).is_some()
            };
            if !ok {
                *l = f32::NEG_INFINITY;
            }
        });
    }

    pub fn bytes(&self, id: u32) -> &[u8] {
        &self.bytes[id as usize]
    }
}
// ANCHOR_END: mask

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(s: &str) -> Option<JsonState> {
        JsonState::default().after(s.as_bytes())
    }

    #[test]
    fn accepts_valid_objects_and_finishes() {
        for doc in [
            r#"{}"#,
            r#"{"a": 1}"#,
            r#"{"tool": "calculator", "args": {"expression": "0.175 * 2480"}}"#,
            r#"{"answer": "caf\u00e9 \"quoted\" \\ 🐍", "n": -0.5e+10, "ok": true, "x": null, "l": [1, [], {}, "s"]}"#,
            r#"{"deep": [[[[{"k": false}]]]]}"#,
        ] {
            let s = accepts(doc).unwrap_or_else(|| panic!("rejected {doc}"));
            assert!(s.done(), "not finished after {doc}");
        }
    }

    #[test]
    fn prefixes_are_accepted_but_not_done() {
        let doc = r#"{"tool": "read_file", "args": {"path": "notes.txt"}}"#;
        for i in 1..doc.len() {
            let s = accepts(&doc[..i]).unwrap_or_else(|| panic!("rejected prefix {:?}", &doc[..i]));
            assert!(!s.done());
        }
    }

    #[test]
    fn rejects_invalid_json() {
        for bad in [
            "x", " {", "[1]", "\"s\"", // the top level must be an object, with no leading space
            "{a", "{\"a\" 1", "{\"a\": }", "{\"a\": 01", "{\"a\": 1.}", "{\"a\": -}", "{\"a\": tru e",
            "{\"a\": \"\\x\"}", "{\"a\": \"\\u12g4\"}", "{\"a\": [1,]", "{\"a\": 1}}", "{\"a\": 1] ",
            "{\"a\": \"line\nbreak\"}", "{}x", "{} ", "{\"a\":    1}", // runaway whitespace is capped
        ] {
            assert!(accepts(bad).is_none(), "accepted {bad:?}");
        }
    }

    #[test]
    fn numbers_end_at_the_next_delimiter() {
        assert!(accepts(r#"{"a": 12, "b": 0.5}"#).unwrap().done());
        assert!(accepts(r#"{"a": 12}"#).unwrap().done());
        assert!(!accepts(r#"{"a": 12"#).unwrap().done()); // still inside the number
    }
}
