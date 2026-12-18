"""Compare our tokenizer against Hugging Face's on tricky strings.

    pip install tokenizers
    python engine/tests/check_tokenizer.py models/smollm2-360m-instruct-q8_0.gguf models/tokenizer.json

Differential testing: when a reference implementation exists, diff against it instead of
hand-writing expected outputs. It finds the bugs you didn't think to test for.
"""

import os
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

CASES = [
    "Hello world",
    "Hello, world! How's it going?",
    "  leading spaces and trailing   ",
    "line one\nline two\n\n\nthree",
    "The year 2024 had 365 days; pi is 3.14159.",
    "I'm, you're, they've, we'll, he'd",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "def f(x):\n    return x**2  # comment",
    "emoji 🐍🚀 and accents café naïve",
    "URL: https://example.com/a?b=c&d=e",
    "tabs\tand\r\nwindows newlines",
    # Rules that differ between GPT-2, Llama 3 and Qwen2 pre-tokenizers:
    "Call 1234567 or 89, I'M SURE THEY'LL ANSWER",
    "(parenthesized) [brackets] {braces} \"quotes\" -dash",
    "end of line   \n   \n\tindented",
    "日本語のテキストと English mixed, नमस्ते",
]


def ours(model: str, text: str) -> list[int]:
    exe = str(Path("engine/target/release/engine" + (".exe" if os.name == "nt" else "")).resolve())
    out = subprocess.run([exe, "tokenize", "--model", model, "--prompt", text],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return [int(line.split()[0]) for line in out.splitlines() if line.strip()]


def main() -> int:
    model, tok_json = sys.argv[1], sys.argv[2]
    ref = Tokenizer.from_file(tok_json)
    failures = 0
    for text in CASES:
        want = ref.encode(text).ids
        got = ours(model, text)
        status = "ok  " if got == want else "DIFF"
        failures += got != want
        print(f"{status} {text!r}")
        if got != want:
            print(f"     want {want}\n     got  {got}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} match")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
