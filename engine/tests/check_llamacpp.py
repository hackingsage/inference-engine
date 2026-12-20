"""Differential test: our token ids and next-token probabilities vs llama.cpp, same GGUF, both on CPU.

    python engine/tests/check_llamacpp.py path/to/llama-server.exe models/a.gguf [models/b.gguf ...]

The two engines round activations to int8 differently (llama.cpp: one scale per 256 values for
K-quants; ours: per 32), so probabilities agree closely, not exactly. What must match: the token ids,
and the top token wherever it is a clear winner.
"""

import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ENGINE = str(Path("engine/target/release/engine" + (".exe" if os.name == "nt" else "")).resolve())
URL = "http://127.0.0.1:7099"
CLEAR = 0.1  # a "clear winner" leads the runner-up by this much probability

TEXT = ("The capital of France is Paris, and the capital of Japan is Tokyo. In 1969, Apollo 11 landed on the "
        "Moon; Neil Armstrong was the first person to walk on its surface. def add(a, b):\n    return a + b\n\n"
        "Water boils at 100 degrees Celsius at sea level because")
WORDS = TEXT.split(" ")
PROMPTS = [" ".join(WORDS[:n]) for n in (2, 5, 8, 12, 15, 20, 24, 30, 35, 38, 44, len(WORDS))]
# Longer than Gemma's 512-token attention window, with a fact at the start that only the full layers can see.
PROMPTS.append("The password is heron. " + "The sea is calm today and the boats are out. " * 80 + "The password is")


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def run(cmd: str, model: str, prompt: str, *extra: str) -> list[list[str]]:
    out = subprocess.run([ENGINE, cmd, "--model", model, "--prompt", prompt, *extra],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return [line.split() for line in out.splitlines() if line.strip()]


def check(server: str, model: str) -> bool:
    proc = subprocess.Popen([server, "-m", model, "--device", "none", "-c", "2048", "--port", "7099", "-np", "1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(URL + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        ids_ok = top_ok = clear = clear_ok = 0
        worst = 0.0
        diffs = []
        for p in PROMPTS:
            theirs_ids = post("/tokenize", {"content": p, "add_special": True, "parse_special": True})["tokens"]
            ids_ok += theirs_ids == [int(r[0]) for r in run("tokenize", model, p)]
            r = post("/completion", {"prompt": theirs_ids, "n_predict": 1, "n_probs": 10, "temperature": 0,
                                     "cache_prompt": False})
            theirs = {t["id"]: math.exp(t["logprob"]) for t in r["completion_probabilities"][0]["top_logprobs"]}
            ours = {int(x[0]): math.exp(float(x[1])) for x in run("logits", model, p, "--top", "200")}
            a, b = max(theirs, key=theirs.get), max(ours, key=ours.get)
            ranked = sorted(theirs.values(), reverse=True)
            top_ok += a == b
            if ranked[0] - ranked[1] > CLEAR:
                clear += 1
                clear_ok += a == b
            diffs += [abs(pr - ours.get(i, 0.0)) for i, pr in theirs.items()]
            worst = max(worst, diffs[-10:] and max(diffs[-10:]))
        n = len(PROMPTS)
        print(f"{Path(model).name:38} ids {ids_ok}/{n}  top token {top_ok}/{n} (clear winners {clear_ok}/{clear})  "
              f"probability diff: mean {sum(diffs) / len(diffs):.4f}, max {worst:.4f}", flush=True)
        return ids_ok == n and clear_ok == clear
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    results = [check(sys.argv[1], m) for m in sys.argv[2:]]
    sys.exit(0 if results and all(results) else 1)
