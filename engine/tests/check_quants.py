"""Differential test: our dequantization vs llama.cpp's reference (the `gguf` Python package).

    pip install gguf numpy
    python engine/tests/check_quants.py models/smollm2-1.7b-instruct-q4_k_m.gguf

For every tensor *type* in the file, compare a few rows element by element.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

EXE = str(Path("engine/target/release/engine" + (".exe" if os.name == "nt" else "")).resolve())


def ours(model: str, name: str, row: int) -> np.ndarray:
    out = subprocess.run([EXE, "tensor", "--model", model, "--name", name, "--row", str(row)],
                         capture_output=True, text=True, check=True).stdout
    return np.array([float(v) for v in out.split()], dtype=np.float32)


def main() -> int:
    model = sys.argv[1]
    reader = GGUFReader(model)
    seen, failures = set(), 0
    for t in reader.tensors:
        kind = t.tensor_type.name
        if kind in seen or len(t.shape) < 2:
            continue
        seen.add(kind)
        ref = dequantize(t.data, t.tensor_type).reshape(-1, int(t.shape[0]))
        for row in (0, ref.shape[0] // 2, ref.shape[0] - 1):
            got = ours(model, t.name, row)
            err = float(np.max(np.abs(got - ref[row])))
            ok = err <= 1e-5 * max(1.0, float(np.max(np.abs(ref[row]))))
            failures += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {kind:5} {t.name:28} row {row:6}  max|diff| = {err:.2e}")
    print(f"\n{len(seen)} tensor types checked, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
