"""Reproduce the shipped example output and report coverage against the observed starts.

Runs on CPU from the bundled embeddings, so it needs neither a GPU nor the language model.
A reviewer can therefore confirm the released heads and thresholds without the research
environment. Coverage on five proteins is not an estimate of the method's coverage; the
leave-one-benchmark-out figures in the paper are.
"""
import json
import sys
from pathlib import Path

import numpy as np

from .model import WINDOW, load_heads, posterior
from .predict import LEVELS, read_fasta

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    rel, ex = ROOT / "release", ROOT / "example"
    meta = json.loads((rel / "thresholds.json").read_text())
    nets = load_heads(rel, "cpu")
    import h5py
    h5 = h5py.File(ex / "plant_example_embeddings.h5", "r")

    obs = {}
    for line in (ex / "plant_example.fasta").read_text().splitlines():
        if line.startswith(">"):
            parts = line[1:].split()
            obs[parts[0]] = int(parts[1].split("=")[1])

    bad = 0
    for level in sorted(LEVELS):
        q = meta[LEVELS[level]]
        want = (ex / f"expected_sets_{level}.tsv").read_text().splitlines()[1:]
        covered = 0
        for row in want:
            f = row.split("\t")
            name = f[0]
            p = posterior(nets, np.asarray(h5[name][:WINDOW], dtype=np.float32))
            got = np.flatnonzero((1.0 - p) <= q) + 1
            top = int(np.argmax(p)) + 1
            if ",".join(map(str, got)) != f[7] or str(top) != f[5]:
                print(f"MISMATCH {level}% {name}\n  expected {f[7]}\n  got      "
                      f"{','.join(map(str, got))}")
                bad += 1
            covered += int(obs[name] in set(got.tolist()))
        print(f"nominal {level}%: {len(want)} proteins reproduced, "
              f"observed start inside the set for {covered} of {len(want)}")

    if bad:
        sys.exit(f"{bad} mismatch(es); the release does not reproduce")
    print("release reproduces the shipped example exactly")


if __name__ == "__main__":
    main()
