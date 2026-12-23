"""Reproduce the shipped example output from the released weights, on CPU.

Runs from the bundled embeddings, so it needs neither a GPU nor the language model: a
reviewer can confirm that the released head reproduces the published example without the
research environment.

The five example proteins come from the X1b evaluation set, which was held out of this
head's training and validation split. They include predictions that miss the observed
start, which is deliberate: five proteins cannot estimate accuracy, and an example made
only of successes would misrepresent the tool. The accuracy figures are in the paper.
"""
import sys

import numpy as np

from .model import WINDOW, load_readout, position_probabilities, rank_positions
from .paths import find_data

TOP = 5


def main(argv=None):
    rel, ex = find_data("release"), find_data("example")
    weights = load_readout(rel)

    import h5py
    h5 = h5py.File(ex / "plant_example_embeddings.h5", "r")

    observed, order_in = {}, []
    for line in (ex / "plant_example.fasta").read_text().splitlines():
        if line.startswith(">"):
            parts = line[1:].split()
            observed[parts[0]] = int(parts[1].split("=")[1])
            order_in.append(parts[0])

    want = {}
    lines = (ex / "expected_predictions.tsv").read_text().splitlines()
    for row in lines[1:]:
        f = row.split("\t")
        want[f[0]] = f

    names = [n for n in order_in if n in want]
    probs = position_probabilities(weights, [np.asarray(h5[n][:WINDOW]) for n in names])

    bad, covered = 0, 0
    for name, p in zip(names, probs):
        f = want[name]
        got, _ = rank_positions(p, TOP)
        mature_len = int(f[6])
        if str(got[0]) != f[2] or ",".join(map(str, got[1:])) != f[4]:
            print(f"MISMATCH {name}\n  expected {f[2]} then {f[4]}\n"
                  f"  got      {got[0]} then {','.join(map(str, got[1:]))}")
            bad += 1
        elif len(f[7]) != mature_len:
            print(f"MISMATCH {name}: mature_length {mature_len} but sequence is {len(f[7])}")
            bad += 1
        inside = observed[name] in got
        covered += inside
        mark = "in top-5" if inside else "missed"
        print(f"  {name}: observed {observed[name]}, predicted {got[0]} ({mark})")

    print(f"{len(names)} example protein(s) reproduced; the observed start is inside the "
          f"top-{TOP} for {covered} of them")
    if bad:
        sys.exit(f"{bad} mismatch(es); the release does not reproduce the shipped example")
    print("release reproduces the shipped example exactly")


if __name__ == "__main__":
    main()
