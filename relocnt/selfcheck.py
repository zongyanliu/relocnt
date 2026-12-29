"""Check every bundled example against the archived output without loading ESM-C."""

import csv
import math
import sys

import h5py

from .model import load_readout, rank_positions
from .paths import find_data
from .predict import read_fasta, scores


def check(ex, release):
    fasta = ex / "plant_example.fasta"
    entries = list(read_fasta(fasta))
    with (ex / "expected_predictions.tsv").open(encoding="utf-8", newline="") as handle:
        expected = list(csv.DictReader(handle, delimiter="\t"))
    if len(entries) != 5 or [n for n, _ in entries] != [r["protein"] for r in expected]:
        raise ValueError("Expected the same five protein IDs in the FASTA and reference TSV")
    weights = load_readout(release)
    with h5py.File(ex / "plant_example_embeddings.h5", "r") as h5:
        for ((name, seq), probs), ref in zip(scores(entries, weights, 1, h5, None), expected, strict=True):
            sites, values = rank_positions(probs, 5)
            expected_sites = [int(ref["mature_start"]), *map(int, ref["alternatives"].split(","))]
            expected_scores = [float(ref["score"]), *map(float, ref["alt_scores"].split(","))]
            if sites != expected_sites:
                raise ValueError(f"{name}: expected positions {expected_sites}, got {sites}")
            if not all(math.isclose(a, b, abs_tol=1e-5)
                       for a, b in zip(values, expected_scores, strict=True)):
                raise ValueError(f"{name}: score mismatch")
            mature = seq[sites[0] - 1:]
            if (ref["mature_sequence"] != mature or int(ref["mature_length"]) != len(mature)
                    or int(ref["length"]) != len(seq)):
                raise ValueError(f"{name}: length or mature sequence mismatch")
            print(f"{name}\t{sites[0]}\t{values[0]:.6f}")


def main():
    try:
        check(find_data("example"), find_data("release"))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        sys.exit(f"Self-check failed: {exc}")
    print("Passed: 5/5 examples matched the reference positions, scores and mature sequences.")


if __name__ == "__main__":
    main()
