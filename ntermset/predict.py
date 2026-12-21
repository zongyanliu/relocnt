"""Emit a calibrated candidate set of mature N-terminal positions for each input protein.

The set is every residue position whose nonconformity, one minus the released head's mean
posterior, falls at or below a threshold frozen at build time. The threshold was taken as an
empirical split-conformal quantile of the same score on six plant organellar benchmarks, so
the guarantee is marginal over proteins drawn from that population.

Scope: plant organellar proteins. The released thresholds were calibrated on plant benchmarks
only. On metazoan proteins the same construction over-covers with sets two orders of magnitude
wider, and for fungi it could not be calibrated at all; see the paper's scope figure.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .model import WINDOW, load_heads, posterior
from .paths import find_data

MAX_LEN = 1022
LEVELS = {80: "threshold_alpha_0.20", 90: "threshold_alpha_0.10"}


def read_fasta(path):
    name, buf = None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(buf)
            name, buf = line[1:].split()[0], []
        elif line.strip():
            buf.append(line.strip())
    if name is not None:
        yield name, "".join(buf)


def embed(seqs, device):
    """ESM-C 600M per-residue embeddings, special tokens removed, as stored at build time."""
    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig
    mod = ESMC.from_pretrained("esmc_600m").to(device).eval()
    cfg = LogitsConfig(sequence=True, return_embeddings=True)
    out = {}
    for name, s in seqs:
        t = mod.encode(ESMProtein(sequence=s[:MAX_LEN]))
        emb = mod.logits(t, cfg).embeddings[0]
        v = emb[1:min(len(s), MAX_LEN) + 1]
        out[name] = v.float().cpu().numpy().astype(np.float16)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fasta", help="protein sequences, one record per protein")
    ap.add_argument("--out", required=True, help="tab-delimited output, must not exist")
    ap.add_argument("--level", type=int, default=80, choices=sorted(LEVELS),
                    help="nominal coverage, per cent (default 80)")
    ap.add_argument("--release", type=Path, default=None,
                    help="directory holding head_seed*.pt and thresholds.json; "
                         "defaults to the bundled release")
    ap.add_argument("--embeddings", type=Path,
                    help="precomputed HDF5 keyed by record name, to skip the language model")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    if args.release is None:
        args.release = find_data("release")
    meta = json.loads((args.release / "thresholds.json").read_text())
    q = meta[LEVELS[args.level]]
    nets = load_heads(args.release, args.device)
    seqs = list(read_fasta(args.fasta))
    if not seqs:
        sys.exit("no sequences read")

    if args.embeddings:
        import h5py
        h5 = h5py.File(args.embeddings, "r")
        missing = [n for n, _ in seqs if n not in h5]
        if missing:
            sys.exit(f"{len(missing)} record(s) absent from the embedding store, "
                     f"first is {missing[0]}")
        emb = {n: np.asarray(h5[n][:WINDOW]) for n, _ in seqs}
    else:
        emb = embed(seqs, args.device)

    with open(args.out, "x", newline="") as dst:
        print("protein\tlength\tnominal_coverage\tthreshold\tn_candidates\t"
              "top_position\ttop_posterior\tcandidates", file=dst)
        for name, s in seqs:
            p = posterior(nets, np.asarray(emb[name], dtype=np.float32))
            inset = np.flatnonzero((1.0 - p) <= q) + 1
            top = int(np.argmax(p)) + 1
            print(f"{name}\t{len(s)}\t{args.level}\t{q:.6f}\t{len(inset)}\t"
                  f"{top}\t{p[top - 1]:.6f}\t{','.join(map(str, inset))}", file=dst)
    print(f"{len(seqs)} protein(s) scored at nominal {args.level}% into {args.out}")


if __name__ == "__main__":
    main()
