"""Predict the mature N-terminus of a plant organellar protein and emit the mature sequence.

For each input protein the tool reports the highest-scoring mature first residue, a short
ranked list of alternatives, and the mature sequence implied by the best position, so that
the output can be used directly to design a construct without counting residues by hand.

Scope and limits, which the paper states and a user should read before trusting a row:

* Plant organellar proteins whose compartment is already known. The head was trained on
  plastid, mitochondrial and secretory N-termini of land plants; it is not a localization
  predictor and will happily score a cytosolic protein.
* Candidate positions are 2 to 200 inclusive. A protein whose mature start lies beyond
  residue 200 cannot be predicted correctly by construction.
* The score is a softmax weight over candidate positions, useful for ranking. It is not a
  calibrated probability that the position is correct, and it must not be read as one.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .model import WINDOW, load_readout, position_probabilities, rank_positions
from .paths import find_data

MAX_LEN = 1022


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
    try:
        mod = ESMC.from_pretrained("esmc_600m").to(device).eval()
    except Exception:
        # Some esm releases resolve the cache through a transformers-style loader that
        # cannot read the SDK's own layout. Build the architecture and load the weight
        # file directly; this is the path the published benchmark used.
        import torch
        from esm.pretrained import (init_empty_weights, data_root,
                                    get_esmc_model_tokenizers)
        ckpt = data_root("esmc-600") / "data/weights/esmc_600m_2024_12_v0.pth"
        if not ckpt.exists():
            raise
        with init_empty_weights():
            mod = ESMC(1152, 18, 36, get_esmc_model_tokenizers(), use_flash_attn=False)
        mod.load_state_dict(torch.load(ckpt, weights_only=True, mmap=True,
                                       map_location="cpu"), strict=True, assign=True)
        mod = mod.eval().to(device, dtype=torch.float32)
    cfg = LogitsConfig(sequence=True, return_embeddings=True)
    out = {}
    for name, s in seqs:
        t = mod.encode(ESMProtein(sequence=s[:MAX_LEN]))
        emb = mod.logits(t, cfg).embeddings[0]
        v = emb[1:min(len(s), MAX_LEN) + 1]
        out[name] = v.float().cpu().numpy().astype(np.float16)
    return out


def predict(weights, seqs, emb, top):
    """Yield one result dict per input protein, in input order."""
    names = [n for n, _ in seqs]
    probs = position_probabilities(weights, [np.asarray(emb[n]) for n in names])
    for (name, seq), p in zip(seqs, probs):
        order, scores = rank_positions(p, top)
        best = order[0]
        yield {
            "protein": name,
            "length": len(seq),
            "mature_start": best,
            "score": scores[0],
            "alternatives": order[1:],
            "alt_scores": scores[1:],
            "mature_sequence": seq[best - 1:],
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fasta", help="precursor protein sequences, one record per protein")
    ap.add_argument("--out", required=True, help="tab-delimited output, must not exist")
    ap.add_argument("--mature-fasta", type=Path,
                    help="also write the predicted mature sequences as FASTA")
    ap.add_argument("--top", type=int, default=5,
                    help="positions to report per protein, best first (default 5)")
    ap.add_argument("--release", type=Path, default=None,
                    help="directory holding head15.npz; defaults to the bundled release")
    ap.add_argument("--embeddings", type=Path,
                    help="precomputed HDF5 keyed by record name, to skip the language model")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    if args.top < 1:
        sys.exit("--top must be at least 1")
    if args.release is None:
        args.release = find_data("release")
    weights = load_readout(args.release)
    seqs = list(read_fasta(args.fasta))
    if not seqs:
        sys.exit("no sequences read")
    short = [n for n, s in seqs if len(s) < 2]
    if short:
        sys.exit(f"{len(short)} sequence(s) shorter than two residues, first is {short[0]}")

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

    rows = list(predict(weights, seqs, emb, args.top))
    with open(args.out, "x", newline="") as dst:
        print("protein\tlength\tmature_start\tscore\talternatives\talt_scores\t"
              "mature_length\tmature_sequence", file=dst)
        for r in rows:
            print("\t".join([
                r["protein"], str(r["length"]), str(r["mature_start"]), f"{r['score']:.6f}",
                ",".join(map(str, r["alternatives"])),
                ",".join(f"{v:.6f}" for v in r["alt_scores"]),
                str(len(r["mature_sequence"])), r["mature_sequence"],
            ]), file=dst)

    if args.mature_fasta:
        with open(args.mature_fasta, "x", newline="") as dst:
            for r in rows:
                print(f">{r['protein']} mature_start={r['mature_start']}", file=dst)
                seq = r["mature_sequence"]
                for i in range(0, len(seq), 60):
                    print(seq[i:i + 60], file=dst)

    beyond = sum(1 for r in rows if r["length"] > WINDOW)
    print(f"{len(rows)} protein(s) scored into {args.out}")
    if args.mature_fasta:
        print(f"mature sequences written to {args.mature_fasta}")
    if beyond:
        print(f"note: {beyond} protein(s) are longer than {WINDOW} residues; positions "
              f"beyond {WINDOW} were not considered")


if __name__ == "__main__":
    main()
