#!/usr/bin/env python3
"""X1 spec section 4: the final cleavage tool. R2 recipe (R2Net, fit(), AdamW, patience 3) trained on ALL R2 pool rows;
10% of families held out for early stopping (seed 20261209); seeds 20261208 + 0, 1, 2. Writes the weights and a manifest
with SHA-256 values, which X1 requires before any candidate prediction is made.

Usage: x1_train_final.py --selftest | x1_train_final.py [--device cuda] [--emb ...] [--out models/x1_final_2026-12-09]"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_train as R  # noqa: E402

VAL_SEED, VAL_FRAC, SEEDS = 20261209, 0.10, (0, 1, 2)


def split_families(families, seed=VAL_SEED, frac=VAL_FRAC):
    """Indices (train, val): a random 10% of families (rounded up) go to validation."""
    fams = np.asarray(families)
    u = np.unique(fams)
    rng = np.random.default_rng(seed)
    val_f = set(rng.permutation(u)[: int(np.ceil(frac * len(u)))])
    is_val = np.array([f in val_f for f in fams])
    return np.where(~is_val)[0], np.where(is_val)[0]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main_train(a):
    import torch
    import r2b_diag as B
    P, F, E, lengths, y, t = R.load_all(a)
    torch.set_num_threads(a.threads)
    pack, cpu_pack = B.gpu_cache(E, lengths, a.device)
    B.check_cache(pack, cpu_pack, E, lengths, a.device)
    R.pack = pack
    tr, va = split_families(P.family.to_numpy())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = dict(spec="docs/prereg/specs/2026-12-09-X1-external-pride-nterminome-test.md section 4",
               pool_sha256=sha(R.SPL / "pool.tsv"), emb=str(a.emb), n_train=int(len(tr)), n_val=int(len(va)),
               val_families=int(len(np.unique(P.family.to_numpy()[va]))), seeds={}, logs={})
    for s in SEEDS:
        lg = []
        m = R.fit(tr, va, E, lengths, y, t, R.SEED + s, a.device, log=lg)
        f = out / f"r2net_seed{s}.pt"
        torch.save(m.state_dict(), f)
        man["seeds"][str(R.SEED + s)] = dict(file=f.name, sha256=sha(f))
        man["logs"][str(R.SEED + s)] = lg
        print(f"seed {R.SEED + s}: best val loss {min(v for _, v in lg):.4f} after {len(lg)} epochs -> {f.name}", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print("manifest:", out / "manifest.json", flush=True)


def selftest():
    fams = np.repeat(np.arange(50), 3)
    tr, va = split_families(fams)
    tr2, va2 = split_families(fams)
    ok = [len(set(fams[tr]) & set(fams[va])) == 0, len(np.unique(fams[va])) == 5, np.array_equal(va, va2),
          len(tr) + len(va) == len(fams)]
    print("x1_train_final selftest:", sum(ok), "/", len(ok), ok, flush=True)
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb", default="data/processed/r2_emb_esmc.h5")
    ap.add_argument("--out", default="models/x1_final_2026-12-09")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if not selftest():
        sys.exit("selftest FAILED")
    if not a.selftest:
        main_train(a)


if __name__ == "__main__":
    main()
