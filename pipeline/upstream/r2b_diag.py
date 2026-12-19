#!/usr/bin/env python3
"""R2b (docs/prereg/specs/2026-12-09-R2b-permutation-seed-diagnostic.md): does the S3' AP_SP failure follow the training
seed (H_geo) or the permutation? Decides whether the unscored R2 predictions may be scored.

Stages
  selftest   two-way decomposition, G1 rule, permutation generator
  run        18 permuted models: folds 0,1 x training seeds SEED+{0,1,2} x permutations default_rng(20261209+300+j)
             (resumable: finished runs in r2b/runs.jsonl are skipped)
  repro      reported check: reproduce S3's fold-0 / index-2 AP_SP with S3's own seeds (not a gate)
  judge      G1 (seed share >= 0.50, permutation share <= 0.20), G2 (33 permuted models on the claimed endpoints),
             G3 (split hashes, S4 closure) -> r2b/judgement.json
No real score is computed here."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_train as R  # noqa: E402

OUT = R.OUTD / "r2b"
FOLDS, SEEDS, PERM_BASE = (0, 1), (0, 1, 2), 20261209 + 300
POOL_SHA = "164274863a54cdb198d704943c594b8ce024d83fdf8511d0605b0eba0c1ad9f6"
FOLDS_SHA = "3784d03cf32984f0e4c0d9f265e439cd54020472dcccb15108347d908e5f8ac4"


def two_way(table):
    """3x3 (rows = seeds, cols = permutations), no replication -> (SS_seed, SS_perm, SS_resid, SS_total)."""
    x = np.asarray(table, float)
    m = x.mean()
    ss_seed = x.shape[1] * ((x.mean(1) - m) ** 2).sum()
    ss_perm = x.shape[0] * ((x.mean(0) - m) ** 2).sum()
    ss_tot = ((x - m) ** 2).sum()
    return ss_seed, ss_perm, ss_tot - ss_seed - ss_perm, ss_tot


def g1(tables):
    """Pool sums of squares over folds (each fold centred on its own mean, which two_way does)."""
    s = np.sum([two_way(t) for t in tables], 0)
    share_seed, share_perm = s[0] / s[3], s[1] / s[3]
    return dict(share_seed=float(share_seed), share_perm=float(share_perm), share_resid=float(s[2] / s[3]),
                passed=bool(share_seed >= 0.50 and share_perm <= 0.20))


def perm_rng(j):
    return np.random.default_rng(PERM_BASE + j)


def gpu_cache(E, lengths, device):
    """Execution-only speed-up (deviation note R2b-E1): all fp16 embeddings live on the GPU and batches are packed there.
    The packed tensor equals R2's CPU pack() bit for bit (fp16 -> fp32 is exact either way); check_cache() asserts it."""
    import torch
    off = np.concatenate([[0], np.cumsum(lengths)])
    store = torch.from_numpy(np.concatenate(E)).to(device)
    cpu_pack = R.pack

    def pack(b, E_, lengths_, device_):
        T = int(lengths_[b].max())
        x = torch.zeros(len(b), T, R.D, dtype=torch.float32, device=device_)
        for i, j in enumerate(b):
            x[i, :lengths_[j]] = store[off[j]:off[j + 1]].float()
        return x, torch.as_tensor(lengths_[b], dtype=torch.long, device=device_)

    return pack, cpu_pack


def check_cache(pack, cpu_pack, E, lengths, device, n=40):
    import torch
    rng = np.random.default_rng(0)
    for _ in range(n):
        b = rng.choice(len(lengths), 32, replace=False)
        x1, l1 = cpu_pack(b, E, lengths, device)
        x2, l2 = pack(b, E, lengths, device)
        if not (torch.equal(x1, x2) and torch.equal(l1, l2)):
            raise SystemExit("GPU cache differs from R2 pack() - not used")
    print(f"GPU cache: {n} random batches identical to R2 pack()", flush=True)


def setup_fast(a, E, lengths):
    import torch
    torch.set_num_threads(a.threads)
    if a.gpu_cache:
        pack, cpu_pack = gpu_cache(E, lengths, a.device)
        check_cache(pack, cpu_pack, E, lengths, a.device)
        R.pack = pack                       # fit() and predict() look pack up in r2_train's module namespace


def metrics(fold, P, F, E, lengths, y, t, seed_off, j, device, rng=None):
    tr, va, te = R.fold_index(P, F, fold)
    trva = np.concatenate([tr, va])
    y2, t2 = R.permute_v5(y, t, lengths, trva, rng if rng is not None else perm_rng(j))
    m = R.fit(tr, va, E, lengths, y2, t2, R.SEED + seed_off, device)
    Pp, Bp = R.predict(m, te, E, lengths, device)
    neg = y[te] == 0
    out = dict(fold=int(fold), seed=int(seed_off), perm=int(j))
    for el, c in (("SP", 1), ("mTP", 2), ("cTP", 3)):
        sel = neg | (y[te] == c)
        out[f"AP_{el}"] = R.ap(Pp[sel, c], y[te][sel] == c)
    for el, c in (("mTP", 2), ("cTP", 3)):
        ev = te[(y[te] == c) & P.eval_ok.to_numpy()[te]]
        sub = np.isin(te, ev)
        med = int(np.median(t[tr][(y[tr] == c) & (t[tr] >= 0)]) + 1)
        out[f"base_{el}"] = float((np.abs(med - (t[ev] + 1)) <= 2).mean())
        out[f"boundary_{el}"] = R.boundary_acc(Bp[sub], t[ev] + 1)
    return out


def stage_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "runs.jsonl"
    done = {(r["fold"], r["seed"], r["perm"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    P, F, E, lengths, y, t = R.load_all(a)
    setup_fast(a, E, lengths)
    for fold in [f for f in FOLDS if f in a.folds]:
        for s in SEEDS:
            for j in range(3):
                if (fold, s, j) in done:
                    continue
                r = metrics(fold, P, F, E, lengths, y, t, s, j, a.device)
                with f.open("a") as h:
                    h.write(json.dumps(r) + "\n")
                print("run", json.dumps(r), flush=True)


def stage_repro(a):
    """Reported check: fold 0, training seed +2 and S3's own permutation generator (SEED + 200 + 2) should reproduce
    S3's AP_SP for that run (0.5525) within 0.02. Not a gate."""
    OUT.mkdir(parents=True, exist_ok=True)
    s3 = json.loads((R.OUTD / "s3.json").read_text())
    want = next(r["value"] for r in s3["rows"] if r["fold"] == 0 and r["perm"] == 2 and r["kind"] == "AP_SP")
    P, F, E, lengths, y, t = R.load_all(a)
    setup_fast(a, E, lengths)
    r = metrics(0, P, F, E, lengths, y, t, 2, 2, a.device, rng=np.random.default_rng(R.SEED + 200 + 2))
    r |= dict(s3_AP_SP=want, diff=r["AP_SP"] - want, reproduced=bool(abs(r["AP_SP"] - want) <= 0.02))
    (OUT / "repro.json").write_text(json.dumps(r, indent=1) + "\n")
    print("repro", json.dumps(r), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def judge(runs, s3, s3r, checks, pool_sha, folds_sha):
    q = {int(k): v for k, v in s3r["null_quantiles"].items()}
    # G1
    tables = []
    for fold in FOLDS:
        tab = np.full((3, 3), np.nan)
        for r in runs:
            if r["fold"] == fold:
                tab[r["seed"], r["perm"]] = r["AP_SP"]
        if np.isnan(tab).any():
            raise SystemExit(f"G1: fold {fold} table incomplete")
        tables.append(tab)
    G1 = g1(tables) | dict(tables={str(f): t.round(4).tolist() for f, t in zip(FOLDS, tables)})
    # G2: 15 S3 runs + 18 R2b runs
    viol = []
    for r in s3["rows"]:
        k, f = r["kind"], r["fold"]
        if k in ("AP_mTP", "AP_cTP") and r["value"] > q[f][k[3:]][2]:
            viol.append(("S3", f, r["perm"], k, r["value"]))
        if k.startswith("boundary_") and r["value"] > r["ref"] + 0.05:
            viol.append(("S3", f, r["perm"], k, r["value"]))
    for r in runs:
        f = r["fold"]
        for el in ("mTP", "cTP"):
            if r[f"AP_{el}"] > q[f][el][2]:
                viol.append(("R2b", f, (r["seed"], r["perm"]), f"AP_{el}", r[f"AP_{el}"]))
            if r[f"boundary_{el}"] > r[f"base_{el}"] + 0.05:
                viol.append(("R2b", f, (r["seed"], r["perm"]), f"boundary_{el}", r[f"boundary_{el}"]))
    n_models = len({(r["fold"], r["perm"]) for r in s3["rows"]}) + len(runs)
    G2 = dict(models=n_models, violations=viol, passed=not viol and n_models == 33)
    # G3
    s4 = [v for k, v in checks.items() if k.startswith("S4 fold")]
    G3 = dict(pool_sha_ok=pool_sha == POOL_SHA, folds_sha_ok=folds_sha == FOLDS_SHA, s4_entries=len(s4),
              passed=bool(pool_sha == POOL_SHA and folds_sha == FOLDS_SHA and len(s4) == 5 and all(s4)))
    return dict(G1=G1, G2=G2, G3=G3, may_score=bool(G1["passed"] and G2["passed"] and G3["passed"]))


def stage_judge(a):
    runs = [json.loads(s) for s in (OUT / "runs.jsonl").read_text().splitlines()]
    if len(runs) != 18 or len({(r["fold"], r["seed"], r["perm"]) for r in runs}) != 18:
        raise SystemExit(f"need 18 distinct runs, have {len(runs)}")
    s3 = json.loads((R.OUTD / "s3.json").read_text())
    s3r = json.loads((R.OUTD / "s3_revised.json").read_text())
    checks = json.loads((R.SPL / "summary.json").read_text())["checks"]
    res = judge(runs, s3, s3r, checks, sha(R.SPL / "pool.tsv"), sha(R.SPL / "folds.tsv"))
    (OUT / "judgement.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str), flush=True)
    print("R2b:", "MAY SCORE" if res["may_score"] else "DO NOT SCORE", flush=True)


def selftest():
    ok = []
    t = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], float)       # row effect 3x, col effect 1x, no interaction
    ss = two_way(t)
    ok.append(np.allclose(ss, (54.0, 6.0, 0.0, 60.0)))
    seed_only = [np.array([[.5] * 3, [.2] * 3, [.3] * 3]), np.array([[.55] * 3, [.25] * 3, [.2] * 3])]
    perm_only = [x.T for x in seed_only]
    rng = np.random.default_rng(0)
    noise = [rng.random((3, 3)), rng.random((3, 3))]
    ok.append(g1(seed_only)["passed"] and abs(g1(seed_only)["share_seed"] - 1) < 1e-9)
    ok.append(not g1(perm_only)["passed"])
    ok.append(not g1(noise)["passed"])
    a, b = perm_rng(0).permutation(50), perm_rng(1).permutation(50)
    ok.append(not np.array_equal(a, b) and np.array_equal(a, perm_rng(0).permutation(50)))
    # judge on a synthetic, all-clean input
    runs = [dict(fold=f, seed=s, perm=j, AP_SP=[.5, .2, .3][s] + .01 * j, AP_mTP=.1, AP_cTP=.05,
                 boundary_mTP=0., boundary_cTP=0., base_mTP=.2, base_cTP=.1) for f in FOLDS for s in SEEDS for j in range(3)]
    s3 = dict(rows=[dict(fold=f, perm=p, kind=k, value=v, ref=.2) for f in range(5) for p in range(3)
                    for k, v in (("AP_SP", .5), ("AP_mTP", .1), ("AP_cTP", .05), ("boundary_mTP", 0.), ("boundary_cTP", 0.))])
    s3r = dict(null_quantiles={str(f): {"SP": [.15, .23, .45], "mTP": [.07, .1, .19], "cTP": [.03, .05, .1]} for f in range(5)})
    checks = {f"S4 fold {k}: x": True for k in range(5)}
    j1 = judge(runs, s3, s3r, checks, POOL_SHA, FOLDS_SHA)
    ok.append(j1["may_score"] and j1["G2"]["models"] == 33)
    runs[0]["AP_cTP"] = .5                                          # one leak-like value must block scoring
    ok.append(not judge(runs, s3, s3r, checks, POOL_SHA, FOLDS_SHA)["may_score"])
    runs[0]["AP_cTP"] = .05
    ok.append(not judge(runs, s3, s3r, checks, "x", FOLDS_SHA)["may_score"])
    print("r2b selftest:", sum(ok), "/", len(ok), ok, flush=True)
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selftest", "run", "repro", "judge"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb", default="data/processed/r2_emb_esmc.h5")
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS), help="subset of folds 0 1 (parallel processes)")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for torch (execution only)")
    ap.add_argument("--no-gpu-cache", dest="gpu_cache", action="store_false")
    a = ap.parse_args()
    if not selftest():
        sys.exit("selftest FAILED")
    {"selftest": lambda _: None, "run": stage_run, "repro": stage_repro, "judge": stage_judge}[a.stage](a)


if __name__ == "__main__":
    main()
