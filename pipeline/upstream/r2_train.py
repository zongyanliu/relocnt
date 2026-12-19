#!/usr/bin/env python3
"""R2 training (spec docs/prereg/specs/2026-12-08-R2-measured-presequence-cleavage.md, commit b606666).

Stages (each refuses to start unless the previous gate passed):
  embed  ESM-C 600M last-layer residue embeddings (first 1,022 residues, fp16) for every pool sequence, keyed by id.
         Sequences already embedded for R1 are copied from r1_emb_esmc.h5 by exact sequence match.
         Gate E0 (as R1, incl. deviation D4) on the 20 R1 reference proteins before any new embedding;
         gate S2: 5 copied sequences re-embedded, min per-residue cosine >= 0.999, and a 1-residue shift must drop
         the mean cosine below 0.9.
  s3     V5 label permutation (spec S3): 5 folds x 3 permutations; must pass before `run`.
  run    5 folds x 3 seeds; writes test-fold predictions (averaged over seeds).

Model (spec section 3): Conv1d(1152->256,k15)-GELU-Conv1d(256->256,k15)-GELU-BiLSTM(128 x 2);
  class head: attention pooling over residues 1..200 -> {NEG, SP, mTP, cTP};
  boundary head: per-residue logit, softmax over 1-based positions 2..min(L,200); target = first mature residue.
  loss = CE(class) + CE(boundary, rows with a boundary label); AdamW 1e-3, wd 1e-2, batch 32, <= 40 epochs,
  early stop when validation loss has not improved for 3 epochs; seeds SEED+{0,1,2}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SPL = Path("data/processed/r2_splits")
SEED = 20261208
MAXLEN, BMAX, D = 1022, 200, 1152
CLS = {"NEG": 0, "SP": 1, "mTP": 2, "cTP": 3}
OUTD = Path("reports/R2_measured_cleavage_20261208")


# ------------------------------------------------------------------ model
class R2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(D, 256, 15, padding=7)
        self.c2 = nn.Conv1d(256, 256, 15, padding=7)
        self.lstm = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.att = nn.Linear(256, 1)
        self.cls = nn.Linear(256, 4)
        self.bnd = nn.Linear(256, 1)

    def forward(self, x, lengths):
        """x: (B, T, 1152) float, zero-padded; lengths: (B,) long. Returns class logits (B,4), boundary logits (B,T)
        with -inf outside the allowed 0-based indices 1..min(L,200)-1, i.e. 1-based positions 2..min(L,200)."""
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device)[None, :]
        valid = pos < lengths[:, None]
        vm = valid[:, None, :].to(x.dtype)
        h = Fn.gelu(self.c1(x.transpose(1, 2) * vm)) * vm        # padding stays exactly zero after every conv
        h = (Fn.gelu(self.c2(h)) * vm).transpose(1, 2)
        p = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(p)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=T)
        win = valid & (pos < BMAX)
        a = self.att(h).squeeze(-1).masked_fill(~win, float("-inf"))
        pooled = (torch.softmax(a, 1)[..., None] * h).sum(1)
        bmask = win & (pos >= 1)
        b = self.bnd(h).squeeze(-1).masked_fill(~bmask, float("-inf"))
        return self.cls(pooled), b


def loss_fn(cl, bl, y, t):
    """t: 0-based index of the first mature residue, -1 when there is no boundary label."""
    loss = Fn.cross_entropy(cl, y)
    m = t >= 0
    if m.any():
        loss = loss + Fn.cross_entropy(bl[m], t[m])
    return loss


# ------------------------------------------------------------------ data
def load_split():
    P = pd.read_csv(SPL / "pool.tsv", sep="\t")
    F = pd.read_csv(SPL / "folds.tsv", sep="\t")
    return P, F


def targets(P):
    y = P.element.map(CLS).to_numpy()
    t = np.where(P.boundary.to_numpy(), P.mature.fillna(0).to_numpy().astype(int) - 1, -1)
    return y, t


def batches(idx, lengths, bs, rng):
    """Length-bucketed batches in random order."""
    idx = np.asarray(idx)
    o = idx[np.argsort(lengths[idx] + rng.random(len(idx)), kind="stable")]
    bl = [o[i:i + bs] for i in range(0, len(o), bs)]
    rng.shuffle(bl)
    return bl


def pack(b, E, lengths, device):
    T = int(lengths[b].max())
    x = torch.zeros(len(b), T, D, dtype=torch.float32)
    for i, j in enumerate(b):
        x[i, :lengths[j]] = torch.from_numpy(E[j].astype(np.float32))
    return x.to(device), torch.as_tensor(lengths[b], dtype=torch.long, device=device)


def fit(tr, va, E, lengths, y, t, seed, device, log=None, max_epochs=40, patience=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = R2Net().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    yt, tt = torch.as_tensor(y, device=device), torch.as_tensor(t, device=device)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(max_epochs):
        m.train()
        for b in batches(tr, lengths, 32, rng):
            x, L = pack(b, E, lengths, device)
            cl, bl = m(x, L)
            loss = loss_fn(cl, bl, yt[b], tt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in batches(va, lengths, 64, np.random.default_rng(0)):
                x, L = pack(b, E, lengths, device)
                cl, bl = m(x, L)
                tot += float(loss_fn(cl, bl, yt[b], tt[b])) * len(b)
                n += len(b)
        vl = tot / n
        if log is not None:
            log.append((ep, vl))
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    return m


def predict(m, ids, E, lengths, device):
    """Returns class probabilities (n,4) and boundary probabilities over 1-based positions 1..BMAX (n,BMAX)."""
    m.eval()
    P, Bp = np.zeros((len(ids), 4)), np.zeros((len(ids), BMAX))
    with torch.no_grad():
        for s in range(0, len(ids), 64):
            b = np.asarray(ids[s:s + 64])
            x, L = pack(b, E, lengths, device)
            cl, bl = m(x, L)
            P[s:s + len(b)] = torch.softmax(cl, 1).cpu().numpy()
            pb = torch.softmax(bl, 1).cpu().numpy()
            w = min(BMAX, pb.shape[1])
            Bp[s:s + len(b), :w] = pb[:, :w]
    return P, Bp


def permute_v5(y, t, lengths, idx, rng):
    """Spec S3 (V5): permute labels among the training rows; every non-negative row's boundary target is moved to a
    random allowed position (0-based 1..min(L,200)-1), so no label block stays anchored at the N-terminus."""
    y2, t2 = y.copy(), t.copy()
    perm = rng.permutation(idx)
    y2[idx], t2[idx] = y[perm], t[perm]
    for j in idx:
        if t2[j] >= 0:
            hi = min(int(lengths[j]), BMAX)
            t2[j] = int(rng.integers(1, hi)) if hi > 1 else -1
    return y2, t2


# ------------------------------------------------------------------ metrics used by the gates
def ap(score, pos):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(pos, score))


def boundary_acc(Bp, mature):
    pred = Bp.argmax(1) + 1
    return float((np.abs(pred - mature) <= 2).mean())


# ------------------------------------------------------------------ stages
def stage_embed(a):
    sys.path.insert(0, str(Path(a.repo) / "scripts"))
    from extract_embeddings import embed_batch, load_model
    P, _ = load_split()
    r1 = pd.read_csv(Path(a.repo) / "data/processed/r1_splits/proteins.tsv", sep="\t")
    seq2acc = {s[:MAXLEN] + f"|{len(s)}": acc for acc, s in zip(r1.acc, r1.sequence)}
    kind, tok, mod, _ = load_model("esmc", a.device)
    rows = []
    with h5py.File(Path(a.repo) / "data/processed/r1_e0_ref.h5", "r") as h, torch.inference_mode():
        for k in h.keys():
            s = h[k].attrs["sequence"]
            e = embed_batch(kind, tok, mod, [s[:MAXLEN]], a.device, MAXLEN)[0].astype(np.float32)
            r = h[k][:].astype(np.float32)
            cos = (e * r).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(r, axis=1)
            rows.append((k, float(np.abs(e - r).max()), float(cos.min())))
    bad = [k for k, d, c in rows if not (d < 1e-2 or (c >= 0.999 and d < 0.05))]
    print(f"E0: {len(rows)} proteins, max|diff| {max(d for _, d, _ in rows):.3e}, failing {bad}", flush=True)
    if bad:
        sys.exit("E0 FAILED")
    out = Path(a.emb)
    copied = 0
    with h5py.File(Path(a.repo) / "data/processed/r1_emb_esmc.h5", "r") as src, h5py.File(out, "a") as f:
        for r in P.itertuples():
            if r.id in f:
                continue
            acc = seq2acc.get(r.seq[:MAXLEN] + f"|{len(r.seq)}")
            if acc is not None and acc in src:
                f.create_dataset(r.id, data=src[acc][:])
                copied += 1
    # S2: re-embed 5 copied sequences
    with h5py.File(out, "r") as f:
        cand = [r for r in P.itertuples() if (r.seq[:MAXLEN] + f"|{len(r.seq)}") in seq2acc and r.id in f][:5]
        s2 = []
        with torch.inference_mode():
            for r in cand:
                e = embed_batch(kind, tok, mod, [r.seq[:MAXLEN]], a.device, MAXLEN)[0].astype(np.float32)
                c = f[r.id][:].astype(np.float32)
                cos = (e * c).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(c, axis=1)
                sh = (e[1:] * c[:-1]).sum(1) / np.linalg.norm(e[1:], axis=1) / np.linalg.norm(c[:-1], axis=1)
                s2.append((r.id, float(cos.min()), float(sh.mean())))
    print("S2:", s2, flush=True)
    if len(s2) < 5 or not all(c >= 0.999 and sh < 0.9 for _, c, sh in s2):
        sys.exit("S2 FAILED")
    t0 = time.time()
    with torch.inference_mode(), h5py.File(out, "a") as f:
        todo = [r for r in P.itertuples() if r.id not in f]
        for n, r in enumerate(todo):
            e = embed_batch(kind, tok, mod, [r.seq[:MAXLEN]], a.device, MAXLEN)[0]
            assert e.shape == (min(len(r.seq), MAXLEN), D), (r.id, e.shape)
            f.create_dataset(r.id, data=e)
            if n % 500 == 0:
                print(f"embed {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    with h5py.File(out, "r") as f:
        miss = [r.id for r in P.itertuples() if r.id not in f or f[r.id].shape[0] != min(r.length, MAXLEN)]
    print(f"embeddings: {len(P)} expected, copied from R1 {copied}, missing/wrong length {len(miss)}", flush=True)
    if miss:
        sys.exit("embedding file incomplete")
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "embed.json").write_text(json.dumps(dict(E0=rows, S2=s2, copied=copied, n=len(P)), indent=1) + "\n")


def load_all(a):
    P, F = load_split()
    with h5py.File(a.emb, "r") as f:
        E = [f[i][:] for i in P.id]
    lengths = np.array([e.shape[0] for e in E])
    y, t = targets(P)
    return P, F, E, lengths, y, t


def fold_index(P, F, fold):
    pos = {i: k for k, i in enumerate(P.id)}
    d = F[F.fold == fold]
    return [np.array([pos[i] for i in d[d.role == r].id]) for r in ("train", "val", "test")]


def stage_s3(a):
    P, F, E, lengths, y, t = load_all(a)
    res, ok = [], True
    for fold in sorted(F.fold.unique()):
        tr, va, te = fold_index(P, F, fold)
        neg = y[te] == 0
        for i in range(3):
            rng = np.random.default_rng(SEED + 200 + i)
            trva = np.concatenate([tr, va])
            y2, t2 = permute_v5(y, t, lengths, trva, rng)
            m = fit(tr, va, E, lengths, y2, t2, SEED + i, a.device)
            Pp, Bp = predict(m, te, E, lengths, a.device)
            for el, c in (("SP", 1), ("mTP", 2), ("cTP", 3)):
                sel = neg | (y[te] == c)
                if (y[te][sel] == c).sum() == 0:
                    continue
                v = ap(Pp[sel, c], y[te][sel] == c)
                frac = float((y[te][sel] == c).mean())
                good = abs(v - frac) <= 0.067
                res.append(dict(fold=int(fold), perm=i, kind=f"AP_{el}", value=v, ref=frac, ok=good))
                ok &= good
            for el, c in (("mTP", 2), ("cTP", 3)):
                ev = te[(y[te] == c) & P.eval_ok.to_numpy()[te]]
                if len(ev) == 0:
                    continue
                sub = np.isin(te, ev)
                med = int(np.median(t[tr][(y[tr] == c) & (t[tr] >= 0)]) + 1)
                base = float((np.abs(med - (t[ev] + 1)) <= 2).mean())
                v = boundary_acc(Bp[sub], t[ev] + 1)
                good = abs(v - base) <= 0.05
                res.append(dict(fold=int(fold), perm=i, kind=f"boundary_{el}", value=v, ref=base, ok=good))
                ok &= good
            print(json.dumps(res[-5:]), flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "s3.json").write_text(json.dumps(dict(passed=bool(ok), rows=res), indent=1) + "\n")
    print("S3", "PASSED" if ok else "FAILED", flush=True)
    if not ok:
        sys.exit("S3 FAILED - real scores are not computed")


def stage_run(a):
    if a.s3_pending:
        # deviation D1: training may start while S3 runs; r2_eval endpoints still refuses to score until S3 / S3' passes
        print("S3 pending: training only, no score is computed here", flush=True)
    else:
        s3 = json.loads((OUTD / "s3.json").read_text())
        if not s3["passed"]:
            sys.exit("S3 did not pass")
    P, F, E, lengths, y, t = load_all(a)
    out = []
    logs = {}
    for fold in sorted(F.fold.unique()):
        tr, va, te = fold_index(P, F, fold)
        Ps, Bs = [], []
        for i in range(3):
            lg = []
            m = fit(tr, va, E, lengths, y, t, SEED + i, a.device, log=lg)
            logs[f"{fold}_{i}"] = lg
            Pp, Bp = predict(m, te, E, lengths, a.device)
            Ps.append(Pp); Bs.append(Bp)
        Pm, Bm = np.mean(Ps, 0), np.mean(Bs, 0)
        for k, j in enumerate(te):
            out.append(dict(id=P.id[j], fold=int(fold), p_NEG=Pm[k, 0], p_SP=Pm[k, 1], p_mTP=Pm[k, 2], p_cTP=Pm[k, 3],
                            pred_mature=int(Bm[k].argmax() + 1), p_pred_mature=float(Bm[k].max())))
        print(f"fold {fold} done", flush=True)
    pd.DataFrame(out).to_csv(OUTD / "test_predictions.tsv", sep="\t", index=False)
    (OUTD / "train_logs.json").write_text(json.dumps(logs) + "\n")


def selftest(device="cpu"):
    torch.manual_seed(0)
    m = R2Net().to(device)
    x = torch.randn(3, 250, D, device=device)
    L = torch.tensor([250, 120, 30], device=device)
    x[1, 120:] = 0
    x[2, 30:] = 0                                             # as pack() builds batches
    cl, bl = m(x, L)
    ok = [cl.shape == (3, 4), bl.shape == (3, 250),
          torch.isinf(bl[0, 0]).item() and torch.isfinite(bl[0, 1]).item() and torch.isinf(bl[0, 200]).item(),
          torch.isfinite(bl[1, 119]).item() and torch.isinf(bl[1, 120]).item(),
          torch.isinf(bl[2, 30:]).all().item()]
    # padding invariance: the same sequence alone or padded in a batch gives the same output
    cl1, bl1 = m(x[1:2, :120], L[1:2])
    ok.append(torch.allclose(cl1, cl[1:2], atol=1e-4) and torch.allclose(bl1[0, :120], bl[1, :120], atol=1e-4))
    y = np.array([0, 2, 3, 1]); t = np.array([-1, 30, 50, 20]); lengths = np.array([100, 300, 150, 60])
    y2, t2 = permute_v5(y, t, lengths, np.arange(4), np.random.default_rng(1))
    ok.append(sorted(y2) == sorted(y) and all((tt == -1) == (yy == 0) for yy, tt in zip(y2, t2))
              and all(tt < min(l, BMAX) for tt, l in zip(t2, lengths)))
    # tiny learning check: boundary at a fixed signal position is learned
    rng = np.random.default_rng(0)
    E = [rng.standard_normal((80, D)).astype(np.float16) for _ in range(64)]
    tt = np.array([int(rng.integers(10, 60)) for _ in range(64)])
    for e, p in zip(E, tt):
        e[p, :50] += 6.0
    yy = np.full(64, 2)
    mdl = fit(np.arange(48), np.arange(48, 64), E, np.full(64, 80), yy, tt, 0, device, max_epochs=25, patience=25)
    _, Bp = predict(mdl, np.arange(48, 64), E, np.full(64, 80), device)
    ok.append(boundary_acc(Bp, tt[48:64] + 1) >= 0.8)
    print("r2_train selftest:", sum(ok), "/", len(ok), ok)
    return all(ok)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("stage", choices=["selftest", "embed", "s3", "run"])
    ap_.add_argument("--device", default="cuda")
    ap_.add_argument("--s3-pending", action="store_true", help="deviation D1: train before the S3 gate is decided")
    ap_.add_argument("--emb", default="data/processed/r2_emb_esmc.h5")
    ap_.add_argument("--repo", default=os.environ.get("RELOC_REPO", "."),
                     help="project copy holding extract_embeddings.py, r1_e0_ref.h5, r1_emb_esmc.h5, r1_splits")
    a = ap_.parse_args()
    if not selftest("cuda" if a.stage != "selftest" and torch.cuda.is_available() else "cpu"):
        sys.exit("selftest FAILED")
    {"selftest": lambda _: None, "embed": stage_embed, "s3": stage_s3, "run": stage_run}[a.stage](a)


if __name__ == "__main__":
    main()
