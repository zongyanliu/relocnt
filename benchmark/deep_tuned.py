"""Robustness check for deep_matched.py: the same retrain with a gentler budget
(lr 3e-4, 60 epochs, patience 6).

Under linear.py's own settings the deep decoder early-stops at epoch 2, so a reviewer can
argue the matched protocol under-trains it. If a longer, gentler run still lands near 87,
the ablation does not depend on that choice.

The `deep` column shipped in history/x1b.tsv came from models/x1_final_2026-12-09, a
MULTI-TASK checkpoint: R2Net carries a 4-way localization head as well as the boundary
head, and it was trained on rows the linear readout never saw (those without a position
label). "Same features, same split, only the prediction layer differs" was therefore not
true of that column.

This file changes exactly one thing relative to linear.py: the module. Same pool, same
family-disjoint split, same rows (t >= 0 only), same three seeds, same AdamW settings,
same 40-epoch cap, same patience-3 early stopping on validation boundary cross-entropy,
same batching, same softmax-across-positions readout. The class head is left untrained
and unused, so the only supervision is the cleavage position.

  cd subcellular_localization
  PYTHONPATH=scripts python3 ../reloc_review_20261218/ismb/deep_matched.py
"""
from pathlib import Path
import numpy as np
import h5py, torch
import torch.nn.functional as F
import r2_train as r
import x1_train_final as x

out = Path(__file__).resolve().parent
torch.set_num_threads(2)
dev = "cuda"
pool, _ = r.load_split()
tr, va = x.split_families(pool.family.to_numpy())
y, t = r.targets(pool)
tr = tr[t[tr] >= 0]
va = va[t[va] >= 0]
tv = np.concatenate([tr, va])
names = [line[1:] for line in (out / 'eval.fa').read_text().splitlines()
         if line.startswith('>')]
assert not set(names).intersection(pool.sha)
N = len(tv) + len(names)
print('counts', len(tr), len(va), N, flush=True)
xx = np.zeros((N, 200, 1152), np.float16)
lengths = []
for ids, base, path in [(pool.id.iloc[tv], 0, 'r2'), (names, len(tv), 'x1')]:
    with h5py.File('data/processed/' + path + '_emb_esmc.h5', 'r') as f:
        for k, i in enumerate(ids):
            a = f[i][:200]
            lengths.append(len(a))
            xx[k + base, :len(a)] = a
X = torch.from_numpy(xx).to(dev).float()
L = torch.tensor(lengths, device=dev)
valid = torch.arange(200, device=dev)[None, :] < L[:, None]
valid[:, 0] = False
Y = torch.tensor(t[tv], device=dev)
assert (Y >= 1).all()
val = torch.arange(len(tr), len(tv), device=dev)
test = torch.arange(len(tv), N, device=dev)


def score(b):
    # R2Net masks positions outside 1..min(len,200)-1 itself, which is the same window
    # linear.py imposes with `valid`; assert that rather than trust it.
    bl = model(X[b], L[b])[1]
    assert bool((torch.isfinite(bl) == valid[b]).all())
    return bl


results = []
for seed in range(20261208, 20261211):
    torch.manual_seed(seed)
    model = r.R2Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    best, bad, best_sd = np.inf, 0, None
    for epoch in range(60):
        model.train()
        for b in torch.randperm(len(tr), device=dev).split(64):
            loss = F.cross_entropy(score(b), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = F.cross_entropy(torch.cat([score(b) for b in val.split(64)]), Y[val]).item()
            if v < best - 1e-6:
                best, bad = v, 0
                best_sd = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
            else:
                bad += 1
            if bad >= 6:
                break
        print(' ', seed, epoch + 1, round(v, 5), 'best' if bad == 0 else '', flush=True)
    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        results.append(torch.cat([score(b).softmax(1) for b in test.split(64)])
                       .float().cpu().numpy())
    print('seed done', seed, epoch + 1, best, flush=True)
np.savez_compressed(out / "deep_tuned.npz", ids=names, pb=np.stack(results))
print('wrote', out / 'deep_tuned.npz', flush=True)
