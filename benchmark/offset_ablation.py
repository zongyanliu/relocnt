"""Task 2: what each offset of the width-15 window actually contributes.

Fig. 2b currently plots the L2 norm of the learned weights per offset, which says how
large a parameter is, not what it does. This zeroes one offset at a time in the released
head and recomputes the exact-match count on the 166-protein panel, which is the quantity
the figure claims to be about.

Run in study/.
"""
import os
import pathlib
import h5py
import numpy as np
import pandas as pd
import homology_recheck as H

ISMB = pathlib.Path(os.environ.get('NTERMSET_PREDICTIONS', 'predictions'))
EMB = pathlib.Path(os.environ.get('NTERMSET_EMBEDDINGS', 'x1_emb_esmc.h5'))
T, W, PAD = 200, 15, 7


def load(keys16):
    """Embeddings for the panel, first 200 residues, keyed by sha256(seq)[:16]."""
    X = np.zeros((len(keys16), T, 1152), np.float32)
    L = np.zeros(len(keys16), int)
    order = {k: i for i, k in enumerate(keys16)}
    with h5py.File(EMB, 'r') as f:
        for full in f.keys():
            i = order.get(full[:16])
            if i is None:
                continue
            a = f[full][:T]
            L[i] = len(a)
            X[i, :len(a)] = a
    assert (L > 0).all(), 'some panel protein is missing from the embedding store'
    return X, L


def predict(X, L, w):
    """w: (seeds, 1152, 15). Mean softmax over seeds, then argmax -> 1-based position."""
    pad = np.zeros((X.shape[0], T + 2 * PAD, 1152), np.float32)
    pad[:, PAD:PAD + T] = X
    pos = np.arange(T)
    valid = (pos[None, :] < L[:, None])
    valid[:, 0] = False
    probs = np.zeros((X.shape[0], T))
    for ws in w:
        s = np.zeros((X.shape[0], T), np.float32)
        for k in range(W):
            s += np.einsum('ntc,c->nt', pad[:, k:k + T], ws[:, k])
        s = np.where(valid, s, -np.inf)
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        probs += e / e.sum(axis=1, keepdims=True)
    return probs.argmax(axis=1) + 1


def main():
    z, lens = H.panel()
    keys = list(z.key)
    w = np.load(ISMB / 'head15.npz')['weights'][:, 0]          # (3, 1152, 15)
    X, L = load(keys)

    def exact(pred):
        return sum(H.hit(p, y, lens[k], 0) for k, p, y in zip(keys, pred, z.pos))

    base_pred = predict(X, L, w)
    base = exact(base_pred)
    print(f'full window: {base}/{len(z)} exact')
    agree = int((base_pred == z.linear.to_numpy()).sum())
    print(f'reproduces the archived linear column: {agree}/{len(z)}')
    assert base == 85 and agree == len(z), 'recomputation does not match the release'

    rows = []
    for k in range(W):
        w2 = w.copy()
        w2[:, :, k] = 0
        pred = predict(X, L, w2)
        e = exact(pred)
        rows.append(dict(offset=k - PAD, exact=e, drop=base - e,
                         moved=int((pred != base_pred).sum())))
        print(f'  offset {k - PAD:+3d}  exact {e:3d}  drop {base - e:+3d}  '
              f'top-1 moved on {rows[-1]["moved"]:3d}/{len(z)}')

    t = pd.DataFrame(rows)
    t.insert(0, 'base_exact', base)
    t.to_csv('results/offset_ablation.tsv', sep='\t', index=False)
    print('\nlargest drops:')
    print(t.sort_values('drop', ascending=False).head(5).to_string(index=False))


if __name__ == '__main__':
    main()
