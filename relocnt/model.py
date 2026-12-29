"""Position scoring head: a single linear convolution over ESM-C residue features.

The released head is `nn.Conv1d(1152, 1, 15, padding=7, bias=False)` with no bias and no
nonlinearity, so the only trainable parameters are the 17,280 weights of one 15-residue
window. Scores are turned into a distribution over candidate positions with a softmax
across positions, not a per-residue sigmoid.

Coordinates. The array index is zero-based and position index ``j`` denotes mature first
residue ``j + 1`` in one-based sequence coordinates. Index 0 is never a candidate, so the
head can only propose mature starts in [2, WINDOW]. This differs from the per-residue
cleavage head released earlier, which scored the last residue of the transit peptide and
therefore mapped ``j`` to ``j + 2``; the two conventions are one residue apart and must not
be mixed.
"""
import numpy as np
import torch
import torch.nn.functional as F

WINDOW = 200
D_IN = 1152
KERNEL = 15


def load_readout(directory):
    """Return the released seed weights as a (seeds, 1, D_IN, KERNEL) float32 array."""
    path = directory / "head15.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no head15.npz in {directory}")
    with np.load(path, allow_pickle=False) as data:
        w = data["weights"]
    if w.ndim != 4 or not len(w) or w.shape[1:] != (1, D_IN, KERNEL):
        raise ValueError(f"expected (seeds, 1, {D_IN}, {KERNEL}) weights, got {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("Readout weights must be finite")
    return np.ascontiguousarray(w, dtype="float32")


def position_probabilities(weights, embeddings):
    """Mean softmax over candidate positions for a batch of proteins.

    embeddings is a sequence of residue-by-feature arrays starting at residue one, with the
    language model's special tokens already removed. Each is zero-padded to WINDOW so that
    the convolution sees the same padding it saw in training. Returns an (n, WINDOW) array
    whose column j scores mature first residue j + 1; invalid positions are exactly zero.
    """
    n = len(embeddings)
    if n == 0:
        return np.zeros((0, WINDOW), dtype="float32")
    xx = np.zeros((n, WINDOW, D_IN), dtype="float16")
    lengths = []
    for k, a in enumerate(embeddings):
        a = np.asarray(a)[:WINDOW]
        if a.ndim != 2 or a.shape[1] != D_IN:
            raise ValueError(f"expected an n-by-{D_IN} array, got {a.shape}")
        lengths.append(len(a))
        xx[k, :len(a)] = a
    if not np.isfinite(xx).all():
        raise ValueError("Non-finite residue features. Check the HDF5 file or encoder precision.")
    x = torch.from_numpy(xx).float().transpose(1, 2)
    valid = torch.arange(WINDOW)[None, :] < torch.tensor(lengths)[:, None]
    valid[:, 0] = False
    if not valid.any(dim=1).all():
        short = [i for i, v in enumerate(valid.any(dim=1).tolist()) if not v]
        raise ValueError(f"{len(short)} sequence(s) too short to hold a candidate position")
    out = []
    with torch.no_grad():
        for w in weights:
            s = F.conv1d(x, torch.from_numpy(w), padding=KERNEL // 2).squeeze(1)
            out.append(s.masked_fill(~valid, -torch.inf).softmax(1).numpy())
    return np.mean(out, axis=0)


def rank_positions(probs, top):
    """Return the highest-scoring mature start positions, best first, as one-based positions.

    Ties are broken towards the N-terminus, which matches the most upstream convention used
    for the primary reference in the evaluation.
    """
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite site scores")
    candidates = np.flatnonzero(probs > 0)
    if not len(candidates):
        raise ValueError("No valid sites to rank")
    order = candidates[np.argsort(-probs[candidates], kind="stable")[:top]]
    return [int(j) + 1 for j in order], [float(probs[j]) for j in order]
