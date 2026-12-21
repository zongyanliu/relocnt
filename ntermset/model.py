"""Position scoring head. One sigmoid per residue, no class head and no CRF."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WINDOW = 260
D_IN = 1152


class CleaveHead(nn.Module):
    def __init__(self, d_in=D_IN, d=128, kernel=9, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.conv = nn.Conv1d(d, d, kernel_size=kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.cleave = nn.Linear(d, 1)

    def forward(self, x):
        h = self.proj(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm(h)))
        return self.cleave(h).squeeze(-1)


def load_heads(directory, device="cpu"):
    paths = sorted(directory.glob("head_seed*.pt"))
    if not paths:
        raise FileNotFoundError(f"no head_seed*.pt in {directory}")
    nets = []
    for p in paths:
        net = CleaveHead().to(device)
        net.load_state_dict(torch.load(p, map_location=device))
        net.eval()
        nets.append(net)
    return nets


def posterior(nets, emb):
    """Mean per-residue sigmoid over the released seeds.

    emb is a residue-by-feature array starting at residue one, with no special tokens.
    Returns one probability per residue, truncated to WINDOW.
    """
    n = min(len(emb), WINDOW)
    if emb.ndim != 2 or emb.shape[1] != D_IN:
        raise ValueError(f"expected an n-by-{D_IN} array, got {emb.shape}")
    x = torch.from_numpy(np.ascontiguousarray(emb[:n], dtype="float32"))[None]
    out = []
    with torch.no_grad():
        for net in nets:
            dev = next(net.parameters()).device
            lg = net(x.to(dev))[0, :n].cpu().numpy()
            out.append(1.0 / (1.0 + np.exp(-np.clip(lg, -60, 60))))
    return np.mean(out, axis=0)
