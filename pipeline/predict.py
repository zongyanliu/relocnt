"""Score precomputed, prefix-aligned ESM-C 600M residue embeddings. No class or cleavage inference."""
from pathlib import Path
import argparse,csv
import h5py
import numpy as np
BASE=Path(__file__).resolve().parent

def score(e,w):
    # Input starts at residue one and excludes padding and special tokens.
    if e.ndim!=2 or e.shape[1]!=1152 or not 2<=len(e)<=200 or not np.isfinite(e).all():
        raise ValueError('Expected 2–200 finite rows of 1152 features.')
    x=np.pad(e.astype('float32'),((7,7),(0,0)))
    logits=np.einsum('ldk,mdk->ml',np.lib.stride_tricks.sliding_window_view(x,15,axis=0),w[:,0],optimize=True)[:,1:]
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p=(p/p.sum(axis=1,keepdims=True)).mean(axis=0)
    return int(p.argmax()+2),float(p.max())

def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('h5',type=Path,help='One residue-by-feature array per key')
    cli.add_argument('out',type=Path,help='New tab-delimited file')
    cli.add_argument('--keys',type=Path,help='Optional FASTA whose first header tokens select HDF5 keys')
    args=cli.parse_args()
    w=np.load(BASE/'head15.npz')['weights']
    assert w.shape==(3,1,1152,15)
    with h5py.File(args.h5,'r') as h, args.out.open('x',newline='') as dst:
        keys=list(h) if args.keys is None else [l[1:].split()[0] for l in args.keys.read_text().splitlines() if l.startswith('>')]
        out=csv.writer(dst,delimiter='\t',lineterminator='\n')
        out.writerow(['key','observed_start_prediction_1based','peak_score'])
        for key in keys:
            site,conf=score(h[key][:200],w)
            out.writerow([key,site,f'{conf:.8f}'])
if __name__=='__main__': run()
