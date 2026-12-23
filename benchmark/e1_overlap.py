"""E1 step 4: how much of the 166-protein panel is homologous to MULoc-target's
published training data. Needs no model weights.

Sources inside the MUTarget repo (commit cbb1c41):
  data/parsed_EC7_v2/fasta/type/*.fasta   the EC7 training set, by signal type
  data/SortingSignalsSwissprot.csv        the DeepLoc2 sorting-signal set

Same rule as the panel's own exclusion: bidirectional DIAMOND 2.1.9 and MMseqs2,
identity >= 30%, both-side coverage >= 50%, E <= 1e-5, plus exact sequence identity.
Set MUTARGET_REPO and NTERMSET_PANEL_FA.
"""
import os, pathlib, subprocess, sys
import pandas as pd
REPO = pathlib.Path(os.environ.get('MUTARGET_REPO', 'mutarget'))
PANEL = pathlib.Path(os.environ['NTERMSET_PANEL_FA'])
W = pathlib.Path(os.environ.get('E1_WORK', 'e1_work')); W.mkdir(exist_ok=True)
DM = os.environ.get('DIAMOND', '/programs/diamond-2.1.9/diamond')
MM = os.environ.get('MMSEQS', '/programs/mmseqs-avx2-18/bin/mmseqs')
COLS = 'q s ident qa qb qlen sa sb slen e'.split()

def keep(f):
    z = pd.read_table(f, header=None, names=COLS)
    return z[(z.ident >= 30) & (z.e <= 1e-5)
             & (2 * ((z.qb - z.qa).abs() + 1) >= z.qlen)
             & (2 * ((z.sb - z.sa).abs() + 1) >= z.slen)]

def pairwise(name, subject):
    """Panel against one subject set, both directions, both tools."""
    f = 'qseqid sseqid pident qstart qend qlen sstart send slen evalue'.split()
    for a, b, tag in [(PANEL, subject, 'fwd'), (subject, PANEL, 'rev')]:
        subprocess.run([DM, 'makedb', '--in', str(b), '-d', str(W / f'{name}{tag}db'),
                        '--quiet'], check=True)
        subprocess.run([DM, 'blastp', '-q', str(a), '-d', str(W / f'{name}{tag}db'),
                        '--outfmt', '6', *f, '--max-target-seqs', '0', '-e', '1e-3',
                        '--quiet', '-o', str(W / f'{name}{tag}.dm')], check=True)
        subprocess.run([MM, 'easy-search', str(a), str(b), str(W / f'{name}{tag}.mm'),
                        str(W / 'tmp'), '--format-output',
                        'query,target,pident,qstart,qend,qlen,tstart,tend,tlen,evalue',
                        '-e', '1e-3', '-v', '1'], check=True, stdout=subprocess.DEVNULL)
    out = set()
    for tag in ('fwd', 'rev'):
        for tool in ('dm', 'mm'):
            z = keep(W / f'{name}{tag}.{tool}')
            out |= set(z.q if tag == 'fwd' else z.s)
    return out
