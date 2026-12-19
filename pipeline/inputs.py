from pathlib import Path
import hashlib
import pandas as pd

out = Path(__file__).resolve().parent
x1 = Path("reports/X1_external_20261209")
read = pd.read_table
a = read(x1/"candidates/candidates.tsv")
b = read(x1/"labels/x1b_labels.tsv")
x = read("reports/X5_20261210/scores.tsv").query("tier_P and element=='cTP'")
a = a[a.tier_P & a.cid.isin(set(b.cid)|set(x.cid))].copy()
assert len(a[a.cid.isin(b.cid)]) == 865
assert (a.seq.map(lambda s: hashlib.sha256(s.encode()).hexdigest()) == a.sha).all()
assert a.sha.is_unique
print(len(a))
def fasta(name, ids, seqs):
    with (out/name).open('w') as f:
        for ident, seq in zip(ids,seqs):
            f.write(f">{ident}\n{seq}\n")
fasta("eval.fa",a.sha,a.seq)
tr=read("models/x5_2026-12-10/embed_input.tsv").drop_duplicates('sha')
assert set(read("reports/X5_20261210/train/sites.tsv").sha)==set(tr.sha)
fasta("train5.fa",tr.sha,tr.seq)
