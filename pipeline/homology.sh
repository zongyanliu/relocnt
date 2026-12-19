#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3
dm=../../dm1/vendor/deepmat/data/targetp.fasta
for name in train5 dm; do
    target=$dm
    if [ "$name" = train5 ]; then target=train5.fa; fi
    "${DIAMOND:-diamond}" makedb --in "$target" -d "$name" --threads 3
    "${DIAMOND:-diamond}" blastp --more-sensitive --query eval.fa -d "$name" --threads 3 --evalue 1e-5 --max-target-seqs 0 --outfmt 6 qseqid sseqid pident qstart qend qlen sstart send slen evalue --out "$name.diamond"
    "${MMSEQS:-mmseqs}" easy-search eval.fa "$target" "$name.mmseqs" "tmp-$name" --threads 3 -s 7.5 -e 1e-5 -a --max-seqs 2000 --format-output query,target,pident,qstart,qend,qlen,tstart,tend,tlen,evalue
done
