"""Predict one-based mature starts for plant precursors of known organellar localization."""

import argparse
from contextlib import ExitStack, contextmanager
import gzip
from itertools import islice
from pathlib import Path
import sys

import h5py
import numpy as np

from . import __version__
from .devices import describe, select_device
from .encoder import Encoder, MAX_LEN
from .model import WINDOW, load_readout, position_probabilities, rank_positions
from .paths import find_data


def read_fasta(path):
    """Read plain or gzipped protein FASTA. The first word is the HDF5 key."""
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    seen = set()
    name, buf = None, []

    def record():
        sequence = "".join(buf).upper().removesuffix("*")
        if len(sequence) < 2 or not sequence.isascii() or not sequence.isalpha():
            raise ValueError(f"{name}: expected at least two amino-acid letters without gaps")
        return name, sequence

    with opener(path, "rt", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield record()
                fields = line[1:].split()
                if not fields:
                    raise ValueError(f"Missing FASTA identifier on line {line_no}")
                name, buf = fields[0], []
                if name in seen:
                    raise ValueError(f"Duplicate FASTA identifier: {name}")
                seen.add(name)
            elif name is None:
                raise ValueError(f"Expected a FASTA header on line {line_no}")
            else:
                buf.append("".join(line.split()))
    if name is None:
        raise ValueError("No FASTA records found")
    yield record()


def windows(records, size):
    it = iter(records)
    while group := list(islice(it, size)):
        yield group


def batches(entries, size):
    """Group similar lengths within a bounded window, with short inputs run singly."""
    order = sorted(range(len(entries)), key=lambda i: min(len(entries[i][1]), MAX_LEN))
    split = sum(len(entries[i][1]) < 128 for i in order)
    for i in order[:split]:
        yield [i]
    yield from windows(order[split:], size)


def cached_features(h5, entries):
    for name, seq in entries:
        if name not in h5:
            raise ValueError(f"No HDF5 features for {name!r}. Check FASTA identifiers.")
        n = min(WINDOW, len(seq))
        dataset = h5[name]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 2 or len(dataset) < n:
            raise ValueError(f"{name}: expected a residue matrix with at least {n} rows")
        yield dataset[:n]


def scores(records, weights, batch_size, cache, encoder):
    if cache is not None:
        for entries in windows(records, 32):
            features = list(cached_features(cache, entries))
            yield from zip(entries, position_probabilities(weights, features), strict=True)
        return
    for entries in windows(records, 512 if batch_size > 1 else 1):
        results = [None] * len(entries)
        for indices in batches(entries, batch_size):
            features = encoder([entries[i][1] for i in indices])
            probs = position_probabilities(weights, features)
            for i, row in zip(indices, probs, strict=True):
                results[i] = row
        yield from zip(entries, results, strict=True)


HEADER = ("protein", "length", "mature_start", "score", "alternatives", "alt_scores",
          "mature_length", "mature_sequence")


def write_prediction(tsv, fasta, record, probs, top):
    name, seq = record
    sites, values = rank_positions(probs, min(top, len(seq) - 1))
    site = sites[0]
    mature = seq[site - 1:]
    fields = [name, str(len(seq)), str(site), f"{values[0]:.6f}",
              ",".join(map(str, sites[1:])), ",".join(f"{s:.6f}" for s in values[1:]),
              str(len(mature)), mature]
    print("\t".join(fields), file=tsv)
    if fasta is not None:
        print(f">{name} mature_start={site}", file=fasta)
        for i in range(0, len(mature), 60):
            print(mature[i:i + 60], file=fasta)


@contextmanager
def output(path):
    """Reserve a new path. Remove only our own incomplete file if processing fails."""
    handle = path.open("x", encoding="utf-8", newline="")
    try:
        with handle:
            yield handle
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(args):
    if args.example:
        example = find_data("example")
        args.fasta = example / "plant_example.fasta"
        args.embeddings = example / "plant_example_embeddings.h5"
    weights = load_readout(args.release or find_data("release"))
    if args.mature_fasta and args.mature_fasta.resolve() == args.out.resolve():
        raise ValueError("--out and --mature-fasta must use different paths")
    for path in (args.out, args.mature_fasta):
        if path and path.exists():
            raise FileExistsError(f"{path} already exists. Choose a new output path.")
    records = read_fasta(args.fasta)
    with ExitStack() as stack:
        stack.callback(records.close)
        cache, encoder = None, None
        if args.embeddings:
            cache = stack.enter_context(h5py.File(args.embeddings, "r"))
            print("Scoring cached embeddings on CPU", file=sys.stderr)
        else:
            device = select_device(args.device)
            print(f"ESM-C 600M on {device} / readout on CPU", file=sys.stderr)
            encoder = Encoder(device, args.local_esmc)
        tsv = stack.enter_context(output(args.out))
        fasta = stack.enter_context(output(args.mature_fasta)) if args.mature_fasta else None
        print("\t".join(HEADER), file=tsv)
        count = 0
        for record, probs in scores(records, weights, args.batch_size, cache, encoder):
            write_prediction(tsv, fasta, record, probs, args.top)
            count += 1
    print(f"{count} protein(s) scored into {args.out}")
    if fasta is not None:
        print(f"Mature sequences written to {args.mature_fasta}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="relocnt", description=__doc__)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--devices", action="store_true", help="show encoder backends and exit")
    ap.add_argument("--example", action="store_true", help="run the bundled offline example")
    ap.add_argument("fasta", type=Path, nargs="?", help="protein FASTA, optionally .gz")
    ap.add_argument("--out", type=Path, help="new TSV path (required for predictions)")
    ap.add_argument("--mature-fasta", type=Path, help="also write mature sequences to a new FASTA")
    ap.add_argument("--top", type=int, default=5, help="number of sites including the best (default 5)")
    ap.add_argument("--release", type=Path, help="directory containing an alternative head15.npz")
    ap.add_argument("--embeddings", type=Path, help="HDF5 residue features keyed by FASTA ID")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda[:N], rocm[:N], mps or xpu[:N]")
    ap.add_argument("--batch-size", type=int, default=1, help="maximum sequences per encoder call (default 1)")
    ap.add_argument("--local-esmc", type=Path, help="local ESM-C 600M model directory or legacy .pth")
    args = ap.parse_args(argv)
    if args.devices:
        describe()
        return
    if args.example == bool(args.fasta) or not args.out:
        ap.error("provide either a FASTA path or --example, plus --out FILE")
    if args.example and args.embeddings:
        ap.error("--example already supplies its own embeddings")
    if (args.example or args.embeddings) and (args.local_esmc or args.device not in ("auto", "cpu") or args.batch_size != 1):
        ap.error("cached features use the CPU readout only. Omit the encoder options.")
    if min(args.top, args.batch_size) < 1:
        ap.error("--top and --batch-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        hint = " Try --batch-size 1 or --device cpu." if "out of memory" in str(exc).lower() else ""
        ap.error(f"{exc}{hint}")


if __name__ == "__main__":
    main()
