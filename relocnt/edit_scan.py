"""Review predicted plant organellar mature starts under single substitutions."""

import argparse
import csv
import re
import sys
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np

from .devices import select_device
from .encoder import MAX_LEN, Encoder
from .model import rank_positions
from .ndegron import A, annotate
from .paths import find_data
from .predict import load_readout, output, read_fasta, scores

NOTICE = (
    "Confirm plant organellar localization independently first. Scores rank candidate "
    "starts and are not calibrated probabilities. Rule A/B are sequence bins, not "
    "half-life or ClpS binding predictions. STABILIZING_SAFE denotes model criteria "
    "only. No edit is validated for stability, import, folding or cleavage."
)
METRICS = (
    "top1_pos",
    "top1_score",
    "top2_pos",
    "top2_score",
    "score_margin",
    "pm2_mass",
    "site_entropy",
    "p1_prime",
    "rule_a",
    "rule_b",
)
SUMMARY = (
    "protein",
    "length",
    *("wt_" + k for k in METRICS[:4]),
    *METRICS[4:7],
    *("wt_" + k for k in METRICS[7:]),
    "triage_band",
    "shift_flip_risk",
    "flip_offsets",
    "warning",
    "edits_tested",
    "best_stabilizing_edit",
    "best_sharpening_edit",
    "encoder_clipped",
)
MUTANTS = (
    "protein",
    "edit",
    "offset",
    "position",
    "wt_top1_pos",
    "wt_top1_score",
    *("mut_" + k for k in METRICS),
    "mut_at_wt",
    "delta_wt_score",
    "site_shifted",
    "shift_aa",
    "delta_margin",
    "edit_tag",
    "meets_stabilizing",
    "meets_sharpening",
)


def band(score):
    return "HIGH" if score > 0.6 else "MANUAL_REVIEW" if score < 0.2 else "AMBIGUOUS_PM2"


def profile(seq, probs):
    sites, values = rank_positions(probs, 2)
    peak = sites[0]
    second = (sites[1], values[1], values[0] - values[1]) if len(sites) == 2 else (None, None, None)
    ps = probs[probs > 0].astype(float)
    mass = float(probs[max(1, peak - 3) : peak + 2].sum(dtype=float))
    entropy = max(0.0, -float(ps @ np.log2(ps)))
    return (peak, values[0], *second, mass, entropy, *annotate(seq, peak))


def edits(seq, peak, mode, window):
    """Offsets relative to the predicted mature first residue, including both endpoints."""
    lo, hi = window
    for offset in range(max(lo, 1 - peak), min(hi, len(seq) - peak, MAX_LEN - peak) + 1):
        i = peak - 1 + offset
        if seq[i] not in A:
            continue
        if mode == "construct":
            targets = (
                "ASVGT" if offset == 0 else "A" if offset in (-3, -2) and seq[i] == "R" else ""
            )
        else:
            targets = "A" if mode == "ala" else "ACDEFGHIKLMNPQRSTVWY"
        for aa in targets:
            if aa != seq[i]:
                yield f"{seq[i]}{i + 1}{aa}", seq[:i] + aa + seq[i + 1 :]


def classify(shift, delta, margin, transition):
    improving = not shift and delta >= 0.05 and margin is not None and margin > 0
    stable = not shift and transition and delta >= -0.05
    tag = (
        "DISRUPTIVE"
        if shift or delta < -0.10
        else "STABILIZING_SAFE"
        if stable
        else "SHARPENING"
        if improving
        else "NEUTRAL"
    )
    return tag, stable, improving


def select(args):
    ids = None if args.ids is None else {v.strip() for v in args.ids.split(",")}
    if ids is not None and "" in ids:
        raise ValueError("Supply comma-separated, nonempty FASTA IDs")
    found = set()
    for record in read_fasta(args.fasta):
        if ids is not None and record[0] not in ids:
            continue
        found.add(record[0])
        if len(found) > args.max_seqs and not args.force:
            raise ValueError(f"More than {args.max_seqs} selected proteins. Use --ids or --force.")
        yield record
    if ids and ids - found:
        raise ValueError("Unknown FASTA IDs: " + ", ".join(sorted(ids - found)))


def render(value):
    return f"{value:.6f}" if isinstance(value, float) else value


def scan_one(name, seq, probs, write, score, args):
    wt = profile(seq, probs)
    peak, value = wt[:2]
    group = band(value)
    flip, offsets = wt[10:]
    warning = "SHIFT_DESTABILIZING_RISK" if flip == "YES" and group == "AMBIGUOUS_PM2" else ""
    keep, sharp, disruptive = [], [], []
    count = 0
    variants = () if args.summary_only else score(edits(seq, peak, args.mode, args.window))
    for (edit, mutant), p in variants:
        count += 1
        pos = int(edit[1:-1])
        mut = profile(mutant, p)
        at_wt = float(p[peak - 1])
        delta = at_wt - value
        margin = None if wt[4] is None or mut[4] is None else mut[4] - wt[4]
        shift = mut[0] - peak
        transition = (
            pos == peak and wt[8] not in ("STABILIZING", "UNKNOWN") and mut[8] == "STABILIZING"
        )
        tag, ok, better = classify(shift != 0, delta, margin, transition)
        row = (
            name,
            edit,
            pos - peak,
            pos,
            peak,
            value,
            *mut[:10],
            at_wt,
            delta,
            bool(shift),
            shift,
            margin,
            tag,
            ok,
            better,
        )
        write(list(map(render, row)))
        if ok:
            keep.append((-delta, edit))
        if better:
            sharp.append((-delta, edit))
        if tag == "DISRUPTIVE":
            disruptive.append((delta, edit))

    def best(pool):
        return min(pool)[1] if pool else ""

    summary = (
        name,
        len(seq),
        *wt[:10],
        group,
        flip,
        offsets,
        warning,
        count,
        best(keep),
        best(sharp),
        len(seq) > MAX_LEN,
    )
    picks = sorted(set(keep + sharp))[:3]

    def listing(rows):
        return ", ".join(f"{e} ({-v:+.3f})" for v, e in rows) or "none"

    card = (
        f"## {name.replace(chr(96), '')}\n\nStart {peak} ({wt[7]}), score {value:.6f}, {group}. "
        f"Rule A {wt[8]}, Rule B {wt[9]}. Shift flag {flip} {offsets} {warning}\n\n"
        f"Mass within two residues {wt[5]:.6f}, entropy {wt[6]:.3f} bits.\n\n"
    )
    if not args.summary_only:
        card += (
            f"- Review candidates with change at the original site: {listing(picks)}\n"
            f"- Disruptive substitutions ({len(disruptive)}, up to 10 shown): {listing(sorted(disruptive)[:10])}\n\n"
        )
    return list(map(render, summary)), card


def run(args):
    # Check IDs, FASTA format and the work bound before model loading or writing.
    n = sum(1 for _ in select(args))
    paths = [args.out_dir / s for s in ("summary.tsv", "mutants.tsv", "report.md", "README.txt")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Choose an unused output directory")
    print(NOTICE, file=sys.stderr)
    label = "wild type only" if args.summary_only else f"{args.mode}, window {args.window}"
    print(f"{n} selected protein(s), {label}", file=sys.stderr)
    weights = load_readout(find_data("release"))
    encoder = None if args.example else Encoder(select_device(args.device), args.local_esmc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cache = None
        if args.example:
            cache = stack.enter_context(
                h5py.File(find_data("example") / "plant_example_embeddings.h5", "r")
            )

        def score(records):
            return scores(records, weights, args.batch_size, cache, encoder)

        def new(path):
            return stack.enter_context(output(path))

        summary, mutants = [
            csv.writer(new(p), delimiter="\t", lineterminator="\n") for p in paths[:2]
        ]
        report = new(paths[2]) if args.markdown else None
        note = (
            NOTICE + "\n\nOne-based starts. Offset 0 = P1'. Default -5:3 ends at P4'. "
            "Rule B is a plastid-oriented grouping only. Missing second candidates have blank margins. "
            "Signs use mutant minus wild type. Only single substitutions were scored.\n"
        )
        if args.summary_only:
            note += "Wild type only. No edits were evaluated. The mutants table contains only its header.\n"
        new(paths[3]).write(note)
        if report:
            report.write("# Plant mature-start review\n\n" + note + "\n")
        summary.writerow(SUMMARY)
        mutants.writerow(MUTANTS)
        for (name, seq), probs in score(select(args)):
            row, card = scan_one(name, seq, probs, mutants.writerow, score, args)
            summary.writerow(row)
            if report:
                report.write(card)
    print(f"{n} protein(s) scanned into {args.out_dir}")


def parse_window(value):
    if not re.fullmatch(r"[+-]?\d+:[+-]?\d+", value):
        raise argparse.ArgumentTypeError("Expected inclusive START:END such as -5:3")
    lo, hi = map(int, value.split(":"))
    if not -MAX_LEN < lo <= hi < MAX_LEN:
        raise argparse.ArgumentTypeError("Require ordered offsets from -1021 to 1021")
    return lo, hi


def main(argv=None):
    p = argparse.ArgumentParser(prog="relocnt scan-edits", description=__doc__, epilog=NOTICE)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("fasta", type=Path, nargs="?", help="protein FASTA, optionally .gz")
    inp.add_argument(
        "--example", action="store_true", help="summarize five cached wild types offline"
    )
    p.add_argument("--out-dir", required=True, type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--mode",
        choices=["construct", "ala", "sat"],
        help="single substitutions (default construct)",
    )
    action.add_argument(
        "--summary-only",
        action="store_true",
        help="report wild-type scores including pm2_mass without substitutions",
    )
    p.add_argument("--ids", help="comma-separated exact first-word identifiers")
    p.add_argument(
        "--max-seqs", type=int, default=50, help="maximum selected proteins (default 50)"
    )
    p.add_argument("--force", action="store_true", help="lift sequence cap only, never overwrite")
    p.add_argument(
        "--window", type=parse_window, help="inclusive offsets, default -5:3 (P5 to P4')"
    )
    p.add_argument("--local-esmc", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--markdown", action="store_true")
    args = list(sys.argv[1:] if argv is None else argv)
    for j in range(len(args) - 2, -1, -1):
        if args[j] == "--window" and re.fullmatch(r"-\d+:[+-]?\d+", args[j + 1]):
            args[j : j + 2] = ["--window=" + args[j + 1]]
    a = p.parse_args(args)
    if a.example:
        if a.mode or a.local_esmc or a.device not in ("auto", "cpu") or a.batch_size != 1:
            p.error("--example uses cached wild-type features. Omit --mode and encoder options.")
        a.fasta = find_data("example") / "plant_example.fasta"
        a.summary_only = True
    if a.summary_only and a.window is not None:
        p.error("--window only applies to substitution scans")
    a.window = a.window or (-5, 3)
    a.mode = a.mode or "construct"
    if min(a.batch_size, a.max_seqs) < 1:
        p.error("--batch-size and --max-seqs must be positive")
    try:
        run(a)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        if str(exc).startswith("Cannot import the ESM encoder"):
            p.error("Install the embed extra for FASTA input, or run scan-edits --example offline.")
        p.error(str(exc))
