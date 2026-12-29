"""Check the manuscript's plant panels from the supplementary benchmark388.tsv."""

import argparse
import csv
from pathlib import Path


def counts(rows, column):
    errors = [abs(int(r[column]) - int(r["refA"])) for r in rows if r[column]]
    return len(errors), errors.count(0), sum(x <= 2 for x in errors)


def check(rows):
    primary = [r for r in rows if r["primary"] == "1"]
    strict = [r for r in rows if r["strict"] == "1"]
    if (len(rows), len(primary), len(strict)) != (388, 166, 384):
        raise ValueError("Expected 388 expanded, 166 primary and 384 strict records")
    if len(set(r["protein"] for r in rows)) != len(rows):
        raise ValueError("Duplicate protein identifier")
    if any(r["strict"] != "1" for r in primary):
        raise ValueError("Primary proteins must belong to the strict subset")
    for data, head, expected in [(primary, "release_site", 85), (rows, "refit", 194),
                                 (strict, "refit", 193)]:
        n, exact, within = counts(data, head)
        if (n, exact) != (len(data), expected):
            raise ValueError(f"Unexpected {head} results for {len(data)} proteins")
        print(f"{head} on {n}: {exact} exact, {within} within two residues")
        for group in ("cTP", "mTP"):
            selected = [r for r in data if r["element"] == group]
            print(f"  {group}: {counts(selected, head)[1]}/{len(selected)} exact")
    for tool in ("MULoc", "DeepMaT", "TargetP"):
        selected = [r for r in rows if r[tool]]
        a, b = counts(selected, "refit")[1], counts(selected, tool)[1]
        print(f"{tool} answered {len(selected)}: {a} vs {b} exact, "
              f"{100 * (a - b) / len(selected):+.2f} percentage points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    try:
        with args.table.open(encoding="utf-8", newline="") as handle:
            check(list(csv.DictReader(handle, delimiter="\t")))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
