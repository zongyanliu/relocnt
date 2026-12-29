"""Time the prediction CLI using an input FASTA and a new TSV path."""

import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

fasta, output = sys.argv[1:]
with tempfile.TemporaryDirectory() as directory, open(output, "x", newline="") as handle:
    results = csv.writer(handle, delimiter="\t")
    results.writerow(["tool", "seconds", "returncode"])
    for device in ("cuda", "cpu"):
        dest = Path(directory) / f"{device}.tsv"
        start = time.perf_counter()
        process = subprocess.run([sys.executable, "-m", "relocnt.predict", fasta,
                                  "--out", str(dest), "--device", device])
        results.writerow([f"reLocNT ({device})", round(time.perf_counter() - start, 1),
                          process.returncode])
