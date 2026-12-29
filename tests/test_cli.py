"""Run from the checkout or against an installed wheel with unittest discovery."""

import csv
import gzip
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from relocnt import devices, predict, selfcheck
from relocnt.model import D_IN, load_readout, rank_positions
from relocnt.paths import find_data


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.tsv = self.dir / "sites.tsv"
        self.fa = self.dir / "input.fa"
        self.h5 = self.dir / "input.h5"
        self.fa.write_text(">short\nAC\n")
        with h5py.File(self.h5, "w") as h:
            h["short"] = np.zeros((2, D_IN))
        self.args = [str(self.fa), "--embeddings", str(self.h5)]

    def invoke(self, *args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            predict.main([*args, "--out", str(self.tsv)])

    def reject(self, *args):
        with self.assertRaises(SystemExit) as caught:
            self.invoke(*args)
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.tsv.exists())

    def rows(self):
        with self.tsv.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    def test_offline(self):
        with redirect_stdout(StringIO()):
            selfcheck.main()
        path = self.dir / "mature.fasta"
        self.invoke("--example", "--mature-fasta", str(path))
        rows = self.rows()
        self.assertEqual([int(r["mature_start"]) for r in rows], [37, 142, 76, 48, 34])
        self.assertEqual([r["mature_sequence"] for r in rows],
                         ["".join(x.splitlines()[1:]) for x in path.read_text().split(">")[1:]])
        self.assertEqual(len(rows[-1]["mature_sequence"]), 1084 - 34 + 1)

    def test_single_candidate(self):
        self.invoke(*self.args)
        row, = self.rows()
        self.assertEqual((row["mature_start"], row["mature_sequence"]), ("2", "C"))
        self.assertEqual((row["alternatives"], row["alt_scores"]), ("", ""))

    def test_plain_and_gzip(self):
        with gzip.open(self.dir / "p.fa.gz", "wt") as f:
            f.write(">A description\n ac \nTG*\n\n>B\nVV\n")
        self.assertEqual(list(predict.read_fasta(self.dir / "p.fa.gz")), [("A", "ACTG"), ("B", "VV")])

    def test_malformed_inputs(self):
        for raw in ("", "AA\n", ">\nAA", ">a\nA", ">a\nA-C", ">a\nAC\n>a other\nAG"):
            with self.subTest(raw=raw):
                self.fa.write_text(raw)
                with self.assertRaises(ValueError):
                    list(predict.read_fasta(self.fa))

    def test_no_overwrite(self):
        self.tsv.write_text("existing")
        with self.assertRaises(SystemExit):
            self.invoke("--example")
        self.assertEqual(self.tsv.read_text(), "existing")

    def test_output_collision(self):
        self.reject(*self.args, "--mature-fasta", str(self.tsv))

    def test_late_failure_removes_partial_outputs(self):
        self.fa.write_text("".join(f">{i}\nAC\n" for i in range(33)))
        with h5py.File(self.h5, "w") as h:
            for i in range(32):
                h[str(i)] = np.zeros((2, D_IN))
        output = self.dir / "suffixes.fasta"
        self.reject(*self.args, "--mature-fasta", str(output))
        self.assertFalse(output.exists())

    def test_bad_cache(self):
        for matrix in (np.zeros((1, D_IN)), np.zeros((2, 5)), np.full((2, D_IN), np.nan)):
            with h5py.File(self.h5, "w") as h:
                h["short"] = matrix
            self.reject(*self.args)

    def test_invalid_options(self):
        for flags in (["--top", "0"], ["--batch-size", "0"], ["--example"], ["--device", "cuda"]):
            self.reject(*self.args, *flags)

    def test_stable_ties(self):
        self.assertEqual(rank_positions(np.array([0, .5, .5, 0]), 4)[0], [2, 3])

    def test_stream_preserves_order(self):
        data = [(str(i), "M" * length) for i, length in enumerate((160, 5, 210, 140, 8))]
        weights = load_readout(find_data("release"))

        def encoder(seqs):
            return [np.zeros((len(s), D_IN)) for s in seqs]

        results = list(predict.scores(iter(data), weights, 2, None, encoder))
        self.assertEqual(data, [record for record, _ in results])
        self.assertEqual([np.count_nonzero(p) for _, p in results], [159, 4, 199, 139, 7])

    def test_device_selection(self):
        for device in ("cuda:0", "mps", "xpu:0", "cpu"):
            with patch.object(devices, "devices", return_value={device: "", "cpu": ""}):
                self.assertEqual(str(devices.select_device("auto")), device)
                self.assertEqual(str(devices.select_device("cpu")), "cpu")
                with self.assertRaises(ValueError):
                    devices.select_device("cuda:9")

    def test_rocm(self):
        with patch.object(devices, "devices", return_value={"cuda:0": "AMD", "cpu": ""}):
            with patch.object(torch.version, "hip", "6.0"):
                self.assertEqual(str(devices.select_device("rocm")), "cuda:0")
            with patch.object(torch.version, "hip", None), self.assertRaises(ValueError):
                devices.select_device("rocm")


if __name__ == "__main__":
    unittest.main()
