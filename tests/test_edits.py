import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from relocnt import cli
from relocnt import edit_scan as scan
from relocnt.ndegron import A, B, annotate


class TestScan(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(set(A), set("ACDEFGHIKLMNPQRSTVWY"))
        self.assertEqual(set(A), set(B))
        self.assertEqual({k for k, v in B.items() if v == "CLPS_TARGET"}, set("FYWL"))
        self.assertEqual(annotate("MRAP", 3)[3:], ("YES", "-1,+1"))
        self.assertEqual(annotate("MVA", 3)[3:], ("NO", ""))
        self.assertEqual(annotate("MXA", 2)[1:4], ("UNKNOWN", "UNKNOWN", "UNKNOWN"))
        self.assertEqual(annotate("MVA", 2)[3], "NO")
        self.assertEqual(annotate("MAG", 2)[2], "NON_TARGET")

    def test_cutoffs(self):
        self.assertEqual(
            [scan.band(q) for q in (0.199, 0.2, 0.6, 0.601)],
            ["MANUAL_REVIEW", "AMBIGUOUS_PM2", "AMBIGUOUS_PM2", "HIGH"],
        )
        self.assertEqual(scan.classify(False, 0.05, 0.01, True), ("STABILIZING_SAFE", True, True))
        self.assertEqual(scan.classify(False, -0.05, 0.01, True)[0], "STABILIZING_SAFE")
        self.assertEqual(scan.classify(False, -0.1, 0, True)[0], "NEUTRAL")
        self.assertEqual(scan.classify(False, -0.101, 0, True)[0], "DISRUPTIVE")
        self.assertEqual(scan.classify(True, 0.2, 0.2, True)[0], "DISRUPTIVE")
        self.assertEqual(scan.classify(False, 0.05, 0.01, False)[0], "SHARPENING")

    def test_windows_and_counts(self):
        s = "MTARRSHVGSLR"
        for mode, n in [("construct", 7), ("sat", 171), ("ala", 8)]:
            m = list(scan.edits(s, 7, mode, (-5, 3)))
            self.assertEqual(len(m), n)
            self.assertEqual(len({v for _, v in m}), n)
            for name, variant in m:
                i = int(name[1:-1]) - 1
                self.assertEqual([j for j, (a, b) in enumerate(zip(s, variant)) if a != b], [i])
                self.assertEqual(s[i] + variant[i], name[0] + name[-1])
        self.assertEqual(len(list(scan.edits("MXA", 2, "sat", (-5, 3)))), 38)
        self.assertEqual(len(list(scan.edits("MA", 2, "construct", (-5, 3)))), 4)
        self.assertEqual(list(scan.edits("A" * 1200, 200, "sat", (823, 850))), [])

    def test_profile(self):
        p = np.array([0, 0.375, 0.375, 0, 0.25])
        r = scan.profile("MASGP", p)
        self.assertEqual(r[:6], (2, 0.375, 3, 0.375, 0, 0.75))
        self.assertAlmostEqual(r[6], -sum(x * np.log2(x) for x in p if x))
        self.assertEqual(
            scan.profile("MT", np.array([0.0, 1.0]))[:7], (2, 1.0, None, None, None, 1.0, 0.0)
        )
        p = np.zeros(200)
        p[-1] = 1
        self.assertEqual(scan.profile("S" * 205, p)[0], 200)
        out = self.root / "example"
        with (
            patch.object(scan, "Encoder") as enc,
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main(["scan-edits", "--example", "--out-dir", str(out)])
            enc.assert_not_called()
        with (out / "summary.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([int(r["wt_top1_pos"]) for r in rows], [37, 142, 76, 48, 34])
        for row in rows:
            self.assertEqual(row["edits_tested"], "0")
            self.assertLessEqual(float(row["wt_top1_score"]), float(row["pm2_mass"]))
        self.assertEqual(len((out / "mutants.tsv").read_text().splitlines()), 1)

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.fa = self.root / "test.fa"
        self.fa.write_text(">p\nMRRSHV\n>short\nMA\n")
        self.args = [
            "scan-edits",
            str(self.fa),
            "--out-dir",
            str(self.root / "out"),
            "--device",
            "cpu",
        ]

    def test_cap_and_ids_before_loading(self):
        with patch.object(scan, "Encoder") as enc, contextlib.redirect_stderr(io.StringIO()):
            for param in (
                ["--ids", "bad"],
                ["--max-seqs", "1"],
                ["--window", "-1:-3"],
                ["--batch-size", "0"],
                ["--mode", "ala", "--summary-only"],
                ["--summary-only", "--window", "-5:3"],
            ):
                with self.assertRaises(SystemExit):
                    cli.main(self.args + param)
            enc.assert_not_called()
            self.assertFalse((self.root / "out").exists())

    def test_cli_negative_window_and_no_overwrite(self):
        def fake(seqs):
            return [np.zeros((len(s), 1152), dtype=np.float16) for s in seqs]

        with (
            patch.object(scan, "Encoder", return_value=fake),
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main(
                self.args
                + [
                    "--ids",
                    "short",
                    "--max-seqs",
                    "1",
                    "--mode",
                    "sat",
                    "--window",
                    "-5:3",
                    "--markdown",
                ]
            )
            p = self.root / "out"
            with (p / "summary.tsv").open() as f:
                (row,) = csv.DictReader(f, delimiter="\t")
            self.assertEqual(
                (row["protein"], row["wt_top1_pos"], row["wt_top2_score"]), ("short", "2", "")
            )
            self.assertEqual(row["edits_tested"], "38")
            self.assertIn(scan.NOTICE, (p / "report.md").read_text())
            with self.assertRaises(SystemExit):
                cli.main(self.args + ["--force"])
            out = self.root / "wild"
            with patch.object(scan, "edits") as variants:
                cli.main(
                    [
                        "scan-edits",
                        str(self.fa),
                        "--out-dir",
                        str(out),
                        "--summary-only",
                        "--device",
                        "cpu",
                    ]
                )
                variants.assert_not_called()
            self.assertEqual(len((out / "summary.tsv").read_text().splitlines()), 3)

    def test_failed_inference_closes_outputs(self):
        with (
            patch.object(scan, "Encoder", return_value=lambda seq: None),
            patch.object(scan, "scores", side_effect=RuntimeError("failure")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                cli.main(self.args + ["--markdown"])
            self.assertEqual(list((self.root / "out").iterdir()), [])

    def test_preserve_old_path(self):
        with patch("relocnt.predict.main") as predict:
            cli.main(["predict", "test.fa"])
            cli.main(["test.fa"])
            self.assertEqual(
                [c.args[0] for c in predict.call_args_list], [["test.fa"], ["test.fa"]]
            )
