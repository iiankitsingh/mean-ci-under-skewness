"""Exercise the fixed-protocol completeness checks on temporary report copies."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import audit
import audit_strict


class StrictAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (*audit_strict.HEADERS, "metadata.json"):
            shutil.copyfile(audit_strict.RESULTS / name, self.root / name)

    def edits(self, name, change):
        path = self.root / name
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
        change(rows)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def original_passes(self):
        previous = audit.ROOT
        try:
            audit.ROOT = self.root
            with contextlib.redirect_stdout(io.StringIO()):
                audit.main()
        finally:
            audit.ROOT = previous

    def strict_fails(self, message):
        with self.assertRaisesRegex(ValueError, message):
            audit_strict.audit_report(self.root)

    def test_reference_read_only(self):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            audit_strict.audit_report(self.root)
        self.assertIn("Audit passed: 24,000 unique intervals", out.getvalue())
        self.assertIn("Strict protocol audit passed", out.getvalue())
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})

    def test_duplicate_summary_replacing_group(self):
        self.edits("summary.csv", lambda rows: rows.__setitem__(-1, rows[0].copy()))
        self.original_passes()
        self.strict_fails("Duplicate protocol key: summary")

    def test_duplicate_paired_replacing_group(self):
        self.edits("paired_differences.csv", lambda rows: rows.__setitem__(-1, rows[0].copy()))
        self.original_passes()
        self.strict_fails("Duplicate protocol key: paired differences")

    def test_missing_summary_group(self):
        self.edits("summary.csv", lambda rows: rows.pop())
        self.strict_fails("Missing or unexpected protocol keys: summary")

    def test_missing_raw_replicate(self):
        self.edits("replicate_intervals.csv", lambda rows: rows.pop())
        self.strict_fails("Missing or unexpected protocol keys: raw intervals")

    def test_raw_truth_drift_with_unchanged_coverage(self):
        self.edits("replicate_intervals.csv", lambda rows: rows[0].update(true_mean="0.01"))
        self.original_passes()
        self.strict_fails("Raw true_mean disagrees")

    def test_summary_truth_drift(self):
        self.edits("summary.csv", lambda rows: rows[0].update(true_mean="0.01"))
        self.original_passes()
        self.strict_fails("Summary true_mean disagrees")

    def test_paired_repetition_drift(self):
        self.edits("paired_differences.csv", lambda rows: rows[0].update(repetitions="1999"))
        self.original_passes()
        self.strict_fails("Paired repetitions disagree")

    def test_fixed_metadata_drift(self):
        path = self.root / "metadata.json"
        metadata = json.loads(path.read_text())
        for key, value in (("master_seed", 20261227), ("repetitions", 1999), ("sample_sizes", [10, 30]), ("nominal_coverage", 0.9), ("population_ids", {"normal": True, "lognormal": 2})):
            with self.subTest(key=key):
                path.write_text(json.dumps(dict(metadata, **{key: value})))
                self.original_passes()
                self.strict_fails(f"Metadata {key} disagrees")
        path.write_text(json.dumps(dict(metadata, true_means={"normal": 0.01, "lognormal": metadata["true_means"]["lognormal"]})))
        self.original_passes()
        self.strict_fails("Metadata true_mean disagrees")

    def test_original_numerical_check_remains_active(self):
        self.edits("summary.csv", lambda rows: rows[0].update(mean_length="0.01"))
        with self.assertRaises(AssertionError):
            audit_strict.audit_report(self.root)

    def test_cli_and_assertion_mode(self):
        script = Path(audit_strict.__file__)
        args = [str(script), "--results", str(self.root)]
        run = subprocess.run([sys.executable, *args], text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        run = subprocess.run([sys.executable, "-O", *args], text=True, capture_output=True)
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("Run without Python -O", run.stderr)
        self.edits("paired_differences.csv", lambda rows: rows[0].update(repetitions="1999"))
        run = subprocess.run([sys.executable, *args], text=True, capture_output=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("Paired repetitions disagree", run.stderr)


if __name__ == "__main__":
    unittest.main()
