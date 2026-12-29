#!/usr/bin/env python3
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "compare-logits.py"


def dump(steps=2, nonfinite=False, step_index=True, selected_present=True):
    rows = []
    for i in range(steps):
        top = []
        for j in range(20):
            logit = 10.0 - j
            if nonfinite and i == 1 and j == 19:
                logit = float("inf")
            top.append({"token": {"id": j}, "logit": logit})
        selected = 0 if selected_present else 99
        row = {"selected": {"id": selected}, "top_logprobs": top}
        if step_index:
            row["step"] = i
        rows.append(row)
    return {"steps": rows}


class CompareLogitsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.a = self.root / "a.json"
        self.b = self.root / "b.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write_pair(self, a, b):
        self.a.write_text(json.dumps(a, allow_nan=True), encoding="utf-8")
        self.b.write_text(json.dumps(b, allow_nan=True), encoding="utf-8")

    def run_traj(self, expected=None):
        cmd = ["python3", str(SCRIPT), "traj", str(self.a), str(self.b)]
        if expected is not None:
            cmd += ["--expected-steps", str(expected)]
        return subprocess.run(cmd, text=True, capture_output=True, check=False)

    def test_equal_valid_trajectory_passes_with_expected_length(self):
        self.write_pair(dump(), dump())
        result = self.run_traj(2)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("steps=2/2", result.stdout)

    def test_one_sided_truncation_fails(self):
        self.write_pair(dump(2), dump(1))
        result = self.run_traj(2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 2 steps", result.stdout)

    def test_equal_but_truncated_dumps_fail_expected_length(self):
        self.write_pair(dump(1), dump(1))
        result = self.run_traj(2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 2 steps", result.stdout)

    def test_nonfinite_unselected_logprob_fails(self):
        self.write_pair(dump(2), dump(2, nonfinite=True))
        result = self.run_traj(2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not finite", result.stdout)

    def test_missing_selected_token_logprob_fails(self):
        self.write_pair(dump(2), dump(2, selected_present=False))
        result = self.run_traj(2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("selected token is absent", result.stdout)

    def test_misindexed_steps_fail(self):
        bad = dump(2)
        bad["steps"][1]["step"] = 7
        self.write_pair(dump(2), bad)
        result = self.run_traj(2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("step must equal 1", result.stdout)

    def test_expected_length_is_mandatory(self):
        self.write_pair(dump(), dump())
        result = self.run_traj()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires --expected-steps", result.stdout)

    def test_frontier_nonfinite_fails(self):
        self.a.write_text('{"logits":[1, 1e999]}', encoding="utf-8")
        self.b.write_text('{"logits":[1, 2]}', encoding="utf-8")
        result = subprocess.run(["python3", str(SCRIPT), "frontier",
                                 str(self.a), str(self.b)],
                                text=True, capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not finite", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
