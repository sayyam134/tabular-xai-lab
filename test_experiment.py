import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import experiment as lab


class LabTests(unittest.TestCase):
    def test_data_and_split_are_repeatable(self):
        x, y = lab.make_data(400, 42)
        np.testing.assert_array_equal(x, lab.make_data(400, 42)[0])
        a, b, _, _ = lab.split_data(x, y, 42)
        self.assertEqual((len(a), len(b)), (300, 100))
        self.assertFalse({tuple(row) for row in a} & {tuple(row) for row in b})
        self.assertGreater(np.corrcoef(x[:, 0], x[:, 3])[0, 1], 0.95)

    def test_local_mask_only_changes_one_input(self):
        row = np.arange(1, 7) / 10
        rows = lab.explain_row({"toy": lambda x: x[:, 0]}, row, np.zeros(6))
        self.assertAlmostEqual(rows[0]["probability_change"], -0.1)
        self.assertTrue(all(r["probability_change"] == 0 for r in rows[1:]))
        np.testing.assert_array_equal(row, np.arange(1, 7) / 10)

    def test_train_predict_is_repeatable_and_returns_probabilities(self):
        x, y = lab.make_data(200, 7)
        a = lab.train_mlp(x[:150], y[:150], 7, 2)(x[150:])
        b = lab.train_mlp(x[:150], y[:150], 7, 2)(x[150:])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (50,))
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_cli_generates_all_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(lab.__file__)),
                    "--samples",
                    "400",
                    "--epochs",
                    "2",
                    "--repeats",
                    "2",
                    "--out",
                    folder,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out = Path(folder)
            data = json.loads((out / "metrics.json").read_text())
            self.assertEqual(data["test_rows"], 100)
            self.assertEqual(set(data["metrics"]), {"random_forest", "pytorch_mlp"})
            for s in data["metrics"].values():
                self.assertTrue(all(0 <= v <= 1 for v in s.values()))
            for name in ("permutation_importance", "local_sensitivity"):
                with (out / (name + ".csv")).open(newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 12)


if __name__ == "__main__":
    unittest.main()
