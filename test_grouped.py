import unittest

import numpy as np

from grouped_importance import compare, shuffle_columns


class GroupedTests(unittest.TestCase):
    def test_joint_shuffle_preserves_pairs_and_original(self):
        x = np.arange(24).reshape(4, 6)
        before = x.copy()
        order = np.array([3, 2, 0, 1])
        shuffled = shuffle_columns(x, [0, 3], order)
        np.testing.assert_array_equal(shuffled[:, [0, 3]], x[order][:, [0, 3]])
        np.testing.assert_array_equal(shuffled[:, [1, 2, 4, 5]], x[:, [1, 2, 4, 5]])
        np.testing.assert_array_equal(x, before)

    def test_duplicate_can_hide_individual_reliance(self):
        s = np.tile([0, 0, 1, 1], 16)
        x = np.zeros((len(s), 6))
        x[:, 0] = x[:, 3] = s
        baseline, detail, summary = compare(
            {"toy": lambda x: np.maximum(x[:, 0], x[:, 3])}, x, s, 42, 12)
        values = {row["group"]: row["mean_auc_drop"] for row in summary}
        self.assertEqual(baseline["toy"], 1.0)
        self.assertEqual(len(detail), 48)
        self.assertEqual(values["noise_a"], 0)
        self.assertGreater(values["signal_a+proxy_a"], values["signal_a"])
        self.assertAlmostEqual(values["joint_minus_signal_alone"],
                               values["signal_a+proxy_a"] - values["signal_a"])


if __name__ == "__main__":
    unittest.main()
