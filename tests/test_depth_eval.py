"""Failure-rate split in eval/depth_eval.py (scale vs structure)."""

import math
import unittest

from eval.depth_eval import group_stats


def row(delta1, delta1_aligned, scale_ratio):
    return {"abs_rel": 0.1, "delta1": delta1, "scale_ratio": scale_ratio, "abs_rel_aligned": 0.1,
            "delta1_aligned": delta1_aligned, "gt_hfov": 60.0}


class GroupStatsTest(unittest.TestCase):
    def test_failure_split(self):
        stats = group_stats([
            row(0.9, 0.95, 1.0),   # passes
            row(0.1, 0.95, 0.5),   # fails on scale only, intact structure
            row(0.2, 0.30, 2.0),   # fails on structure too
            row(0.3, 0.60, 0.7),   # fixable by rescale, structure not intact
            row(0.6, 0.40, 1.0),   # passes metric, bad aligned shape
        ])
        self.assertEqual(stats["failure_rate"], 0.6)
        self.assertEqual(stats["scale_fixable_failure_rate"], 0.4)
        self.assertEqual(stats["intact_structure_failure_rate"], 0.2)
        self.assertEqual(stats["structure_failure_rate"], 0.4)
        self.assertEqual(stats["log_scale_abs_median"], round(-math.log(0.7), 4))
        self.assertNotIn("pred_hfov_mean", stats)


if __name__ == "__main__":
    unittest.main()
