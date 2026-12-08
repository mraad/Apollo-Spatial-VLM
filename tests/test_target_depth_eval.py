import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from target_depth_eval import gap_stats, mask_median, patch_median  # noqa: E402


class TargetDepthTest(unittest.TestCase):
    def test_patch_at_an_edge_mixes_background_but_the_mask_does_not(self):
        depth = np.full((100, 100), 10.0)
        depth[:, :50] = 2.0  # object on the left half, background at 10 m
        depth[0, 0] = 0  # invalid pixels are ignored
        polygon = [[0, 0, 100, 0, 100, 200, 0, 200]]  # image is 200x200 px; left half
        self.assertEqual(mask_median(depth, polygon, 200, 200), 2.0)
        self.assertEqual(patch_median(depth, 250, 500), 2.0)
        self.assertEqual(patch_median(depth, 505, 500), 10.0)  # 11 px patch straddles the edge: 5 left, 6 right

    def test_patch_ignores_depths_the_demo_ignores(self):
        depth = np.full((11, 11), 2.0)
        depth.flat[:61] = 0.10  # majority below the demo's 0.15 m cut-off
        self.assertEqual(patch_median(depth, 500, 500), 2.0)
        self.assertIsNone(patch_median(np.full((11, 11), 0.10), 500, 500))  # the demo drops this target

    def test_gap_shares(self):
        stats = gap_stats([1.0, 1.06, 0.8, 1.3])
        self.assertEqual((stats["n"], stats["share_gap_over_0.05"], stats["share_gap_over_0.25"]), (4, 0.75, 0.25))


if __name__ == "__main__":
    unittest.main()
