"""Offline checks for clock correction and transit scoring on synthetic tracks."""

import math
import unittest

import numpy as np

from semantic_vehicle.tools import kinematic_transit as kt
from semantic_vehicle.tools import time_sync as ts
from semantic_vehicle.tools import transit_physics as tp


class ClockTests(unittest.TestCase):
    def test_scan_recovers_clock_sign_and_excludes_parked_car(self):
        # Six moving vehicles and one parked vehicle seen in two views.
        # Camera B reads three seconds ahead, so its timestamps must decrease.
        tracks = {}
        t = np.arange(31) / 10
        for i in range(7):
            x = 12 * t if i < 6 else np.zeros_like(t)
            xy = np.column_stack((x, np.full_like(t, 8 * i)))
            tracks["A", i] = t, xy
            tracks["B", i] = t + 3.0, xy
        keys = list(tracks)
        points = ts.camera_points(tracks, keys, [cam for cam, _ in keys])
        a, b = points["A"], points["B"]
        self.assertGreaterEqual(ts.overlap_points(a, b), ts.MIN_OVERLAP_POINTS)
        self.assertEqual(ts.colocated_count(a, b, 0), 0)
        delta, peak, _ = ts.scan(a, b)
        self.assertEqual(peak, 6)
        self.assertAlmostEqual(delta, -3.0)

    def test_window_centers_each_component_separately(self):
        edges = {
            ("A", "B"): (3.0, 9),
            ("B", "C"): (-3.0, 4),
            ("C", "A"): (0.0, 6),
            ("D", "E"): (8.0, 3),
        }
        self.assertEqual(ts.triangle_residuals(edges), [0.0])
        shifts = kt.solve_window(list("ABCDEF"), edges)
        np.testing.assert_allclose(
            [shifts[c] for c in "ABCDE"], [0, 3, 0, -4, 4], atol=1e-9
        )
        self.assertIsNone(shifts["F"])

    def test_interpolation_bridges_missing_windows_and_holds_endpoints(self):
        windows = [{"A": 1.0}, {}, {"A": 7.0}]
        curves = kt.correction_curves([15, 30, 45], windows, ["A", "B"])
        correct = kt.make_time_func(curves)
        t = np.array([0.0, 15.0, 22.5, 30.0, 45.0, 60.0])
        np.testing.assert_allclose(correct("A", t) - t, [1, 1, 2.5, 4, 7, 7])
        np.testing.assert_array_equal(correct("B", t), t)

    def test_stability_rule_can_reject_a_consistent_step(self):
        info = {
            "windows": [
                {"A-B": 0.0, "B-C": step, "C-A": -step} for step in [0.0, 5.0]
            ],
            "curves": {"A": [0, 0], "B": [0, 0], "C": [0, 5]},
        }
        checks = kt.verified_cameras(info)
        self.assertTrue(checks["A"]["keep"])
        self.assertTrue(checks["B"]["keep"])
        self.assertEqual(checks["C"]["share"], 1.0)
        self.assertEqual(checks["C"]["median_step"], 5.0)
        self.assertFalse(checks["C"]["keep"])

    def test_edges_in_different_windows_cannot_verify_a_triangle(self):
        info = {
            "windows": [{"A-B": 0.0, "B-C": 0.0}, {"A-B": 0.0, "A-C": 0.0}],
            "curves": {cam: [0, 0] for cam in "ABC"},
        }
        self.assertEqual(kt.rule_curves(info, info["curves"]), {})


class TransitTests(unittest.TestCase):
    def test_motion_states_and_optional_travel_time(self):
        t = np.arange(21) / 10
        xy = np.column_stack((10 * t, np.zeros_like(t)))
        self.assertIsNone(tp.state(t, np.zeros_like(xy), "exit"))
        self.assertIsNone(tp.state(t[:4], xy[:4], "entry"))
        exit_state = tp.state(t, xy, "exit")
        entry_state = tp.state(t, xy + [48.0, 0.0], "entry")
        # The three-point medians lie at x = 19 and 49 m, both at 10 m/s.
        on_time = tp.pair_physics(exit_state, entry_state, 3.0)
        np.testing.assert_allclose(on_time, [1.0, 1.0, 1.0])
        self.assertAlmostEqual(kt.kinematic_score(on_time), 1.0)
        late = tp.pair_physics(exit_state, entry_state, 6.0)
        self.assertAlmostEqual(kt.kinematic_score(late, terms="heading"), 1.0)
        expected = math.exp(-math.log(2) ** 2 / (2 * 0.7 ** 2))
        self.assertAlmostEqual(kt.kinematic_score(late), expected)
        self.assertEqual(kt.kinematic_score((1.0, -1.0, 1.0)), 0.0)
        self.assertEqual(kt.kinematic_score((1.0, 1.0, 9.0)), 0.0)

    def test_soft_penalty_is_strict_and_updates_are_symmetric(self):
        s = np.full((3, 3), 0.5)
        updated = kt.link_similarity(s, {(0, 1): 0.1, (0, 2): 0.05}, 0.2, 0.1)
        self.assertAlmostEqual(updated[0, 1], 0.52)
        self.assertAlmostEqual(updated[0, 2], 0.41)
        self.assertEqual(updated[1, 2], 0.5)
        np.testing.assert_array_equal(updated, updated.T)
        np.testing.assert_array_equal(s, 0.5)


if __name__ == "__main__":
    unittest.main()
