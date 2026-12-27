"""Order is a correspondence proposal, never a biological label."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landmarks import match, normalize, direction_checks


def axis(i):
    xy = np.column_stack((np.linspace(30, 130, 50) + i * 3, np.full(50, 60.0 + i)))
    return xy[::-1] if i % 2 else xy


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.lines = [axis(i) for i in range(7)]
        self.keys = {3: [[49, 65], [124, 61]]}

    def run_match(self, keys=None, **kwargs):
        return match(self.lines, self.keys if keys is None else keys, **kwargs)

    def test_both_directions_and_tip_offsets(self):
        before = np.stack(self.lines).copy()
        result = self.run_match()
        for i, row in enumerate(result):
            self.assertEqual(row["status"], "manual" if i == 3 else "suggested")
            self.assertEqual(row["head_index"], 49 if i % 2 else 0)
            np.testing.assert_allclose(
                row["points"], [[40 + 3 * i, 62 + i], [115 + 3 * i, 58 + i]]
            )
        np.testing.assert_array_equal(self.lines, before)

    def test_no_anchor_no_guess(self):
        self.assertTrue(all(r["points"] is None for r in self.run_match({})))

    def test_missing_and_explicit_stop(self):
        self.lines[2] = None
        r = self.run_match(self.keys | {5: None})
        self.assertEqual(r[2]["status"], "missing")
        self.assertEqual(r[5]["status"], "blocked")
        for i in [0, 1, 2, 5, 6]:
            self.assertIsNone(r[i]["points"])
        manual = self.run_match({2: [[38, 62], [110, 62]]})
        self.assertEqual(manual[2]["status"], "manual")
        self.assertIsNone(manual[2]["head_index"])
        self.assertIsNone(manual[3]["points"])

    def test_conflicting_keys(self):
        other = {5: [[130, 65], [50, 65]]}
        r = self.run_match(other | self.keys)
        self.assertEqual(r[4]["status"], "conflict")
        self.assertIsNone(r[4]["points"])
        self.assertEqual(r[5]["points"], other[5])

    def test_check_direction_across_an_unmarked_interval(self):
        # The skeleton reverses its storage order on every other frame.
        pair = {0: [[30, 60], [130, 60]], 5: [[145, 65], [45, 65]]}
        self.assertEqual(direction_checks(self.lines, pair, set()), [(0, 5)])
        self.assertEqual(
            direction_checks(self.lines, pair | {5: pair[5][::-1]}, set()), []
        )
        self.assertEqual(direction_checks(self.lines, pair | {2: None}, set()), [])
        self.assertEqual(direction_checks(self.lines, pair, {3}), [])
        for invalid in [None, self.lines[2] + 1000, np.zeros((50, 2))]:
            self.lines[2] = invalid
            self.assertEqual(direction_checks(self.lines, pair, set()), [])

    def test_interpolate_in_local_frame(self):
        r = self.run_match({0: [[40, 60], [125, 60]], 6: [[68, 66], [133, 66]]})
        np.testing.assert_allclose(r[3]["points"], [[54, 63], [129, 63]])
        self.assertEqual(r[3]["anchors"], [0, 6])

    def test_curl_jump_time_and_continuity(self):
        for line in [axis(4) + 500, axis(4)[:, ::-1], np.tile([56.0, 61.0], (50, 1))]:
            self.lines[4] = line
            self.assertIsNone(self.run_match()[5]["points"])
        self.lines[4] = axis(4)
        for kw in [dict(breaks={4}), dict(radius=1)]:
            self.assertIsNone(self.run_match(**kw)[5]["points"])
        self.assertIsNone(self.run_match(direction="forward")[2]["points"])
        self.assertIsNone(self.run_match(direction="backward")[4]["points"])

    def test_input_validation(self):
        for keys in [
            {"8": None},
            {"1": [[0, 0], [400, 0]]},
            {"0": [[3, 4], [3, 4]]},
            {"2": [[1, float("nan")], [5, 6]]},
        ]:
            with self.assertRaises(ValueError):
                normalize(keys, 7, 200, 100)

    def test_rotating_and_timing(self):
        lines = []
        for i in range(7):
            angle = i * 0.1
            v = np.array([np.cos(angle), np.sin(angle)])
            xy = [200, 200] + np.linspace(-50, 50, 50)[:, None] * v
            lines.append(xy[::-1] if i % 2 else xy)
        result = match(lines, {0: [[150, 200], [250, 200]]})
        for i, item in enumerate(result):
            np.testing.assert_allclose(item["points"][0], lines[i][-1 if i % 2 else 0])
        result = match(
            self.lines,
            {0: [[40, 60], [125, 60]], 6: [[68, 66], [133, 66]]},
            times=[0, 1, 1.5, 2, 4, 6, 8],
        )
        np.testing.assert_allclose(result[3]["points"], [[51.5, 63], [131.5, 63]])
        far = match(lines, {0: [[25, 25], [250, 200]]})
        self.assertEqual(far[0]["status"], "manual")
        self.assertIsNone(far[1]["points"])


class AxisEditTests(unittest.TestCase):
    def test_inward_tip_updates_curve_and_neighbors(self):
        from landmarks import corrected, match

        lines = [axis(i) for i in range(3)]
        pts = [[30, 60], [105, 51]]
        matches = match(lines, {0: pts})
        for i, item in enumerate(matches):
            self.assertEqual(item["status"], "manual" if not i else "suggested")
            # A bounded silhouette is required to test lateral centering.
            mask = np.zeros((160, 200), np.uint8)
            mask[51 + i : 70 + i, 30 + 3 * i : 106 + 3 * i] = 1
            path, method = corrected(lines[i], item["points"], mask)
            self.assertEqual(path.shape, (50, 2))
            np.testing.assert_allclose(path[[0, -1]], np.array(pts) + [3 * i, i])
            self.assertLess(path[:, 0].max(), 110 + 3 * i)
            np.testing.assert_allclose(path[10, 1], 60 + i, atol=0.15)
            self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), 95)

    def test_reversal_and_mask_barriers(self):
        from landmarks import corrected

        mask = np.zeros((160, 200), np.uint8)
        mask[50:71, 30:131] = 1
        line = axis(0)
        rev, _ = corrected(line, line[[-1, 0]], mask)
        np.testing.assert_allclose(rev, line[::-1])
        mask[:, 75:80] = 0
        path, method = corrected(line, [[30, 60], [120, 60]], mask)
        self.assertIsNone(path)
        path, method = corrected(line, [[75, 60], [120, 60]], mask)
        self.assertIsNone(path)
        self.assertEqual(method, "outside_mask")
