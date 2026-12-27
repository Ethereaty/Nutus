"""Geometry checks with known centerlines, independent of animal identification."""

import sys
from pathlib import Path
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landmarks import corrected, contained
from midline_guides import fit, transfer


def tube(points, radius=12):
    mask = np.zeros((180, 210), np.uint8)
    cv2.polylines(mask, [np.rint(points).astype(np.int32)], False, 1, 2 * radius)
    return mask


class GuideTests(unittest.TestCase):
    def test_off_center_inside_is_insufficient(self):
        mask = tube([[35, 80], [165, 80]])
        bad = np.column_stack(
            [np.linspace(23, 177, 50), 80 + 8 * np.sin(np.linspace(0, np.pi, 50))]
        )
        self.assertTrue(contained(bad, mask))
        out, _ = corrected(bad, bad[[0, -1]], mask)
        self.assertLess(np.max(abs(out[6:-6, 1] - 80)), 1.25)
        self.assertEqual(out.shape, (50, 2))

    def test_bent_tube(self):
        theta = np.linspace(-1.35, 1.35, 140)
        center = np.c_[100 + 62 * np.sin(theta), 105 - 62 * np.cos(theta)]
        pts = center[[0, -1]] + np.array([[-2, 10], [2, 10]])
        mask = tube(center)
        path, how, sections = fit(mask, pts)
        self.assertEqual(how, "section_midpoints")
        self.assertTrue(contained(path, mask))
        self.assertGreater(len(sections), 5)
        radial = np.linalg.norm(path[6:-6] - [100, 105], axis=1)
        self.assertLess(np.median(abs(radial - 62)), 2)
        np.testing.assert_allclose(path[[0, -1]], pts)
        reverse, _, _ = fit(mask, pts[::-1])
        np.testing.assert_allclose(reverse, path[::-1], atol=0.01)

    def test_single_and_multiple_manual_guides(self):
        mask = tube([[35, 80], [165, 80]])
        for guides in [[[100, 75]], [[60, 77], [95, 83], [145, 78]]]:
            p, how, _ = fit(mask, [[23, 80], [177, 80]], controls=guides)
            self.assertEqual(how, "manual_curve")
            for pt in guides:
                self.assertLess(np.linalg.norm(p - pt, axis=1).min(), 1e-5)
        bad, status, _ = fit(mask, [[23, 80], [177, 80]], controls=[[100, 20]])
        self.assertIsNone(bad)
        self.assertEqual(status, "guide_outside")

    def test_transfer_uses_full_exemplar(self):
        m = tube([[35, 80], [165, 80]])
        n = tube([[39, 85], [169, 85]])
        ends = np.array([[23, 80], [177, 80]])

        def moved(dy):
            axis, _, _ = fit(m, ends, controls=[[100, 80 + dy]])
            path = transfer(axis, m, n)
            self.assertIsNotNone(path)
            dest, how, _ = fit(n, path[[0, -1]], prior=path)
            self.assertEqual(how, "guided_sections")
            self.assertTrue(contained(dest, n))
            return dest

        self.assertGreater(moved(5)[25, 1] - moved(-5)[25, 1], 2)
        self.assertIsNone(transfer(moved(0), n, np.zeros_like(n)))

    def test_hole_and_split(self):
        m = tube([[35, 80], [165, 80]])
        m[:, 99:101] = 0
        self.assertIsNone(fit(m, [[23, 80], [177, 80]])[0])
        m = tube([[35, 80], [165, 80]])
        m[78:81, 80:85] = 0
        self.assertIsNone(fit(m, [[23, 80], [177, 80]])[0])


class PropagationTests(unittest.TestCase):
    def generate(self, stop=False, conflict=False):
        from midline_guides import propagate

        masks = [tube([[35, 80], [165, 80]]) for _ in range(7)]

        def image(i):
            return masks[i], np.array([i * 2, 0])

        def assign(item, path, method, cuts, origin):
            item.update(axis=path + origin, axis_status=method)

        result = [dict(status="unmarked", points=None, anchors=[]) for _ in range(7)]
        keys = {2: [[27, 80], [181, 80]]}
        guides = {2: np.array([[104, 85]])}
        if stop:
            keys[4] = None
            result[4]["status"] = "blocked"
        if conflict:
            keys[6] = [[189, 80], [35, 80]]
            guides[6] = np.array([[112, 85]])
        for k, v in keys.items():
            if v is not None:
                result[k].update(status="manual", points=v, anchors=[k])
        propagate(result, keys, guides, image, assign, set(), list(range(7)), 4, "both")
        return result

    def test_guide_without_tracker_axis_and_barrier(self):
        r = self.generate(stop=True)
        for j in [0, 1, 3]:
            self.assertEqual(r[j]["axis_status"], "guided_sections")
            np.testing.assert_allclose(r[j]["axis"][[0, -1]], r[j]["points"], atol=0.01)
            self.assertGreater(r[j]["axis"][25, 1], 81)
        self.assertEqual(r[4]["status"], "blocked")
        self.assertIsNone(r[5]["points"])

    def test_disagreement(self):
        r = self.generate(conflict=True)
        self.assertEqual(r[4]["status"], "conflict")
        self.assertIsNone(r[4]["points"])
