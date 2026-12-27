"""Cross-check independently readable exports against the existing geometry code."""
import argparse
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"examples")]
from extract_c20 import geometry
from public_io import write_rows
from read_reuse import decode, measurements, metadata, open_data
from reuse_export import export
from tracking import compute_moments


class ReuseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.tracker = base/"clip"/"tracker"
        self.tracker.mkdir(parents=True)
        self.args = argparse.Namespace(clip_dir=self.tracker.parent, out=base/"out.sqlite",
                                       animals=base/"ids.json", every=1, arena=None, centerline="direct")
        self.names = ["A", "B", "dish-03", "D"]
        self.meta = dict(recording_id="clip", native_width=600, native_height=100,
                         mm_per_px=.0125, arena_ids=self.names, time_base="1/1000",
                         position_rescue={"enabled": True})
        self.args.animals.write_text(json.dumps({"A": "animal-1", "D": "animal-4"}))
        self.mask = np.zeros((36, 100), np.uint8)
        cv2.ellipse(self.mask, (51, 18), (45, 12), 0, 0, 360, 1, -1)
        self.hole = self.mask.copy()
        self.hole[9:13, 45:49] = 0
        self.save_fixture()

    def save_fixture(self):
        (self.tracker/"metadata.json").write_text(json.dumps(self.meta))
        for i, name in enumerate(self.names):
            x0, y0 = 10+i*130, 30
            frames, boxes, positions, data = [], [], [], bytearray()
            for j, (mask, pts) in enumerate(zip([self.mask, None, self.hole, None], [80, 117, 170, 212])):
                frame = j*5 if self.meta.get("quick_mode") else j
                row = dict(frame=frame, time_s=str((pts-80)/1000), pts=pts, mode="full",
                           quality_flag="failed", reason="not_found", x="", y="", area="",
                           major="", minor="", wall_contact="", wall_ellipse_fraction="")
                box = dict(frame=frame, offset="", nbytes="", w="", h="", x0="", y0="")
                if mask is not None:
                    crop = zlib.compress(np.packbits(mask).tobytes())
                    box.update(offset=len(data), nbytes=len(crop), w=100, h=36, x0=x0, y0=y0)
                    data.extend(crop)
                    row.update(compute_moments(mask, x0, y0), quality_flag="ok", reason="")
                if self.meta.get("quick_mode"):
                    row["mode"] = "centroid"
                pos = dict(frame=frame, time_s=row["time_s"], arena=name, break_before=int(j==0),
                           x_px=row["x"], y_px=row["y"], source="tracker" if mask is not None else "unknown")
                if j == 1:
                    pos.update(x_px=x0+49, y_px=y0+18, source="image")
                frames.append(row)
                boxes.append(box)
                positions.append(pos)
            for suffix, values in (("frames", frames), ("masks", boxes), ("positions", positions)):
                write_rows(self.tracker/f"side_{i}_{suffix}.csv", list(values[0]), values)
            (self.tracker/f"side_{i}_masks.bin").write_bytes(data)

    def test_round_trip(self):
        export(self.args)
        with open_data(self.args.out) as db:
            info = metadata(db)
            self.assertEqual(info["arena_ids"], self.names)
            self.assertEqual(info["mm_per_px"], .0125)
            self.assertEqual(db.execute("SELECT count(*) FROM samples").fetchone()[0], 16)
            for i, name in enumerate(self.names):
                a, rescued, hole, lost = db.execute(
                    "SELECT * FROM samples WHERE arena=? ORDER BY source_frame", (name,))
                self.assertEqual(a["animal_id"], {0:"animal-1", 3:"animal-4"}.get(i))
                mask, contours, line = decode(a)
                np.testing.assert_array_equal(mask, self.mask)
                original = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
                np.testing.assert_array_equal(contours[0], original.reshape(-1,2)+[10+i*130,30])
                self.assertEqual(line.shape, (50,2))
                self.assertTrue(np.all(line[:, 0] >= a["x0"]))
                self.assertEqual((rescued["time_s"],rescued["pts"]), (.037,117))
                self.assertEqual((rescued["position_source"], rescued["x_px"]), ("image",59+i*130))
                self.assertEqual(a["mask_centroid_x_px"], a["x_px"])
                self.assertIsNone(rescued["mask_centroid_x_px"])
                self.assertEqual(decode(rescued), (None, None, None))
                self.assertEqual(hole["contour_status"], "ok")
                self.assertEqual(hole["centerline_status"], "轮廓有孔")
                np.testing.assert_array_equal(decode(hole)[0], self.hole)
                self.assertIsNone(lost["x_px"])
                self.assertEqual(lost["position_status"], "missing")
                results = list(measurements(db, name))
                original = geometry(mask, compute_moments(mask, a["x0"], a["y0"]))
                self.assertEqual(results[0][-2], original["defect_depth"])
                self.assertIsNone(results[1][-2])
        with self.assertRaises(FileExistsError):
            export(self.args)

    def test_sampling_and_axis(self):
        self.args.arena = ["D"]
        self.args.every = 2
        self.args.centerline = "v2"
        export(self.args)
        with open_data(self.args.out) as db:
            a, b = db.execute("SELECT * FROM samples ORDER BY source_frame")
            self.assertEqual((a["arena"], a["axis_method"], b["source_frame"]), ("D","direct",2))
            self.assertEqual(decode(a)[2].shape,(50,2))

    def test_quick_nonconsecutive(self):
        self.meta.update(quick_mode=True, sample_fps=5, mm_per_px=None)
        self.save_fixture()
        self.args.every = 2
        export(self.args)
        with open_data(self.args.out) as db:
            self.assertIsNone(metadata(db)["mm_per_px"])
            a, b = db.execute("SELECT * FROM samples WHERE arena='B' ORDER BY source_frame")
            self.assertEqual((a["source_frame"], b["source_frame"]), (0,10))
            self.assertEqual(a["mask_status"], "quick_mode")
            self.assertIsNone(a["centerline"])
            self.assertIsNotNone(a["x_px"])

    def test_skip_axes_and_check_clock(self):
        self.args.centerline = "none"
        f = self.tracker/"side_3_frames.csv"
        f.write_text(f.read_text().replace("0.037,", "0.039,"))
        with self.assertRaisesRegex(ValueError, "PTS"):
            export(self.args)
        self.assertFalse(self.args.out.exists())
        self.save_fixture()
        export(self.args)
        with open_data(self.args.out) as db:
            row = db.execute("SELECT * FROM samples WHERE source_frame=0").fetchone()
            self.assertEqual(row["centerline_status"], "not_requested")
            self.assertEqual(row["mask_status"], "ok")

    def test_reject_inconsistent_data(self):
        for file in ("side_2_positions.csv", "side_1_masks.csv", "side_3_masks.bin"):
            with self.subTest(file=file):
                self.save_fixture()
                (self.tracker/file).write_bytes(b"")
                with self.assertRaises(ValueError):
                    export(self.args)
                self.assertFalse(self.args.out.exists())
        self.save_fixture()
        self.args.animals.write_text('{"A":"same","D":"same"}')
        with self.assertRaises(ValueError):
            export(self.args)
