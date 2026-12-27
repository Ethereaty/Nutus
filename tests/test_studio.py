import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import studio


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.demo = ROOT / "examples/synthetic"
        self.config = json.loads((self.demo / "arenas.json").read_text())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)
        self.job = dict(
            video=str(self.demo / "DSC_demo.MOV"),
            background=str(self.demo / "background.npy"),
            preview=True,
            purpose="shape",
            scale=self.config["scale_mm_per_px"],
            arenas=self.config["arenas"],
        )

    def test_preview(self):
        studio.execute(self.run_dir, self.job)
        meta = studio.load(self.run_dir / "summary.json")
        self.assertEqual(len(meta["arenas"]), 2)
        self.assertEqual(meta["frames"], 60)
        with studio.open_data(self.run_dir / "data.sqlite") as db:
            record = json.loads(db.execute("SELECT json FROM metadata").fetchone()[0])
            self.assertEqual(record["studio"]["scope"], "preview")
            self.assertFalse(record["studio"]["practice"])
        self.assertTrue(meta["preview"])
        series = studio.series(self.run_dir, "arena_01")
        self.assertEqual(len(series), 60)
        self.assertIsNone(series[0][2])
        self.assertGreater(series[46][2], 0)
        self.assertIsNotNone(studio.overlay(self.run_dir, "arena_01", 46)["line"])
        self.assertIsNone(studio.overlay(self.run_dir, "arena_01", 0)["line"])
        self.assertTrue((self.run_dir / "metrics.csv").exists())
        # Saving manual tips must not edit either tracking artifact or another arena.
        import landmarks

        path = self.run_dir / "data.sqlite"
        db_before = path.read_bytes()
        csv_before = (self.run_dir / "metrics.csv").read_bytes()
        line = studio.overlay(self.run_dir, "arena_01", 46)["line"]
        payload = {
            "revision": "0",
            "change": {
                "keys": {"46": [line[0], line[-1]], "48": None},
                "radius": 15,
                "direction": "both",
            },
        }
        with studio.open_data(path) as db:

            def review(name, change):
                return landmarks.review(db, self.run_dir / "edits", name, change)

            saved = review("arena_01", payload)
            self.assertEqual(saved["rows"][46]["status"], "manual")
            self.assertEqual(saved["rows"][47]["status"], "suggested")
            self.assertEqual(saved["rows"][48]["status"], "blocked")
            self.assertIsNone(saved["rows"][49]["points"])
            self.assertEqual(review("arena_01", {}), saved)
            self.assertEqual(review("arena_02", {})["state"]["keys"], {})
            with self.assertRaisesRegex(ValueError, "changed elsewhere"):
                review("arena_01", payload)
        self.assertEqual(db_before, path.read_bytes())
        self.assertEqual(csv_before, (self.run_dir / "metrics.csv").read_bytes())

    def test_limits(self):
        for key, value in [("scale", 0), ("arenas", []), ("purpose", "bad")]:
            with self.assertRaises(ValueError):
                studio.validate(self.job | {key: value})
        with self.assertRaises(ValueError):
            studio.validate(self.job | {"arenas": [self.job["arenas"][0]] * 2})

    def test_revisiting_a_frame_preserves_timing_and_decoder_position(self):
        source = studio.Frames(studio.probe(self.job["video"]))
        self.addCleanup(source.close)
        first = source.get(4)
        pts = source.frame.pts
        source.get(5)
        self.assertEqual(source.get(4, pts), first)
        self.assertEqual(source.index, 5)
        with self.assertRaisesRegex(ValueError, "timestamps differ"):
            source.get(4, pts + 1)
        self.assertAlmostEqual(source.get(6)[1], 6 * 1001 / 30000)
        source.close()
        self.assertFalse(source.cache)

    def test_cache_budget(self):
        source = studio.Frames(studio.probe(self.job["video"]))
        self.addCleanup(source.close)
        source.cache_limit = 1
        self.assertTrue(source.get(0)[0])
        self.assertFalse(source.cache)

    def test_source(self):
        info = studio.probe(self.job["video"])
        self.assertEqual((info["width"], info["frames"]), (1920, 181))
        source = studio.Frames(info)
        try:
            for frame in (46, 47, 0):
                jpeg, clock = source.get(frame)
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
                self.assertAlmostEqual(clock, frame * 1001 / 30000)
        finally:
            source.close()


class MeasurementTests(unittest.TestCase):
    def test_hull_not_inertia(self):
        import numpy as np

        contour = np.array(
            [[0, 0], [8, 0], [8, 6], [5, 6], [5, 3], [3, 3], [3, 6], [0, 6]], np.int32
        )
        self.assertAlmostEqual(studio.depth([contour]), 0.3)
        self.assertAlmostEqual(studio.depth([contour[::-1].copy()]), 0.3)
        self.assertIsNone(studio.depth([]))
        self.assertEqual(
            studio.depth([np.array([[0, 0], [8, 0], [8, 6], [0, 6]], np.int32)]), 0
        )

    def test_workspace_handles_changed_input(self):
        import shutil

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            video = folder / "clip.mov"
            shutil.copyfile(ROOT / "examples/synthetic/DSC_demo.MOV", video)
            workspace = studio.Workspace(folder)
            try:
                key = workspace.select(video)["video"]["key"]
                with self.assertRaises(ValueError):
                    workspace.api("frame", {"frame": 0, "key": "invalid"})
                workspace.api("frame", {"frame": 0, "key": key})
                with video.open("ab") as file:
                    file.write(b"x")
                with self.assertRaises(ValueError):
                    workspace.api("frame", {"frame": 0, "key": key})
                with self.assertRaises(ValueError):
                    workspace.api("history-open", {"id": "../"})
            finally:
                workspace.decoder.close()
