"""Portable tracking of independently drawn regions."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from confirmed_arenas import SCHEMA, fingerprint, mask_for, simple_polygon


class LayoutTests(unittest.TestCase):
    def test_boundary(self):
        self.assertFalse(simple_polygon(np.array([[0,0],[8,8],[0,7],[6,0]])))
        self.assertFalse(simple_polygon(np.array([[0,0],[9,0],[9,9],[4,0],[0,9]])))

    def test_layouts(self):
        shapes = [dict(shape="circle", ellipse=[80,80,75,75]),
                  dict(shape="ellipse", ellipse=[240,80,76,67]),
                  dict(shape="polygon", vertices=[[325,5],[475,5],[475,155],[325,155]]),
                  dict(shape="polygon", vertices=[[485,5],[595,5],[595,45],[635,45],[635,155],[485,155]])]
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for count in (1,2,4):
                frames = base / f"images{count}"
                frames.mkdir()
                bg = np.full((160,160*count),200,np.uint8)
                np.save(base/"bg.npy", bg.astype(float)*4)
                for t in range(12):
                    frame = bg.copy()
                    for i in range(count):
                        cv2.ellipse(frame,(i*160+70+t,80),(21,6),0,0,360,30,-1)
                    cv2.imwrite(str(frames/f"{t:04}.png"),frame)
                areas = [dict(s,id=f"roi{i}",body_length_mm=0.42,
                              body_length_confirmed=True,body_length_method="entered")
                         for i,s in enumerate(shapes[:count])]
                layout = dict(schema=SCHEMA,confirmed=True,width=bg.shape[1],height=160,
                              source_sha256=fingerprint(frames),scale_mm_per_px=.01,arenas=areas)
                path = base/"layout.json"
                path.write_text(json.dumps(layout))
                out = base/f"result{count}"
                result = subprocess.run([sys.executable,str(ROOT/"nutus.py"),"track",
                    "--video",str(frames),"--sequence-fps","10","--background",str(base/"bg.npy"),
                    "--arenas",str(path),"--out",str(out)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                meta = json.loads(next(out.rglob("metadata.json")).read_text())
                self.assertEqual(meta["arena_ids"],[a["id"] for a in areas])
                self.assertEqual([m["usable"] for m in meta["measurements"]],[12]*count)
            saved = json.loads((out/"geometry/arena_shapes.json").read_text())
            mask = mask_for(bg.shape,saved[-1])
            self.assertFalse(mask[25,610])
            self.assertTrue(mask[65,610])
