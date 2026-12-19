"""Checks for the public merger/schema; no modification to study scoring."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from position_rescue import merge_public_positions, fuse
from public_measurement import portable_export, domain
from public_io import write_rows


class PublicTests(unittest.TestCase):
    def test_preserve_without_image_and_keep_frozen_semantics(self):
        points = np.array([[1., 2.],[4., 5.]])
        blank = np.full_like(points,np.nan)
        self.assertTrue(np.isnan(fuse(points,blank,100)[0]).all())
        out,source,breaks = merge_public_positions(points,blank,.01)
        np.testing.assert_array_equal(out,points)
        self.assertEqual(list(source),["tracker","tracker"])
        self.assertEqual(list(breaks),[True,False])

    def test_disagreement_and_continuity(self):
        a = np.full((8,2),np.nan); a[0]=[0,1]; a[7]=[0,2]
        b = np.repeat([[200.,200]],8,axis=0)
        p,source,cuts = merge_public_positions(a,b,.01)
        self.assertEqual(list(source),["tracker"]+["image"]*6+["tracker"])
        np.testing.assert_equal(p[[0,7]],a[[0,7]])
        self.assertEqual(list(cuts),[True,True]+[False]*5+[True])

    def test_schema_preserves_fields_and_morphology_not_filled(self):
        with tempfile.TemporaryDirectory() as d0:
            d=Path(d0)
            f=[dict(frame=0,time_s=0,quality_flag="uncertain",area=75,major=9,x=1,y=2,mode="full")]
            m=[dict(frame=0,arena="A",time_s=0,break_before=1,x_px=10,y_px=20,source="image")]
            write_rows(d/"side_0_frames.csv",list(f[0]),f)
            write_rows(d/"side_0_positions.csv",list(m[0]),m)
            portable_export(d,d,"C",{"arena_ids":["A"]},.1)
            with (d/"measurements.csv").open() as h: rows=list(csv.DictReader(h))
            self.assertEqual(rows[0]["x_mm"],"1")
            self.assertEqual(rows[0]["position_source"],"image")
            self.assertEqual(rows[0]["source_frame"],"0")
            self.assertEqual(rows[0]["area_mm2"],"")
            self.assertEqual(rows[0]["length_mm"],"")
            self.assertEqual(rows[0]["morphology_status"],"unavailable: tracking_quality")

    def test_domain_label_is_nominal(self):
        meta=dict(background_method="supplied",native_width=7680,native_height=4320,reference_clock=True,arena_ids=["L","R"])
        d=domain(meta,"L","Mesostoma sp.")
        self.assertTrue(d["out_of_training_domain"])
        self.assertEqual(d["declared_culture_group"],"Mesostoma sp.")
        self.assertFalse(d["sideStand_eligible"])
        self.assertFalse(domain(meta,"L","Mesostoma sp.","mesostoma")["out_of_training_domain"])
        self.assertTrue(d["training_domain_check"].startswith("nominal_"))

if __name__ == "__main__":
    unittest.main()
