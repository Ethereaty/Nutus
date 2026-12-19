"""Regression tests for the public measurement contract, using synthetic inputs."""
import io
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import legacy_extractor as legacy
from batch_run import layout, ProjectLoader, window_starts
from bend import unpack, geometry, window_geometry_cache
from media import sample_clock, selected_frames
from public_io import clocks_from, write_rows
from public_measurement import domain, validate_positions
from report_inputs import speed_series


class WindowTests(unittest.TestCase):
    def test_native_grid(self):
        times = np.arange(130)*legacy.DT
        end, ids = sample_clock(times, 41, legacy=True)
        self.assertEqual(end, 130)
        self.assertEqual(ids, legacy.sampled_frames(41,129))
        with self.assertRaises(ValueError):
            sample_clock(times, 42, legacy=True)

    def test_vfr(self):
        times = np.cumsum([0]+[.035,.055]*40)
        end, ids = sample_clock(times, 3, duration=2.2)
        self.assertEqual(len(set(ids)),15)
        self.assertEqual(ids, [int(np.argmin(abs(times-t))) for t in np.linspace(times[3],times[end-1],15)])
        for invalid in [np.nan,np.inf,times[4]]:
            bad = times.copy()
            bad[5] = invalid
            with self.assertRaises(ValueError):
                sample_clock(bad,0)

    def test_nonreference_baseline(self):
        rows = [{"time_s": i/20} for i in range(5000)]
        self.assertEqual(legacy.baseline_indices(rows,False),list(range(1200,4801,4)))
        row = dict(first_frame=100,frame=190,last_frame=280,_reference_clock=False)
        self.assertFalse(legacy.outside_baseline_buffer(row,rows,380))
        self.assertTrue(legacy.outside_baseline_buffer(row,rows,381))

    def test_missing_frame_rejected(self):
        with self.assertRaisesRegex(ValueError,"Missing requested"):
            list(selected_frames(ROOT/'examples/synthetic/DSC_demo.MOV',[180,181],legacy=True))

    def test_uncertain_centroid_cannot_bridge_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            frames = [dict(x=str(i),y="2",quality_flag="ok") for i in range(89)]
            boxes = [dict(nbytes="0") for _ in frames]
            blob = path/'empty'
            blob.touch()
            row = dict(J1='test',group='g',side='L',clip='c',source='video',
                       first_frame=0,last_frame=88,frame=44)
            with patch.object(legacy,'read_native',return_value=(frames,boxes,None,blob)):
                def measure():
                    return legacy.measure(row,{},path,path,0.1,{'grid':{'curl':{'thresholds':[]},
                                                                        'sideStand':{'thresholds':[]}}})
                self.assertAlmostEqual(measure()['centroid_path_mm'],8.8)
                frames[1]['quality_flag']='uncertain'
                result = measure()
                self.assertIsNone(result['centroid_path_mm'])
                self.assertAlmostEqual(result['centroid_net_mm'],8.8)
                frames[0]['quality_flag']='missing'
                self.assertIsNone(measure()['centroid_net_mm'])

    def test_mask_integrity(self):
        for raw in (b'bad',zlib.compress(b'123')):
            with self.assertRaises(ValueError):
                unpack(dict(w=2,h=3,nbytes=len(raw),offset=0),io.BytesIO(raw))

    def test_cache_lifetime(self):
        with patch('bend._geometry',return_value=(None,'missing')) as calc:
            mask = np.zeros((6,8),np.uint8)
            with window_geometry_cache():
                geometry(mask)
                geometry(mask.copy())
                geometry(mask.T)
                mask[0,0]=1
                geometry(mask)
                self.assertEqual(calc.call_count,3)
            geometry(mask)
            self.assertEqual(calc.call_count,4)


class MetadataTests(unittest.TestCase):
    def test_no_taxonomic_promotion(self):
        meta = dict(native_width=7680,native_height=4320,reference_clock=True,
                    arena_ids=['A','B'],background_method='supplied')
        for label, ok in [('Mesostoma sp.',False),('Mesostoma ehrenbergii',False),
                          ('Girardia sp.',True),('Girardia cf. tigrina',True),
                          ('Guizhou Dugesia',True),('ABC',False),(None,False)]:
            out=domain(meta,'A',label,warn=False)
            self.assertEqual(out['declared_culture_group'],label)
            self.assertTrue(out['out_of_training_domain'])
            self.assertEqual(out['sideStand_eligible'],ok)
        with self.assertRaises(ValueError):
            domain(meta,'A','Mesostoma sp.','girardia',warn=False)
        meta['background_method']='recording_q80'
        self.assertTrue(domain(meta,'A',None,'dugesia',warn=False)['out_of_training_domain'])

    def test_clock_arena_column_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'clock.csv'
            row=dict(phase='baseline',group='g',arena='L',clip='a',status='unknown',high_or_later_frame='0')
            write_rows(p,list(row),[row])
            self.assertEqual(clocks_from(p,['well'])['g','well']['side'],'well')
            for entries in [[row,row],[dict(row,high_or_later_frame='-2')]]:
                write_rows(p,list(row),entries)
                with self.assertRaises(ValueError):
                    clocks_from(p,['well'])

    def test_rescue_alignment(self):
        frame = dict(frame='0',time_s='0',quality_flag='ok',x='0',y='4')
        rec = dict(arena='a',frame='0',time_s='0',x_px='0',y_px='4',break_before='1',source='tracker')
        validate_positions([frame],[rec],'a')
        for bad in [[],[rec,rec],[dict(rec,time_s='1')],[dict(rec,x_px='1')],[dict(rec,arena='b')]]:
            with self.assertRaises(ValueError):
                validate_positions([frame],bad,'a')

    def test_speed_no_bridging(self):
        rows = [dict(x=str(i),y='0',time_s=i/4,quality_flag='ok') for i in range(5)]
        rows[2]['quality_flag']='uncertain'
        self.assertEqual([s for t,s in speed_series(rows,None,.5)],[None,2,None,None,2])
        pos = [dict(x_px=str(i),y_px='0',break_before=str(int(i==3))) for i in range(5)]
        self.assertEqual([s for t,s in speed_series(rows,pos,.5)],[None,2,2,None,2])

    def test_config_ambiguity(self):
        with self.assertRaises(ValueError):
            yaml.load("track:\n  mm_per_px: 1\n  mm_per_px: 2\n",Loader=ProjectLoader)
        for config in [dict(recordings={'x':{'window':{'frst':1}}}),
                       dict(recordings={'x':{},'./x':{}}),dict(recordings={'x':{'trck':{}}})]:
            with self.assertRaises(ValueError):
                layout(config,ROOT)

    def test_explicit_relative_recording(self):
        key='../source.mov'
        r=layout({'recordings':{key:{'window':{'group':'g'}}}},ROOT)
        self.assertEqual(r[0][3],{'group':'g'})

    def test_tiny_steps_unique_frames(self):
        self.assertEqual(window_starts([0.,1.,2.,3.],{'window_step_seconds':1e-7},2.),[0,1,2])
        with self.assertRaises(ValueError):
            window_starts([0.,1.],{'window_starts':[0,0]},1.)
