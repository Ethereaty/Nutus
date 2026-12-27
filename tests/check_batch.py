"""Run from the software root. Uses synthetic media only."""
from pathlib import Path
import sys,subprocess,tempfile,json,csv,yaml,shutil
app=Path.cwd()
def run(*args,bad=False):
 r=subprocess.run([sys.executable,'-B','nutus.py',*map(str,args)],capture_output=True,text=True)
 if (r.returncode==0)==bad:raise RuntimeError((args,r.stderr))
 return r.stderr
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp);s=app/'examples/synthetic'
 for v in ['A','Z']: shutil.copyfile(s/'DSC_demo.MOV',d/(v+'.MOV'))
 (d/'clocks.csv').write_text('phase,group,arena,clip,status,high_or_later_frame\nbaseline,group1,arena_01,Z,unknown,0\nbaseline,group1,arena_02,Z,visible_release,2\n')
 cfg=yaml.safe_load(Path('project.example.yaml').read_text())
 cfg.update(video_dir='.',output_dir='output',window=dict(culture_group='Girardia sp.',clocks='clocks.csv',other_postures=True))
 for k in ['background','arenas']:cfg['track'][k]=str(app/cfg['track'][k])
 cfg['track']['rings']=[str(app/x) for x in cfg['track']['rings']]
 cfg['track']['position_rescue']=True
 (d/'project.yaml').write_text(yaml.safe_dump(cfg))
 run('run','--config',d/'project.yaml','--jobs',2)
 out=d/'output'
 wins=list(out.glob('*/windows/*/*.json'));assert len(wins)==4
 for path in wins:
  w=json.loads(path.read_text()); assert w['baseline']['clip']=='Z'
  assert w['declared_culture_group']=='Girardia sp.' and w['sideStand_eligible']
  for k in ['sideStand','overlap']:
   assert w['behaviors'][k]['status']=='insufficient_matched_baseline'
  assert w['rescued_position']['sampled_steps']==14
 print('cross-clip parallel, position rescue and short baseline OK')
 v=d/'A.MOV'
 run('track','--video',v,'--arenas',s/'arenas.json','--background',s/'background.npy','--sample-fps',5,'--out',d/'quick')
 assert 'full-rate' in run('window','--video',v,'--first',0,'--clips',d,'--clip','quick','--arena','L','--out',d/'bad.json',bad=True)
 rows=list(csv.DictReader((d/'quick/measurements.csv').open()))
 assert len(rows)==62 and all(not r['area_mm2'] and not r['length_mm'] for r in rows)
 print('quick OK')
 rows_quick=[r for name in ['arena_01','arena_02'] for r in [x for x in rows if x["arena"]==name][::2]]
 # Reuse must still work after the synthetic videos have been moved away.
 for video in d.glob("*.MOV"):
  video.rename(video.with_suffix(".hidden"))
 sys.path.insert(0,str(app/'examples'))
 from read_reuse import open_data,decode,measurements
 import numpy as np
 for method,key in [('direct','old'),('v2','v2')]:
  database=d/f"{method}.sqlite"
  run('export','--clip-dir',out/'A','--out',database,'--centerline',method)
  with open_data(database) as db:
   for name in ['arena_01','arena_02']:
    with np.load(out/'A'/'axes'/f'{name}.npz') as axes:
     paths=axes[key]
    rows=db.execute('SELECT * FROM samples WHERE arena=? ORDER BY source_frame',(name,))
    for row,path in zip(rows,paths,strict=True):
     mask,contours,line=decode(row)
     if line is None: assert np.isnan(path).all()
     else: np.testing.assert_array_equal(line,path)
     if mask is None: assert contours is None
     else: assert contours and mask.sum()==row['area_px']
    values=list(measurements(db,name))
    assert len(values)==181 and any(row[-2] is not None for row in values)
 run('export','--clip-dir',d/'quick','--out',d/'sparse.sqlite','--every',2)
 with open_data(d/'sparse.sqlite') as db:
  samples=db.execute('SELECT arena,source_frame,mask_status FROM samples ORDER BY arena,source_frame')
  for sample,original in zip(samples,rows_quick,strict=True):
   assert tuple(sample)==(original['arena'],int(original['source_frame']),'quick_mode')
 print('offline export, exact axes and sparse source frames OK')
