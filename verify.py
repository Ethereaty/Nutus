"""Offline acceptance tests. All generated files live in a fresh temporary directory."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
from motion import load
from pair_qc import score_pair
from score_fixed import score
import numpy as np


def cli(cwd,script,*args,fail=False):
    result=subprocess.run([sys.executable,"-B",str(HERE/script),*map(str,args)],cwd=cwd,
                          env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
                          capture_output=True,text=True)
    if (result.returncode==0)==fail:
        raise RuntimeError(f"{script} unexpected exit {result.returncode}\n{result.stderr}")


def run(tmp, runtime_only=False):
    if not __debug__:
        raise RuntimeError("Run verify.py without -O so that validation assertions are active.")
    checked=0
    for line in (HERE/("SHA256SUMS" if (HERE/"SHA256SUMS").exists() else "VERIFY_ASSETS.sha256")).read_text(encoding="utf-8").splitlines():
        expected,name=line.split("  ",1); file=HERE/name
        with file.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError(name)
        checked+=1
    sample=HERE/"examples/synthetic"
    video=sample/"DSC_demo.MOV"; target=tmp/"clips/DSC_demo"
    background=tmp/"background.npy"
    cli(tmp,"make_background.py","--video",video,"--frame","0","--out",background)
    np.testing.assert_array_equal(np.load(background),np.load(sample/"background.npy"))
    cli(tmp,"motion.py","track","--video",video,"--background",background,"--geometry",sample/"ellipses.json",
        "--rings",sample/"ring_L.npz",sample/"ring_R.npz","--out",target)
    counts=[]
    for side in (0,1):
        with (target/"tracker"/f"side_{side}_frames.csv").open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==181 and all(int(r["pts"])==j*1001 and int(r["frame"])==j for j,r in enumerate(rows))
        counts.append(sum(r["quality_flag"]=="ok" for r in rows))
        assert counts[-1]>150 and rows[0]["quality_flag"]!="ok"
    qc=tmp/"tracking-qc"
    cli(tmp,"report_track.py","--video",video,"--track-dir",target,"--out",qc)
    report=json.loads((qc/"report_input.json").read_text(encoding="utf-8"))
    animals=report["recordings"][0]["animals"]
    assert len(animals)==2 and all(len(a["checks"])==6 for a in animals)
    assert all(a["axis_coverage"] is None and a["out_of_training_domain"] is None
               and not a["series"]["frame_difference"] for a in animals)
    assert "Tracking-only review" in (qc/"report.html").read_text(encoding="utf-8")
    cli(tmp,"motion.py","report","--run-dir",qc)
    refused=tmp/"wrong-source-qc"
    cli(tmp,"report_track.py","--video",background,"--track-dir",target,"--out",refused,fail=True)
    assert not refused.exists()
    cmd=("window","--clips",target.parent,"--clip",target.name,"--side","L","--video",video,"--mm-per-px",".01")
    result=tmp/"window.json"; cli(tmp,"motion.py",*cmd,"--first",46,"--out",result)
    w=json.loads(result.read_text(encoding="utf-8"));assert w["frame_difference_features"]["steps"]==14
    assert {k:v["status"] for k,v in w["local_activity_model"].items()}=={"centroid":"scored","augmented":"scored"}
    assert set(w["curl_comparison_models"])=={"motion_and_contour","motion_contour_and_shape"} and all(0<=v[0]<=1 for v in w["curl_comparison_models"].values())
    # Known synthetic left arena. Catch errors in intensity conversion,
    # clock, scale or score application even when scores remain in [0,1].
    assert counts == [177,177]
    assert w["window"]["sample_frames"] == [46+round(88*i/14) for i in range(15)]
    np.testing.assert_allclose(
        [w["local_activity_features"]["centroid_net_mm"],
         w["local_activity_features"]["centroid_path_mm"],
         w["frame_difference_features"]["B"],
         w["local_activity_model"]["centroid"]["score"]],
        [0.030875332690460243,0.11979445431331857,47.422795349595866,0.3468095615329804],
        rtol=1e-6, atol=1e-8)
    channels=w['behaviors']
    assert set(channels)=={'localMotion','curl','contraction','overlap','sideStand','writhing'}
    assert channels["sideStand"]["status"]=="unsupported_for_declared_culture"
    assert channels["sideStand"]["probability"] is None
    assert channels["overlap"]["probability"] is None
    assert channels["overlap"]["status"]=="missing_usable_baseline_clock"
    assert channels['writhing']['probability'] is None and channels['writhing']['status']=='model_not_established'
    # Missing evidence is retained; a measured zero is allowed.
    features={**w["frame_difference_features"],**w["window"]}; models=load("curl_pair.json")
    zero=dict(features,B=0.0)
    assert "ABC" in score_pair(zero,dict(features,B=0.0),models,score)
    for key,block in models['ABCD']['blocks'].items():
        missing={**features,**dict.fromkeys(block['fields'],"")}
        assert "缺测" in score_pair(missing,features,models,score)
    wrong_scale=tmp/"wrong_scale.json"
    cli(tmp,"nutus.py","window","--clips",target.parent,"--clip",target.name,"--side","L",
        "--video",video,"--first",46,"--out",wrong_scale,fail=True)
    assert not wrong_scale.exists()
    unsupported=tmp/"unsupported.json"
    cli(tmp,"motion.py",*cmd,"--first",160,"--out",unsupported,fail=True)
    assert not unsupported.exists()
    archive=tmp/"axes.npz";cli(tmp,"motion.py","axes","--clips",target.parent,"--clip",target.name,"--side","L","--out",archive)
    with np.load(archive,allow_pickle=False) as f:
        assert f["old"].shape==f["v2"].shape==(181,50,2)
        assert np.isnan(f['v2'][f['method']==0]).all() and np.isfinite(f['v2'][f['method']>0]).all()
        a=f['old'][90].astype(float)
        assert np.isfinite(a).all()
    # Reverse the endpoints of an identical curve to check orientation independence.
    ann=tmp/"annotations.csv"; man=tmp/"trace_plan.csv"
    points=";".join(f"{x}:{y}" for x,y in a[::-1])
    ann.write_text("id,status,points\nexample,done,"+points+"\n")
    man.write_text("id,clip,side,frame,x0,y0,mm_per_px\nexample,DSC_demo,L,90,0,0,0.01\n")
    cli(tmp,"compare_traces.py","--annotations",ann,"--manifest",man,"--axes",archive,"--out",tmp/"comparison.json")
    compare=json.loads((tmp/"comparison.json").read_text(encoding="utf-8"))
    assert compare[0]['errors']['point_mm']<1e-8 and compare[0]['errors']['turn_deg']<1e-7
    if runtime_only:
        return dict(scope="runtime_only",files_verified=checked,synthetic_frames_per_side=181,quality_ok=counts,
                    native_window_steps=w["frame_difference_features"]["steps"],axis_points=50)
    if not (HERE/"examples/discovery/all_behavior_features.csv").is_file():
        raise ValueError("Study fixtures are not included in the runtime-only archive; use verify.py --runtime-only.")
    cli(tmp,"motion.py","reproduce","--out",tmp/"results.json")
    result=json.loads((tmp/"results.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose([result["local_activity"][k]["estimate"] for k in ("centroid","augmented")],[.6401515151515152,.7628787878787878],atol=1e-10)
    curl={r["model"]:r for r in result["curl_nested_group_cv"]}
    assert (curl['paired_difference']['pos'],curl['paired_difference']['neg'],curl['paired_difference']['used_groups'])==(24,64,18)
    np.testing.assert_allclose([curl['motion_and_contour']['AUC'],curl['motion_contour_and_shape']['AUC'],curl['paired_difference']['BA']],[.8253783353245716,.9361559139784945,.11140979689366781],atol=1e-8)
    axis=result["centerlines"]
    assert axis["coverage"]["all"]["attempted_frames"]==1083588
    assert [axis["coverage"][k]["attempted_frames"] for k in ('curl','overlap')]==[2136,1424]
    np.testing.assert_allclose([axis["coverage"]["curl"][k]["mean"] for k in ("old","v2")],[.713,.865],atol=.0005)
    np.testing.assert_allclose([axis['author_trace'][k]['correct']['mean'] for k in ('old','v2','repeat')],[.947619047619,.939814814815,1],atol=1e-10)
    assert axis['synthetic_crossing_peaks']=={k:dict(attempted=18,returned=n,correct_order=0) for k,n in [('old',5),('v2',10)]}
    cli(tmp,"replay_behaviors.py","--out",tmp/"all_behavior.json")
    all_labels=json.loads((tmp/"all_behavior.json").read_bytes())
    assert all_labels["checked_oof_predictions"]==14672 and len(all_labels["results"])==246
    return dict(behavior_tasks=10, behavior_reference_analyses=30, checked_oof_predictions=14672, files_verified=checked,synthetic_frames_per_side=181,quality_ok=counts,
                native_window_steps=w["frame_difference_features"]["steps"],axis_points=50,discovery_curl_windows=88,
                discovery_activity_windows=41,synthetic_crossing_peaks_per_method=18)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-only",action="store_true",help="Skip archived study fixtures and validate the synthetic runtime")
    parser.add_argument("--with-study",action="store_true",help="Require separate discovery fixtures")
    args=parser.parse_args()
    if args.with_study and args.runtime_only:
        parser.error("Choose only one verification scope.")
    if not args.with_study and not (HERE/"examples/discovery/all_behavior_features.csv").is_file():
        args.runtime_only=True
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp),runtime_only=args.runtime_only),indent=2))
