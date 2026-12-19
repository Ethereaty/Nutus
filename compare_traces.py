"""Compare the author's exported clicks with old/v2 paths in a clip-side axes archive."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from motion import output
from trace_metrics import errors


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(annotations,manifest,axes):
    annot=records(annotations); plan=records(manifest)
    by_id={r["id"]:r for r in annot}
    if len(by_id)!=len(annot) or len({r["id"] for r in plan})!=len(plan) or set(by_id)!={r["id"] for r in plan}:
        raise ValueError("annotation and manifest IDs must be unique and match")
    with np.load(axes,allow_pickle=False) as z:
        paths={k:z[k] for k in ("old","v2")}
        destination = str(z["arena"] if "arena" in z else z["side"])
        aliases = {"L":"arena_01","R":"arena_02"}
        for row in plan:
            requested = row.get("arena") or row.get("side")
            if row["clip"] != str(z["clip"]) or aliases.get(requested,requested) != aliases.get(destination,destination):
                raise ValueError("Use the clip and arena from the axes archive in every manifest row.")
    results=[]
    for r in plan:
        status=by_id[r["id"]]["status"]
        if status not in ("draft","done","unclear"):raise ValueError("unexpected trace status")
        frame=int(r["frame"]);scale=float(r["mm_per_px"])
        if not 0<=frame<len(paths["old"]) or not np.isfinite(scale) or scale<=0:raise ValueError("invalid frame or scale")
        ref=None
        if status=="done":
            points=np.array([[float(x) for x in p.split(":")] for p in by_id[r["id"]]["points"].split(";")],float)
            if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all() or np.linalg.norm(np.diff(points,axis=0),axis=1).sum()==0:
                raise ValueError("invalid completed trace")
            ref=points+np.array([float(r["x0"]),float(r["y0"])])
            if not np.isfinite(ref).all():
                raise ValueError("Trace offsets must be finite.")
        for method, seq in paths.items():
            candidate=seq[frame].astype(float)
            valid=np.isfinite(candidate).all()
            results.append(dict(id=r["id"],frame=frame,method=method,status=status,available=bool(valid),
                                errors=errors(ref,candidate,scale) if valid and ref is not None else None))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("annotations","manifest","axes","out"):p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args();output(args.out,compare(args.annotations,args.manifest,args.axes))
