"""Re-fit discovery comparisons by paired-pool group and audit held-out results."""
import argparse
import csv
import gzip
from pathlib import Path

from motion import BASE, load, output
from discovery_cv import NAMES, REFS, fit_task, label, eligible, num
from legacy_extractor import read_csv
from score_fixed import score
import numpy as np


def check_metrics(rows, reference):
    if {r["model"] for r in rows} != set(reference):
        raise ValueError("models with results differ from archive")
    for row in rows:
        other=reference[row["model"]]
        for key in ("n","animals","groups","pos","neg","excluded","disagree","used","used_animals","used_groups"):
            if int(row[key])!=int(other[key]):
                raise ValueError(f"denominator mismatch: {row['tag']} / {key}")
        if row["model"]!="不可估":
            for metric in ("AUC","BA"):
                for suffix in ("","_lo","_hi","_valid"):
                    col=metric+suffix
                    np.testing.assert_allclose(row[col],float(other[col]),atol=1e-8,rtol=1e-9)


def replay(refs):
    folder=BASE/"examples/discovery"
    data=read_csv(folder/"all_behavior_features.csv")
    if len(data)!=95 or len({r["J1"] for r in data})!=95:
        raise ValueError("require the 95 distinct development windows")
    metadata={"J1","group","animal"} | {f"{tag}_{ref}" for tag in NAMES for ref in REFS}
    for row in data:
        for key in row.keys()-metadata:
            row[key]=num(row[key])
    archive=read_csv(folder/"behavior_reference_metrics.csv")
    with gzip.open(folder/"behavior_reference_oof.csv.gz","rt",encoding="utf-8",newline="") as f:
        held=list(csv.DictReader(f))
    models=load("discovery_behavior_fits.json")
    report={"stage":"discovery_nested_group_cv","checked_oof_predictions":0,"results":[]}
    for ref in refs:
        for tag in NAMES:
            rows,pred,fits,_=fit_task(data,tag,ref)
            expected={r["model"]:r for r in archive if (r["tag"],r["ref"])==(tag,ref)}
            check_metrics(rows,expected)
            source=[r for r in held if (r["tag"],r["ref"])==(tag,ref)]
            previous={(r["model"],r["J1"]):r for r in source}
            keys={(r["model"],r["J1"]) for r in pred}
            if len(keys)!=len(pred) or len(source)!=len(previous) or keys!=previous.keys():
                raise ValueError("duplicate or missing held-out window/model")
            if pred:
                ordered=[previous[r["model"],r["J1"]] for r in pred]
                np.testing.assert_allclose([[r["score"],r["cut"]] for r in pred],
                                           [[float(r["score"]),float(r["cut"])] for r in ordered],atol=1e-8,rtol=1e-9)
                if any((r["y"],r["hit"])!=(int(o["y"]),int(o["hit"])) for r,o in zip(pred,ordered)):
                    raise ValueError("held-out reference or call differs")
            if ref=="一致":
                saved=models.get(tag,{})
                if saved.keys()!=fits.keys():
                    raise ValueError("model availability differs from archive")
                valid=[r for r in data if eligible(r,tag,ref) and label(r[f"{tag}_{ref}"])>=0]
                for name in fits:
                    np.testing.assert_allclose([score(r,fits[name]) for r in valid],
                                               [score(r,saved[name]) for r in valid],atol=1e-8,rtol=1e-9)
            report["checked_oof_predictions"]+=len(pred)
            report["results"].extend(rows)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",choices=("all","consensus","first","second"),default="all")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); ref={"all":REFS,"consensus":["一致"],"first":["A"],"second":["B"]}[a.reference]
    if not (BASE/"examples/discovery/all_behavior_features.csv").is_file():
        p.error("Discovery replay requires the separate study fixtures. Use verify.py for runtime checks.")
    output(a.out,replay(ref))
