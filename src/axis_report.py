"""Equal-animal summaries of availability and comparison with the author's tracings."""
from collections import defaultdict
import numpy as np
from legacy_extractor import read_csv


def summarize(rows, values):
    by_animal = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        if value is not None and np.isfinite(value):
            by_animal[row["group"], row["animal"]].append(value)
    if not by_animal:
        return {"n": 0, "mean": None, "ci95": None}
    animals=sorted(by_animal)
    means=np.array([np.mean(by_animal[a]) for a in animals])
    groups, idx=np.unique([a[0] for a in animals],return_inverse=True)
    reps=np.random.default_rng(20261206).multinomial(len(groups),np.full(len(groups),1/len(groups)),2000)
    weights=reps[:,idx]
    ci=np.quantile((weights@means)/weights.sum(axis=1),[.025,.975])
    return dict(n=sum(map(len,by_animal.values())), animals=len(animals),groups=len(groups),
                mean=float(means.mean()),ci95=ci.tolist())


def report(folder):
    cov=read_csv(folder/"axis_coverage.csv")
    traced=read_csv(folder/"axis_author_comparison.csv")
    synth=read_csv(folder/"synthetic_peaks.csv")
    coverage={}
    for scope in ("all","curl","overlap"):
        sub=[r for r in cov if r["scope"]==scope]
        coverage[scope]={"attempted_frames":sum(int(r["frames"]) for r in sub)}
        for method in ("old","v2"):
            coverage[scope][method]=summarize(sub,[int(r[method])/int(r["frames"]) for r in sub])
    errors={}
    for method in ("old","v2","repeat"):
        sub=[r for r in traced if r["method"]==method]
        errors[method]={"attempted":len(sub),"returned":sum(int(r["available"]) for r in sub)}
        for k in ("correct","point_mm","length_mm","turn_deg","Q_error"):
            errors[method][k]=summarize(sub,[float(r[k]) if r[k] else None for r in sub])
    crossings={}
    for method in ("old","v2"):
        sub=[r for r in synth if r["kind"]=="contact" and r["method"]==method]
        crossings[method]=dict(attempted=len(sub),returned=sum(int(r["available"]) for r in sub),
             correct_order=sum(r["crossing_order_ok"]=="True" and r["available"]=="1" for r in sub))
    return dict(coverage=coverage,author_trace=errors,synthetic_crossing_peaks=crossings)
