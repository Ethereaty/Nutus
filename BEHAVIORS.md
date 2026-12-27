# Window behavior outputs

The behaviors can co-occur. Labels describe visible appearance in top view.

| Channel | Readout | Missing evidence |
| --- | --- | --- |
| Local activity | Separate position and contour-augmented scores for windows in the low-net-displacement range. | Displacement gate or missing features. |
| Curl | Fixed centerline and silhouette-edge rule plus separate paired comparison scores. | Insufficient axis, edge or technically qualified frame-pair support. |
| Contraction | Fixed longitudinal-shortening and synchronized ratio-increase rule. | Missing length or ratio evidence. |
| Projection overlap | Fixed model conditioned on a usable same-animal baseline. | Missing baseline, clock or features. Real crossing order remains unmeasured. |
| Side-standing candidate | Score for a characteristic view-dependent appearance using a same-animal baseline. | Missing baseline or uncertain outline. Eligible only for declared Dugesia or Girardia. Missing and unsupported declarations remain undetermined. Actual body orientation requires independent evidence. |
| Rapid writhing | Unavailable automatic classifier; retained as a manual observation channel. | The development gate was not met. |

The discovery replay covers ten tasks using consensus, first-reader and second-reader references and held paired-pool groups. The conditional translation comparison with two positive consensus windows is retained as unestimable. Nine development-only model snapshots are separately bundled. Study sample support and prediction scope vary by channel.

## Reading the window output

The `behaviors` object from `motion.py window` contains the six channels above. A missing score is distinct from a negative decision. Local movement scores apply only when the endpoints are at most 0.25 mm apart. The curl rule can return an undetermined result when there is too little evidence from either the midline or the edges. A wall band measures optical contact separately. Proximity to an ellipse is only a position proxy.

## What the discovery replay checks

`python replay_behaviors.py --out behaviors.json` requires the separate discovery feature tables. The software distribution does not include them. Use `--reference consensus`, `first` or `second` to select a label source. Each outer fit holds out a paired recording group. The replay checks the eligible windows, disagreements, positives and negatives, animals and recording groups, then compares held-out predictions, decision thresholds, ROC AUC, balanced accuracy and intervals.

The ten comparisons cover curling, projected overlap, apparent side-standing, longitudinal contraction, rapid writhing, local movement with low net displacement, local movement across strata, wall contact, strong deformation during overlap and translation during overlap. The last two apply only to eligible windows with manually identified overlap. For translation, the consensus subset had only 2 positives and 14 negatives. The original analysis treated that comparison as unestimable.

The candidate writhing model had balanced accuracy 0.680 (95% interval 0.545–0.818) across 15 positive and 94 negative consensus windows. It did not meet the release criterion. The nine [development fits](models/discovery_behavior_fits.json) each include five feature combinations. These fits do not establish performance on new recordings.

[Measurement limits](CAPABILITIES.md) · [User guide](docs/guide.md)
