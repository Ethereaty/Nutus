# Capabilities and limits

| Measurement | Evidence and limits |
| --- | --- |
| Position | Reports planar centroid and deployment coverage. Stable points can be missing near edges and during handling. The optional rescue records original, independent image and final positions separately. |
| Shape | Full mode can return projected masks, area, inertial axes and centerlines. Minimum pixel size is a gate for attempting geometry. It provides no individual accuracy guarantee. |
| Wall contact | Optical contact requires a supplied wall band. Ellipse proximity alone cannot supply this measurement. Rim fitting cannot recover tissue hidden by the vessel. |
| Activity | The fixed scores apply to visible local movement in low-net-displacement windows. Among 41 discovery windows with net displacement at most 0.25 mm, ROC AUC was 0.640 for tracking alone, 0.763 with contour features and 0.767 for local frame differences. |
| Curl | The discovery paired comparison included 88 consensus windows, 34 animals and 18 recording groups. AUC was 0.825 with motion and image-change features and 0.936 after adding shape features. Transfer to a different setup requires evidence. |
| Axes | Paths have unordered endpoints. Severe projected overlap may leave the centerline ambiguous. Neither axis method recovered correct crossing order at the peaks of the 18 noisy synthetic crossings. |
| Portability | The recording timebase and arena geometry can vary in the general path. Coverage and precision depend on lighting, background, scale, animal visibility and arena delimitation. |
| Excluded readouts | Multiple animals within one arena, automatic head/tail identity, three-dimensional posture, hidden body order, physiological state and drug mechanisms are outside the package scope. |

Discovery scores and held-group evaluations document the original measurement tasks. They do not establish deployment accuracy on new species or cameras.

## Comparing curl models

The two models scored the same 88 windows on which both readers agreed. The first used motion and image-change features. Adding measurements from the midline and silhouette edges raised ROC AUC by 0.111 (95% interval 0.024–0.201). The result depends on which features are available to the comparison model. With the full, uncompressed baseline, the interval for the gain included zero. Generalization to new recording dates remains open.

## Coverage and path quality

In windows labeled as curls, the share of frames with a usable path rose from 71.3% to 86.5% when the second method used recent paths to help trace the body. In windows with projected overlap, it rose from 54.5% to 89.0%. Each animal contributed equal weight. In the set of frames assessable for both methods, each agreed with the reference path on 86 of 90 frames. An available path can still be wrong, especially at a crossing.

The [behavior inventory](BEHAVIORS.md) describes which outputs require manual review. The [offline tracing page](annotate/index.html) is for tracing visible paths independently. To try it, open the local copy of `annotate/index.html` with its example files in place. Neither example includes animal study data.
