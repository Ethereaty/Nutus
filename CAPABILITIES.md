# Capabilities and limits

| Measurement | Evidence and limits |
| --- | --- |
| Position | Reports planar centroid and deployment coverage. Stable points can be missing near edges and during handling. The optional rescue records original, independent image and final positions separately. |
| Shape | Full mode can return projected masks, area, inertial axes and centerlines. Minimum pixel size is a gate for attempting geometry. It provides no individual accuracy guarantee. |
| Wall contact | Optical contact requires a supplied wall band. Ellipse proximity alone cannot supply this measurement. Rim fitting cannot recover tissue hidden by the vessel. |
| Activity | The fixed scores apply to visible local movement in low-net-displacement windows. The discovery track-only and contour-augmented AUC values were 0.640 and 0.763, respectively. |
| Curl | The discovery paired comparison included 88 consensus windows, 34 animals and 18 recording groups. AUC was 0.825 with motion and image-change features and 0.936 after adding shape features. Transfer to a different setup requires evidence. |
| Axes | Paths have unordered endpoints. Severe projected overlap may leave the centerline ambiguous. Neither axis method recovered correct crossing order at the peaks of the 18 noisy synthetic crossings. |
| Portability | The recording timebase and arena geometry can vary in the general path. Coverage and precision depend on lighting, background, scale, animal visibility and arena delimitation. |
| Excluded readouts | Multiple animals within one arena, head/tail identity, three-dimensional posture, hidden body order, physiological state and drug mechanisms are outside the package scope. |

Discovery scores and held-group evaluations document the original measurement tasks. They do not establish deployment accuracy on new species or cameras.
