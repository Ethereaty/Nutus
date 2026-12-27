# Reading the Nutus illustrations

[Project overview](../README.md) · [Explore the drawing](https://ethereaty.github.io/#nutus) · [Measurement limits](../CAPABILITIES.md)

The amber flatworm is an original illustration. Its white dot is the area centroid of the drawn silhouette. The outline and midline views explain geometry. The drawing contains no video frames, inferred anatomy or experimental results.

## Interpreting the three views

**Position.** The centroid follows the distribution of projected area. For a concave shape it may lie outside the silhouette. The distance between two positions describes net displacement, even if the animal took a longer path in between.

**Outline.** Compare masks at the same scale and in the same camera coordinates. If you recenter each crop, part of the motion can disappear. Outline changes also depend on image quality and segmentation.

**Midline.** Connect the ends directly for the chord. Follow the fitted path for the arc. Dividing chord by arc gives a dimensionless ratio. A straight path gives one. Projected overlap can make the path ambiguous.

## Comparing software outputs

The command-line report uses the original fitted path before resampling. Its ratio is the third column of `measures` in the per-arena axis file. The `v2` array contains the 50-point path used for display. Studio measures that sampled path directly. Small differences between the ratios are possible even for the same mask. Keep the path representation fixed when comparing runs.

The [software check](../README.md#try-it-on-the-two-dish-recording) uses a separate synthetic test fixture. It checks data handling and calculation. It cannot establish the accuracy of any behavior classifier on animals.
