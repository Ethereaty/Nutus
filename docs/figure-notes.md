# Reading the Nutus figures

[Project overview](../README.md) · [Measurement limits](../CAPABILITIES.md)

The animation uses the first arena of the [two-arena synthetic example](../examples/make_synthetic.py). Run the [example](../README.md#try-it-on-the-two-dish-recording) to obtain the source tables. No study frames are shown.

The animation samples frames 4 through 178 at a stride of three. Each shape comes from the saved binary mask at that frame. The axis comes from `v2` in `axes/arena_01.npz`. The blue dot is the area centroid. It can fall outside a concave outline. The chart uses all 177 qualified frames and the third column of `measures`. No missing outlines were interpolated.

The numerical example uses the inclusive, zero-based interval 46–134. The centroid displacement is the Euclidean distance between the two endpoints in `measurements.csv`. The range of chord-to-arc ratios uses all 89 frames, not just the animation samples. The synthetic calibration is 0.01 mm per pixel.

This illustration shows why displacement alone can miss a change in posture. It does not measure the accuracy of a behavioral classifier.

## Compare two frames

In the [interactive view](https://ethereaty.github.io/#nutus), frames 84 and 103 have chord-to-arc ratios of 0.999 and 0.918, respectively. Their centroids are 0.039 mm apart. These two frames fall inside the longer 46–134 interval above. The two endpoint distances refer to different pairs of frames.

The command-line report stores the ratio measured on the original fitted path, before the path is resampled to 50 points for display. Studio measures the 50-point path directly. That difference in sampling gives slightly different ratios, even for the same mask. To compare runs, keep the path representation fixed.
