# Reading the Nutus figures

[Project overview](../README.md) · [Measurement limits](../CAPABILITIES.md)

The animation uses the first arena of the [two-arena synthetic example](../examples/make_synthetic.py). Run the [example](../README.md#try-it-on-the-two-dish-recording) to obtain the source tables. No study frames are shown.

The animation samples frames 4 through 178 at a stride of three. Each shape comes from the saved binary mask at that frame. The axis comes from `v2` in `axes/arena_01.npz`. The blue dot is the area centroid. It can fall outside a concave outline. The chart uses all 177 qualified frames and the third column of `measures`. No missing outlines were interpolated.

The numerical example uses the inclusive, zero-based interval 46–134. The centroid displacement is the Euclidean distance between the two endpoints in `measurements.csv`. The range of chord-to-arc ratios uses all 89 frames, not just the animation samples. The synthetic calibration is 0.01 mm per pixel.

This illustration shows why displacement alone can miss a change in posture. It does not measure the accuracy of a behavioral classifier.
