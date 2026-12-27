<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" width="136" alt="Nutus, a smiling amber flatworm with a motion trail">
  </picture>
</p>

<h1 align="center">Nutus</h1>
<p align="center"><strong>Measuring movement and posture in freshwater flatworms</strong></p>
<p align="center"><a href="#nutus-studio">Nutus Studio</a> · <a href="#what-a-speed-trace-can-miss">How it works</a> · <a href="#try-it-on-the-two-dish-recording">Run the example</a> · <a href="docs/guide.md">User guide</a></p>

A flatworm can bend and straighten without travelling far. Nutus tracks one animal per dish in overhead video, measuring its position, outline and midline frame by frame.

![A synthetic flatworm bends in place. The blue dot marks its centroid and the graph shows its chord-to-arc ratio over six seconds.](docs/bending.gif)

*The blue dot hardly moves as the body bends.* In frames 46–134 of this [synthetic recording](examples/synthetic/DSC_demo.MOV), the centroid ended just 0.031 mm from its starting position. The chord-to-arc ratio ranged from 0.918 to 0.999. [Explore the frames](https://ethereaty.github.io/#nutus) · [Figure notes](docs/figure-notes.md)

## What a speed trace can miss

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/measures-dark.svg">
    <img src="docs/assets/measures-light.svg" width="900" alt="A centroid path, the difference between two outlines, and the chord and arc of a curved midline">
  </picture>
</p>

The **centroid** tracks where the worm goes. Comparing **outlines** between frames reveals movement around that point. Once the animal holds a curl, the outlines may barely change, but the **midline** still shows the bend.

The chart in the animation divides the straight-line distance between the ends of the midline by the distance along it. A straight midline gives a ratio of 1. As the body bends, the ratio falls.

### Does shape help identify curls in animal recordings?

In the [discovery analysis](CAPABILITIES.md), adding shape measurements to motion and image-change features raised ROC AUC from **0.825 to 0.936** across 88 consensus windows from 34 animals. The gain depended on the baseline. With a [stronger baseline](CAPABILITIES.md#comparing-curl-models), the interval for the AUC difference included zero. The synthetic example below illustrates the measurements and cannot reproduce the animal study.

## Try it on the two-dish recording

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg">
    <img src="docs/assets/workflow-light.svg" width="900" alt="Calibrate the scale, confirm the wells, track each animal and inspect the report">
  </picture>
</p>

The synthetic example includes the calibration and dish boundaries. Use Python 3.12 in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements-lock.txt
python verify.py
python nutus.py run --config project.example.yaml
```

Open `example-results/report.html` to check the outlines against the video. The first four frames show empty dishes. On the reference run, the tracker returned measurements for the remaining 177 frames in each dish.

For the underlying numbers, see `example-results/DSC_demo/measurements.csv`. A blank field means the measurement was unavailable. The `axes/` folder holds the 50-point midlines.

## Nutus Studio

After [installation](docs/guide.md#install-and-run-the-bundled-example), open the workbench in your browser from the Nutus folder.

```sh
python nutus.py studio
```

Draw one arena per animal and select **Preview** to check the first 60 frames. Open **Edit midline & tips** to adjust a curve and compare neighboring frames. Check the suggested head and tail against the video before confirming. **Edited midlines CSV** exports the corrections and suggestions separately from the original tracking data.

[Try Studio with the bundled recording](docs/studio.md#try-the-bundled-recording) · [Review head and tail assignments](docs/studio.md#correct-head-and-tail-tips)

## Using your own recordings

For one animal or several, run `python nutus.py confirm --video animal.mov --manual --out confirm.html`. Open the page and add one separate region per animal. Mix circles, ellipses, rectangles and simple polygons, including concave outlines. Animals sharing a region cannot be tracked individually.

Start with [scale calibration and dish boundaries](docs/guide.md#calibrate-and-choose-the-arenas). Pay particular attention to animals near the rim. A position can still be usable when the outline is too uncertain to measure shape.

[User guide](docs/guide.md) · [Measurement limits](CAPABILITIES.md) · [Behavior outputs](BEHAVIORS.md)

## Reuse saved observations

Run `python nutus.py export --clip-dir example-results/DSC_demo --out demo.sqlite` after tracking. The [offline example and data dictionary](docs/reuse.md) show how to join positions, masks, external contours and midlines by arena and source frame, assign known animal IDs and compute a custom shape metric without reopening the video.

## Versions

This repository contains **0.2.2rc2** and a synthetic demonstration. The study used **0.2.1** with a separate research archive. The demonstration checks that the software runs. It cannot reproduce the animal study results. The [change log](CHANGELOG.md) describes which measurements can differ between versions.

[License](LICENSE) · [Citation](CITATION.txt)
