# Nutus

Nutus measures movement and body shape in overhead videos of freshwater flatworms. It follows one animal per dish and saves the position, outline and midline for each usable frame.

![A synthetic flatworm bends in place. The blue dot marks its centroid and the graph shows its chord-to-arc ratio over six seconds.](docs/bending.gif)

*The blue dot hardly moves as the body bends.* In frames 46–134 of this [synthetic recording](examples/synthetic/DSC_demo.MOV), the centroid ended just 0.031 mm from its starting position. The chord-to-arc ratio ranged from 0.918 to 0.999. [How the figure was made](docs/figure-notes.md)

## Try it on the two-dish recording

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements-lock.txt
python verify.py
python nutus.py run --config project.example.yaml
```

Open `example-results/report.html` to check the outlines against the video. The first four frames show empty dishes. On the reference run, the tracker returned measurements for the remaining 177 frames in each dish.

For the underlying numbers, see `example-results/DSC_demo/measurements.csv`. A blank field means the measurement was unavailable. The `axes/` folder holds the 50-point midlines.

## Using your own recordings

Start with [scale calibration and dish boundaries](docs/guide.md#calibrate-and-choose-the-arenas). Pay particular attention to animals near the rim. A position can still be usable when the outline is too uncertain to measure shape.

[User guide](docs/guide.md) · [Measurement limits](CAPABILITIES.md) · [中文说明](QUICKSTART.zh.md)

## Versions

This repository contains **0.2.2rc2** and a synthetic demonstration. The study used **0.2.1** with a separate research archive. The demonstration checks that the software runs. It cannot reproduce the animal study results. The [change log](CHANGELOG.md) describes which measurements can differ between versions.

[License](LICENSE) · [Citation](CITATION.txt)
