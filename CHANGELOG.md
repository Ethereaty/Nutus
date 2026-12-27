# 0.2.2rc2

This software candidate follows 0.2.2rc1. Use 0.2.1 and the frozen research archive for the manuscript. No study model has been refitted in this distribution.

## Nutus Studio on the main branch

- Run `python nutus.py studio` for local video setup, multi-arena tracking, linked measurements and frame review. The [Studio guide](docs/studio.md) includes a walkthrough with the synthetic recording.
- Head and tail keyframes, hand-drawn midlines and neighboring-frame suggestions are stored separately from the original measurements. Review suggestions before using them. The direction check flags inconsistent assignments without identifying the anatomical head.
- Studio reports relative depth using the convex hull diameter. The legacy offline example uses the inertia major axis. Keep these measurements separate.

## Changes affecting results

- Position features use only qualified coordinates. Net displacement needs both endpoints. Sampled path needs a continuous valid track across all intervals. A rejected point can now remove a local activity score. The paired curl models retain their own qualified step and missing-feature rules. The separate rescue trace never fills a contour.
- Culture labels are preserved. Study stock is a separate, optional declaration. Side-standing needs declared Dugesia or Girardia and a usable baseline. Unspecified groups now receive no side-standing score.
- Baseline clocks use the baseline recording's own timestamps. Both arena and legacy side columns resolve to the tracked ID. A clock entry alone no longer permits scoring through fully missing matched baseline ratios.
- Native-context VideoToolbox decoding now applies to the tracking pass. In rc1 a probe or background could use hardware while the tracking loop used software. Compare actual timestamps and measurements before pooling versions.

## Reliability and performance

- Each full window can reuse decoded gray crops for frame differences. The two gray conversion conventions stay separate. The cache is released after the window and falls back to decoding missing crops. Geometry reuse is local to a single window.
- Window JSON records frame indices, timestamps, source hash, tracking scale and software version. Checks cover nonfinite clocks, sequence rates, missing or misaligned rescue data, compressed masks and inconsistent geometry.
- Batch processing rejects ambiguous configuration keys and resolves per-recording relative paths. Multi-recording baseline jobs complete tracking before parallel scoring. Reports and result files should be retained together.
- Default verification in the software-only distribution uses the synthetic fixtures. Study replay remains optional and requires separate inputs. No reader labels or real videos are bundled.
