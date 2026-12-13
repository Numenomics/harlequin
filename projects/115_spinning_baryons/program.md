# 115 · Spinning Baryons

**Does alternating the orientation cancel directional error?**

Hold the centers and radii fixed and point all triplets the same way. Compare held-in TV and repeat after rotating the phase target by 90°. A benefit that vanishes after rotation suggests accidental alignment.

Separate the effects of fitting residuals and stopping extrapolation. Compare each change in isolation on fresh targets.

## Protocol

Edit only [`fit` in spinning_baryons.py](spinning_baryons.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
