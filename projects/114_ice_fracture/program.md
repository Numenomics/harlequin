# 114 · Ice Fracture

**Is bending energy useful once spacing and mass are known?**

Replace bending energy with a constant while leaving the other two factors unchanged. Compare the number of near-duplicate holes, TV and the largest weight on each held-in target.

Try drilling on opposite sides of the dominant curvature direction. A drop in the largest weight at unchanged TV would suggest the pair uncovers underrepresented shoulders.

## Protocol

Edit only [`fit` in ice_fracture.py](ice_fracture.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
