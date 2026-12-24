# 157 · Origami Universe

**Does separating symmetry help even when one side is brighter?**

Use the same 256 readings with a direct rectangular spline. Compare TV in a narrow strip along each crease with TV in the rest of the square.

Estimate the fold center from a separate pilot, charging it to the same budget. Test whether aligning a crease with a near-symmetry reduces the odd components.

## Protocol

Edit only [`fit` in origami_universe.py](origami_universe.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
