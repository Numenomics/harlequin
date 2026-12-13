# 110 · Dark Lens

**Does long-range pull find more of a curved ridge than local ascent?**

First set the displacement to zero, keeping the same 112 scout starts. Then replace the field by the nearest grid gradient with the same step cap. Compare cell TV and the largest importance weight on the two held-in targets.

Test a second lens that subtracts the mass already covered by the first scout pass. Measure how often both lenses spend probes in the same output cells.

## Protocol

Edit only [`fit` in dark_lens.py](dark_lens.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
