# 154 · Maxwell’s Demon

**Is it the logarithm or the interpolator that makes the demon useful?**

Give both observers linear interpolation but keep their different scales. Separately, keep the different orders and give both log densities. Compare held-in TV with the original and a mass-only acquisition rule.

Try allocating queries according to disagreement in predicted tail integrals. Check whether it reduces extreme weights even if average TV barely changes.

## Protocol

Edit only [`fit` in maxwell_demon.py](maxwell_demon.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
