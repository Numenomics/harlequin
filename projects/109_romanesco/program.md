# 109 · Romanesco

**Does recursion buy anything beyond a good initial spiral?**

Use 252 tips and four corners in one pass. Keep the interpolator fixed. Compare cell TV on the tilted ring and the phase aliases. If a single spiral wins on both, the branching rule needs better evidence than peak height.

Try ranking buds by local mass times disagreement between linear and cubic interpolation. This should favor a long uncertain ridge over a well-resolved peak.

## Protocol

Edit only [`fit` in romanesco.py](romanesco.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
