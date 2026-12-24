# 153 · Pulsar Clocks

**Can phase coherence identify unreliable interpolation?**

Compare the clock cascade with its slowest clock alone, then remove coherence weighting. Measure TV and the frequency of large weights on the aliased phase target.

Allow a second candidate turn at ambiguous cells. Test whether the resulting mixture protects against missing an entire branch.

## Protocol

Edit only [`fit` in pulsar_clocks.py](pulsar_clocks.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
