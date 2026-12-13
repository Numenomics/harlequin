# 122 · Fermi Sea

**How much does orthogonality buy over simple distance?**

Give both methods the same candidate amplitudes. Replace the projection step by distance to the nearest selected site. Compare TV on the ring and ESS on the aliases.

Replace the circular kernel with one elongated along a local ridge. Measure whether the resulting probes cover multiple nearby branches.

## Protocol

Edit only [`fit` in fermi_sea.py](fermi_sea.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
