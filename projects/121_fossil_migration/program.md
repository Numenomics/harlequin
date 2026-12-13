# 121 · Fossil Migration

**Can moving mass avoid the blur caused by averaging stationary images?**

Compare moving quantiles with linear blends of complete neighboring slice densities. Keep the kernel bandwidth fixed. Measure held-in TV and inspect the fraction of weight near the walls.

Permit births and deaths when adjacent layers have little overlap. Charge a fixed cost per unmatched rank and check whether it prevents false migration tracks.

## Protocol

Edit only [`fit` in fossil_migration.py](fossil_migration.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
