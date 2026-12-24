# 160 · Sandpile

**Does avalanche history expose shoulders missed by probing the highest points?**

Rank by initial grains, then by final grains, then by cumulative topplings. Keep the same spacing rule. Compare TV and the largest importance weight on both held-in targets.

Repeat at several grain budgets. Check whether sites that become active at multiple scales predict persistent ridges.

## Protocol

Edit only [`fit` in sandpile.py](sandpile.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
