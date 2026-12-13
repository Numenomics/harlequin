# 113 · Ant Bridges

**Can the colony detect shortcuts across an empty valley?**

Compare the current scouts with the same number of randomly chosen edges and with edges ranked by the better endpoint alone. On held-in targets record the share of scouts finding a gap below −1 nat and the final TV.

Reserve a fraction of scouts for apparently empty edges close to a successful crossing. Test whether this finds missed branches without losing too much precision around the dominant mode.

## Protocol

Edit only [`fit` in ant_bridges.py](ant_bridges.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
