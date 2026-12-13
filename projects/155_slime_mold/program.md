# 155 · Slime Mold

**Does solving for pressure add information beyond endpoint density?**

Rank tubes by their initial food supply alone. Compare against one and eight rounds of feedback. Track TV and the proportion of selected edges whose midpoint falls sharply below both endpoints.

Add diagonals with conductance scaled by edge length. Look for an improvement specifically on slanted ridges.

## Protocol

Edit only [`fit` in slime_mold.py](slime_mold.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
