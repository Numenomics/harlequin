# 124 · Echo Chamber

**How much does the assumed room acoustics control reconstruction?**

Vary the exponent in the frequency response while keeping the microphones fixed. Compare held-in TV in the boundary strip and interior. Record the condition number of each transfer matrix.

Let the room reproduce a fitted linear trend separately so the waves only need to explain residual structure. Test whether that repairs wall bias.

## Protocol

Edit only [`fit` in echo_chamber.py](echo_chamber.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
