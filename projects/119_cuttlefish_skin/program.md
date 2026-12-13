# 119 · Cuttlefish Skin

**Do the pigment dynamics add anything to simple spatial inhibition?**

Skip the 20 updates and rank by the density drive alone, keeping the final suppression step. Compare held-in TV and ESS over several initial pigment seeds.

Set the inhibitory radius using the local width of a ridge. Test whether the sheet can represent two nearby branches without spending all its spots there.

## Protocol

Edit only [`fit` in cuttlefish_skin.py](cuttlefish_skin.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
