# 112 · Vinyl Grooves

**How can the stylus tell when it is undersampling a groove?**

Record the fraction of spectral power in the highest quarter of nonconstant harmonics per track. On held-in targets compare that diagnostic with the error on each annulus. Use the reference only in evaluation.

When high frequencies dominate, spend the remaining probes on an interleaved second revolution. Compare against fixed tracks at the same total cost and check for spurious peaks near the center and boundary.

## Protocol

Edit only [`fit` in vinyl_grooves.py](vinyl_grooves.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
