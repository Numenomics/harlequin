# 148 · Quantum Slits

**Do signed cross terms recover more valley structure?**

Replace the signed kernel with its normalized absolute value. Then try interpolating density directly with the signed kernel and clipping negative values. Compare TV and ESS on the phase aliases with the probe grid held fixed.

Let a slit reverse phase only when a neighboring cell provides evidence for a node. Compare against all-positive source amplitudes before adding more phase parameters.

## Protocol

Edit only [`fit` in quantum_slits.py](quantum_slits.py). Keep the [weighted-particle benchmark](../planar_posterior.md) fixed. Use at most 256 pilot queries and return a log mass for every supplied cell center. The harness applies the T2 correction.

Run `uv run python harness.py --held-in-only --notes "hypothesis"` here during development. Run the full harness at a checkpoint. Compare against both controls and inspect each target before accepting a higher mean score.
