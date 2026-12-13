# 154 · Maxwell’s Demon

Two interpolators average on different scales. Local contributions to Jensen–Shannon divergence guide extra measurements.

**Where would a demon spend one more measurement if it could hear two thermometers arguing?**

One observer smooths log density, the other smooths density. Send the next probe where their probability assignments disagree.

Start with 144 readings. A cubic interpolator sees the log values, while a linear one sees normalized probabilities. On a 45 × 45 lattice, score each location by its contribution to Jensen–Shannon divergence plus a small mass allowance. Greedily choose 112 sites using the square root of that score times distance from earlier probes. Fit a piecewise cubic surface to all readings.

## Failure mode

The two observers can agree because both missed the same peak. They also differ in interpolation order, which can create disagreement independently of the logarithm.

## Run

```bash
uv run python projects/154_maxwell_demon/harness.py --no-log
```

See the [solver](maxwell_demon.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
