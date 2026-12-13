# 152 · Spinning Baryons

Three satellite probes estimate a slope at each anchor. A thin plate spline restores information lost in the slope estimates.

**Can four readings tell us which way a surface tilts?**

Put three satellites around a central probe, like three quarks in a baryon. Turn every other triplet by 60°.

Place 64 centers on an 8 × 8 grid. Each satellite reports its log-density difference from its center. Multiply each difference by its arm vector and sum. Three arms spaced 120° apart have an isotropic second moment, so one scalar division recovers the exact slope of any plane. Estimate the mixed derivative from neighboring slopes, then interpolate with bicubic Hermite patches.

Three differences contain more information than two slope components. At each measured point compute the discrepancy between the reading and the Hermite prediction. Fit a thin plate spline to those discrepancies and add it back. Outside the centers, hold the Hermite patch at the boundary and let the outer satellite readings constrain the correction.

## Failure mode

A ridge can wind through the spaces between triplets. The first run discarded the residuals and extrapolated the outer patches. It failed the crossing traces with cell TV 0.9682. The revision reduced mean held-in TV from 0.0999 to 0.0497. Its crossing-trace TV of 0.1842 is a follow-up measurement on a previously seen failure.

## Run

```bash
uv run python projects/152_spinning_baryons/harness.py --no-log
```

See the [solver](spinning_baryons.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
