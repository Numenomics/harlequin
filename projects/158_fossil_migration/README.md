# 158 · Fossil Migration

Interpolating conditional quantile paths connects populations across slices of a density.

**What if separated slices are fossils of a population moving through time?**

Follow equal population ranks from one slice to the next. Then swap the roles of space and time.

Sample 16 × 16 sites. For each column, reconstruct a one-dimensional density and locate 96 quantiles. Interpolate the path of each rank between columns. Deposit narrow Gaussian kernels along those paths, reflect them at the walls and restore the interpolated column mass. Repeat with rows as time and pool both estimates.

## Failure mode

A new mode can appear while a distant one dies. Matching ranks then invents a migration through a region that held almost no mass. The two orientations can disagree strongly.

## Run

```bash
uv run python projects/158_fossil_migration/harness.py --no-log
```

See the [solver](fossil_migration.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
