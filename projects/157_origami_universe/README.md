# 157 · Origami Universe

Four mirrored log densities split into even and odd components that interpolate separately across two folds.

**Can four mirror universes share one posterior without erasing their differences?**

Fold the square twice. Split each stack of four readings into agreement, two directional differences and a diagonal difference.

Measure 64 stacks of four reflected points. Use a four-way sign transform on the log densities to separate parts that are even or odd across each crease. Divide each odd component by its signed distance factor. Interpolate the resulting fields in squared distance from the creases and multiply the factors back in when unfolding. Exact reflections of the target are unnecessary.

## Failure mode

Near a fold, dividing a small difference by a small distance can amplify noise. A feature found in only one quadrant must survive cancellation among four fitted fields.

## Run

```bash
uv run python projects/157_origami_universe/harness.py --no-log
```

See the [solver](origami_universe.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
