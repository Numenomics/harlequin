# 149 · Vinyl Grooves

Fourier series interpolate along concentric tracks, and radial splines interpolate between them.

**Can a stylus read a posterior one revolution at a time?**

Map the square smoothly into a disk. Lay down eight concentric tracks carrying 4, 12, …, 60 equally spaced observations. Shift every other track by half a sample. Map the probes back into the square before querying the target.

A real Fourier series reconstructs each closed track without a seam. A cubic spline mixes the tracks radially. The map only indexes field values, so the resulting log density still refers to area in the square.

## Failure mode

This method followed the tilted ring closely but failed on the crossing traces. Cell TV reached 0.904 and ESS fell to 5.4% of draws. The uniform component gave the correction a chance to recover. The gate alone would hide the failure.

## Run

```bash
uv run python projects/149_vinyl_grooves/harness.py --no-log
```

See the [solver](vinyl_grooves.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
