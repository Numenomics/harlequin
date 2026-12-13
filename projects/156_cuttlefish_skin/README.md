# 156 · Cuttlefish Skin

Local excitation and longer-range inhibition organize pigment cells into a pattern of probe sites.

**Could camouflage decide where the next sensor should open?**

Let nearby pigment cells excite one another while more distant cells inhibit them. Turn the resulting spots into queries.

Project 144 measurements onto a 56 × 56 sheet. Drive a field of artificial pigment cells with the coarse density. For 20 rounds, combine a narrow Gaussian blur with a broader inhibitory blur, add the drive and apply a saturating nonlinearity. Select 112 spots one by one. Each selection suppresses nearby candidates. Reconstruct the log density from the original grid and all spots.

## Failure mode

The pattern has its own preferred spacing. It can paint stripes on a featureless region or merge two real ridges that happen to be close together.

## Run

```bash
uv run python projects/156_cuttlefish_skin/harness.py --no-log
```

See the [solver](cuttlefish_skin.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
