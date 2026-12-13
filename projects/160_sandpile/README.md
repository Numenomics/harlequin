# 160 · Sandpile

Grain topplings on a coarse density map guide the placement of new probes.

**What if the most informative places are where avalanches keep passing through?**

Pour grains onto a coarse posterior. Follow the history of the landslides after the pile settles.

Interpolate 144 log readings onto a 48 × 48 field. Allocate 5,200 grains in proportion to probability, rounding down per site. Whenever a cell has four grains it can send one to each neighbor. Grains crossing the boundary disappear. Count every toppling and place 112 probes by balancing the square root of one plus that count against distance to prior measurements. Fit a new surface through all readings.

## Failure mode

An avalanche records the geometry of the box as well as the target. Grains leave quickly near the edges, so an important boundary mode may look quiet.

## Run

```bash
uv run python projects/160_sandpile/harness.py --no-log
```

See the [solver](sandpile.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
