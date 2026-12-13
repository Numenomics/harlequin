# 150 · Ant Bridges

Midpoint probes check whether high-density vertices connect across a triangle before a quadratic correction fills the gap.

**Should two attractive endpoints be connected?**

Build a triangular mesh on 144 sites. Score each unique edge by the mean of its endpoint log densities. Send a scout to the midpoint of each of the 112 most promising bridges. The scout reports the gap $g_{ij}$ between the measured and predicted log density.

Inside a triangle, start with linear interpolation in barycentric coordinates $b$. Add $4b_i b_j g_{ij}$ per surveyed edge. Each term reproduces its midpoint observation and vanishes on the other two edges. Neighboring triangles agree on their shared edge.

## Failure mode

A crossing can look deserted at both endpoints. On the crossing traces the proposal had TV 0.191 but only 34% ESS. A small patch of missing mass can cost more than a broad error of the same size.

## Run

```bash
uv run python projects/150_ant_bridges/harness.py --no-log
```

See the [solver](ant_bridges.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
