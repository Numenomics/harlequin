# 146 · Romanesco

Nested golden-angle spirals concentrate probes near promising tips before a cubic fit fills the gaps.

**Where should the next floret grow?**

Spend 108 probes on a sunflower spiral stretched into the square and four on the corners. The angle between tips is $\pi(3-\sqrt5)$ and radius grows as the square root of the tip index. Each generation picks nine high-density tips, excluding a neighborhood after every pick. Each tip sprouts an eight-point spiral. Halving the radius in the second generation lets a child become a parent.

Fit a piecewise cubic surface through the measured log densities. The spirals only decide where to look. Counting the buds themselves as draws would overstate mass around parents that happened to win twice.

## Failure mode

A thin ridge can slip between the first tips. On the crossing traces, the proposal missed enough of the ridges to give a cell TV of 0.175.

## Run

```bash
uv run python projects/146_romanesco/harness.py --no-log
```

See the [solver](romanesco.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
