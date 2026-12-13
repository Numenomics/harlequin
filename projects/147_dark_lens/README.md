# 147 · Dark Lens

A gravitational field from the difference between a coarse posterior and the prior bends a second pass of probes.

**Can a mode bend probes toward itself before they hit it?**

Treat the difference between a coarse posterior and the flat prior as invisible mass. At 12 × 12 grid sites compute trapezoidal area weights $a_i$ and excess $m_i = a_i p_i / \sum_j a_j p_j - a_i / \sum_j a_j$. The excess sums to zero, so a flat target leaves the scout rays straight.

Launch 112 scouts. Three times, compute $F(x)=\sum_i m_i(s_i-x)/(\|s_i-x\|^2+0.07^2)$ and advance by $0.075 F/(1+\|F\|)$. Only the final landings cost queries. Interpolate all measured log densities with piecewise cubics. The field steers the experiment, so it needs no transport Jacobian.

## Failure mode

An unresolved mode exerts little pull. A strong mode can divert scouts from a weak neighbor. The fixed grid keeps a record of what the lens saw before bending the rays.

## Run

```bash
uv run python projects/147_dark_lens/harness.py --no-log
```

See the [solver](dark_lens.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
