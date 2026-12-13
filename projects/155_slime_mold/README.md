# 155 · Slime Mold

Flow through a grid of resistors reinforces promising edges and guides 112 midpoint probes.

**Could a hungry network draw a posterior by deciding which tubes to keep alive?**

Pump fluid from high-density patches toward a uniform drain. Reinforce the tubes that carry it.

Connect 144 grid sites to horizontal and vertical neighbors. Subtract the uniform distribution from the normalized measurements to obtain a balanced source vector. Solve the network pressure equations eight times, fixing one pressure to zero. Each round retains 55% of the previous conductance and replaces the rest with a floor plus a term proportional to local food supply and the square root of flow. Probe the midpoints of the 112 strongest tubes and interpolate all log readings.

## Failure mode

Current can take a shortcut through a low-density channel. The initial grid also privileges horizontal and vertical routes.

## Run

```bash
uv run python projects/155_slime_mold/harness.py --no-log
```

See the [solver](slime_mold.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
