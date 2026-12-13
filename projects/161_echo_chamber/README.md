# 161 · Echo Chamber

Virtual speakers excite standing waves whose combined pressure matches the measured log densities.

**Can we reconstruct a posterior by making an imaginary room sing the right notes?**

Treat log densities as microphone readings. Solve for a set of virtual speakers whose echoes reproduce them all.

Place 256 microphones on a square grid. Each speaker excites 48 × 48 cosine modes. Attenuate each mode by the inverse square of four plus the sum of the squared frequency indices. This determines a transfer matrix between all speakers and microphones. Solve for speaker strengths matching the centered readings, then evaluate the resulting standing waves throughout the square.

## Failure mode

The cosine basis forces zero normal slope at the walls. A density rising steeply toward the boundary can be flattened there. The dense solve grows expensive as the number of microphones increases.

## Run

```bash
uv run python projects/161_echo_chamber/harness.py --no-log
```

See the [solver](echo_chamber.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
