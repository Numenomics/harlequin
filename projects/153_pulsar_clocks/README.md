# 153 · Pulsar Clocks

A sequence of clocks encodes log density as phase. Each slower clock resolves the turn count of the next.

**What if an entire log density could be read from clocks that keep losing count?**

Encode each measurement as a hand on a clock. A slow clock remembers the turn count while faster ones refine the angle.

Use 16 × 16 readings. The first clock has a period at least three times the observed range in log density. Interpolate the sine and cosine of its phase separately. Halve the period successively down to a minimum of 12 nats. At each step choose the integer turn nearest the previous estimate. Limit the correction to half a nat and attenuate it by the fourth power of the interpolated phasor magnitude, capped at one.

## Failure mode

A fast clock can agree on the wrong turn. The slow clock may already have smoothed away a narrow feature, and the correction cap can keep it buried.

## Run

```bash
uv run python projects/153_pulsar_clocks/harness.py --no-log
```

See the [solver](pulsar_clocks.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
