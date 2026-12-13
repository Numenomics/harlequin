# 159 · Fermi Sea

Pivoted Cholesky selects probes that combine high predicted density with low redundancy.

**Can exclusion keep a cloud of probes from collapsing into the same attractive mode?**

Give each candidate a spatial wavefunction. Every accepted probe removes its direction from all remaining candidates.

Use 144 readings to estimate a smooth density. On 1,024 candidate sites, build a Gaussian similarity kernel scaled by the estimated density raised to the power 0.2 plus a small floor. A pivoted Cholesky factorization greedily chooses the largest remaining squared length. The 112 selected sites approximately maximize the kernel determinant. Interpolate all measured log values.

## Failure mode

Exclusion acts on similarity at one length scale. Too little repulsion duplicates measurements and too much repulsion forces probes into empty regions.

## Inference Atlas

[Watch the selection on Crossing traces](https://atlas.numenomics.com/#posterior=crossing_traces&method=fermi_sea). The [Rust teaching version](../../atlas/rust/src/samplers/fermi_sea.rs) keeps the kernel and pivot rule, with bilinear pilot interpolation, nearest-probe cell masses and a Gaussian component for support beyond the viewport.

## Run

```bash
uv run python projects/159_fermi_sea/harness.py --no-log
```

See the [solver](fermi_sea.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
