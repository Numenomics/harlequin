# 162 · wbpce research brief

**Can a compile → scout → factorize → polish pipeline replace Markov warmup, and when does it beat Cascade v0.5?**

Source: [harlequin#59](https://github.com/Numenomics/harlequin/issues/59).

## Questions

1. How much does white-box structure buy? Compare `wbpce` with `wbpce_blackbox` (Stage 1 off) on Eight Schools and the funnel, where the Schur collapse removes the hierarchical funnel entirely.
2. When does the Born-TT proposal certify (PSIS `k_hat <= 0.5`) without any MCMC? Track `refine_batch_ess`, which predicts the gate for free.
3. Do the Stage-2 KSD weights calibrate mode masses? The spec claims yes. Langevin-Stein discrepancies are known to be blind to the masses of well-separated modes, so treat this as a falsification test (`test_ksd_weights_calibrate_modes`).
4. Is the Stage-4 polish competitive per target call with Cascade's NUTS when the proposal fails?

## Protocol

Keep `targets.py`, `benchmark.py`, `cascade_baseline/` and the metrics fixed. Change the engine modules only. Count every target call (value-and-gradient or HVP) through `fermi_stein.Meter`. Never compare wall time between the JAX prototype and Rust Cascade.

```bash
uv run python projects/162_wbpce/benchmark.py --seeds 3          # all engines, all targets
uv run pytest projects/162_wbpce/test_wbpce.py -q                 # spec section 8
```

## Next experiments

- Mode-aware TT bases: centre one algebraic-tail basis per Stage-2 basin, or use a TT mixture with one component per basin. M = 12 Legendre functions on a global scale cannot resolve three unit-width modes 10 apart.
- Make the polish budget adaptive (stop once split-R-hat and ESS targets are met) instead of a fixed 60 cycles.
- Re-slice the jaxpr after Schur collapse so the chromatic blankets evaluate only their factors.
