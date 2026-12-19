# 164 · PURA: Partition-of-Unity Riemannian Atlas sampler

A single-file prototype ([`pura.py`](pura.py)) of a red–black particle sampler. K = 2M particles
are split into Red and Black halves. While Red moves, the frozen Black half defines M affine
charts `x = c_m + L_m y` with densities `phi_m(x) = N(x | c_m, L_m L_m^T)`. Augmenting `x` with a
chart index `m ~ phi_m(x) / Phi(x)` and pulling back into whitened coordinates gives one target
on `(y, m)`:

    pi(y, m) ∝ N(y; 0, I) * exp(ell_m(y)),   ell_m(y) = log p(x) - log Phi(x),   x = c_m + L_m y

Each half-sweep applies three kernels, each invariant for the current tempered target:

1. a Gibbs chart draw `m ~ phi_m(x) / Phi(x)`;
2. a fixed-`y` chart swap: a Suwa–Todo step over a random block of P charts (this is the mode
   "teleport");
3. harmonic-split HMC in `y` inside chart `m` (exact rotation of the Gaussian part, residual kicks).

An adaptive-ESS geometric tempering bridge from `pi_0 = N(mu0, diag(s0^2))` to `p` supplies cold
starts and log Z.

## Chart geometry

Each chart's covariance comes from the k nearest frozen particles and their scores:

- `geomean`: the secant SPD `Sigma = A # B^{-1}` (A = particle spread, B = score spread). It is
  exact for a Gaussian whatever the spread A, but only in the span of the k neighbours.
- `dlr` (default): diagonal plus rank-r, fitted to the same pairs. This one stays exact when `d >> k`.
- `auto`: chooses per anchor with a Fisher criterion.

## Follow-up patches (`pura.py`)

- **Default `geometry="dlr"`** with neighbour-only scale averaging (`shrink="local"`).
- **Per-chart MAMS-style EEVPD step-size adaptation** (`adapt_eevpd=True`, `eevpd_target=1e-3`, `h_scale_min=0.002`): probes one harmonic-split step on the frozen half, smooths `dH²/d` over each chart's masked neighbourhood, and sets per-chart substep counts `L_m` and step sizes `h_m`. Because `L_m, h_m` depend only on the frozen half, Move 3 stays strictly reversible and exact.
- **Lazy β = 1 initialization and likelihood-only tempering:** `run()` now starts directly at β = 1 by default (no isotropic-π₀ bridge) and tempers only when `need_log_z=True`, `multimodal=True`, or `cfg.temper=True`. When `log_prior` and `sample_prior` are provided for a hierarchical model, the bridge tempers only the likelihood against the hierarchical prior, eliminating the 114-nat isotropic funnel barrier.
- **Numerical guards:** fixed a bug in `suwa_todo_index_step` where `+1e-300` could pick a masked `-inf` slot and poison the atlas with `NaN`/`inf` scores; added scale normalization in `_dlr_diag`.

## Results (`uv run pytest -q -s projects/164_pura/test_pura.py`, CPU)

| Test | Result | Measured |
|---|---|---|
| Suwa–Todo slot balance (P = 2, 3, 4, 7) | pass | row and column sums exact |
| Secant SPD from an off-equilibrium cloud, d = 8, cond 1e5 | pass | rel. error 6.2e-12; chart rel. error 9.7e-15 (geomean), 6.7e-15 (dlr) |
| d = 200 from k = 20 neighbours (diag + rank 6) | pass | sd of `ell_m` over the typical shell: geomean 18.7, **dlr 3.6e-3** |
| Gaussian 200-D, one sweep | pass | acceptance 0.9984, lag-1 autocorrelation +0.0004, whitened variance 0.996 |
| Bimodal 200-D mode balance from a 75/25 wrong start (true 20/80) | pass | heavy-mode share 0.75 → ~0.80 within 2–9 sweeps |
| Eight Schools log Z and `log tau` marginal (4 seeds, likelihood-only tempering) | pass | mean log Z err −0.001, `log tau` 0.791 / 1.150 (truth 0.812 / 1.149), polish div 2.5–3.3% |
| 100-D funnel (prior/likelihood-only tempering + lazy β = 1 check) | pass | v mean / sd 0.104 / 2.824 (truth 0 / 3), log Z err 0.000, polish acc 0.91–0.93, div 2.2–3.4% |

## Diagnosis of the funnel failure

Started from exact draws at β = 1, the sampler holds the funnel. Started from the bridge, it does
not. The cause is the bridge, not the kernels. Integrate the n = 99 coordinates
`x | v ~ N(0, e^v I)` out of the geometric bridge `pi_0^(1-β) p^β` with `pi_0 = N(0, s0^2 I)`:

    log p_β(v) = C_β - ½ (β/9 + (1-β)/s0²) v² - (n/2) [β v + ln(β e^(-v) + (1-β)/s0²)]

At β = 1 this is `N(0, 9)`. Before that, the bracket puts a barrier of order n nats on the neck.
The table gives the exact bridge marginal for this test's `s0 = 3` (n = 99):

| β | log p_β(−6) − log p_β(0) | v mean / sd under the bridge |
|---|---:|---|
| 0.5 | −145 nats | 2.18 / 0.29 |
| 0.9 | −31 nats | 2.05 / 0.50 |
| 0.99 | −4.9 nats | 0.95 / 1.71 |
| 1.0 | −2.0 nats | 0 / 3 |

The measured end state (mean 1.00, sd 1.16) is the β ≈ 0.99 bridge marginal. The last few sweeps
at β = 1 cannot carry the swarm 4–6 units down a neck that stiffens as `e^(-v/2)`.

Implemented fixes (see above):

- lazy β = 1 default initialization (tempering only when `need_log_z=True`, `multimodal=True`, or `cfg.temper=True`);
- likelihood-only tempering when `log_prior` and `sample_prior` are provided for hierarchical priors;
- per-chart MAMS-style EEVPD step-size adaptation using only the frozen half.

## Status

Exploratory prototype from the issue #59 family (162–165). All 7 tests in `test_pura.py` (including Eight Schools and the 100-D funnel) pass. There is no benchmark against Cascade here.
