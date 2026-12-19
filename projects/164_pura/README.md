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
- `dlr`: diagonal plus rank-r, fitted to the same pairs. This one stays exact when `d >> k`.
- `auto` (default): chooses per anchor with a Fisher criterion.

## Results (`uv run pytest -q -s projects/164_pura/test_pura.py`, CPU, 2026-12-18)

| Test | Result | Measured |
|---|---|---|
| Suwa–Todo slot balance (P = 2, 3, 4, 7) | pass | row and column sums exact |
| Secant SPD from an off-equilibrium cloud, d = 8, cond 1e5 | pass | rel. error 6.2e-12; chart rel. error 9.7e-15 (geomean), 9.5e-15 (dlr) |
| d = 200 from k = 20 neighbours (diag + rank 6) | pass | sd of `ell_m` over the typical shell: geomean 18.7, **dlr 2.8e-3** |
| Gaussian 200-D, one sweep | pass | acceptance 0.9985, lag-1 autocorrelation +0.0004, whitened variance 1.002 |
| Bimodal 200-D mode balance from a 75/25 wrong start (true 20/80) | pass | heavy-mode share 0.75 → 0.79–0.83 within 2–9 sweeps |
| Eight Schools log Z and `log tau` marginal (4 seeds) | **fail** | one divergent transition (rate 0.0039) violates the test's zero-divergence assertion |
| 100-D funnel from the bridge (2 seeds) | **fail** | v mean / sd 1.00 / 1.16 (truth 0 / 3); log Z errors −2.17, +0.79 |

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

Candidate fixes, not yet implemented:

- start at β = 1 from a scouted initialization and temper only when log Z or several modes are
  requested;
- temper the likelihood only against the hierarchical prior, not against an isotropic `pi_0`;
- adapt the HMC step per chart (for example EEVPD/MAMS-style) so the neck is reachable at β = 1.

## Status

Exploratory prototype from the issue #59 family (162–165). There is no benchmark against Cascade
here; the two `slow` failures above are open.
