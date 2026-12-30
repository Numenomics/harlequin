# 170 · Sub-Cauchy Stereographic Geometry-Matching Sampler

- **Exactness tier:** `T2` (MH-exact on $S^d$ after frozen AIR geometry matching; inspired by `arXiv:2612.18524` + Stereographic MCMC)
- **Wild DNA gene:** Closed-form sub-Cauchy radial-warped stereographic compactification $\Phi_{\mu, R, L, \gamma}: \mathbb{R}^d \to S^d \setminus \{N\}$ + geodesic proposals crossing infinity + AIR geometry matching with Tyler's M-estimator
- **Implementation:** [`stereographic_geometry_match.py`](stereographic_geometry_match.py), [`test_stereographic_geometry_match.py`](test_stereographic_geometry_match.py)

## Mathematical Derivation

Lift $\mathbb{R}^d$ onto the unit $d$-sphere $S^d \subset \mathbb{R}^{d+1}$ minus the North Pole $N = (0, \dots, 0, 1)$ with location $\mu$, radius $R > 0$, unit-determinant Cholesky shape factor $L$ ($\Sigma = L L^\top$), and sub-Cauchy tail exponent $\gamma \in (0, 1]$ ($\gamma = 1$ recovers the exact classical conformal stereographic projection):
$$y = L^{-1}(x - \mu), \quad v = \frac{\|y\|^2}{R^2}, \quad u = \left(1 + \frac{v}{\gamma}\right)^\gamma - 1, \quad z = \left(\frac{2\sqrt{u}}{1+u}\frac{y}{\|y\|}, \; \frac{u - 1}{u + 1}\right) \in S^d.$$

Exact closed-form inverse from $S^d \setminus \{N\}$ ($u = \|z_{1:d}\|^2 / (1 - z_{d+1})^2$, $v = \gamma((1 + u)^{1/\gamma} - 1)$):
$$y = R\sqrt{\frac{v}{u}}\,\frac{z_{1:d}}{1 - z_{d+1}}, \qquad x = \mu + L y,$$
with exact closed-form surface-measure log-Jacobian pullback:
$$\log\left|\frac{dx}{d\sigma(z)}\right| = \log|\det L| + d\log\frac{R}{1 - z_{d+1}} + \left(\frac{d}{2} - 1\right)\log\frac{v}{u} + \left(\frac{1}{\gamma} - 1\right)\log(1 + u).$$

**Why $\gamma < 1$ is critical when $\nu < d$:** For a $d$-dimensional Student-$t_\nu$ / Cauchy target ($\pi(x) \sim r^{-(\nu+d)}$), classical stereographic projection ($\gamma = 1$) leaves a North Pole singularity $\pi_S(z) \sim r^{d - \nu} \to \infty$ whenever $\nu < d$ (for 10D Cauchy, an $r^9$ spike!). Setting $\gamma = \min(1, \nu / d)$ cancels the North Pole blowup identically so $\pi_S(z) = O(1)$ at **both** poles.

Proposals follow the exact symmetric exponential-map geodesic on $S^d$ ($v_\perp = v - (v\cdot z)z$, $z' = \cos\|v_\perp\| z + \sin\|v_\perp\| \hat{v}_\perp$). During AIR (Adapting Increasingly Rarely) warmup epochs of length $n_k = \mathrm{base}\cdot k^\beta$, $(\mu, \Sigma, R, \gamma)$ are matched toward spherical uniformity via coordinate median, regularized Tyler's M-estimator (consistent even for Cauchy $\nu = 1$ with infinite variance), and radial tail probes, then **frozen** for strictly T2 MH-exact sampling.

## Atlas Visual Notes

In 2D Atlas views, heavy-tailed Cauchy / Student-$t$ proposals wrap cleanly through infinity (jumping from far $+x$ to far $-x$ via North Pole crossings on $S^2$), and an inset projection of $S^2$ shows AIR flattening the target into a near-uniform spherical distribution.

## Verbatim Measured Results

Run via `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -v harlequin/projects/170_stereographic_geometry_match/`: **5/5 passed**.

| Benchmark / Check | Measured Result | Exact Reference / Target |
|---|---|---|
| Exact inverse & tangent-frame FD Jacobian ($d=2, 10$; $\gamma = 1.0, 0.5, 0.15$) | inverse err `< 1e-10`, FD log-det err `< 1e-5` | exact closed form |
| Exact uniformity on $t_{\nu=d}$ ($d=2, 10$, $R = \sqrt{d}, \gamma = 1$) | `ptp(log pi_S(z)) < 1e-11` across $S^d$ | `0.0` (exact constant) |
| 2D Cauchy extreme-tail start `x_0 = [200, 200]` | Stereographic median `||x|| < 3.0` vs Flat RWM stalled at `> 50.0` | immediate bulk recovery |
| **10D Correlated Cauchy ($\nu = 1, \rho = 0.4$)** | learned `R=4.70, gamma=0.168`, acc `0.330`, `med log r = 1.503` (true `1.494`), `tail_q90 = 0.121`, **ESS `31.4` vs RWM `1.0` (`31.4×`)** | `med log r = 1.494`, `q90 = 0.10` |
| **10D Correlated Student-$t$ ($\nu = 2, \rho = 0.4$)** | learned `R=1.98, gamma=0.239`, acc `0.706`, `med log r = 1.296` (true `1.286`), `tail_q90 = 0.096`, **ESS `3,662.0` vs RWM `14.1` (`259.9×`)** | `med log r = 1.286`, `q90 = 0.10` |
| Atlas 2D Neal's Funnel | acc `> 0.20`, `E[y]` and `std[y] = 1.35` recovered within `< 0.15` | `E[y] = 0`, `std[y] = 1.350` |
