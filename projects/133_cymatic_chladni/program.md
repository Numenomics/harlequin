# Project 133: Acoustic Cymatics & Chladni Standing-Wave Generators (`cymatic_chladni.py`)

## Objective
Maximize `-(swd + 0.5 * energy_distance + 2.0 * mmd_rbf)` on concentric double-ring, Chladni 4-lobe cloverleaf, 6-lobe rosette, and interference-fringe posteriors from a score-only oracle (`s(theta) = grad log p(theta)`, no `log_prob`) under `<= 1,200` score queries (`T4`, Implicit Generator).

## Files
- **Mutable**: `cymatic_chladni.py` (`generate_cymatic_samples`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-(SWD + 0.5 * EnergyDistance + 2.0 * MMD_RBF)`
- **Hard Gate**: Score-only access (`<= 1,200` score evaluations, zero `log_prob` access), shape `(1000, D)`, zero NaNs, `gate_projection_generalization`, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Score-matched single full-covariance Gaussian pushforward $G(z) = \mu + Lz$.
- **Ideas**: Identify active acoustic plate plane vs Gaussian ambient modes via score Fisher matrix $\mathbb{E}[s(\theta)s(\theta)^\top]$; solve the first-order Witten-Helmholtz standing-wave ground state $(\nabla - \tfrac{1}{2}s(\theta))\psi_0 = 0$ over a Gabor/Gaussian Chladni wavepacket basis via generalized eigendecomposition $K_{\text{Witten}} c = \lambda_{\min} G c$; emit implicit draws from Born-rule wave intensity $|\psi_0(\theta)|^2$ refined by 1-step Bohmian drift.
