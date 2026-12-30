# 167 · Kelvin–Möbius Conformal Sphere-Inversion Kaleidoscope

- **Exactness tier:** `T2` (MH-exact involutive MCMC)
- **Wild DNA gene:** Conformal $d$-dimensional Kelvin sphere inversions $\iota_{c, R}$ pairing inter-mode mirrors, osculating ridge spheres, and scale-matched funnel throat↔mouth spheres
- **Implementation:** [`kelvin_mobius_kaleidoscope.py`](kelvin_mobius_kaleidoscope.py), [`test_kelvin_mobius_kaleidoscope.py`](test_kelvin_mobius_kaleidoscope.py)

## Mathematical Derivation

Inversion in the $d$-dimensional sphere $S(c, R)$ is the conformal involution:
$$\iota_{c, R}(x) = c + \frac{R^2}{\|x - c\|^2}(x - c), \qquad \iota_{c, R}(\iota_{c, R}(x)) = x.$$

Its Jacobian matrix is a scaled Householder reflection ($u = x - c$):
$$D\iota_{c, R}(x) = \frac{R^2}{\|u\|^2}\left(I_d - 2\frac{u u^\top}{\|u\|^2}\right) \implies |\det D\iota_{c, R}(x)| = \left(\frac{R}{\|x - c\|}\right)^{2d}.$$

Selecting a sphere index $m \in \{1, \dots, M\}$ from a frozen dictionary $\mathcal{D} = \{(c_m, R_m)\}$ independently of $x$ yields exact involutive Metropolis–Hastings detailed balance:
$$\alpha(x \to x') = \min\!\left(1, \exp\!\left(\log\pi(x') - \log\pi(x) + 2d \log\frac{R_m}{\|x - c_m\|}\right)\right).$$

**Conformal Scale Matching (Throat ↔ Mouth & Unequal Modes):** Given two anchors $m_a, m_b$ with local scales $\sigma_a < \sigma_b$, placing the inversion center at $c = m_a - \gamma (m_b - m_a)$ with $\gamma = \sigma_a / (\sigma_b - \sigma_a)$ and $R = \|m_b - m_a\|\sqrt{\gamma(\gamma + 1)}$ satisfies $\iota(m_a) = m_b$, $\iota(m_b) = m_a$, and linear magnification $\|D\iota(m_a)\| = \sigma_b / \sigma_a$. On Neal's Funnel, the conformal volume factor $(\sigma_b / \sigma_a)^d$ directly cancels the Gaussian normalizing-constant gap $(\sigma_a / \sigma_b)^{d-1}$ between narrow throat and wide mouth! Paired with a local RWM or HMC kernel for ergodicity.

## Atlas Visual Notes

In 2D Atlas views, the sphere dictionary renders as delicate dashed circles (osculating circles hugging Banana's bend, pairwise mirrors between Four Modes, and nested concentric spheres centered beneath Funnel's neck). Accepted inversion moves flash as instantaneous radial arcs leaping across mode chasms or teleporting directly between Funnel's narrow neck and wide mouth.

## Verbatim Measured Results

Run via `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -v harlequin/projects/167_kelvin_mobius_kaleidoscope/`: **6/6 passed**.

| Benchmark / Check | Measured Result | Exact Reference / Target |
|---|---|---|
| Exact involution `iota(iota(x)) == x` ($d=2, 8$) | max error `< 1e-12`, `|log J1 + log J2| < 1e-12` | `0.0` |
| Finite-difference Jacobian vs `(R/||x-c||)^(2d)` ($d=2, 8$) | max log-det error `< 1e-6`, matrix FD error `< 1e-7` | exact closed form |
| Atlas 2D Four Modes (8000 steps, RWM local) | **`inv_acc = 0.618`**, **`1,559` mode switches**, weights `[0.302, 0.278, 0.210, 0.209]` | `[0.30, 0.25, 0.25, 0.20]` |
| Atlas 2D Neal's Funnel (8000 steps) | **`inv_acc = 0.398`**, `E[y] = 0.017`, `std[y] = 1.397`, `P(y < -2.5) = 0.039` | `E[y] = 0`, `std[y] = 1.350`, `P(y<-2.5) = 0.032` |
| Atlas 2D Banana (osculating spheres + HMC) | `inv_acc > 0.20`, exact mean & var recovered | mean `[0, 0.702]`, var `[2.56, 2.777]` |
| 8D Neal's Funnel (`sig_y = 1.2`, 10k steps) | **`inv_acc = 0.181`** (`636` accepted 8D conformal teleports), `E[y] = -0.055`, `std[y] = 1.117` | `E[y] = 0`, `std[y] = 1.200` |
