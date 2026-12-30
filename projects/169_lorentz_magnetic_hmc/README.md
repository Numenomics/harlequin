# 169 · Lorentz–Magnetic Symplectic HMC

- **Exactness tier:** `T2` (MH-exact non-canonical magnetic HMC)
- **Wild DNA gene:** Antisymmetric Lorentz magnetic force $\dot{p} = \nabla\log\pi(q) + G p$ ($G^\top = -G$) doing zero work ($p^\top G p = 0$) with $O(d)$ exact orthogonal Givens/Rodrigues rotations and random $G \mapsto -G$ sign flips
- **Implementation:** [`lorentz_magnetic_hmc.py`](lorentz_magnetic_hmc.py), [`test_lorentz_magnetic_hmc.py`](test_lorentz_magnetic_hmc.py)

## Mathematical Derivation

Add a velocity-dependent Lorentz magnetic field $G = -G^\top \in \mathbb{R}^{d\times d}$ to Hamiltonian dynamics:
$$\dot{q} = p, \qquad \dot{p} = \nabla \log\pi(q) + G p.$$

Because $G^\top = -G$, the Lorentz force does **zero work** ($p^\top G p = 0$), so $H(q, p) = -\log\pi(q) + \frac{1}{2}\|p\|^2$ is conserved identically and $\mathrm{div}(\dot{q}, \dot{p}) = \mathrm{tr}(G) = 0$ preserves phase-space volume.

We discretize with a 2nd-order volume-preserving symmetric splitting using exact $O(d)$ orthogonal rotation $\Phi_M(\epsilon; G): p \mapsto e^{\epsilon G} p$ (via disjoint 2×2 Givens blocks or orthonormal rank-2 Rodrigues planes, matching dense `scipy.linalg.expm` to `< 1e-13`), as well as the exact circular-arc combined drift-rotation splitting:
$$\Psi_\epsilon^{(G)} = \Phi_K(\epsilon/2) \circ \Phi_D(\epsilon/2) \circ \Phi_M(\epsilon; G) \circ \Phi_D(\epsilon/2) \circ \Phi_K(\epsilon/2).$$

Magnetic dynamics breaks standard momentum-flip reversibility, but satisfies **exact generalized reversibility** under the combined involution $\mathcal{F}(q, p, G) = (q, -p, -G)$:
$$\mathcal{F} \circ \Psi_\epsilon^L \circ \mathcal{F} \circ \Psi_\epsilon^L = \mathrm{Id}.$$

Drawing a uniform random sign $\sigma \sim \mathrm{Uniform}\{-1, +1\}$ (setting $G_{\mathrm{eff}} = \sigma G$) before each trajectory yields exact T2 Metropolis–Hastings detailed balance.

## Atlas Visual Notes

In 2D Atlas views, magnetic HMC traces sweeping cyclotron arcs that bend smoothly along curved ridges (Banana) and precess out of narrow-wall resonant U-turns in stiff anisotropic valleys — visually distinguishing clockwise ($\sigma = +1$) and counterclockwise ($\sigma = -1$) magnetic eddies.

## Verbatim Measured Results

Run via `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -v harlequin/projects/169_lorentz_magnetic_hmc/`: **4/4 passed**.

| Benchmark / Check | Measured Result | Exact Reference / Target |
|---|---|---|
| Zero work `p^T G p = 0` & norm `||exp(eps G) p|| = ||p||` | `< 1e-13` (both Givens $d=10$ & Rodrigues $d=7$), matches `expm` to `< 1e-13` | `0.0` |
| Generalized reversibility `(q, p, G) -> (q, -p, -G)` & `det J` | max err `< 1e-11`, `|det J - 1| < 1e-8` (falsified without `G -> -G`: err `> 0.1`) | `0.0` / `1.0` |
| Anisotropic Gaussian $d=2$ (`scales = [3.0, 0.25]`, $T = 1.56$) | narrow ESS **`644.1` vs `11.8` (`54.6×`)**, acc `0.983` | exact marginals |
| Anisotropic Gaussian $d=10$ (5 wide/narrow pairs) | narrow ESS **`612.9` vs `11.2` (`54.8×`)**, acc `0.952` | exact marginals |
| Atlas 2D Banana (5000 steps) | acc `0.985`, flips `3.33` vs HMC `3.36`, mean `[0.057, 0.701]`, var `[2.549, 2.690]` | mean `[0, 0.702]`, var `[2.560, 2.777]` |
