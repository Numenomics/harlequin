# 168 · Canonical Breathing-Mass NPT Barostat HMC

- **Exactness tier:** `T2` (MH-exact symplectic HMC on augmented canonical phase space)
- **Wild DNA gene:** Molecular-dynamics NPT barostat with per-coordinate breathing log-scales $s_i$ and Hessian-free $O(d)$ virial shock absorber $\dot{p}_{s,i} = -e^{2s_i}p_i^2$
- **Implementation:** [`breathing_mass_barostat.py`](breathing_mass_barostat.py), [`test_breathing_mass_barostat.py`](test_breathing_mass_barostat.py)

## Mathematical Derivation

Augment position $q \in \mathbb{R}^d$ with breathing log-scales $s \in \mathbb{R}^d$ and conjugate momenta $(p, p_s) \in \mathbb{R}^{2d}$ under the canonical Hamiltonian:
$$H(q, s, p, p_s) = U(q) + \sum_{i=1}^d \left[\frac{1}{2} e^{2 s_i} p_i^2 - s_i - \log p_0(s_i) + \frac{1}{2 m_s} p_{s,i}^2\right].$$

Integrating $e^{-H}$ over $p_i$ yields $\sqrt{2\pi}\,e^{-s_i}$, which cancels the $e^{+s_i}$ factor from $-s_i$ identically. Hence the equilibrium joint density factorizes cleanly as $\pi(q)\prod_i p_0(s_i)\mathcal{N}(p_i \mid 0, e^{-2s_i})\mathcal{N}(p_{s,i} \mid 0, m_s)$, preserving the **exact** marginal $\pi(q) \propto e^{-U(q)}$.

Hamilton's equations give an $O(d)$, Hessian-free **virial shock absorber**:
$$\dot{q}_i = e^{2s_i} p_i, \quad \dot{p}_i = -\nabla_i U(q), \quad \dot{s}_i = \frac{p_{s,i}}{m_s}, \quad \dot{p}_{s,i} = -e^{2s_i} p_i^2 + 1 + \frac{\partial \log p_0(s_i)}{\partial s_i}.$$

When a gradient wall spikes $p_i^2$ (e.g., inside Neal's Funnel throat), $\dot{p}_{s,i} \ll 0$ drives $s_i$ sharply negative, dynamically compressing the effective step-scale $e^{s_i}$ without computing Hessians. The explicit 3-way symmetric symplectic Strang splitting:
$$\Psi_\epsilon = \Phi_C(\epsilon/2) \circ \Phi_A(\epsilon/2) \circ \Phi_B(\epsilon) \circ \Phi_A(\epsilon/2) \circ \Phi_C(\epsilon/2)$$
uses only **1 gradient evaluation per full step**, is exactly symplectic ($J^\top \Omega J = \Omega$, $\det J = 1$), and is time-reversible under $(p, p_s) \mapsto (-p, -p_s)$.

## Atlas Visual Notes

In 2D Atlas views, each trajectory can be rendered as a breathing ellipse around the particle with semi-axes proportional to $(e^{s_1(t)}, e^{s_2(t)})$: wide and relaxed in Funnel's mouth, snapping down to a needle-thin compressed ellipse as the virial shock absorber absorbs kinetic spikes inside Funnel's throat.

## Verbatim Measured Results

Run via `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -v harlequin/projects/168_breathing_mass_barostat/`: **5/5 passed**.

| Benchmark / Check | Measured Result | Exact Reference / Target |
|---|---|---|
| Exact time-reversibility & $O(\epsilon^2)$ energy scaling | max rev err `< 1e-11`, halving $\epsilon$ cuts $|\Delta H|$ by `> 3.2×` | exact 2nd-order |
| Symplectic FD Jacobian ($4d = 8$ phase space) | `|det J - 1| < 1e-8`, `max|J^T Omega J - Omega| < 1e-6` | `1.0` / `0.0` |
| 6D anisotropic Gaussian (`q` + `s` marginals) | acc `> 0.75`, div `< 1%`, rel std err `< 10%`, `s` matches `N(-0.2, 0.7^2)` | exact joint marginal |
| **Funnel throat shock (`y = -4.0, eps = 0.32`)** | Barostat survives (`ok=True`, **`min exp(s_x) = 0.0011`**, `dH = 13.57`) | Fixed-mass HMC **diverges (`dH = inf`)** |
| Atlas 2D Neal's Funnel (5000 steps, `eps = 0.16`) | acc `0.978`, div `0.0024`, `E[y] = 0.029`, `std[y] = 1.337` | `E[y] = 0`, `std[y] = 1.350` |
| Atlas 2D Banana (5000 steps) | acc `0.828`, mean `[-0.013, 0.709]`, var `[2.568, 2.712]` | mean `[0, 0.702]`, var `[2.560, 2.777]` |
