# 175 · Bohmian Quantum-Potential Score-Matching Trajectories

- **Exactness tier:** `T3` (deterministic strictly non-crossing pilot-wave flow; honest `T3` equilibrium bias explicitly measured against local-$k$NN KDE importance-weight polishing)
- **Wild DNA gene:** De Broglie–Bohm quantum potential $Q[\rho] = -\frac{\hbar^2}{2m}\frac{\nabla^2\sqrt{\rho}}{\sqrt{\rho}}$ coupled with closed-form Hyvärinen score matching for non-crossing repulsive particle trajectories
- **Reference:** `arXiv:2604.25137` (*Bohmian Quantum-Potential Score-Matching Trajectories*)

## Mathematical Derivation

### Madelung / Bohmian Hydrodynamics & Score-Matching Identity
Writing a probability wave $\psi = \sqrt{\rho}\, e^{i S/\hbar}$ in Madelung form yields damped pilot-wave particle dynamics under the classical target potential $U(x) = -\log\pi(x)$ plus the self-consistent Bohmian quantum potential $Q[\rho](x)$:
$$m \frac{dv_i}{dt} = -\nabla U(x_i) - \nabla Q[\rho](x_i) - \gamma v_i, \qquad Q(x) = -\frac{\hbar^2}{2m}\frac{\nabla^2 \sqrt{\rho(x)}}{\sqrt{\rho(x)}}.$$
Substituting $s(x) = \nabla \log \rho(x)$ gives the exact score-matching identity:
$$Q(x) = -\frac{\hbar^2}{4m}\left(\nabla \cdot s(x) + \frac{1}{2}\|s(x)\|^2\right).$$

### Why Score Matching (Not Raw Spiky KDE) Prevents Dimensional Clumping
In a raw finite-sample KDE with fixed bandwidth $h$, isolated outer particles have sharper local curvature ($\nabla \cdot s \approx -d/h^2$) than clustered center particles, giving outer particles higher zero-point confinement energy $+\frac{\hbar^2 d}{4 m h^2}$ and causing an unphysical clumping collapse in $d \ge 2$. Instead, fitting a smooth macroscopic score model $s_W(x) = W \phi(x)$ ($\phi(x) = [x - \bar{x}, 1, \text{RBF}_1(x), \dots, \text{RBF}_M(x)]$) in one closed-form Hyvärinen score-matching linear solve
$$W^* = -\left(\frac{1}{N}\sum_{i=1}^N J_\phi(x_i)^\top\right)\left(\frac{1}{N}\sum_{i=1}^N \phi(x_i)\phi(x_i)^\top + \Lambda\right)^{-1}$$
produces a $C^\infty$ score field whose Bohmian force $-\nabla Q(x)$ is strictly outward-repulsive in every dimension (for any Gaussian cloud $\mathcal{N}(\mu, \Sigma)$, $s(x) = -\Sigma^{-1}(x-\mu) \implies -\nabla Q(x) = +\frac{\hbar^2}{4m}\Sigma^{-2}(x-\mu)$).

### Strict Zero-Crossing Theorem & Honest `T3` Equilibrium
Synchronized semi-implicit integration with CFL step control $\Delta t \le c_{\text{CFL}} \min_{i \neq j} \|x_i - x_j\| / (\|v_i\| + \|v_j\|)$ applied identically to $V$ and $X$ guarantees **strictly zero trajectory crossings** in 1D (order preservation) and 2D (zero pairwise segment intersections). For a Gaussian target $\mathcal{N}(0, \sigma_\pi^2 I)$, force balance gives $\sigma_{\text{eq}} = (\hbar^2 / 4m)^{1/4}\sqrt{\sigma_\pi}$; thus fixed $\hbar$ exhibits genuine `T3` approximation bias on multi-scale targets like Neal's Funnel (where conditional width $e^{v/2}$ varies exponentially across $v$), which we quantify explicitly against local-$k$NN KDE IS polishing.

## Inference Atlas Visual Notes
- **2D & 3D views (showstopper visual!):** An ensemble of deterministic streamlines fans out from a single compact wavepacket at a saddle point like water flowing around stones — **zero crossings ever**, splitting cleanly into all 4 quadrants of Four Modes or compressing coherently into the Funnel neck while a subtle contour overlay shows the live quantum potential $Q(x, t)$.

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/175_bohmian_pilot_wave/test_bohmian_pilot.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Exact $Q(x)$ and $\nabla Q(x)$ vs FD | KDE & Score-Matched $\max\|\nabla Q - \text{FD}\|$ | `KDE: 5.10e-10`, `SM: 1.18e-09` | `< 1e-6` |
| 1D Double-Well mode split (`N=48`, `t_final=6.0`) | Crossings / L-R split / mode means | `crossings=0`, `split=24/24`, `means=-1.894 / +1.894` | `0 crossings`, `24/24` |
| 2D Four Modes split from origin (`N=100`, `t_final=8.0`) | 2D segment crossings / quadrant counts / radii | `crossings=0`, `counts=[26, 25, 23, 26]`, `radii=[3.08, 3.10, 3.10, 3.08]`, `IS_ESS=99.7/100` | `0 crossings`, `r ~ 3.11` |
| 2D Neal's Funnel (`N=144`, `t_final=6.0`, honest `T3` vs IS) | Crossings / throat vs mouth $\text{sd}(z)$ / $v$ moments | `crossings=0`, `throat_sd=0.081 < mouth_sd=2.174`; raw `T3`: `v=-0.134 (var=2.088)` vs IS: `v=-0.504 (var=3.906)`, `IS_ESS=94.4/144` | `0 crossings`, truth `v=0, var=2.25` |
| 6D Unit Gaussian (pure Bohmian, $\hbar=2$) | Mean error / raw variance / IS ESS | `mean_err=0.001`, `raw_var_mean=0.996`, `IS_ESS=72.4/120` | `mean_err=0`, `var=1.0` |
