# 174 · Autonomous Beckmann Transport / Training-Free Coulomb Flow

- **Exactness tier:** `T2` (exact divergence-free autonomous Coulomb flux + continuous-time Liouville ODE divergence integrated via RK4 for consistent IS polishing)
- **Wild DNA gene:** Electrostatic Poisson/Coulomb lifting to $\mathbb{R}^{d+1}$ solving Beckmann's continuity equation $\nabla \cdot b = \mu_0 - \mu_1$ in closed form with zero neural training
- **Reference:** `arXiv:2608.01692` (*Autonomous Beckmann Transport / Training-Free Coulomb Flow*)

## Mathematical Derivation

### Electrostatic Lifting onto Hyperplane $z = 0 \subset \mathbb{R}^{d+1}$
Embed $\mathbb{R}^d$ as the hyperplane $z = 0$ inside $\mathbb{R}^{d+1}$ with coordinates $p = (x, z)$, $z \ge 0$, and place the target measure $\mu_1$ as a surface charge on $z = 0$. Using the $(d+1)$-dimensional Coulomb fundamental kernel $K(u) = \frac{1}{\omega_{d+1}} \frac{u}{\|u\|^{d+1}}$ ($\omega_{d+1} = 2\pi^{(d+1)/2} / \Gamma((d+1)/2)$), the upper-half-space autonomous flux field is
$$E(x, z) = -\frac{2}{\omega_{d+1}} \int_{\mathbb{R}^d} \frac{(x - y,\; z)}{(\|x - y\|^2 + z^2)^{(d+1)/2}}\, d\mu_1(y).$$
It satisfies four exact conservation laws:
1. **Exact zero divergence in $z > 0$:** $\nabla_{(x,z)} \cdot E(x, z) = 0$ everywhere above $z = 0$ (Beckmann flux conservation).
2. **Exact boundary landing flux:** $\lim_{z \to 0^+} (-E_z(x, z)) = \mu_1(x)$ (Poisson kernel identity).
3. **Far-field hemisphere uniformity:** On a large upper hemisphere $S^d_+(R)$, $-E(p)\cdot \hat{n}(p) \to 1 / \operatorname{Area}(S^d_+(R))$.
4. **Strict downward monotonicity:** $E_z(x, z) < 0$ everywhere in $z > 0$, so every autonomous streamline $dp/d\tau = E(p)/\|E(p)\|$ descends monotonically without loops or stalls and lands on $z = 0$ via self-braking crossing interpolation.

### Training-Free Construction & `T2` IS Polishing
From an unnormalized target $\pi(x)$, we approximate $\mu_1$ by a Student-$t_4$ importance-weighted anchor cloud $\{(y_j, w_j)\}_{j=1}^M$ (zero training, zero target gradients!). Parameterizing streamlines by vertical height $z$ (in logarithmic coordinates $u = \log z$ from $\log z_0$ to $\log z_{\text{end}}$):
$$\frac{dx}{dz} = v(x, z) := \frac{E_x(x, z)}{E_z(x, z)}, \qquad \frac{d \log |\det J|}{dz} = \nabla_x \cdot v(x, z),$$
where $\nabla_x \cdot v(x, z)$ is evaluated analytically in closed form. Starting from exact draws on the Poisson/Cauchy source slice $q_{z_0}(x) = \frac{2}{\omega_{d+1}} \frac{z_0}{(\|x\|^2 + z_0^2)^{(d+1)/2}}$, RK4 integration tracks the continuous-time Liouville divergence to produce the pushforward log-density $\log q_{\text{flow}}(x) = \log q_{z_0}(x_0) - \log|\det J|$ up to $O(h^4)$ ODE time-discretization error (exact in the continuous-time ODE limit $h \to 0$, rather than the exact Jacobian of the discrete RK4 map; verified by step-halving convergence against finite-difference Jacobians). In the exact continuous-pushforward limit, the linear evidence estimator $\hat{Z} = \frac{1}{N}\sum_i \pi(x_i)/q_{\text{flow}}(x_i)$ is unbiased, while self-normalized IS moments and $\log \hat{Z}$ are consistent (asymptotically unbiased, with standard finite-sample ratio and Jensen bias).

## Inference Atlas Visual Notes
- **3D view (signature visual!):** The 3D viewport literally visualizes the $\mathbb{R}^{2+1}$ electrostatic lifting! Particles spawn on the upper dome/slice above the posterior terrain and surf smooth, non-intersecting electric field lines downward until braking and landing on the $z = 0$ contour map, with dot sizes reflecting `T2` IS polish weights.
- **2D view:** Streamline projections fan cleanly from the outer ring into all modes simultaneously, making multimodal mass splitting immediately legible.

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/174_beckmann_coulomb_flow/test_coulomb_flow.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Exact Coulomb flux divergence ($\varepsilon = 0$) & RK4 convergence | $\max \|\nabla \cdot E_{\text{FD}}\|$ & RK4 Liouville step-halving | `max |div_fd| = 4.34e-12`; `err(16)=3.42e-05 → err(32)=2.10e-06` (`16.3×` $O(h^4)$) | `0.0`, $\sim 16\times$ |
| Hemisphere streamlines on Four Modes 2D | Raw landing mode weights / TV | `[0.2058, 0.2775, 0.3300, 0.1867]`, `raw_TV=0.0358` | `[0.2, 0.3, 0.3, 0.2]` |
| Four Modes 2D (slice + `T2` IS polish) | `raw_TV` / `is_TV` / ESS / $\log Z$ | `raw_TV=0.0350`, `is_TV=0.0172`, `ESS=571/1600 (35.7%)`, `logZ=-0.024` | `logZ=0.000` |
| Banana 2D (slice + `T2` IS polish) | `raw_mean` / `is_mean` / `is_var` / ESS | `raw_mean=[0.048, -0.048]`, `is_mean=[0.055, 0.019]`, `is_var=[0.970, 0.986]`, `ESS=1248 (78.0%)`, `logZ=-0.007` | `[0, 0]`, `[1.0, 1.045]` |
| Ring 2D (slice + `T2` IS polish) | `raw_r` / `is_r` / `is_std_r` / ESS | `raw_r=3.204`, `is_r=2.652`, `is_std_r=0.384`, `ESS=878 (54.9%)` | `~2.65`, `~0.38` |
| Bimodal GMM 6D (slice + `T2` IS polish) | `is_mean[0]` / right share / ESS / $\log Z$ | `is_mean[0]=0.538`, `right_share=0.622`, `ESS=438 (19.9%)`, `logZ=+0.001` | `0.400`, `0.600`, `0.000` |
