# 177 · ENCORE: Trajectory-Space Non-Equilibrium Replica Exchange + Non-Reversible DEO Swaps

- **Exactness tier:** `T2` (exact target-invariant trajectory-space replica exchange via global balance)
- **Wild DNA gene:** Storing forward annealed bridge trajectories so upward swaps become exact $O(1)$ trajectory truncations (eliminating intractable time-reversals!), paired with ballistic non-reversible Deterministic Even–Odd (DEO) swaps
- **Reference:** NeurIPS 2026 PriGM (*ENCORE*) + `arXiv:2501.16506` (*Non-Reversible Parallel Tempering / DEO Swaps*)

## Mathematical Derivation

### Extended Trajectory-Space Target
Along a tempering ladder $0 = \beta_0 < \beta_1 < \dots < \beta_{L-1} = 1$ connecting a tractable reference $\pi_0$ to target $\pi_1 = \pi$, let $F_k$ be a forward $M$-step annealed bridge from $\beta_k$ to $\beta_{k+1}$ using $\pi_{\gamma_m}$-reversible kernels $K_{\gamma_m}$ at micro-temperatures $\beta_k = \gamma_0 < \gamma_1 < \dots < \gamma_M = \beta_{k+1}$. Its Jarzynski incremental log-work is
$$\Delta W_k(\mathbf{u}) = \sum_{m=0}^{M-1} \big[\log \pi_{\gamma_{m+1}}(u_m) - \log \pi_{\gamma_m}(u_m)\big].$$
Define the extended path-space stationary law for replica $k$ (which stores its full trajectory $\mathbf{X}_k$ from level $0$ to $x_k$) using the exact time-reversed bridge kernels $\tilde{F}_j$:
$$\Pi_k(\mathbf{X}_k) = \pi_k(x_k) \prod_{j=0}^{k-1} \tilde{F}_j(\text{seg}_j \mid x_{j+1}).$$
Integrating out all past segments yields the **exact marginal $\pi_k(x_k)$** (so level $L-1$'s endpoint has exact law $\pi$).

### Upward Swaps as Exact $O(1)$ Trajectory Truncations
To swap replica $k$ ($\mathbf{X}_k$) and replica $k+1$ ($\mathbf{Y}_{k+1}$):
- **Downward ($k \to k+1$):** extend $\mathbf{X}_k$ forward by one bridge $\mathbf{u}_x \sim F_k(\cdot \mid x_k)$ with work $\Delta W_k(\mathbf{u}_x)$.
- **Upward ($k+1 \to k$):** **truncate** $\mathbf{Y}_{k+1}$ by dropping its stored last segment $\mathbf{u}_y$ (zero simulation, zero time-reversal required!).

In the exact MH acceptance ratio, all prior reverse kernels $\tilde{F}_0 \cdots \tilde{F}_{k-1}$ cancel identically, and telescoping detailed balance across the $M$ micro-steps reduces the exact ratio to:
$$\alpha_{\text{ENCORE}} = \min\!\Big(1,\; \exp\!\big(\Delta W_k(\mathbf{u}_x) - \Delta W_k(\mathbf{u}_y)\big)\Big).$$

### Non-Reversible DEO vs. Reversible REO Swaps
Level $0$ refreshes $x_0 \sim \pi_0$ i.i.d. every sweep (exact Gibbs on $\Pi_0$). Strictly alternating Even pairs $(0,1),(2,3),\dots$ and Odd pairs $(1,2),(3,4),\dots$ (DEO) preserves $\bigotimes_k \Pi_k$ via exact global balance while replacing diffusive $O(L^2)$ random-walk index motion (REO) with ballistic $O(L)$ round-trip transport!

## Inference Atlas Visual Notes
- **2D & 3D views (top-tier Atlas candidate!):** Draw the ladder of $L$ live trajectories simultaneously as color-coded ribbons (warm orange at $\beta_0 = 0$ cooling to deep violet at $\beta_{L-1} = 1$). On each Even/Odd DEO sweep, accepted downward extensions visibly grow a new annealed filament tip while upward swaps snap-truncate the top segment; the **This move** panel plots the ballistic replica index trace (sawtooth round trips $0 \to L-1 \to 0$) alongside per-pair swap acceptance.

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/177_encore_trajectory_swap/test_encore_swap.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Discrete exact detailed-balance proof | $\max |\Pi(s)T(s\to s') - \Pi(s')T(s'\to s)|$ | `1.73e-18` | `< 1e-15` |
| Four Modes 2D (`L=10`, DEO vs REO) | Mode weights / TV / round-trip speedup | DEO: `[0.1573, 0.3587, 0.2720, 0.2120]`, `TV=0.0280`, `swap_acc=0.867`, `559` RTs vs REO `151` RTs (**`3.70x`** speedup) | `[0.15, 0.35, 0.30, 0.20]` |
| Neal's Funnel 2D (`L=8`, DEO) | $E[v]$ / $\operatorname{Var}(v)$ / $\min v$ / RTs | `swap_acc=0.894`, `904` RTs, `E[v]=+0.048`, `Var(v)=3.198`, `min_v=-5.59` | `0.0`, `3.24` |
| Banana 2D (`L=8`, DEO) | Mean / Var / RTs | `swap_acc=0.871`, `675` RTs, `mean=[-0.037, -0.044]`, `var=[1.013, 1.083]` | `[0, 0]`, `[1.0, 0.99]` |
| Neal's Funnel 6D (`L=12`, DEO vs REO) | $E[v]$ / $\operatorname{Var}(v)$ / DEO speedup | `swap_acc=0.880`, `E[v]=+0.091`, `Var(v)=1.828`, `RT_DEO=412` vs `RT_REO=90` (**`4.58x`** speedup) | `0.0`, `2.25` |
