# 172 · MAD-Path: Metropolis-Adjusted Diffusion Path MCMC

- **Exactness tier:** `T2` (exact path-space Metropolis–Hastings targeting $\pi$; zero score or discretization bias)
- **Wild DNA gene:** Gaussian-convolution diffusion paths replacing power tempering $\pi^\beta$, coupled with a path-space MH acceptance filter
- **Reference:** `arXiv:2607.11631` (*MAD-Path: Metropolis-Adjusted Diffusion Path MCMC*)

## Mathematical Derivation

### Why Power Tempering $\pi^\beta$ Fails on Asymmetric-Width Modes
For a $d$-dimensional Gaussian mixture $\pi(x) = \sum_k w_k \mathcal{N}(x; \mu_k, \sigma_k^2 I)$ with well-separated modes, raising $\pi$ to power $\beta \in (0, 1)$ reweights mode $k$ by
$$Z_k(\beta) \propto w_k^\beta \, (\sigma_k^2)^{\frac{d}{2}(1 - \beta)}.$$
Whenever modes have unequal widths ($\sigma_B \gg \sigma_A$), the broad mode gains an exponential factor $(\sigma_B/\sigma_A)^{d(1-\beta)}$ over the narrow mode. On our 2D asymmetric Four Modes benchmark ($\sigma \in \{0.22, 1.10, 1.10, 0.22\}$, true weights $[0.25, 0.25, 0.25, 0.25]$), at $\beta = 0.20$ naive power tempering collapses the two narrow modes from $50\%$ total mass down to **$< 7.1\%$** ($[0.035, 0.465, 0.465, 0.035]$).

### Exact Mode-Weight Invariance of Gaussian-Convolved Diffusion Paths
Along a discrete noise ladder $0 = \sigma_0 < \sigma_1 < \dots < \sigma_T$ with incremental variances $\Delta_k = \sigma_k^2 - \sigma_{k-1}^2$, define the convolved marginals
$$p_k(x) = (\pi * \mathcal{N}(0, \sigma_k^2 I))(x) = \sum_k w_k \mathcal{N}(x; \mu_k, (\sigma_k^2 + \sigma_{\text{mode}}^2) I).$$
Every relative mode weight $w_k$ is **identically invariant** for all $\sigma_k \ge 0$, while large $\sigma_T$ merges distant basins into a single smooth hill.

### Exact Path-Space Metropolis–Hastings Filter (`T2`)
Augment $x_0 \sim \pi$ with the forward noising chain $q_k(x_k \mid x_{k-1}) = \mathcal{N}(x_k; x_{k-1}, \Delta_k I)$:
$$\Pi(x_{0:m}) = \pi(x_0) \prod_{k=1}^m q_k(x_k \mid x_{k-1}).$$
The $x_0$-marginal of $\Pi$ is strictly $\pi$. Given **any** deterministic score oracle $s_k(x) \approx \nabla \log p_k(x)$ — either analytic or a frozen-bank antithetic Monte-Carlo Tweedie estimator
$$\hat{s}_k(x) = \frac{1}{\sigma_k} \sum_{j=1}^M \operatorname{softmax}_j\!\big(\log \pi(x + \sigma_k z_j)\big)\, z_j,$$
define the Gaussian reverse denoising kernel $r_k(x_{k-1} \mid x_k) = \mathcal{N}(x_{k-1}; x_k + \Delta_k s_k(x_k), v_k I)$. Each step:
1. Exact Gibbs lift: forward-noise $x_0 \to x_1 \to \dots \to x_m$.
2. Propose coarse endpoint $x'_m$ (either independent regeneration $x'_T \sim q_{\text{ref}}$ for global mode teleportation, or symmetric perturbation $x'_m = x_m + h_m \varepsilon$ at partial depth $m$).
3. Reverse-denoise $x'_m \to x'_{m-1} \to \dots \to x'_0$ via $r_k$.
4. Accept with exact path-space MH probability $\alpha = \min(1, \exp(\log W(x'_{0:m}) - \log W(x_{0:m})))$, where
$$\log W(x_{0:m}) = \log \pi(x_0) + \sum_{k=1}^m \big[\log q_k(x_k \mid x_{k-1}) - \log r_k(x_{k-1} \mid x_k)\big] - \mathbf{1}_{\text{regen}} \log q_{\text{ref}}(x_T).$$
Because $s_k$ is deterministic, $r_k$ is identical in forward and reverse evaluations, so the MH filter cancels **all** score approximation and discretization bias exactly.

## Inference Atlas Visual Notes
- **2D view:** Each micro-step animates an upward noising filament $x_0 \to x_m$ (translucent plum dotted arc) followed by a downward score-guided denoising descent $x'_m \to x'_0$ (bright cyan curve). Accepted full-depth regenerations render as raised teleportation arcs across asymmetric-width modes; rejected paths fade cleanly.
- **3D view:** The noise level $\sigma_k$ maps naturally to elevation above the $U(x)$ surface, showing the particle lifting out of a narrow valley into the blurred upper cloud and parachuting into a different basin without collapsing narrow peaks.

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/172_mad_path_diffusion/test_mad_path.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Asymmetric Four Modes (`beta=0.20` vs diffusion) | Narrow-mode mass under $\pi^\beta$ vs $p_\sigma$ | $\pi^\beta$: $< 0.08$ collapse; $p_\sigma$: exact `[0.25]*4` | `[0.25]*4` |
| Deliberately corrupted score oracle (`0.6*s + bias`) | Pooled 6-seed mean / var / acc | `acc=0.212`, `mean=[1.486, -0.732]`, `var=[0.397, 1.751]` | `[1.5, -0.8]`, `[0.4, 1.8]` |
| Asymmetric Four Modes 2D (analytic score) | Mode weights / TV / switches | `[0.2676, 0.2494, 0.2280, 0.2550]`, `TV=0.0226`, `acc=0.384`, `841` switches | `[0.25]*4` |
| Asymmetric Four Modes 2D (black-box Tweedie MC) | Mode weights / TV / switches | `[0.2262, 0.2635, 0.2250, 0.2852]`, `TV=0.0488`, `acc=0.260`, `306` switches | `[0.25]*4` |
| Banana 2D (black-box Tweedie MC) | Mean / Var / Acc | `acc=0.364`, `mean=[-0.041, -0.098]`, `var=[0.981, 1.612]` | `[0, 0]`, `[1.0, 1.5]` |
| Ring 2D (black-box Tweedie MC) | Radius mean / std / $R_{\text{bar}}$ | `acc=0.290`, `mean_r=3.070`, `std_r=0.351`, `R_bar=0.097` | `~3.04`, `~0.35`, `< 0.12` |
| Asymmetric Four Modes 6D | Mode weights / TV / extra-dim var | `[0.2336, 0.2667, 0.2889, 0.2109]`, `TV=0.0444`, `extra_var=0.488` | `[0.2, 0.3, 0.3, 0.2]`, `0.514` |
