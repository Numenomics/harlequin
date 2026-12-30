# 176 · Blue Noise as a Lattice Gibbs Ensemble (Backward-Truncated Parallel Sampler)

- **Exactness tier:** `T2` (exact lattice Gibbs conditional + consistent Horvitz–Thompson / self-normalized importance weighting against target $\pi$)
- **Wild DNA gene:** Hyperuniform repulsive lattice Gibbs point process with causal backward-in-time dependency light-cone truncation for parallel spatial tile sampling
- **Reference:** `arXiv:2608.13446` (*Blue Noise as a Lattice Gibbs Ensemble*)

## Mathematical Derivation

### Density-Adaptive Repulsive Lattice Gibbs Model
On a $d$-dimensional grid $\Lambda$ with cell centers $c_i$ and binary occupancies $\eta_i \in \{0, 1\}$, define the antiferromagnetic (repulsive) Gibbs ensemble
$$P(\eta) \propto \exp\!\left(\sum_{i \in \Lambda} h_i \eta_i - \frac{1}{2} \sum_{i \neq j} J_{ij} \eta_i \eta_j\right), \qquad J_{ij} = J_{ji} \ge 0 \;\text{ for } \|c_i - c_j\| \le R_c.$$
The exact single-site Gibbs conditional is $P(\eta_i = 1 \mid \eta_{-i}) = \sigma(h_i - \sum_{j \in \mathcal{N}(i)} J_{ij} \eta_j)$. Inverting the mean-field equation $h_i = \operatorname{logit}(p_i^*) + \sum_j J_{ij} p_j^*$ makes the equilibrium occupancy density-adaptive to any target $\pi(x)$ while short-range repulsion suppresses low-frequency fluctuations, producing a hyperuniform structure factor $S(k) = \frac{1}{N}\left|\sum_j e^{-i k \cdot x_j}\right|^2 \to 0$ as $\|k\| \to 0$.

### Causal Backward-in-Time Light-Cone Truncation (Parallel Tile Independence)
Under asynchronous Glauber updates driven by a space-time event tape $\{(i_m, U_m)\}$ with $U_m \sim \operatorname{Unif}(0, 1)$, each site has unconditional bounds:
$$p_{\text{lo}}(i) = \sigma\!\left(h_i - \sum_{j \in \mathcal{N}(i)} J_{ij}\right), \qquad p_{\text{hi}}(i) = \sigma(h_i).$$
If $U_m \le p_{\text{lo}}(i)$ then $\eta_i = 1$ unconditionally; if $U_m > p_{\text{hi}}(i)$ then $\eta_i = 0$ unconditionally. Only when $U_m \in (p_{\text{lo}}(i), p_{\text{hi}}(i)]$ does site $i$ causally depend on its neighbors $\mathcal{N}(i)$ at earlier times. Tracing active dependencies backward from a spatial tile $B$ inside a finite collar $B^{+W}$ requires evaluating only a small fraction of events. Dropping dependencies that cross outside $B^{+W}$ introduces a bounded truncation error that decays exponentially in $W$ under Dobrushin contraction ($\alpha = \max_i \frac{1}{4}\sum_j J_{ij} < 1$) — rather than universal exact finite-collar agreement — and matches the global full-lattice update bit-for-bit whenever no active dependency crosses the collar boundary (as well as empirically matching global updates on our test seeds).

### Consistent `T2` Importance Weighting & Empirical Variance Reduction
Each occupied cell emits a sub-cell jittered point $x_i$. Exact Horvitz–Thompson unbiasedness requires the exact marginal inclusion probabilities $p_i = \mathbb{P}(\eta_i = 1)$; plugging in independently calibrated finite-chain Rao–Blackwellized estimates $\hat{p}_i$ and self-normalizing $w_i = \pi(x_i)\,\Delta V / \hat{p}_i$ introduces finite-sample reciprocal-estimation and ratio bias, so consistency requires **both** the independent calibration chain length (removing $\hat{p}_i$ error) **and** the estimation sample size (removing self-normalization ratio bias) to grow. Negative pairwise correlations $\operatorname{Cov}(\eta_i, \eta_j) < 0$ empirically reduce integral estimation variance relative to matched-$N$ i.i.d. Bernoulli draws on our smooth benchmark targets (not a universal guarantee for arbitrary integrands).

## Inference Atlas Visual Notes
- **2D view:** Disjoint spatial tiles light up in parallel with translucent collar boundaries showing active causal light-cones; occupied blue-noise dots self-organize into crisp stippled patterns (dense in high-probability basins, evenly spaced in tails) with zero clumping, unlike noisy Poisson clouds.
- **This move panel:** Displays the live radial structure factor $S(k)$ dip below the dashed Poisson $S(k) = 1$ line alongside variance reduction ratio vs. i.i.d. Monte Carlo.

## Measured Results

Run: `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -q -s harlequin/projects/176_blue_noise_gibbs/test_blue_noise_gibbs.py`

| Test / Target | Metric | Verbatim Measured | Truth / Criterion |
|---|---|---|---:|
| Hyperuniformity (`32x32` periodic) | Low-$k$ $S(k)$ & short-$r$ $g(r)$ vs Poisson | `S(k)=0.174` vs `1.131`; `g(r)=0.214` vs `1.055` | $S(k) \ll 1$, $g(r) \ll 1$ |
| Parallel 4-tile light-cone (`24x24`, $\alpha=0.303$) | Exact match vs global / events evaluated | `W=2`: `match=1.0000` (`635/4608` events/tile); `W=6`: `match=1.0000` (`710/4608`) | `>= 0.995` |
| Four Modes 2D (`T2` IS) | $\mathbb{E}[x_0^2]$ / variance reduction vs i.i.d. | `5.2852` (true `5.2625`), **`1.87x`** variance reduction | `> 1.0x` |
| Banana 2D (`T2` IS) | $\mathbb{E}[x_1^2]$ / variance reduction vs i.i.d. | `1.0104` (true `0.9675`), **`1.48x`** variance reduction | `> 1.0x` |
| Ring 2D (`T2` IS) | $\mathbb{E}[r]$ / variance reduction vs i.i.d. | `2.4658` (true `2.4650`), **`1.47x`** variance reduction | `> 1.0x` |
| 6D Gaussian (`3^6 = 729` lattice, `T2` IS) | $\mathbb{E}[x^2]$ / variance reduction vs i.i.d. | `0.8492` (true `~0.803`), **`3.87x`** variance reduction | `> 1.0x` |
