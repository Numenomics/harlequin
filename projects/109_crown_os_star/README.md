# 109 · CROWN-Accelerated Piecewise-Tilted OS* Sampling

Exact continuous OS* rejection sampling on unbounded $\mathbb{R}^d$ accelerated by backward linear bound propagation (CROWN) over traced `jaxpr` computation graphs. Absorbing the CROWN linear tilt $a_B^\top x$ directly into the factorized Gaussian base keeps box integration and truncated sampling $O(d)$ closed-form while cutting relaxation error from first-order $O(w)$ to second-order $O(w^2)$.

| | |
| :--- | :--- |
| Output | Exact i.i.d. draws (`mcmc_stream`) |
| Exactness tier | `T0`, finite-sample unbiased |
| Status | PoC. Score -2.299 held-in / -3.910 held-out, baseline -3.763 / -4.539 |
| Score | $-\text{mean}\log(1 + \text{splits/draw}) - 0.5\,\text{mean}\log(1 + \text{props/draw}) - 0.05\,\text{wall}$. Higher is better |

## The idea

Classical continuous A* and OS* emit 100% exact i.i.d. draws with zero burn-in and global mode coverage, but naive interval arithmetic (IBP) produces flat box ceilings $M_B \ge \sup_{x \in B} o(x)$ whose relaxation gap grows as $O(d w \|\nabla o\|)$.

`crown_os_star.py` traces $o(x)$ once via `jax.make_jaxpr`, runs forward IBP for pre-activation bounds, and runs sign-switched backward CROWN linear bound propagation to emit a certified linear upper bound $o(x) \le a_B^\top x + c_B$ on each box $B$. Absorbing $a_B^\top x$ into the factorized Gaussian prior $i(x)$ shifts only the per-coordinate mean to $\tilde{\mu}_j = \mu_j + \sigma_j^2 a_j$, keeping box integrals and truncated draws closed-form $O(d)$.

## Tricks

- **Exact unbounded $\mathbb{R}^d$ coverage**: Partition $\mathbb{R}^d = \Omega_0 \sqcup \Omega_{\text{tail}}$ with $\Omega_0 = \mu \pm 3\sigma$ and $d$ pairwise-disjoint exterior slabs bounded by $M_{\text{global}}$. Exterior draws are $O(d)$ rejection-free with zero truncation bias.
- **Fused softplus relaxation**: Detects single-consumer `log1p(exp(z))` chains in the `jaxpr` and relaxes `softplus(z)` directly as a single convex primitive with exact derivative $\sigma(z)$, eliminating composition slack on logistic regression.
- **Bilinear `dot_general` McCormick**: Handles 2-variable matrix products (such as the hidden-to-output layer `h @ w2` in `small_tanh_bnn_16d`) via midpoint-radius McCormick linearization and `jax.vjp`.
- **Monotonic volume shrinkage & gradient-gap splits**: Each child box keeps the tighter of its fresh CROWN bound, inherited parent bound, and global ceiling; splits target $j^* = \arg\max_j |a_{k,j} - \partial_j o(x)|(u_{k,j} - l_{k,j})$.
- **Cancellation-free truncated Gaussian math**: Uses 3-branch `log_ndtr`/`log1mexp`/`erf` for box log-integrals and switches to Robert's exact truncated-exponential rejection in extreme tails.

## Guarantees

| | |
| :--- | :--- |
| In theory | Every accepted draw is 100% i.i.d. from the exact target posterior on $\mathbb{R}^d$, independent of the adaptive partition state $\mathcal{P}_t$, provided every box satisfies $a_k^\top x + c_k \ge o(x)$ and $M_{\text{global}} \ge \sup_{\mathbb{R}^d} o(x)$. |
| Where it can break | Nonlinear primitives outside the supported `jaxpr` set raise `NotImplementedError`; very high-curvature non-convex graphs in high dimensions can still require many splits before acceptance rates climb. |
| What the harness checks | Per-proposal envelope check across all 8 seeds + final-box soundness probe (32 random/corner/midpoint evaluations per sampled box) with 0 violations (`a^T x + c >= o(x) - 1e-10`). T0 unbiasedness across 8 seeds $\times$ 48 draws (`tol_sigma=3.5`), `swd <= 1.0`, zero NaNs, budget $\le 500{,}000$ evals, wall time $\le 60$ s. |
| Measured | Held-in: 0.96 splits/draw, 17.47 proposals/draw, SWD 0.0947, 0 violations. Held-out: 1.33 splits/draw, 87.99 proposals/draw, SWD 0.0602, 0 violations. Wall time 32.79 s (down from 50.81 s baseline). |

## Files

- `crown_os_star.py`: JAXPR CROWN propagator, tilted Gaussian box integrator/sampler, and adaptive OS* loop. Mutable.
- `harness.py`: 8D–16D multimodal, logistic, Student-t, and tanh BNN targets, soundness verifier, T0 gate, and score. Fixed.
- `program.md`: research brief.
- `results.tsv`: baseline and PoC runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
