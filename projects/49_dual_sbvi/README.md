# 49 · Sample-free dual Schrödinger-bridge VI

Full-rank Gaussian variational inference fitted by reverse KL from target score evaluations alone, with an exact normalized $\log q$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T4`, projection with a persistent gap |
| Status | PoC. Score -0.157 held-in / -0.118 held-out, baseline -0.510 / -0.118 |
| Score | $-(\mathrm{SWD} + 0.5 \cdot \text{relative variance error})$, higher is better, 0 is perfect |

## The idea

The title names a dual Schrödinger-bridge formulation, and the brief lists Fisher-divergence VI, full-rank Gaussian VI and flows as directions. The code builds only the full-rank Gaussian. The baseline is diagonal Gaussian VI.

`fit_dual_sbvi` fits $q = \mathcal N(\mu, LL^\top)$ with $L$ lower triangular and a log-parameterized diagonal. It only calls `grad_log_prob_batch`. The gradients are the reparameterization gradients of $\mathrm{KL}(q \,\Vert\, p)$ with the Gaussian entropy in closed form: $\nabla_\mu = -\mathbb E[\nabla \log p(x)]$ and $\nabla_L = -\mathbb E[\nabla \log p(x)\, z^\top] - L^{-\top}$, with $x = \mu + Lz$. It returns 512 draws, their $\log q$ values and a function that evaluates $\log q$ anywhere.

## Tricks

- A 50-step diagonal warm start with plain gradient steps sets $\mu$ and the scales before the full-rank phase. The full-rank phase starts from that diagonal fit.
- The full-rank phase uses Adam for 100 steps of 64 draws. With the warm start that spends 9,600 of the 10,000 gradient evaluations.
- The log-diagonal is clipped to $[-4, 2]$ and off-diagonal entries to $[-3, 3]$, and a $10^{-3}$ penalty pulls each scale toward 1. These keep $L$ invertible.

## Guarantees

| | |
| :--- | :--- |
| In theory | The optimum is the Gaussian closest to $p$ in reverse KL. For a Gaussian target that is the target. For any other target a gap remains, and reverse KL tends to under-cover. |
| Where it can break | Multimodal or skewed targets keep a gap that no amount of fitting removes. With 64 draws per step and a fixed step count, the optimizer can also stop short of the optimum. |
| What the harness checks | No NaNs, shapes, returned $\log q$ equal to `log_q_fn` on the same draws within $10^{-5}$, sample covariance minimum eigenvalue $> 10^{-4}$, SWD below that of $\mathcal N(0, I)$ draws, held-out score $\ge -10$ (`gate_t4_projection_generalization`), at most 10,000 gradient evaluations, wall time $\le 10$ s. |
| Measured | SWD 0.116 and variance error 0.082 held-in, SWD 0.091 and variance error 0.055 held-out, against 1024 exact reference draws. |

## Good to know

- All of the gain is on the held-in target (`correlated_gauss_8d`), where the diagonal baseline cannot represent correlations. The held-out target (`gmm_2mode_8d`, two modes at $\pm 1.2$ with scale 0.7) is a mixture no Gaussian fits. The held-out score moved from -0.1178 to -0.1181, so it is unchanged.
- The $\log q$ check compares the solver's own function with itself, so it cannot fail for a correct implementation. Nothing in the harness checks that $q$ integrates to one. The Gaussian form makes it so.
- No importance weights or $\hat k$ diagnostic are computed, although $\log q$ would allow both. It gives no $\log Z$.
- It needs gradients of $\log p$ only.

## Files

- `dual_sbvi.py`: the Gaussian VI fit and the $\log q$ function (`fit_dual_sbvi`). This is the file the research loop edits.
- `harness.py`: the score-only targets, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
