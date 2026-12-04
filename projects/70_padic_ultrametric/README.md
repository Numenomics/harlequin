# 70 · Ultrametric / p-adic tree-space samplers

Mode jumping on mixtures whose modes form a hierarchy. The code finds the modes by gradient ascent, fits an isotropic Gaussian mixture to them, and then runs a chain on that fitted mixture with jumps weighted by an ultrametric tree distance.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact (claimed; the code samples a fitted surrogate, see below) |
| Status | PoC. Score 0.963 held-in / 0.924 held-out, baseline $-0.524$ / 0.021 |
| Score | Mode switch rate minus 2 times mode-weight TVD minus 0.2 times SWD. Higher is better |

## The idea

The targets are Gaussian mixtures whose centres sit on a binary tree: two clusters far apart, each split into two closer modes, and in the 8-mode target split once more. Distances between such modes behave like an ultrametric, where the distance is set by the level at which two branches part. A jump proposal built on that tree can prefer near relatives.

`sample_padic_ultrametric` in `padic_sampler.py` has two phases. In the first it runs 105 steps of normalized gradient ascent from 120 starts drawn from $N(0, 2.5^2 I)$ and merges end points within 0.4 of a cluster mean into mode centres $\mu_i$. From $p(\mu_i)$ it derives one common scale $\sigma$ (assuming equal weights and isotropic modes) and leaf weights $w_i \propto p(\mu_i)$. The tree is the subdominant ultrametric of the centres, the minimax edge length on their minimum spanning tree. In the second phase each of 8 chains holds a leaf $i$ and a whitened coordinate $z$, with $x = \mu_i + \sigma z$. Each step does one HMC update of $z$ against a standard normal, then proposes a leaf $j \ne i$ with probability $\propto e^{-0.3\, U_{ij}}$, keeps $z$, and applies a Metropolis-Hastings test.

## Tricks

- Keeping $z$ fixed across the jump maps a point in one mode to the matching point in another mode. With one common $\sigma$ the density and Jacobian terms cancel, and the acceptance ratio reduces to $w_j\, q(j \to i) / (w_i\, q(i \to j))$. On these targets that is close to 1, so nearly every step jumps.
- The leaf proposal includes its Hastings term $\log q(j \to i) - \log q(i \to j)$. The rows of the jump matrix have different normalizers, so this term is needed for the jump kernel to be reversible for the fitted model.
- Chain $c$ starts at leaf $c \bmod k$ with $z \sim N(0, I)$. That is a draw from one component of the fitted model, so the chains start spread over the modes. The start is stationary only if the fitted weights are equal, and the second phase discards no burn-in.

## Guarantees

| | |
| :--- | :--- |
| In theory | The chain on $(i, z)$ is reversible for the fitted mixture $\sum_i w_i N(\mu_i, \sigma^2 I)$. It is exact for $p$ only when $p$ equals that mixture. |
| Where it can break | After the first phase the target is never evaluated, and no step corrects against $p$. A mode the gradient ascent misses is never visited. Unequal or anisotropic mode shapes, unequal weights that $p(\mu_i)$ does not reflect, or overlap between modes all bias the draws silently. The `T2` label does not hold for this code on a general target. |
| What the harness checks | At most 50,000 calls per target. No NaNs. SWD $\le 5.0$ and mean error per $\sqrt d$ $\le 5.0$ against 1024 exact draws. Wall time $\le 10$ s. Detailed balance is not checked. Mode switching and TVD enter only the score. |
| Measured | Held-in (4 modes, 6 D): switch rate 0.984, mode-weight TVD 0.004. Held-out (8 modes, 10 D): switch rate 0.946, TVD 0.006. The scores imply SWD of about 0.06 held-in and 0.05 held-out. Wall time 3.62 s. |

## Good to know

- The targets have equal weights and a common isotropic $\sigma = 0.4$, which is exactly the model the code fits. That is why the draws match the reference so closely.
- The switch rate is near 1 by construction: a jump to another leaf is proposed at every step and almost always accepted. In the 8-mode target sibling modes are 1.0 apart ($2.5\sigma$), so some draws are nearest to a sibling of their own leaf, and the measured rate drops to 0.946.
- The 8 chains start spread evenly over the leaves. That alone keeps the mode-weight TVD small.
- The mode search costs $120 \times 105 = 12{,}600$ gradient calls, the bulk of the budget. It needs $\nabla \log p$ there and only there. The HMC steps use the analytic gradient of the standard normal.
- "p-adic" and "Bruhat-Tits" appear only in names and comments. The code uses the subdominant ultrametric to set jump probabilities and nothing else. It gives no $\log Z$.

## Files

- `padic_sampler.py`: the mode search, the fitted model and the tree-jump chain. This is the file the research loop edits.
- `harness.py`: the tree-structured mixtures, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
