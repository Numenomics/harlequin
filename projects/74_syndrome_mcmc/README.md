# 74 · Syndrome-decoded combinatorial jumps

Exact discrete MCMC on binary vectors in $\{0, 1\}^D$ combining GF(2) parity-check codeword jumps with multi-bit locally-balanced DMALA. Every transition queries the counted target oracle strictly on binary inputs.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Score 0.2509 held-in / 0.0521 held-out (baseline -0.0208 / -0.4930) |
| Score | Minimum split-ESS per target evaluation plus 0.2 times mean Hamming jump minus 2.0 times TVD. Higher is better |

## The idea

Strongly coupled binary models have parity constraints where single-bit flips cross deep energy barriers. If a parity-check matrix $H \in \mathbb{F}_2^{K \times D}$ captures the dominant spin couplings, any codeword $c \in \ker_{\mathbb{F}_2}(H)$ satisfies $H(x \oplus c) = Hx \pmod 2$. XORing by $c$ flips multiple correlated spins at once while preserving those parity checks.

`sample_syndrome_mcmc` in `syndrome_mcmc.py` runs in two phases on 16 parallel chains:

1. Binary warm-up and parity discovery. Chains run 120 steps of multi-bit locally-balanced DMALA (`_dmala_step`), tuning the step penalty `tau` during the first 90 steps toward 0.55 acceptance and freezing it afterward. From the warm-up binary states, `_discover_codebook` selects disjoint high-correlation spin pairs as rows of $H \in \mathbb{F}_2^{K \times D}$ and runs exact GF(2) Gauss-Jordan elimination in `_gf2_nullspace` to obtain a basis for $\ker_{\mathbb{F}_2}(H)$.
2. Frozen-kernel sampling. For 2950 recorded steps per chain, each transition applies a fixed random-scan mixture: 65% locally-balanced syndrome codeword jumps (`_codeword_jump_step`) and 35% multi-bit DMALA (`_dmala_step`). Both kernels reuse the cached `(log_prob, grad)` of the current state and make one `target.value_and_grad` call per chain per step.

## Tricks

- `_discover_codebook` builds a fixed codeword set $\mathcal{C}$ from the $\ker_{\mathbb{F}_2}(H)$ basis vectors, their pairwise XORs, and the global spin flip $\mathbf{1}$, keeping all multi-bit codewords of weight $\ge 2$ (and working identically on odd or even dimension $D$).
- `_codeword_jump_step` scores each codeword $c \in \mathcal{C}$ with the first-order locally-balanced logit $0.5 \sum_{i: c_i = 1} (1 - 2 x_i) g_i(x) - 0.10 \sum_i c_i$, draws $c$ from the resulting softmax, proposes $y = x \oplus c$, and applies the exact forward/reverse Metropolis-Hastings ratio against `target.value_and_grad(y)`.
- `_dmala_step` flips each bit independently with probability $\sigma(0.5 (1 - 2 x_i) g_i(x) - \tau)$ and Metropolis-corrects with exact forward and reverse flip log probabilities, guaranteeing irreducibility across all $2^D$ states.
- `tau` and `codebook` are frozen before the first recorded sample, so the production chain is time-homogeneous.

## Guarantees

| | |
| :--- | :--- |
| In theory | Both `_codeword_jump_step` and `_dmala_step` satisfy exact discrete Metropolis-Hastings detailed balance against the true target `log_prob`. Their 65/35 frozen mixture is irreducible and leaves arbitrary binary targets invariant (`T2`), including non-quadratic higher-order parity models. |
| Where it can break | Parity checks are discovered only from pairwise spin correlations during warm-up. A target with pure higher-order parity constraints and zero pairwise correlations would get a weaker codebook and rely more heavily on DMALA. |
| What the harness checks | Strictly binary `{0, 1}` oracle queries and output states, at least 0.5 oracle calls per recorded draw, at most 50,000 target calls, no NaNs, empirical TVD $\le 0.40$ against exact $2^D$ enumeration, and wall time $\le 10$ s. |
| Measured | Held-in TVD is 0.038 with mean Hamming jump 1.44 (baseline TVD 0.103, jump 0.78). Held-out TVD is 0.113 with mean Hamming jump 1.24 (baseline TVD 0.338, jump 0.84). Wall time is 2.39 s. |

## Good to know

- The sampler uses first-order gradients via `target.value_and_grad` on binary `{0, 1}` states (about 49,136 calls per target out of 50,000 allowed).
- `harness.py` tests `ising_parity_10d` (held-in) and `ising_parity_12d` (held-out), each combining a random dense Ising coupling $J$, external field $h$, pairwise parity terms $0.6 (s_0 s_1 + s_2 s_3)$, and a 4-spin higher-order parity term $0.5 s_0 s_1 s_2 s_3$.
- Earlier `results.tsv` rows from the quadratic-only harness and the non-binary surrogate-bypass solver are marked `discard`.
- This is an MCMC sampler and returns no $\log Z$ estimate.

## Files

- `syndrome_mcmc.py`: GF(2) parity discovery, locally-balanced codeword jumps, and DMALA sampler.
- `harness.py`: 4-spin parity Ising targets, binary oracle validation, exact $2^D$ TVD gate, and scoring.
- `program.md`: the research brief.
- `results.tsv`: recorded runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
