# 171 · Universal Lifted Event-Chain Monte Carlo (ECMC) & Embedded-Cluster Reflection

- **Exactness tier:** `T2` (exact, **rejection-free** $\alpha \equiv 1$ for Lifted ECMC and symmetric Wolff FK cluster flips)
- **Wild DNA gene:** Non-reversible continuous-time factorized Event-Chain PDMP (`arXiv:2610.01659`) with exact velocity-baton lifting + Fortuin–Kasteleyn continuous embedded-cluster hyperplane reflections (Wolff)
- **Implementation:** [`lifted_ecmc_wolff_cluster.py`](lifted_ecmc_wolff_cluster.py), [`test_lifted_ecmc_wolff_cluster.py`](test_lifted_ecmc_wolff_cluster.py)

## Mathematical Derivation

### (a) Factorized Lifted Event-Chain Monte Carlo (ECMC)

Decompose $U(x) = \sum_{M \in \mathcal{M}} U_M(x_M)$. Lift state $x \in \mathbb{R}^d$ with an active coordinate $a \in \{0, \dots, d-1\}$ and unit velocity $v \in \{-1, +1\}$. While $x_a(t) = x_a + v t$ moves ballistically, each factor $M \ni a$ runs an independent Poisson event clock with rate:
$$\lambda_M(t) = \max\!\left(0, \; v \frac{\partial U_M}{\partial x_a}(x(t))\right).$$

First arrival times are simulated **exactly** via closed-form analytical inversion for quadratic unary/pairwise factors, or exact Lewis–Shedler Poisson thinning with mathematically rigorous segment upper bounds $\bar{\lambda}_M$ for Ring, Four Modes, and quartic $\phi^4$ factors. When $M^*$ fires, exact non-reversible global balance holds **rejection-free** under minimum-reflection Suwa–Todo / direct lifting on $\{|g_k|\}_{k \in M^*}$: for translation-invariant bonds $U_{ij}(x_i - x_j)$, the velocity baton transfers deterministically $(a, v) \to (b, v)$ with zero reflection!

### (b) Continuous Embedded-Cluster Hyperplane Reflection (Wolff FK)

Given a reflection involution $R(u) = 2c - u$ (or hyperplane reflection $R(x) = x - 2((x-c)\cdot n)n$) leaving pairwise bonds invariant ($U_{ij}(R(x_i), R(x_j)) = U_{ij}(x_i, x_j)$), grow a cluster $C$ by BFS from a random seed, activating coupled bonds with exact Fortuin–Kasteleyn probability:
$$p_{ij} = 1 - \exp\!\left(-\max\!\big(0, \; U_{ij}(R(x_i), x_j) - U_{ij}(x_i, x_j)\big)\right),$$
and flip all $i \in C$ simultaneously. On boundary bonds $(i \in C, j \notin C)$, the ratio of non-activation probabilities $(1 - p_{ij}(R(x_i), x_j)) / (1 - p_{ij}(x_i, x_j)) = \exp(\Delta U_{ij})$ cancels the Boltzmann ratio $\exp(-\Delta U_{ij})$ identically, yielding **exact acceptance $\alpha \equiv 1$** whenever unary terms are reflection-symmetric (and exact collective MH on asymmetric external fields).

## Atlas Visual Notes

In 2D Atlas views, Lifted ECMC traces crisp Manhattan-axis ballistic rays around the Ring that hand off momentum between $x$ and $y$ without bouncing backward, while embedded hyperplane reflections flash across the Ring and across Four Modes' zero-density chasms with $\alpha \equiv 1$. On 10D coupled chains, Wolff cluster flips invert magnetized multi-site domains in a single rejection-free move.

## Verbatim Measured Results

Run via `/home/m0hawk/sandbox/numenomics/harlequin/.venv/bin/python -m pytest -v harlequin/projects/171_lifted_ecmc_wolff_cluster/`: **4/4 passed**.

| Benchmark / Check | Measured Result | Exact Reference / Target |
|---|---|---|
| Atlas 2D Ring (Lifted ECMC + origin reflection) | `alpha = 1.0`, `2,754` baton handoffs vs `2,037` reflections, `E[r] = 2.533`, `std[r] = 0.301`; `200/200` origin reflections accepted | `E[r] = 2.536`, `std[r] = 0.300` |
| Four Modes (symmetric + Atlas unequal weights) | symmetric: **`2500/2500` (`alpha = 1.0`)** chasm flips, weights within `< 0.04` of `0.25`; Atlas weights within `< 0.045` of `[0.30, 0.25, 0.25, 0.20]` | exact mode weights |
| 10D Coupled Gaussian Chain (ECMC + Wolff) | ECMC `alpha = 1.0`, **`11,408` handoffs vs `2,454` reflections**, max rel std err `0.053`; Wolff `3500/3500` (`alpha = 1.0`) | exact $\Sigma = Q^{-1}$ |
| **10D Coupled $\phi^4$ Double-Well Chain (Wolff + ECMC)** | **`2500/2500` (`acc = 1.000`)**, mean cluster **`4.40/10`**, **`1,429` global basin flips**, `E[m] = 0.038`, `E[|m|] = 0.690` | exact `E[m] = 0.0`, rapid tunneling |
