# 72 · LLL-lattice-reduced fundamental-domain samplers

Preconditioned Hamiltonian Monte Carlo (HMC) in the coordinates of an LLL-reduced lattice basis, mixed with Metropolis jumps by single lattice vectors, on a posterior whose modes sit on a skewed lattice.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 132.5 held-in / 139.3 held-out, baseline 6.5 / 0.61 |
| Score | Minimum split-ESS of the wrapped observables per 1,000 target calls minus 0.5 times their SWD. Higher is better |

## The idea

The target is $\log p(x) = -\sum_i \sin^2(\pi u_i) / 2\sigma^2 - \lVert u \rVert^2 / 2 r^2$ with $u = B^{-1}(x - s)$, $\sigma = 0.65$, and $r = 3$. Its modes sit near the lattice points $x = Bk + s$ for integer $k$, inside a broad Gaussian envelope. $B$ is the identity with 1.2 on the superdiagonal, so the lattice cells are skewed in $x$.

`sample_lll_lattice` in `lll_sampler.py` reads the public lattice basis `target.B` (falling back to the identity if absent) and runs `_lll_reduce_rows` (Lenstra-Lenstra-Lovasz reduction with $\delta = 0.75$) on its columns. That produces $B_{\text{red}} = B U$ with integer unimodular $U$ ($\det U = \pm 1$), spanning the same lattice with nearly orthogonal basis vectors. Next, `_find_lattice_mode` runs up to 16 steps of Barzilai-Borwein gradient ascent from the origin in LLL-reduced coordinates using `target.value_and_grad` to locate a local lattice mode `shift` without reading private target attributes.

The sampler then works in reduced coordinates $z$ defined by $x = \text{shift} + B_{\text{red}} z$. Because $|\det B_{\text{red}}|$ is constant, the target density in $z$ needs no Jacobian correction. A central-difference Hessian of $-\log p$ at $z = 0$ (averaged 50/50 with the identity and floored at eigenvalue $10^{-3}$) sets a frozen mass matrix. Each of 4 chains runs 32 unrecorded burn-in steps and 400 recorded steps. Each step applies one 3-leapfrog HMC update (`eps=0.5`) followed with probability 0.5 by a symmetric discrete lattice jump $z \to z \pm e_i$, accepted with the Metropolis ratio.

## Tricks

- `_lll_reduce_rows` tracks the integer transform $U$ in Python ints and checks $|\det U| = 1$, keeping the original basis if the check fails.
- `_find_lattice_mode` runs gradient ascent in LLL-reduced coordinates with a norm-clamped initial step so it locates a lattice mode in at most 17 gradient calls without touching `target._shift`.
- A jump $z \to z \pm e_i$ translates $x$ by a reduced lattice vector $B_{\text{red}} e_i$. It leaves the periodic factor unchanged, so acceptance depends only on the envelope ratio. The proposal is symmetric and costs one `target.log_prob` call.
- Carrying the gradient between HMC steps keeps each HMC step at 3 `value_and_grad` calls, plus 1 extra call after an accepted lattice jump.

## Guarantees

| | |
| :--- | :--- |
| In theory | Preconditioned HMC with a frozen mass matrix and step size, and symmetric Metropolis lattice jumps, each leave $p(x)$ invariant. Their mixture is `T2` asymptotically exact, and the jumps move chains between lattice cells without crossing energy barriers. |
| Where it can break | The sampler relies on the public lattice basis `target.B` when available. Without a known basis it falls back to the identity matrix, where unit steps in $x$ are not lattice vectors and the preconditioning no longer removes the shear. The chain stays valid, but efficiency drops. |
| What the harness checks | At most 50,000 calls per target, zero NaNs, SWD at most 3.0 and mean error per $\sqrt{2d}$ at most 3.0 on the wrapped observables $(\cos 2\pi u, \sin 2\pi u)$ against 1,024 reference draws, and wall time at most 10.0 s. |
| Measured | Held-in (6 D): score 132.534, wrapped ESS per 1,000 calls 132.553, wrapped SWD 0.0375. Held-out (10 D): score 139.297, wrapped ESS per 1,000 calls 139.322, wrapped SWD 0.0501. Wall time 0.93 s. |

## Good to know

- Requires first-order derivatives (`target.value_and_grad`) and `target.log_prob`. It does not estimate $\log Z$.
- The wrapped observables take the same value at every lattice point. A lattice jump leaves them unchanged, so the jumps do not directly increase the measured wrapped ESS or lower wrapped SWD; they mix the unwrapped envelope distribution while preconditioned HMC drives the wrapped score.
- The harness does not score unwrapped envelope mixing, so a chain that stays in one cell can still score well on wrapped observables.
- The mean-error gate at 3.0 cannot fail because every wrapped coordinate lies in $[-1, 1]$, bounding the error per $\sqrt{2d}$ by 2.0.

## Files

- `lll_sampler.py`: LLL reduction (`_lll_reduce_rows`), mode finding (`_find_lattice_mode`), frozen preconditioned HMC, and symmetric lattice jumps (`sample_lll_lattice`).
- `harness.py`: skewed lattice targets, wrapped observables, budget metering, gates, and scoring.
- `program.md`: research brief and metric definition.
- `results.tsv`: recorded benchmark runs.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
