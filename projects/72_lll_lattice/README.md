# 72 · LLL-lattice-reduced fundamental-domain samplers

Preconditioned Hamiltonian Monte Carlo (HMC) in the coordinates of an LLL-reduced lattice basis, mixed with Metropolis jumps by single lattice vectors, on a posterior whose modes sit on a skewed lattice.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 145 held-in / 135 held-out, baseline 6.5 / 0.61 |
| Score | Minimum split-ESS of the wrapped observables per 1000 target calls minus 0.5 times their SWD. Higher is better |

## The idea

The target is $\log p(x) = -\sum_i \sin^2(\pi u_i) / 2\sigma^2 - \lVert u \rVert^2 / 2 r^2$ with $u = B^{-1}(x - s)$, $\sigma = 0.65$ and $r = 3$. Its modes sit near the lattice points $x = Bk + s$ for integer $k$, inside a broad Gaussian envelope. $B$ is the identity with 1.2 on the superdiagonal, so the lattice cells are skewed in $x$.

`sample_lll_lattice` in `lll_sampler.py` runs the Lenstra-Lenstra-Lovász (LLL) reduction with $\delta = 0.75$ on $B$. This gives $B_{\text{red}} = BU$ with $U$ unimodular: the same lattice with a nearly orthogonal basis. The sampler works in $z$ with $x = s + B_{\text{red}} z$, so lattice points are the integer $z$. Each step is one HMC step (3 leapfrog steps, step size 0.5, frozen mass matrix). With probability 0.5 a jump $z \to z \pm e_i$ follows, accepted with the Metropolis ratio.

The code does not discover the lattice. It reads `target.B` and `target._shift` from the harness's target object. The docstring says the basis can also be recovered from Hessian or covariance structure. That branch does not exist: without the attributes the code uses the identity basis and a zero shift. A 16-step random-walk burn-in labeled "lattice identification" runs, and its draws are passed to a function that ignores them.

## Tricks

- LLL tracks the unimodular transform $U$ in exact integers and checks $\det U = \pm 1$. If the check fails it keeps the original basis.
- A jump by a reduced basis vector is a lattice translation. It leaves the periodic factor unchanged, so the acceptance depends only on the envelope ratio. The proposal is symmetric, so the plain Metropolis ratio applies. A jump costs one `log_prob` call.
- The mass matrix is a central-difference Hessian of $-\log p$ at $z = 0$, the mode of the central cell, averaged 50/50 with the identity and floored at eigenvalue $10^{-3}$. It costs $2d$ gradient calls and stays frozen, so the HMC step stays exact.
- The gradient at the current state is carried between HMC steps. A step costs 3 gradient calls, plus one more after an accepted jump.
- Each chain runs 32 unrecorded HMC-plus-jump steps before the 400 recorded ones.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a fixed mass and step size and the symmetric Metropolis jumps each leave the target invariant. Their mixture is exact in the limit of long run time, and the jumps let chains change cells without crossing the barriers. |
| Where it can break | The method needs the exact lattice basis and shift. Without them it falls back to the identity basis and zero shift. Most unit jumps in $x$ are then not lattice vectors for this target and would often be rejected, and the Hessian is taken at $x = 0$ instead of a mode. The chain stays valid but loses the lattice structure. |
| What the harness checks | At most 50,000 calls per target. No NaNs. On the wrapped observables $(\cos 2\pi u, \sin 2\pi u)$, SWD $\le 3.0$ and mean error per $\sqrt{2d}$ $\le 3.0$ against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | Wrapped SWD 0.040 held-in (6 D) and 0.048 held-out (10 D). Wrapped ESS per 1000 calls 145 and 135. Wall time 0.84 s. |

## Good to know

- The wrapped observables take the same value at every lattice point. A lattice jump leaves all of them unchanged, so the jumps add nothing directly to the measured ESS or SWD, and their calls lower the score. The gain over the baseline comes from preconditioned HMC inside a cell. The docstring's claim that the jumps make the wrapped observables mix across modes does not hold for these observables.
- Nothing measures the weights of the cells, which the envelope sets. A chain that never leaves its cell can score well.
- The mean-error gate cannot fail: every wrapped coordinate lies in $[-1, 1]$, so the error per $\sqrt{2d}$ is at most 2. The SWD gate at 3.0 is very loose on the same scale.
- The reference draws each $u_i$ on its own from a 4000-point grid over $[-8, 8]$. That is exact up to the grid because the target factorizes in $u$.
- It needs gradients. There is one target per split. It gives no $\log Z$.

## Files

- `lll_sampler.py`: the LLL reduction, the preconditioned HMC and the lattice jumps. This is the file the research loop edits.
- `harness.py`: the lattice targets, the wrapped observables, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
