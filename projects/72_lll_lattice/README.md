# 72 · LLL-lattice-reduced fundamental-domain samplers

Sampling a posterior whose modes sit on a skewed lattice. The project is named after LLL lattice-basis reduction, but the code so far is only the baseline: plain Euclidean Hamiltonian Monte Carlo (HMC) in the original coordinates.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | Baseline only. Score 6.5 held-in / 0.61 held-out |
| Score | Minimum split-ESS of the wrapped observables per 1000 target calls minus 0.5 times their SWD. Higher is better |

## The idea

The target is $\log p(x) = -\sum_i \sin^2(\pi u_i) / 2\sigma^2 - \lVert u \rVert^2 / 2 r^2$ with $u = B^{-1}(x - s)$, $\sigma = 0.65$ and $r = 3$. Its modes sit near the lattice points $x = Bk + s$ for integer $k$, inside a broad Gaussian envelope. $B$ is the identity with 1.2 on the superdiagonal, so the lattice is sheared and its cells are skewed in $x$. The LLL algorithm finds a short, nearly orthogonal basis for the same lattice. With it, a sampler could jump between modes by exact lattice vectors $x' = x + Bk$, or move on the torus of one fundamental cell. `program.md` lists LLL preconditioning, lattice-vector mode jumps and toroidal HMC. None of them is built.

`sample_lll_lattice` in `lll_sampler.py` runs 4 chains of 400 HMC steps from $N(0, 0.8^2 I)$ with unit mass, step size 0.12 and 4 leapfrog steps.

## Tricks

- Nothing beyond textbook HMC is built. There is no warmup, no step-size adaptation and no mass matrix, and every draw is kept.

## Guarantees

| | |
| :--- | :--- |
| In theory | HMC with a Metropolis correction leaves the target invariant. It is exact in the limit of long run time. |
| Where it can break | Each lattice cell is a separate mode. Local HMC moves between cells only by crossing a barrier of height $1/2\sigma^2 \approx 1.2$ nats per coordinate, so chains change cells only now and then. With 400 draws per chain the weights over cells are poorly estimated. |
| What the harness checks | At most 50,000 calls per target. No NaNs. On the wrapped observables, SWD $\le 3.0$ and mean error per $\sqrt{2d}$ $\le 3.0$ against 1024 reference draws. Wall time $\le 10$ s. |
| Measured | ESS of the wrapped observables per 1000 calls is 6.56 held-in (6 D) and 0.75 held-out (10 D). Wrapped SWD is 0.097 held-in and 0.273 held-out. Wall time 0.66 s. |

## Good to know

- All metrics use the wrapped observables $(\cos 2\pi u, \sin 2\pi u)$. These take the same value at every lattice point, so they cannot tell one cell from another. A chain that never leaves its starting cell can score well. The envelope that sets the weight of each cell is never tested.
- The reference draws each $u_i$ on its own from a 4000-point grid over $[-8, 8]$, which is exact up to that discretization because the target factorizes in $u$.
- It needs gradients. A run uses about 8,000 of the 50,000 allowed calls.
- There is one target per split: `skewed_lattice_6d` held-in and `skewed_lattice_10d` held-out.
- It gives no $\log Z$.

## Files

- `lll_sampler.py`: the HMC baseline. This is the file the research loop edits.
- `harness.py`: the lattice targets, the wrapped observables, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
