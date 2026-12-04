# 56 · Wasserstein-Fisher-Rao birth-death flows

64 SVGD particles with a birth-death step: every 10 steps the 4 particles with the most excess KDE density are moved onto the 4 with the largest deficit.

| | |
| :--- | :--- |
| Output | Correlated draws (`mcmc_stream`), here a final set of 64 particles |
| Exactness tier | `T3`, tunable bias |
| Status | PoC. Score $-0.742$ held-in / $-2.66$ held-out, baseline $-0.871$ / $-2.79$ |
| Score | $-(\overline{\text{SWD}} + \overline{\text{aux}})$, where aux is the mode-weight TVD on mixtures and the mean relative variance error otherwise. Higher is better. |

## The idea

Stein variational gradient descent (SVGD) is a Wasserstein gradient flow of the KL divergence in a kernel geometry. Particles move, but mass cannot jump. A particle cloud that lands with the wrong share of particles in each mode fixes the shares only by slow transport across low-density gaps. The Wasserstein-Fisher-Rao (WFR) flow adds a Fisher-Rao term that kills mass where $\log p - \log q$ is low and creates it where it is high, so mode weights can change without transport.

`run_particle_flow` in `wfr_flow.py` starts 64 particles from $\mathcal{N}(0, 2.5^2 I)$ and runs 500 SVGD steps with an RBF kernel (median heuristic bandwidth $h$) and Adam (learning rate 0.08). Every 10th step, from step 30 to step 470, it computes the fitness $\log p(x_i) - \log q_{\text{KDE}}(x_i)$ and replaces the 4 particles with the lowest fitness by jittered copies of the 4 with the highest.

## Tricks

- The KDE uses bandwidth $\sqrt{h/2}$ and leaves each particle out of its own density estimate. Without the leave-out, an isolated particle would see its own kernel and look over-represented.
- Teleported particles get fresh Adam moments. Their old momentum belongs to a different place.
- Birth-death runs only from step 30 to step 470. The first steps let SVGD sort out the initial cloud. The last steps let new copies spread before the run ends.
- Gradients are clipped elementwise to $[-50, 50]$, which keeps the wide $\mathcal{N}(0, 2.5^2)$ start stable.

## Guarantees

| | |
| :--- | :--- |
| In theory | The continuous WFR gradient flow of KL converges to $p$, and its Fisher-Rao part moves mass between modes without crossing the barrier between them. 64 particles, a fixed step count and a KDE estimate of $q$ only approximate that flow. |
| Where it can break | The birth-death step is greedy and deterministic: always 4 out, 4 in. It does not sample from the Fisher-Rao rates, so it can overshoot. It can only clone modes that already hold particles. With 64 particles in 20 dimensions the KDE is very coarse. |
| What the harness checks | Output shape $(64, d)$, finite draws with $\lvert x \rvert \le 10^6$, at least two mixture modes occupied on the GMM targets, at most $64 \times 500 + 64$ gradient calls per target, wall time $\le 20$ s. SWD is scored but not gated. |
| Measured | Held-in: unstandardized SWD 0.49, aux 0.25. Held-out: SWD 2.14, aux 0.53. Baseline SVGD: 0.60 / 0.27 held-in, 2.21 / 0.57 held-out. |

## Good to know

- The held-out SWD of 2.14 is above the 2.0 used in `T2` gates elsewhere in the repo. Here it is not gated. The gain over plain SVGD is small on both splits.
- The output is 64 final particles from one run. They are neither a Markov chain nor weighted, and the score has no ESS or mixing term.
- The method needs $\nabla \log p$. It gives no $\log Z$ estimate.
- The 20-dimensional 8-mode mixture leaves an average of 8 particles per mode, so the mode-weight TVD is noisy.

## Files

- `wfr_flow.py`: the SVGD plus birth-death flow. This is the file the research loop edits.
- `harness.py`: the budgeted run, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
