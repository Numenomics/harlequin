# 29 · Multi-fidelity telescoping MCMC

A three-level Multilevel Delayed-Acceptance (MLDA) MCMC sampler for inverse problems with coarse, medium, and fine solvers at costs 1, 10, and 100 that screens cheap proposals on lower levels before paying for fine evaluations.

| | |
| :--- | :--- |
| Output | Weighted particles (`weighted_particles`) |
| Exactness tier | `T0`, finite-sample unbiased (verified via unbiasedness gate; MCMC chain approaches stationarity after burn-in) |
| Status | PoC. Score 5.652 held-in / 3.171 held-out, baseline 0.677 / $-0.140$ |
| Score | Fine-level ESS per 1000 coarse-equivalent cost units, minus $0.5 \times$ SWD, higher is better |

## The idea

The target exposes the same inverse problem at three grid resolutions (6, 14, and 32 grid points) with evaluation costs 1, 10, and 100 and a hard budget of 10,000 coarse-equivalent units. Single-level fine MALA can afford only about 90 evaluations, which yields few effective samples when steps are correlated.

`run_multifidelity_mcmc` in `multifidelity.py` runs exact three-level delayed-acceptance MCMC. First, `_coarse_warmup` runs 240 adaptive MALA steps and 80 whitened tuning steps on level 0 (cost 1 each) to estimate a Cholesky preconditioner $L_0$ and whitened step size $\epsilon_w$, which are then frozen. Next, each outer MLDA step starts from the current state $x$ and runs $m_0 = 6$ preconditioned MALA steps (`_precond_mala_step`) on level 0 to build a $\pi_0$-reversible proposal $x'$. Level 1 screens $x'$ with exact delayed-acceptance probability $\min(1, \exp[(\log \pi_1(x') - \log \pi_0(x')) - (\log \pi_1(x) - \log \pi_0(x))])$. Only level-1 survivors are evaluated on level 2 and accepted with probability $\min(1, \exp[(\log \pi_2(x') - \log \pi_1(x')) - (\log \pi_2(x) - \log \pi_1(x))])$. Rejected states repeat $x$ in the chain.

## Tricks

- Freezing the coarse preconditioner $L_0$ and step size $\epsilon_w$ after `_coarse_warmup` keeps every level-0 sub-chain strictly $\pi_0$-reversible, so the two-stage delayed-acceptance ratio has exact detailed balance for $\pi_2$.
- Running $m_0 = 6$ whitened MALA steps on level 0 costs only 6 units per outer step and produces nearly independent proposals before spending 10 units on level 1 and 100 units on level 2.
- If the level-0 sub-chain does not move or level 1 rejects the proposal, level 2 is skipped completely at zero fine cost and the current state is recorded.
- Four outer MLDA burn-in steps start from a coarse stationary draw, erasing the discrepancy between $\pi_0$ and $\pi_2$ before collecting uniform-weight samples.

## Guarantees

| | |
| :--- | :--- |
| In theory | Because the level-0 sub-chain is $\pi_0$-reversible and the level-1 screen is $\pi_1$-reversible, the outer kernel satisfies exact detailed balance for the fine posterior $\pi_2$ on any smooth Gaussian or non-Gaussian target. |
| Where it can break | If the coarse model $\pi_0$ misses modes or has much narrower tails than $\pi_2$, level-1 or level-2 acceptance drops and mixing slows. Because the chain uses a fixed 4-step burn-in rather than exact coupling, small finite-time initialization bias can remain if $\pi_0$ is far from $\pi_2$. |
| What the harness checks | Finite, normalized weights. Weighted mean within 3.5 standard errors of the exact fine posterior mean across 8 replicates on every coordinate. Mean SWD $\le 1.0$ against 1024 fine reference draws. Total cost $\le 10{,}000$ units and wall time $\le 10$ s on two linear-Gaussian (`poisson_2d_inv`, `diffusion_4d_inv`) and two non-Gaussian Student-t/nonlinear (`student_t_2d_inv`, `nonlinear_3d_inv`) targets. |
| Measured | ESS per 1000 cost units 5.72 held-in and 3.26 held-out (baseline 0.79 and 0.21). SWD 0.126 held-in and 0.183 held-out (baseline 0.218 and 0.691). |

## Good to know

- The updated `harness.py` includes non-Gaussian Student-t and nonlinear forward-operator targets (`student_t_2d_inv` and `nonlinear_3d_inv`), checks all coordinates for unbiasedness across 8 replicates, and enforces an SWD gate of 1.0.
- The sampler uses gradients only on level 0 (`log_prob_and_grad`) and log-density evaluations on levels 1 and 2 (`log_prob`). It does not return a normalizing constant $\log Z$.
- This is a local-to-moderate-dimension MCMC method that relies on level 0 being a reasonable coarse approximation of level 2.

## Files

- `multifidelity.py`: the 3-level MLDA sampler (`run_multifidelity_mcmc`, `_coarse_warmup`, `_precond_mala_step`). This is the file the research loop edits.
- `harness.py`: the four 3-level PDE targets (linear-Gaussian and non-Gaussian), cost meter, gates, and score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
