# 163 — rnc: Radon–Nikodym Measure Compiler

A prototype of the "Shifts A + B + C" proposal that replaces the four-stage wbpce pipeline
(project 162). Every operator acts on one weighted ensemble `(Phi, log w, log Z, aux)` and
emits an exact `Delta log w`.

| file | role |
|---|---|
| `fiber.py` | **Shift A.** Hessian-graph hub peeling finds a global core phi and conditionally independent latent blocks. Implicit Laplace pullback uses colored block Hessians (s_max HVPs, not d_lat) and a one-step implicit-function gradient. `lift` draws z \| phi by per-block SIR and returns the block-factorised debiasing weight; one gradient call per path node serves all blocks. |
| `transport.py` | **Shift B.** Liouville least squares (diag + rank-r affine + IMQ kernels at pivoted-Cholesky landmarks), the Sylvester `(r+P)x(r+P)` log-det, and a certified global diffeomorphism (contraction ≤ 0.8). Also the Fisher-SPD geometric-mean metric `M = Sigma_x^-1 # Sigma_s` and per-basin reaction constants. |
| `mams.py` | **Shift C.** Lockstep isokinetic dynamics with the minimal-norm integrator: MAMS (exact, `Delta log w = 0`) and the LAPS unadjusted warm-up with EEVPD step control. |
| `reference.py` | Defensive-mixture reference pi_0 = broad Gaussian + Laplace components at scouted modes (added after the first benchmark; see findings). |
| `rnc.py` | Driver: `run_rnc(log_prob, theta_init, key, RNCConfig()) -> RNCResult`. |
| `targets_rnc.py` | The five 162 targets plus `poisson_hier_40` (non-conjugate, centred) and `mixture_unbalanced_20d` (3 % narrow mode whose peak is e^10 above the main one). |
| `bench.py`, `report.py` | Benchmark against exact gold draws; Markdown table. |
| `cascade_baseline/` | Copy of the 162 Cascade v0.5.3 driver, extended with `poisson_hier`. |

Verified pieces: the Shift-A marginal equals the exact Eight Schools and funnel marginals to
machine precision, and its gradient matches finite differences. The Sylvester log-det and
the Liouville features match autodiff to 1e-15. MAMS acceptance → 1 as eps → 0 and recovers
Gaussian variances.

## Results (median of 3 seeds; `results/table.md`)

SWD ratio = SWD(method, gold) / SWD(gold, gold) at the same n; ~1 means indistinguishable
from exact draws. Evals are gradient equivalents (an HVP counts 2, reverse mode through
Hessians counts 3x).

| target | method | evals | SWD ratio | max z(mean) | mode TVD | log Z err |
|---|---|---:|---:|---:|---:|---:|
| eight_schools | cascade | 91,946 | 1.12 | 0.068 | | |
| | rnc | 227,128 | **1.00** | 0.041 | | 0.054 |
| | rnc, no fiber | 39,264 | 3.10 | 0.217 | | 0.693 |
| funnel_10d | cascade | 52,468 | 1.00 | 0.055 | | |
| | rnc | 173,560 | 0.98 | 0.035 | | 0.004 |
| | rnc, no fiber | 87,904 | 1.62 | 0.426 | | 1.808 |
| poisson_hier_40 | cascade | 47,543 | 1.05 | 0.069 | | |
| | rnc | 847,736 | 1.09 | 0.066 | | 0.039 |
| | rnc, no fiber | 73,568 | 3.62 | 0.434 | | 5.670 |
| rotated_banana_100d | cascade | 88,311 | 2.11 | 0.174 | | |
| | rnc | 33,760 | 1.63 | 0.111 | | 2.860 |
| | rnc, no transport | 28,640 | **1.54** | 0.094 | | 0.476 |
| banana_2d | cascade | 56,579 | **2.21** | 0.094 | | |
| | rnc | 21,856 | 2.82 | 0.142 | | 0.120 |
| mixture_3mode_10d | cascade | 63,648 | **1.05** | 0.062 | 0.018 | |
| | rnc | 19,040 | 4.14 | 0.093 | 0.047 | 0.042 |
| | rnc, no transport | 19,040 | 2.79 | 0.052 | 0.028 | 0.008 |
| mixture_unbalanced_20d | cascade | 32,803 | 2.18 | 0.152 | 0.030 (mode missed) | |
| | rnc | 19,200 | 2.95 | 0.151 | 0.030 (mode missed) | 0.032 |

## Findings

1. **Shift A is the real gain.** Without it, the dense path fails on all three hierarchical
   targets (SWD ratio 1.6–3.6, log Z off by 0.7–5.7). With it, the 10–42-D problems become
   1–2-D, and the Poisson Laplace + block-SIR debias matches gold within the noise floor. It
   is not cheaper than Cascade, though: each reduced evaluation costs 18–36 gradient
   equivalents (third-order AD through the log-det), so rnc uses 3–18x Cascade's evaluations
   for equal accuracy. The win needs a target where Cascade fails structurally, such as a
   larger non-conjugate hierarchy or GP latents.
2. **Shift B (Sylvester Stein–Poisson transport) did not help on any target.** The algebra
   is exact, but at finite K:
   - The tempered path changes relative mode masses. A mass-conserving field that zeroes
     the Liouville residual must therefore push particles across voids; here 20–67 % of
     minority-mode particles left their basin per step. Per-basin reaction constants
     (Feynman–Kac split) are the right correction but need reliable basin detection.
   - The global Lipschitz certificate shrinks the kernel part to gamma ≈ 0.1–0.3, so the
     field is close to affine, and a global affine field cannot contract modes by
     different amounts.
   - On the 100-D banana, log Z error grows from 0.48 to 2.86 with transport (adaptive-map
     bias).
   With the scouted reference it stops doing harm on the mixture but still costs accuracy.
   The claim that "Sylvester steps lock in multimodal weights" does not hold empirically.
3. **Shift C works.** Fisher geometric-mean preconditioning plus lockstep MAMS gives the
   best 100-D banana result (SWD ratio 1.54 vs Cascade 2.11 at a third of the evaluations).
   LAPS never triggered: the swarm always reached beta = 1 with ESS above 10 %.
4. **The scout is valuable, against crack 2.** Geometric tempering from a broad Gaussian
   kills narrow modes, since relative mass ~ s^{d(1-beta)}. Seeding pi_0 with Laplace
   components at scouted modes keeps them alive with exact weights. All 3 mixture modes
   were then recovered (TVD 0.028 without transport).
5. **Open failure:** `mixture_unbalanced_20d`. The narrow mode's basin of attraction is a
   radius-4.6 ball that neither random scout starts nor Cascade reach. Both put 100 % of
   draws in the major mode.

Recommended configuration from this evidence: `RNCConfig(transport=False)`, i.e. Shift A +
scouted reference + tempering + Shift C.

    uv run python projects/163_rnc/bench.py --methods rnc,rnc_notransport,rnc_nofiber --out projects/163_rnc/results/bench_rnc.json
    uv run python projects/163_rnc/bench.py --methods cascade --out projects/163_rnc/results/bench_cascade.json
    uv run python projects/163_rnc/report.py
