# Harlequin

Harlequin holds 161 Bayesian inference prototypes in JAX, the browser-based [Inference Atlas](https://atlas.numenomics.com), and the [benchmark archive](https://eval.numenomics.com).

- [Inference Atlas](https://atlas.numenomics.com) compiles the [Numenomics Rust engine](https://github.com/Numenomics/numenomics) ([numenomics.com](https://numenomics.com)) to WebAssembly and runs 26 samplers side by side with NUTS in the browser. See [`atlas/README.md`](atlas/README.md).
- [Benchmark results](https://eval.numenomics.com) displays the frozen `apin` Referee v2 three-lane bake-off (`v05_sota`) alongside earlier Cascade development releases. See [`eval/README.md`](eval/README.md).
- The [prototype catalog](ONTOLOGY.md) organizes 161 executable JAX experiments (`projects/01..161`) across six output representations and six exactness tiers, linked to the [research papers](https://papers.numenomics.com).

## Catalog overview

- Total ideas cataloged: `161 / 161`
- Exactness tiers: `T0`: 7, `T1`: 7, `T2`: 123, `T3`: 9, `T4`: 12, `T5`: 3
- Every project includes an executable `harness.py` checking invariants, evaluation budgets, and synthetic target accuracy.
- [Sixteen ways to spend 256 posterior queries](projects/planar_posterior.md) compares the planar experiments (`146`–`161`) and links to the Fermi Sea sheet in Atlas.

## Prototype checks vs. independent evaluation (`apin`)

The shared harness in `shared/` screens ideas quickly on small synthetic log-densities. Independent benchmarking and public leaderboards live in [`Numenomics/apin`](https://github.com/Numenomics/apin) ([apin.numenomics.com](https://apin.numenomics.com)), which scores submissions under fixed budgets and secret-salted affine transforms across `dev` / `val` / `holdout` Stan bundles, Frontier geometries, and GPU targets (using continuous single-run `open_score` on live boards and paired split-reference Bias-ESS in Referee v2 bake-offs).

## Repository layout

```text
harlequin/
├── atlas/                     # Inference Atlas: Rust/WASM 2D sampler visualizer (atlas.numenomics.com)
├── eval/                      # Static benchmark viewer and archived releases (eval.numenomics.com)
├── shared/                    # Synthetic prototype harness (independent benchmarks live in Numenomics/apin)
│   ├── __init__.py            # Freeze notice, jax_enable_x64=True, shared cache resolution
│   ├── targets.py             # Held-in and held-out synthetic benchmark log-densities
│   ├── metrics.py             # SWD, Energy Distance, RBF MMD, split-ESS, PSIS k_hat, TVD
│   ├── gates.py               # MeteredTarget, CountedTarget, ExecToken, T0-T5 gate helpers
│   └── cache/                 # Pre-computed reference posteriors (gitignored)
├── templates/                 # 6 output-representation harness templates, planar template, and brief template
├── scripts/                   # build_cache.py, update_readme.py
├── projects/                  # 161 Bayesian inference prototypes (01..161)
├── ONTOLOGY.md                # Six output representations, six exactness tiers, and polishing assumptions
└── orchestrator_manifest.json # 161-project primary representation and tier routing table
```

## Ontology summary

Each project has one primary output representation (`templates/`) and one primary exactness tier (`shared/gates.py`). See [`ONTOLOGY.md`](ONTOLOGY.md) for gate definitions and assumptions.

| Dimension | Categories |
| :--- | :--- |
| Output representations | `mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit` |
| Exactness tiers | `T0` Finite-sample unbiased, `T1` Certified containment, `T2` Asymptotically exact, `T3` Tunable stability, `T4` Structural projection, `T5` Frequentist coverage |
| Polishing routes | Upgrade `T3`/`T4` approximations via importance weighting (given support coverage and tail control), Metropolis/SIR kernels, or interval audits. |

## Quickstart

```bash
# Install dependencies
uv sync

# Enable the >200 KB pre-commit blob guard (once per clone)
git config core.hooksPath .githooks

# Build reference cache on CPU (needed for standard targets; planar projects 146..161 need no cache)
uv run python scripts/build_cache.py

# Run a project verification harness
(cd projects/01_auto_bounding_pdmp && uv run python harness.py --no-log)

# Regenerate this catalog README
uv run python scripts/update_readme.py
```

## 161-idea catalog

### Correlated sample streams (59)

Markov chains and particle flows returning correlated posterior draws.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #01 | [Auto-bounding PDMPs](projects/01_auto_bounding_pdmp/README.md) | `T2` | A Bouncy Particle Sampler (BPS) that builds its own Poisson-thinning bounds from local derivative probes, so no one has to derive a rate bound by hand for each model. |
| #02 | [High-D SVGD](projects/02_highd_svgd/README.md) | `T3` | Stein variational gradient descent (SVGD) with 64 particles using a hybrid matrix-valued and eigen-sliced inverse multi-quadric (IMQ) kernel to reduce variance collapse in 10 to 50 dimensions while keeping the exact Stein identity. |
| #03 | [Unadjusted non-reversible integrators](projects/03_unadjusted_integrators/README.md) | `T3` | An unadjusted underdamped Langevin sampler (BAOAB splitting) with a diagonal preconditioner, run on a budget of 2,000 gradient evaluations per target. |
| #05 | [Posterior coordinate rewriter](projects/05_graph_rewriter/README.md) | `T2` | A white-box coordinate rewriter that inspects the JAX computation graph and local Hessian of `log_prob`, detects centered hierarchical funnels, and builds an unbounded $\mathbb{R}^d \to \mathbb{R}^d$ non-centering and Laplace whitening bijection for a fixed, untuned HMC sampler. |
| #07 | [Surrogate delayed-acceptance MCMC](projects/07_surrogate_da_mcmc/README.md) | `T2` | Gradient-free MCMC on a budget of 5,000 log-density calls per target. |
| #09 | [Involutive teleportation kernels](projects/09_involutive_teleport/README.md) | `T2` | An MCMC sampler for separated modes. It finds mode centers by batched gradient ascent, then proposes deterministic reflections that swap two modes, accepted by a Metropolis-Hastings (MH) step, mixed with local HMC. |
| #11 | [Metric discovery for Riemannian HMC](projects/11_od_rmhmc_metric/README.md) | `T2` | NUTS on a learned triangular transport composed with a score-regression dense affine layer, paired with an exact independence Metropolis-Hastings step. |
| #12 | [Multi-flip discrete kernels](projects/12_discrete_multiflip/README.md) | `T2` | Gibbs-with-Gradients (GWG) MCMC on binary vectors that flips one to three bits per step, with an exact Metropolis-Hastings correction for the unordered set of flipped bits. |
| #14 | [Non-Gaussian subposterior fusion](projects/14_subposterior_fusion/README.md) | `T4` | A non-Gaussian product combiner that fits a factorized Azzalini Skew-Normal density to each shard in symmetrically whitened coordinates and samples the product via Laplace importance sampling. |
| #15 | [Parallel-in-time single-chain MCMC](projects/15_parareal_mcmc/README.md) | `T2` | Sliding-window Parareal fixed-point MALA that evaluates blocks of 32 time slices in parallel via `jax.vmap` and reproduces the exact serial MALA trajectory under identical pre-drawn noise. |
| #17 | [Automated cross-dimensional RJMCMC maps](projects/17_cross_dim_rjmcmc/README.md) | `T2` | A reversible-jump sampler over nested regression models with $k \in \{1, 2, 3\}$ coefficients, whose birth and death moves are built from per-model Laplace fits so that model switches are almost always accepted. |
| #20 | [Exact mixed-precision MCMC](projects/20_mixed_precision_mcmc/README.md) | `T2` | HMC whose leapfrog steps use a cheap `bfloat16` gradient and whose accept step uses the exact `float64` log density, so the chain still targets the `float64` posterior. |
| #21 | [Implicit manifold and hard-boundary billiards](projects/21_manifold_billiards/README.md) | `T2` | Constrained HMC on an implicit surface $c(\theta) = 0$ that also has a hard wall $g(\theta) \ge 0$. It uses RATTLE steps with elastic reflections at the wall. |
| #22 | [Graph-structured non-reversible replica exchange](projects/22_replica_graph/README.md) | `T2` | Connected non-reversible parallel tempering between a unimodal Gaussian reference and the target across 12 replicas, combining Deterministic Even/Odd (DEO) adjacent swaps with periodic 2-hop chord edges and an adaptive communication-barrier ladder. |
| #26 | [Dimension-independent function-space samplers](projects/26_function_space/README.md) | `T2` | A preconditioned Crank-Nicolson (pCN) sampler for Gaussian-prior inverse problems that picks its step size from a short probe before running frozen-kernel chains, and on these targets selects prior independence sampling. |
| #27 | [Gauge-fixed / quotient-space sampling](projects/27_gauge_quotient/README.md) | `T2` | An HMC sampler for targets with continuous gauge symmetries that detects gauge directions from the Jacobian of the invariant observable and runs exact Faddeev-Popov quotient-space HMC on both scaling and rotation gauges. |
| #32 | [Speculative draft-and-verify MCMC](projects/32_speculative_mcmc/README.md) | `T2` | A speculative binary lookahead tree Metropolis-Hastings sampler that drafts a full depth-8 decision tree with a cheap preconditioned surrogate MALA kernel, evaluates all $2^8 - 1 = 255$ candidate states per chain in one parallel batch, and traverses the exact serial MH path including repeated states on rejection. |
| #33 | [Thermodynamic hardware-co-designed samplers](projects/33_thermo_hardware/README.md) | `T3` | Dithered underdamped Langevin dynamics driven by a simulated analog gradient chip with 6-bit quantization and 5% per-channel gain and offset mismatch, with online thermostat compensation for readout noise. |
| #34 | [Auto-calibrated Gibbs posteriors](projects/34_gibbs_posteriors/README.md) | `T5` | A generalized-Bayes sampler for misspecified linear regression: a Huber-loss Gibbs posterior whose learning rate $\eta$ is calibrated by 5-fold cross-validation and the Lyddon-Holmes sandwich temperature, sampled with preconditioned MALA. |
| #36 | [Algebraic blow-up samplers](projects/36_algebraic_blowup/README.md) | `T2` | HMC for singular posteriors (bilinear ridges, cusps, degenerate mixtures) run in an $\operatorname{asinh}$ blow-up chart whitened from warmup draws, paired with exact global sign-flip involutions and the exact Jacobian folded into the target. |
| #37 | [Topological wormhole samplers](projects/37_topological_wormholes/README.md) | `T2` | An MCMC sampler for separated multimodal targets that finds the modes by multi-start gradient ascent, then alternates local HMC with Metropolis-Hastings jumps that translate the state from one mode to another. |
| #40 | [Quantum-tunneling ring-polymer samplers](projects/40_ring_polymer/README.md) | `T2` | A tempered $P$-bead ring-polymer HMC sampler that evolves coupled beads in normal-mode spring coordinates and exchanges adjacent beads along the ring while preserving the exact classical marginal on the physical bead. |
| #41 | [Hyperbolic-space geodesic samplers](projects/41_hyperbolic_geodesic/README.md) | `T2` | HMC for hierarchical funnels that learns a coordinate-order-invariant log-scale warp during a two-stage warmup, then samples in the warped chart with the exact Jacobian. |
| #42 | [Fractional Langevin and Levy-flight samplers](projects/42_fractional_levy/README.md) | `T2` | An exact independence Metropolis-Hastings sampler using a pilot-fitted elliptical multivariate Student-$t$ mixture with heavy power-law tails, replacing Gaussian-proposal MALA on heavy-tailed and multimodal targets. |
| #43 | [Causal and DAG-aware interventional proposals](projects/43_dag_interventional/README.md) | `T2` | A DAG-aware MCMC sampler that estimates a sparse moral-graph precision matrix and causal descendant propagator from `target.adj` and metered gradient evaluations during warmup, then composes preconditioned HMC with causal `do`-interventional moves. |
| #44 | [Decentralized particle belief propagation](projects/44_particle_bp/README.md) | `T4` | Damped Gaussian belief propagation plus Gibbs sampling on pairwise Gaussian Markov random fields, with the output draws moment-matched to the BP mean and a Gibbs covariance estimate. |
| #47 | [Meta-learned dimension-agnostic transition kernels](projects/47_meta_kernel/README.md) | `T2` | A single coordinate-equivariant L2HMC kernel with O(1) shared meta-parameters that adapts step size and covariance during warmup, freezes them, and samples across Gaussian and non-Gaussian targets of varying dimensions with exact detailed balance. |
| #56 | [Wasserstein-Fisher-Rao birth-death flows](projects/56_wfr_birth_death/README.md) | `T3` | 64 SVGD particles paired with probabilistic Fisher-Rao birth-death updates driven by the centered log-density discrepancy $\alpha_i = (\log p(x_i) - \log \hat{q}(x_i)) - \bar{\alpha}$, so particle mass teleports between modes and stops moving when $\hat{q} = p$. |
| #58 | [Shadow-Hamiltonian compensated HMC](projects/58_shadow_hmc/README.md) | `T2` | Fourth-order symplectic HMC using the Velocity Extended Forest-Ruth Like (VEFRL) splitting with warmup diagonal mass matrix and step-size adaptation, plus exact Metropolis-Hastings correction on the true Hamiltonian. |
| #59 | [Mirror-descent and Bregman-geometry samplers](projects/59_mirror_bregman/README.md) | `T2` | HMC on positive-orthant and simplex posteriors, run in the dual coordinates of the entropic mirror map: $\log\theta$ on the orthant and a centered softmax on the simplex. |
| #63 | [CMA-ES covariance-adapted MCMC](projects/63_cma_mcmc/README.md) | `T2` | A gradient-free random-walk Metropolis sampler whose proposal covariance and step size are learned during burn-in with the CMA-ES update rules, then frozen for sampling. |
| #68 | [Discrete Ricci-flow posterior flattening](projects/68_ricci_flatten/README.md) | `T2` | A sampler that fits a lower-triangular flattening diffeomorphism to the target and runs Hamiltonian Monte Carlo (HMC) in the flattened coordinates with an exact Jacobian and Metropolis correction. |
| #69 | [Continuous-space Suwa-Todo lifting](projects/69_suwa_todo_cont/README.md) | `T2` | A target-exact, non-reversible continuous MCMC sampler that applies the Suwa-Todo geometric weight allocation to an importance-weighted candidate pool drawn from a frozen Laplace-preconditioned defensive mixture. |
| #70 | [Ultrametric / p-adic tree-space samplers](projects/70_padic_ultrametric/README.md) | `T2` | Mode jumping on hierarchical multimodal targets using a subdominant ultrametric tree. |
| #72 | [LLL-lattice-reduced fundamental-domain samplers](projects/72_lll_lattice/README.md) | `T2` | Preconditioned Hamiltonian Monte Carlo (HMC) in the coordinates of an LLL-reduced lattice basis, mixed with Metropolis jumps by single lattice vectors, on a posterior whose modes sit on a skewed lattice. |
| #73 | [Optical eikonal / Snell's-law ray-tracing samplers](projects/73_eikonal_ray/README.md) | `T2` | Event-driven Hamiltonian ray-tracing MCMC for piecewise-smooth targets whose log density has kinks. |
| #74 | [Syndrome-decoded combinatorial jumps](projects/74_syndrome_mcmc/README.md) | `T2` | Exact discrete MCMC on binary vectors in $\{0, 1\}^D$ combining GF(2) parity-check codeword jumps with multi-bit locally-balanced DMALA. |
| #78 | [Set-valued contractive CFTP](projects/78_zonotope_cftp/README.md) | `T3` | Coupling from the past (CFTP) with a bounding zonotope: push an enclosing zonotope forward from time $-T$ to $0$ through a target-evaluating implicit midpoint Langevin map until its enclosing radius drops below 0.05, then emit the coalesced centers as approximate $\varepsilon$-coalescent draws. |
| #83 | [Compressible Euler-Poisson / SPH fluid samplers](projects/83_sph_euler_flow/README.md) | `T3` | This project transports 128 particles to an ill-conditioned posterior using an anisotropic smoothed particle hydrodynamics (SPH) pressure-gradient flow. |
| #84 | [Krylov-Magnus exponential symplectic HMC](projects/84_krylov_magnus_hmc/README.md) | `T2` | This project implements a matrix-free Krylov-Magnus exponential symplectic HMC sampler that integrates stiff local harmonic modes analytically via a rank-12 Lanczos subspace built from metered Hessian-vector products, while stepping only the nonlinear residual with symmetric Strang kicks. |
| #90 | [Contact-geometry / Nosé-Hoover thermostatted samplers](projects/90_contact_sampler/README.md) | `T2` | A Contact / Nosé-Hoover thermostatted HMC sampler that augments whitened phase space with a thermostat friction variable $\xi$ and includes the exact phase-space volume compression factor in the Metropolis-Hastings acceptance test. |
| #92 | [Lanczos pseudo-marginal MCMC](projects/92_lanczos_pm_mcmc/README.md) | `T2` | Matvec-only correlated pseudo-marginal MCMC for Gaussian-process hyperparameters that replaces exact Cholesky log-likelihoods with Schur-deflated Block-Lanczos CG and a strictly positive, unbiased Gaussian-integral determinant estimator. |
| #93 | [Deterministic chaotic-billiard thermostat samplers](projects/93_chaotic_billiard/README.md) | `T2` | A mass-whitened Hamiltonian Monte Carlo (HMC) sampler that replaces per-step pseudo-random numbers with one seeded Arnold cat-map and scrambled Sobol torus field. |
| #100 | [Conjecture-and-proof MCMC synthesis](projects/100_symbolic_dsl/README.md) | `T2` | An automated synthesizer that conjectures symmetric splitting programs in a measure-preserving DSL, verifies both volume preservation and momentum-flip reversibility, and runs the winning program inside a Metropolis-Hastings loop. |
| #105 | [Spatial tracing-JIT samplers](projects/105_spatial_jit/README.md) | `T2` | An HMC sampler with a giant-step speculative fast path, early-exit geometric guards, reversible deoptimization bailout to a tiny-step safe integrator, and strict forward-backward guard verification for exact Tier-2 detailed balance. |
| #109 | [CROWN-Accelerated Piecewise-Tilted OS* Sampling](projects/109_crown_os_star/README.md) | `T0` | Exact continuous OS* rejection sampling on unbounded $\mathbb{R}^d$ accelerated by backward linear bound propagation (CROWN) over traced `jaxpr` computation graphs. |
| #112 | [Count-Vector Orbit-Mass Estimation under Broken Exchangeability](projects/112_orbit_mass/README.md) | `T2` | Labeled binary configurations $z\in\{0,1\}^N$ split into exact orbits $\mathcal{O}_n=\{z:\sum_i z_i=n\}$ with $\|\mathcal{O}_n\|=\binom{N}{n}$. |
| #115 | [Sticky Release Rates for Interacting Inclusion Indicators](projects/115_sticky_release_rates/README.md) | `T2` | Sparse sticky Zig-Zag on mixed Lebesgue + Dirac face measures, where a pairwise Ising potential acts on the inclusion indicators $\eta_i=\mathbf 1_{x_i\neq0}$. |
| #117 | [Implicit Laplace Transport with Block Conditional SIR (ILT)](projects/117_ilt_block_csir/README.md) | `T2` | An MCMC sampler for bounded hierarchical latents that maps box and ray domains to $\mathbb{R}$, preconditions blocks with a saddle-free SoftAbs Newton transport, and refreshes conditionally independent blocks via parallel conditional SIR. |
| #118 | [Windowed Sticky Zig-Zag with Certified Lookahead](projects/118_windowed_sticky_zigzag/README.md) | `T2` | Sticky Zig-Zag (Bierkens, Grazzi, van der Meulen, Schauer 2023) samples $\mu(dx)\propto e^{-\Psi(x)}\prod_i(dx_i+\kappa_i^{-1}\delta_0(dx_i))$. |
| #120 | [Tempered Coupled Ensemble (TCE)](projects/120_tempered_coupled_ensemble/README.md) | `T2` | A single ensemble engine steered by free parallel width $W$ and a continuous temperature path: adaptive tempering warmup, MBAR readout with a forward/reverse residual $\chi^2$, and a lag-1 coupled tail that returns finite-sample unbiased $T0$ expectations together with meeting-time total-variation bounds. |
| #122 | [Symplectically Split Continuous–Discrete–Ordinal Kinetic Flow (CDO-Kinetic Flow)](projects/122_cdo_kinetic_flow/README.md) | `T2` | A non-reversible Markov kernel for mixed-measure posteriors on $\mathbb{R}^{d_c}\times\mathbb{Z}^{d_o}\times\prod_m\{1,\dots,K_m\}$. |
| #124 | [Automatic 1D Ray Taylor-Model Thinning, Pole-Aware Barrier Horizons & Sticky BPS (AutoHorizon-SPDMP)](projects/124_autohorizon_spdmp/README.md) | `T2` | This project compiles certified Poisson thinning bounds for sticky PDMPs, so they no longer have to be derived by hand. |
| #127 | [Dark-matter halo and gravitational-lensing samplers](projects/127_dark_matter_lensing/README.md) | `T2` | An MCMC sampler for compact modes separated by flat, near-zero-gradient voids. |
| #128 | [SU(3) quark color-confinement and spin-exchange samplers](projects/128_quark_chromodynamics/README.md) | `T2` | An ensemble MCMC sampler that groups 12 chains into four Red-Green-Blue baryon triplets and updates one color charge at a time, using frozen complementary diquarks to set local funnel scales, rank-1 flux-tube directions, and involutive midpoint reflections. |
| #129 | [Special-relativistic Maxwell-Jüttner HMC](projects/129_relativistic_born_infeld/README.md) | `T2` | Hamiltonian Monte Carlo with Einstein's relativistic kinetic energy $K(u) = m c^2 (\sqrt{1 + \lVert u \rVert^2} - 1)$ and exact closed-form rejection sampling from the $D$-dimensional Maxwell-Jüttner momentum distribution, built to stop leapfrog trajectories from blowing up on steep quartic and sextic walls. |
| #137 | [Kerr ergosphere frame-dragging and Penrose superradiance MCMC](projects/137_kerr_ergosphere_penrose/README.md) | `T2` | An MCMC sampler for thin, high-aspect-ratio orbital rings and vortex manifolds. |
| #139 | [Floquet discrete time-crystal subharmonic HMC](projects/139_floquet_time_crystal/README.md) | `T2` | An MCMC sampler for rotated, ill-conditioned anharmonic posteriors that calibrates a frozen phonon normal-mode preconditioner during warmup and drives each 5-step HMC cycle through $\approx 2.25$ radians ($\approx 129^\circ$), inducing period-doubled antithetic oscillations across the mode. |
| #144 | [Enzymatic induced-fit and allosteric catalysis MCMC](projects/144_enzyme_allosteric_catalysis/README.md) | `T2` | An MCMC sampler for multimodal posteriors whose modes have incompatible shapes and orientations (orthogonal $8.5:1$ cigars paired with curved non-Gaussian banana wells behind $> 20$-nat barriers). |

### Weighted particle clouds (48)

Particle sets with importance or path weights and normalizing-constant estimates.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #06 | [Non-linear annealing paths](projects/06_nonlinear_annealing/README.md) | `T2` | Sequential Monte Carlo (SMC) along a nonlinear $q$-path power-mean bridge from a heavy-tailed Student-$t$ reference to the posterior, paired with cross-fitted escorted Jarzynski affine transport and red-black differential-evolution rejuvenation. |
| #10 | [Coalescence engineering for unbiased MCMC](projects/10_coalescence_mcmc/README.md) | `T0` | Coupled HMC and two-scale maximal-reflection MALA with the untruncated Glynn-Rhee bias correction of Jacob, O'Leary and Atchade (2020). |
| #16 | [Branchless GPU nested sampling kernels](projects/16_branchless_nested/README.md) | `T2` | The constrained MCMC step inside a nested sampler: a jitted, fixed-step kernel that moves all 128 live points at once inside the likelihood contour $L(\theta) > L^*$. |
| #19 | [Optimal posterior distillation](projects/19_posterior_distillation/README.md) | `T3` | A compressor that turns 20,000 posterior draws into 50 weighted super-particles using k-means initialization followed by sliced quantile matching. |
| #28 | [Controlled non-equilibrium diffusions](projects/28_controlled_diffusions/README.md) | `T2` | Controlled Monte Carlo Diffusion (CMCD) over 64 Euler-Maruyama bridge steps from a Gaussian prior to the target, with a parametric drift control $u_k(x)$ fitted on warmup paths and exact discrete-time Radon-Nikodym path weights that give an unbiased estimate of $Z$. |
| #29 | [Multi-fidelity telescoping MCMC](projects/29_multifidelity_mcmc/README.md) | `T2` | A three-level Multilevel Delayed-Acceptance (MLDA) MCMC sampler for inverse problems with coarse, medium, and fine solvers at costs 1, 10, and 100 that screens cheap proposals on lower levels before paying for fine evaluations. |
| #30 | [Optimal twisting for pretrained generative priors](projects/30_generative_twisting/README.md) | `T2` | A 32-particle Twisted Diffusion Sampler (TDS) that conditions a pretrained reverse VP-SDE prior on linear Gaussian observations using score-only Tweedie twisting potentials and exact Feynman-Kac Radon-Nikodym importance weights. |
| #45 | [Streaming and online exact posterior assimilation](projects/45_streaming_assimilation/README.md) | `T2` | An exact Tier-2 Iterated Batch Importance Sampling (IBIS / streaming SMC) sampler that assimilates incoming data batches with incremental importance weights, ESS-triggered systematic resampling, and Metropolis-Hastings rejuvenation. |
| #46 | [Rare-event and tail-splitting samplers](projects/46_rare_event_splitting/README.md) | `T2` | An estimator for tail probabilities $P(g(\theta) > c) \approx 10^{-4}$ under a Gaussian prior: subset simulation finds the rare region, then cross-entropy importance sampling estimates the probability. |
| #48 | [Optimal-transport ensemble fusion](projects/48_ot_ensemble_fusion/README.md) | `T2` | Fuses three imperfect sampler clouds through a Bures-Wasserstein barycenter and geodesic moment refinement, then draws fresh particles from the frozen mixture for exact importance sampling. |
| #57 | [Picard-Lefschetz thimbles](projects/57_picard_lefschetz/README.md) | `T2` | Monte Carlo estimation of oscillatory integrals $Z = \int e^{-S(x)}\,dx$ with complex action $S$, after the real contour is moved onto the steepest-descent thimble through the complex saddle. |
| #75 | [Auction-allocated multi-chain exploration](projects/75_auction_mcmc/README.md) | `T2` | Multi-chain diagonal-preconditioned MALA with a two-stage compute auction across adaptation and sampling. |
| #80 | [Matrix-controlled stochastic localization](projects/80_matrix_sl/README.md) | `T2` | Finite-horizon Matrix-Controlled Stochastic Localization (SL) with exact discrete-time Girsanov path-space Radon-Nikodym weights. |
| #81 | [Continuous Wang-Landau density-of-states samplers](projects/81_continuous_wl/README.md) | `T2` | Flat-histogram sampling in energy for deep-well multimodal targets: learn the density of states $g(E)$, freeze it, sample $\propto 1/g(E(x))$, then reweight to the posterior and estimate $\log Z$. |
| #85 | [Fleming-Viot interacting particle systems](projects/85_fleming_viot/README.md) | `T2` | This project samples separated multimodal targets under a matched gradient budget using an annealed Fleming-Viot interacting particle system. |
| #87 | [Discrete-jump flow matching (CTMC)](projects/87_discrete_energy_fm/README.md) | `T2` | A continuous-time Markov chain (CTMC) annealing bridge on binary states $\{0, 1\}^D$ with locally-balanced single-bit-flip jump rates and exact path-space Girsanov importance weights. |
| #95 | [Per-datum vector-temperature annealing](projects/95_vector_tempering/README.md) | `T2` | Sequential Monte Carlo (SMC) tempering for outlier-contaminated regression posteriors using an adaptive per-datum temperature vector $\beta \in [0, 1]^N$. |
| #96 | [Zero-waste warmup and rejected-trajectory recycling](projects/96_zero_waste_recycle/README.md) | `T2` | A post-processor that turns a raw HMC trace into weighted particles by Rao-Blackwellizing rejected proposals and recycling the verified stationary tail of warmup. |
| #98 | [Heavy-tailed Lévy-bridge samplers](projects/98_levy_bridge/README.md) | `T2` | An annealed SMC sampler for Cauchy and Student-t targets that replaces the Gaussian reference with an adapted multivariate Cauchy reference and rejuvenates particles with radial-scaling and heavy-tailed jump moves. |
| #101 | [Continuous WISH](projects/101_continuous_wish/README.md) | `T2` | Evidence estimation and Tier-2 exact posterior sampling on $[0, 1]^d$ using independent random Fourier-parity constraints, constrained multi-start optimization, and defensive Student-t importance resampling within a metered 20,000-evaluation budget. |
| #102 | [BayesSort escalation cascade](projects/102_bayessort/README.md) | `T2` | A router that sends each posterior in a mixed portfolio through cheap inference first and escalates to tempered SMC or HMC only when its diagnostics fail. |
| #103 | [Query-driven lazy inference](projects/103_query_planner/README.md) | `T2` | An estimator of a single posterior expectation $\mathbb E_p[g(\theta)]$ that inspects the query $g$ first, tilts a heavy-tailed Student-t Laplace proposal toward query-sensitive regions, and applies cross-fitted Stein control variates under a metered evaluation budget. |
| #104 | [Incremental hot-reload inference](projects/104_incremental_diff/README.md) | `T2` | Incremental Bayesian inference across a sequence of model edits that carries exact cumulative importance weights across PSIS steps, falls back to a short warm HMC bridge when overlap drops, and resamples carried coordinates before lifting to higher dimensions. |
| #106 | [Progressive posterior streaming](projects/106_progressive_stream/README.md) | `T2` | An anytime importance sampler that emits a weighted posterior snapshot at 250, 1,000, 3,000, and 8,000 target evaluations, folding every earlier evaluation into each later snapshot. |
| #107 | [Straggler-proof asynchronous fleet](projects/107_async_straggler_pool/README.md) | `T2` | A simulated fleet of 32 MCMC workers whose step latency is 20 times higher in one region of the posterior. |
| #110 | [FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes](projects/110_model_fep_graph/README.md) | `T2` | Simultaneous Bayesian model selection across families of $M = 16$ nested and varying-dimension probabilistic models using a sparse 2-edge-connected perturbation graph, conditional Student-$t$ dimension-lifting bridges, weighted Graph Laplacian reconciliation, and zero-ground-truth cycle-closure holonomy diagnostics. |
| #123 | [MegaKernel Surrogate-SMC](projects/123_megakernel_surrogate_smc/README.md) | `T2` | Tempered SMC whose inner mutation kernel is compiled entirely onto a stage-frozen surrogate of the log target, so the exact oracle is evaluated exactly once per particle per temperature rung and every proposal is filtered by an exact Christen–Fox delayed-acceptance correction. |
| #125 | [Extended-Space Feynman-Dirichlet t-PoE Score-Matched Proposal & Tempered Bridge](projects/125_feynman_poe_bridge/README.md) | `T2` | A heavy-tailed multivariate-Student-t Product of Experts (PoE) is fitted by score matching, lifted into an exactly normalised Feynman–Dirichlet extended space, and polished into an unbiased-$\hat Z$ / asymptotically exact posterior sampler by a two-rung tempered bridge. **The intractable PoE normalising constant is never evaluated.** |
| #130 | [Superconducting BCS Cooper-pair antipodal samplers](projects/130_cooper_pair_bcs/README.md) | `T2` | An annealed sequential Monte Carlo (SMC) sampler that pairs 512 walkers into opposite-position, opposite-momentum Cooper singlets around a fitted Fermi-surface reference and uses antipodal Andreev reflections to balance asymmetric multi-vortex lattices. |
| #135 | [Holographic AdS/CFT Poincaré bulk-boundary samplers](projects/135_holographic_ads_cft/README.md) | `T0` | A finite-sample unbiased (`T0`) Feynman-Kac particle sampler that anneals from a broad "IR bulk" Gaussian down to sharp multimodal "UV boundary" targets along uniform proper-distance steps in Poincaré hyperbolic geometry, scaling HMC step sizes with bulk depth $z_k$. |
| #138 | [Ferrofluid Rosensweig spike-instability samplers](projects/138_ferrofluid_rosensweig/README.md) | `T2` | A weighted-particle sampler for multimodal targets where a broad central decoy basin hides narrow, high-mass outer spikes. |
| #141 | [Mycorrhizal carbon-phosphorus barter-market samplers](projects/141_mycorrhizal_barter_market/README.md) | `T2` | A weighted-particle sampler for unequal-peak multimodal posteriors where tall, narrow dominant modes (~20$\times$ higher peak density) outcompete wider, lower-peak minor modes during ordinary Boltzmann resampling. |
| #146 | [Romanesco](projects/146_romanesco/README.md) | `T2` | Nested golden-angle spirals concentrate probes near promising tips before a cubic fit fills the gaps. |
| #147 | [Dark Lens](projects/147_dark_lens/README.md) | `T2` | A gravitational field from the difference between a coarse posterior and the prior bends a second pass of probes. |
| #148 | [Quantum Slits](projects/148_quantum_slits/README.md) | `T2` | Signed diffraction kernels combine square roots of measured densities. Squaring the resulting wave gives a proposal. |
| #149 | [Vinyl Grooves](projects/149_vinyl_grooves/README.md) | `T2` | Fourier series interpolate along concentric tracks, and radial splines interpolate between them. |
| #150 | [Ant Bridges](projects/150_ant_bridges/README.md) | `T2` | Midpoint probes check whether high-density vertices connect across a triangle before a quadratic correction fills the gap. |
| #151 | [Ice Fracture](projects/151_ice_fracture/README.md) | `T2` | A thin plate spline directs new queries to places with both high density and high bending energy. |
| #152 | [Spinning Baryons](projects/152_spinning_baryons/README.md) | `T2` | Three satellite probes estimate a slope at each anchor. A thin plate spline restores information lost in the slope estimates. |
| #153 | [Pulsar Clocks](projects/153_pulsar_clocks/README.md) | `T2` | A sequence of clocks encodes log density as phase. Each slower clock resolves the turn count of the next. |
| #154 | [Maxwell’s Demon](projects/154_maxwell_demon/README.md) | `T2` | Two interpolators average on different scales. Local contributions to Jensen–Shannon divergence guide extra measurements. |
| #155 | [Slime Mold](projects/155_slime_mold/README.md) | `T2` | Flow through a grid of resistors reinforces promising edges and guides 112 midpoint probes. |
| #156 | [Cuttlefish Skin](projects/156_cuttlefish_skin/README.md) | `T2` | Local excitation and longer-range inhibition organize pigment cells into a pattern of probe sites. |
| #157 | [Origami Universe](projects/157_origami_universe/README.md) | `T2` | Four mirrored log densities split into even and odd components that interpolate separately across two folds. |
| #158 | [Fossil Migration](projects/158_fossil_migration/README.md) | `T2` | Interpolating conditional quantile paths connects populations across slices of a density. |
| #159 | [Fermi Sea](projects/159_fermi_sea/README.md) | `T2` | Pivoted Cholesky selects probes that combine high predicted density with low redundancy. |
| #160 | [Sandpile](projects/160_sandpile/README.md) | `T2` | Grain topplings on a coarse density map guide the placement of new probes. |
| #161 | [Echo Chamber](projects/161_echo_chamber/README.md) | `T2` | Virtual speakers excite standing waves whose combined pressure matches the measured log densities. |

### Explicit tractable densities (28)

Normalized densities q(theta) supporting direct sampling, exact log_q evaluation, and importance polishing.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #04 | [Beating Pathfinder](projects/04_beating_pathfinder/README.md) | `T2` | A fast importance-sampling proposal: a Student-t mixture placed at L-BFGS end points, shaped by finite-difference Hessians and picked by its own Pareto $\hat k$ on pilot draws. |
| #13 | [Triangular transport maps](projects/13_triangular_transport/README.md) | `T2` | Lower-triangular Knothe-Rosenblatt transport maps with exact closed-form log-determinants, fitted by ELBO ascent and used as importance-sampling proposals. |
| #18 | [Fixed-point variational inference without autodiff](projects/18_fixed_point_vi/README.md) | `T4` | Diagonal Gaussian variational inference fitted by balance-heuristic multiple importance sampling (MIS) moment matching using only zeroth-order log-density calls. |
| #23 | [Post-hoc posterior repair operators](projects/23_posthoc_repair/README.md) | `T2` | A repair step that takes a broken Gaussian approximation (Laplace or mean-field ADVI with Pareto $\hat k > 0.9$) and returns a Student-t mixture that works better as an importance sampling proposal, using at most 500 target calls. |
| #24 | [Active truncated simulation-based inference](projects/24_active_sbi/README.md) | `T5` | A three-round Truncated Sequential Neural Posterior Estimation (TSNPE) loop that draws rounds 2 and 3 from the truncated prior via rejection sampling and fits a normalized conditional Gaussian mixture by EM within 2,000 simulator calls. |
| #25 | [Functional tensor-train cross-approximation](projects/25_ftt_cross/README.md) | `T2` | A gradient-free density fit on the box $[-4, 4]^d$ where TT-cross builds a functional tensor train for $f = \sqrt{\tilde p}$, giving a proposal $q = f^2 / Z_q$ that normalizes and samples exactly within the 20,000-call zeroth-order budget. |
| #35 | [Renormalization-group posterior flows](projects/35_rg_posterior_flows/README.md) | `T2` | An importance sampler built from a multi-scale nonlinear renormalization-group (RG) flow: greedy block-spin pairing and exact Schur-complement coarse-graining across $L = \lceil \log_2 d \rceil$ scales, augmented at every level with invertible nonlinear wavelet-lifting couplings trained by reverse-KL, with an exactly normalized $\log q$. |
| #49 | [Sample-free dual Schrödinger-bridge VI](projects/49_dual_sbvi/README.md) | `T4` | Fits a tractable full-rank Gaussian mixture using only score queries by transporting a reference cloud through an annealed Schrödinger-bridge SDE and refining the mixture with exact mixture-score dual gradients. |
| #52 | [Tropical polytopes](projects/52_tropical_polytopes/README.md) | `T2` | Two-stage adaptive importance sampling fits a mixture of rotated asymmetric-Laplace tropical cross-polytopes with a defensive multivariate Student-t floor, returning exact normalized `log_q` and ancestral `sample` for importance sampling on piecewise-linear targets. |
| #53 | [Compressive recovery](projects/53_compressive_recovery/README.md) | `T2` | Gradient-free Orthogonal Matching Pursuit recovers a sparse quadratic log-density surrogate from 768 uniform design evaluations, turning it into a normalized Gaussian or two-component Gaussian mixture proposal for importance sampling. |
| #54 | [Koopman spectral samplers](projects/54_koopman_spectral/README.md) | `T2` | Short-burst preconditioned MALA transitions feed ridge-regularized Extended Dynamic Mode Decomposition (EDMD) to extract Perron-Frobenius stationary weights and metastable clusters, building an exact normalized Gaussian and Student-t mixture proposal for importance sampling. |
| #60 | [Adaptive multiresolution wavelet trees](projects/60_wavelet_trees/README.md) | `T2` | A gradient-free, piecewise-constant density on an adaptive dyadic tree of boxes (a Haar scaling-function approximation), used as an importance proposal that also estimates $\log Z$. |
| #64 | [Projection-pursuit conjugate Bayes](projects/64_proj_pursuit_bayes/README.md) | `T2` | A normalized density $q$ built from an orthogonal rotation followed by a lower-triangular quadratic ridge map. |
| #66 | [Bifurcation-tracking homotopy continuation](projects/66_homotopy_bifurcation/README.md) | `T2` | Mode finding by continuation from a broad Gaussian to the target, with branch splitting along flat Hessian directions. |
| #67 | [Space-filling-curve 1D collapse](projects/67_hilbert_collapse/README.md) | `T2` | Gradient-free importance sampling from a Gaussian proposal fitted by density-weighted least squares to $\log p$ values on a Hilbert-ordered Sobol design, refined by a 16-cell piecewise-constant correction along a Skilling-Butz Hilbert curve. |
| #77 | [Taylor-mode AD radial-ray collapse](projects/77_jet_radial_collapse/README.md) | `T2` | Tractable polar importance-sampling proposal built by propagating 1D Taylor series with `jax.experimental.jet` along 128 whitened rays. |
| #79 | [Cech-nerve / sheaf-glued local atlas posteriors](projects/79_sheaf_atlas/README.md) | `T2` | A tractable density for curved posteriors (rings, bananas, and general curved ridges). |
| #82 | [Semi-discrete OT / Laguerre cell samplers](projects/82_laguerre_sdot/README.md) | `T2` | This project builds a tractable proposal density on non-convex and multimodal 4D to 10D targets using a semi-discrete optimal transport (SDOT) Laguerre power diagram. |
| #86 | [Curl-gauge Liouville flow matching](projects/86_curl_liouville_fm/README.md) | `T2` | A four-step continuous-time flow trained with zero target samples by minimizing the Liouville continuity PDE residual and terminal reverse KL, with an exact normalized $\log q$ for importance sampling (IS) polishing. |
| #88 | [Energy-weighted 1-step reflow](projects/88_energy_reflow/README.md) | `T2` | A single-step invertible transport map from $N(0, I)$ to the posterior with an exact Jacobian log-determinant and normalized $\log q$, fitted from target energy and gradients alone. |
| #91 | [Active-subspace posterior factorization](projects/91_active_subspace/README.md) | `T2` | Importance sampling for 50- to 100-dimensional inverse problems that discovers the low-rank likelihood subspace from posterior gradients, fits a refined proposal in that subspace, and pairs it with the exact Gaussian prior on the orthogonal complement. |
| #97 | [Learned perturb-and-MAP](projects/97_perturb_map/README.md) | `T2` | Importance sampling (IS) from a learned strictly convex surrogate energy whose linearly perturbed argmin defines a global bijection with an exact implicit-differentiation Jacobian. |
| #99 | [Adaptive α-divergence manifold flows](projects/99_alpha_manifold_flow/README.md) | `T2` | A mass-covering variational fit within a strict 2,000-evaluation budget that trains a full-covariance Gaussian mixture on the statistical manifold via adaptive $\alpha(t)$-divergence natural-gradient updates and a Multiple Importance Sampling replay buffer. |
| #119 | [CAP: Compositional Amortised Block Proposals with Exact Correction](projects/119_cap_block_proposals/README.md) | `T2` | Factor-level amortized Student-$t$ mixture proposals for person-level conditionals, paired with defensive importance weighting and Block Conditional SIR so one small network composes across group sizes without retraining. |
| #126 | [Fractal Romanesco phyllotaxis densities](projects/126_romanesco_phyllotaxis/README.md) | `T2` | A gradient-free importance-sampling proposal that probes the target along three self-similar generations of golden-angle Fibonacci spirals, pools all evaluated florets with deterministic-mixture weights, and fits an anisotropic Gaussian mixture with an exact normalized $\log q$. |
| #131 | [Physarum slime-mold vascular network transport](projects/131_physarum_slime_mold/README.md) | `T2` | A tractable-density proposal for thin branched, looped and filamentary posteriors. |
| #136 | [Miura-Ori rigid origami crease-folding densities](projects/136_miura_ori_origami/README.md) | `T2` | A gradient-free importance-sampling proposal for non-differentiable V-chevron, W-accordion, and ReLU-cone posteriors. |
| #142 | [Bat FM-chirp biosonar glint-tomography densities](projects/142_bat_echolocation_sonar/README.md) | `T2` | A gradient-free importance-sampling proposal for $O(D)$-rotated 8D–10D curved shells and multi-mode clusters under a 1,000-call fit budget. |

### Implicit pushforward generators (6)

Direct sample generators without a tractable log_q density.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #31 | [Martingale posteriors and predictive resampling](projects/31_martingale_posteriors/README.md) | `T5` | A martingale-posterior sampler that imputes 120 future observations via Normal-Inverse-Gamma predictive resampling with online variance updates, antithetic Student-t innovations, and exact finite-horizon truncation tails. |
| #38 | [One-step implicit WGF samplers](projects/38_implicit_wgf/README.md) | `T4` | A one-step linear pushforward $G(z) = \mu + Lz$ whose parameters are fitted from target score evaluations alone, by the Wasserstein-2 gradient flow of $\mathrm{KL}(q \,\Vert\, p)$ projected onto Gaussians. |
| #39 | [Adversarial Stein-game inference](projects/39_stein_game/README.md) | `T4` | A linear pushforward $G(z) = \mu + Lz$ trained from target scores alone by amortized Stein variational gradient descent, with an adversary that reweights the kernel scales of the Stein discrepancy. |
| #121 | [TailFlow-SBI: Heavy-Tailed Flow Matching + Self-Healing NPE/NLE Bridge](projects/121_tailflow_sbi/README.md) | `T4` | Conditional rectified flow matching from a heavy-tailed Student-$t_\nu$ source ($\nu > 4$) for simulation-based inference, paired with a likelihood-ratio head for out-of-distribution detection, truncated sequential refinement, and prior shift without retraining. |
| #133 | [Acoustic cymatics and Chladni standing-wave generators](projects/133_cymatic_chladni/README.md) | `T4` | An implicit sampler that sees only the first-order score $s(\theta) = \nabla \log p(\theta)$ (no $\log p$ values) on a 1,200-query budget, reconstructs log wave-amplitude across a 2D vibrating plate in the free-edge Chladni Neumann cosine eigenbasis, and deposits draws by Born's rule $\lvert \psi_0 \rvert^2$. |
| #143 | [Twisted bilayer Moiré spectral-demodulator generators](projects/143_twisted_bilayer_moire/README.md) | `T4` | A gradient-free implicit sampler for corrugated multi-wavevector interference posteriors (25 to 45 separated lattice dimples in 4D–6D) on a 900-evaluation budget. |

### Sampling-free functionals (13)

Direct estimates of moments, marginals, quantiles, or log evidence without full posterior sampling.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #08 | [Active posterior quadrature with control variates](projects/08_active_quadrature/README.md) | `T2` | Posterior means, variances, 95% quantiles and $\log Z$ from at most 1,000 target evaluations using two-stage active adaptive importance quadrature (AMIS-QMC), defensive Student-$t$ mixtures, balance-heuristic multiple importance sampling, and Stein control variates. |
| #61 | [Black-box generalized INLA](projects/61_general_inla/README.md) | `T4` | A nested Laplace approximation (INLA) that works from a black-box log-density and its gradient, and returns marginal means, variances and 5% and 95% quantiles for hierarchical models. |
| #62 | [Fourier-domain posterior recovery](projects/62_fourier_bayes/README.md) | `T3` | Approximate Bayesian computation (ABC) that compares simulated and observed data through their empirical characteristic functions (ECF), for location models whose noise has no usable closed-form density. |
| #65 | [Optimal warp-bridge evidence estimators](projects/65_warp_bridge/README.md) | `T2` | Log-evidence estimation within 1,000 target evaluations using a Laplace-weighted sinh-arcsinh warped mixture proposal, genuine target draws from independent Metropolis-Hastings, and a log-space Meng-Wong bridge fixed point. |
| #71 | [Continuous-variable tensor-network contraction](projects/71_cont_einsum/README.md) | `T2` | Exact Gaussian marginalization of the nuisance variables of a hierarchical linear-Gaussian model by a Schur complement, followed by independent i.i.d. draws of the global parameters. |
| #76 | [Multipoint Borel-Padé analytic continuation](projects/76_pade_continuation/README.md) | `T4` | Estimates $\log Z$, posterior means and posterior variances at $\beta = 1$ from tempered statistics measured only at $\beta \le 0.35$, by fitting rational functions on a grid of small $\beta$ and evaluating them at $\beta = 1$. |
| #89 | [Sparse-grid spectral Fokker-Planck solver](projects/89_spectral_fp/README.md) | `T3` | A deterministic, zero-RNG quadrature solver that estimates $\log Z$, the mean, the covariance, and the 95% quantile of coordinate 0 using multi-mode full-covariance Gauss-Hermite mixture quadrature. |
| #94 | [Multi-loop Feynman-diagrammatic perturbative Bayes](projects/94_feynman_bayes/README.md) | `T4` | Estimates $\log Z$, the posterior mean, and the marginal variances from higher-order derivatives using a 2-loop 2PI Feynman-diagrammatic expansion. |
| #111 | [Marginalizing Person-Level Wiener Drift Analytically in Hierarchical Latent-Trait Regression](projects/111_wiener_drift_collapse/README.md) | `T0` | Exact Gaussian marginalization of the person-level drift in hierarchical drift-diffusion (DDM) regression: Girsanov splits each trial's Wiener likelihood into a drift-independent zero-drift series (cached once per trial) plus a quadratic drift tilt, so the drift integral is closed form and the conditional drift is restored exactly as $\mathcal N(h/Q, 1/Q)$. |
| #113 | [Exact Prefix-Integral Marginalization of Ordered Cutpoints Across Empty Ordinal Categories](projects/113_empty_ordinal_cutpoints/README.md) | `T0` | This PoC computes the exact mass of the whole ordered cutpoint block in an Albert–Chib cumulative ordinal model and draws i.i.d. block samples given the utilities. |
| #114 | [Randomized Bracket-Level Unbiasing of Normalized Posterior Functionals](projects/114_randomized_bracket_unbias/README.md) | `T0` | Exact finite-sample unbiased estimation of a normalized posterior functional $\mu = \int h f / \int f$ by randomizing the refinement level of a deterministic ratio bracket: the Rhee–Glynn single-term telescoping estimator $H = a_0 + \Delta_L / p_L$, plus the Bernoulli-factory event variant, with explicit $(s, r)$ finite-variance / finite-work regimes. |
| #132 | [Cut-and-project quasicrystal phason integrators](projects/132_quasicrystal_penrose/README.md) | `T2` | Estimates $\log Z$, the posterior mean, marginal variances, and a cubic-quadratic expectation within 512 target evaluations, using a two-stage $2D$-superspace cut-and-project quasicrystal point set paired with Hermite and Stein control variates. |
| #140 | [Pythagorean prime-harmonic polyrhythmic Lissajous integrators](projects/140_pythagorean_polyrhythm/README.md) | `T0` | A finite-sample unbiased (`T0`) estimator of $Z$ (and consistent estimator of posterior means and variances) under a 320-evaluation budget. |

### Certified sets and audits (7)

Deterministic enclosures, moment bounds, failure detectors, and adversarial fuzzers.

| # | Idea | Tier | Summary |
| :--- | :--- | :--- | :--- |
| #50 | [Adversarial posterior-failure auditors](projects/50_adversarial_auditors/README.md) | `T1` | A classifier that reads a finished multi-chain MCMC output plus 500 target evaluations and returns the probability that the draws do not represent the posterior. |
| #51 | [Taylor-model certified enclosures](projects/51_taylor_enclosures/README.md) | `T1` | Branch-and-bound over boxes with first-order mean-value Taylor models returns intervals that contain $\log Z$ and every posterior mean and variance of a low-dimensional target on a compact box. |
| #55 | [Lasserre moment-SOS hierarchy posteriors](projects/55_lasserre_sos/README.md) | `T1` | Certified Tier-1 interval bounds on first and second moments of polynomial exponential-family densities on $[-1, 1]^D$, solved via a primal-dual Lasserre Moment-SOS semidefinite program with vanishing-boundary Stein constraints and verified dual SOS certificates. |
| #108 | [Bayes-AFL model fuzzer](projects/108_bayes_afl/README.md) | `T1` | A coverage-guided red-team fuzzer that mutates small invertible test posteriors with exact ground truth to expose false-confidence and false-escalation failures in the BayesSort router of project 102. |
| #116 | [Randomised certificates from O(1)-gap enclosures (CRS)](projects/116_crs_certificates/README.md) | `T1` | Bounding the transport residual to an `O(1)` gap on a fixed core partition, then stratified sampling with width-proportional allocation, gives a finite-sample unbiased evidence estimate with a Hoeffding tail certificate and exact rejection draws — without refining deterministically to `eps`. |
| #134 | [Black-hole event-horizon and Hawking-flux certified enclosures](projects/134_hawking_horizon_audit/README.md) | `T1` | Rigorous interval bounds `(lo, hi)` on $\log Z$ and the posterior second moment $\mathbb E_p[\theta_0^2]$ over all of unbounded $\mathbb R^D$ ($D \in \{2, 3\}$), combining an anharmonic outer event-horizon tail bound with priority-queue 2nd-order diagonal-`erf` Taylor enclosures inside the horizon. |
| #145 | [Spider-web pre-stressed tensegrity simplicial enclosures](projects/145_spider_tensegrity_pluck/README.md) | `T1` | Rigorous interval bounds `(lo, hi)` on $\log Z$ and $\mathbb E_p[\theta_0]$ for globally convex, obliquely tilted ($30^\circ$–$56^\circ$), high-stiffness ($28:1$ to $55:1$) ridge potentials on $[-3.5, 3.5]^2$ under 600 jet queries, using principal-axis simplicial meshing, exact convex secant-vs-tangent bounds, and closed-form triangle exponential divided differences. |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
