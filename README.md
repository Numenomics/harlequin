# bayes-autoresearch

Autonomous Bayesian inference research monorepo using JAX, BlackJAX, and `uv`.

## Live Status

- **Total scaffolded**: `124 / 124`
- **PoC-upgraded (`PoC ✅`)**: `124` (projects with a gate-passing run beating baseline)
- **Baseline-only (`Baseline`)**: `0`

## Architecture

```text
bayes-autoresearch/
├── shared/                    # Immutable evaluation & reference infrastructure
│   ├── __init__.py            # Enforces jax_enable_x64=True & shared cache resolution
│   ├── targets.py             # Held-in & held-out benchmark log-densities
│   ├── metrics.py             # SWD, Energy Distance, RBF MMD, split-ESS, PSIS k_hat, TVD
│   ├── gates.py               # CountedTarget, BudgetExceededError, T0-T5 gate helpers
│   └── cache/                 # Pre-computed reference posteriors (gitignored)
├── templates/                 # 6 output-representation harness templates & program.md
├── scripts/                   # build_cache.py, launch_worktree.sh, update_readme.py
├── projects/                  # 124 autonomous research projects
├── ONTOLOGY.md                # 6-axis ontology & Polishability Bridge specification
└── orchestrator_manifest.json # Complete 124-project harness & tier routing table
```

## Ontology Summary (`ONTOLOGY.md`)

Every project is routed by **6 Output Representations** (`templates/`) and **6 Exactness Tiers** (`shared/gates.py`):

| Axis | Categories |
| :--- | :--- |
| **Output Representations** | `mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit` |
| **Exactness Tiers** | `T0` Finite-Sample Unbiased · `T1` Certified Containment · `T2` Asymptotically Exact · `T3` Tunable Stability · `T4` Projection/Generalization · `T5` Frequentist Coverage |
| **Polishability Bridge** | Connects fast approximate solvers (`T3`/`T4`) to exact/unbiased inference (`T2`/`T0`/`T1`) via IS/PSIS, MCMC warm-start/preconditioning, and certified audits. |

## Quickstart

```bash
# Install dependencies
uv sync

# Build reference cache (CPU)
uv run python scripts/build_cache.py

# Verify a project harness
(cd projects/01_auto_bounding_pdmp && uv run python harness.py --no-log)

# Launch an isolated research worktree
./scripts/launch_worktree.sh exp/my-project

# Regenerate this README scoreboard
uv run python scripts/update_readme.py
```

## Posterior experiments in two dimensions

[Projects 109–124](projects/planar_posterior.md) explore sixteen ways to spend 256 density queries. The [latest ten](projects/planar_posterior.md#ten-more-experiments) include spinning triplets, slime mold, pulsar clocks and a Fermi sea.

## 124-Project Live Scoreboard (124 PoC ✅ / 0 Baseline)

| # | Project | Harness / Tier | Baseline (hi / ho) | Best (hi / ho) | Wall (s) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| #01 | [01_auto_bounding_pdmp](projects/01_auto_bounding_pdmp/) | `mcmc_stream` / `T2` | 0.420 / 2.632 | 3.655 / 16.111 | 18.54 | PoC ✅ |
| #02 | [02_highd_svgd](projects/02_highd_svgd/) | `mcmc_stream` / `T3` | -12.940 / -11.778 | -12.335 / -11.078 | 17.25 | PoC ✅ |
| #03 | [03_unadjusted_integrators](projects/03_unadjusted_integrators/) | `mcmc_stream` / `T3` | -1.227 / -2.046 | -1.062 / -2.041 | 16.48 | PoC ✅ |
| #04 | [04_beating_pathfinder](projects/04_beating_pathfinder/) | `tractable_density` / `T2` | -1.066 / 0.002 | -0.351 / 0.657 | 6.31 | PoC ✅ |
| #05 | [05_graph_rewriter](projects/05_graph_rewriter/) | `mcmc_stream` / `T2` | 9.761 / 4.819 | 18.914 / 9.355 | 4.03 | PoC ✅ |
| #06 | [06_nonlinear_annealing](projects/06_nonlinear_annealing/) | `weighted_particles` / `T2` | 0.236 / 0.175 | 0.593 / 0.209 | 3.94 | PoC ✅ |
| #07 | [07_surrogate_da_mcmc](projects/07_surrogate_da_mcmc/) | `mcmc_stream` / `T2` | 0.751 / 0.164 | 1.692 / 3.257 | 18.12 | PoC ✅ |
| #08 | [08_active_quadrature](projects/08_active_quadrature/) | `functional` / `T2` | -14.751 / -7.732 | -5.428 / -3.780 | 3.00 | PoC ✅ |
| #09 | [09_involutive_teleport](projects/09_involutive_teleport/) | `mcmc_stream` / `T2` | -0.914 / -1.182 | 0.471 / 0.387 | 3.21 | PoC ✅ |
| #10 | [10_coalescence_mcmc](projects/10_coalescence_mcmc/) | `weighted_particles` / `T0` | -22.456 / -20.448 | -4.375 / -2.025 | 10.44 | PoC ✅ |
| #11 | [11_od_rmhmc_metric](projects/11_od_rmhmc_metric/) | `mcmc_stream` / `T2` | 44.618 / -8.250 | 197.711 / -7.043 | 3.97 | PoC ✅ |
| #12 | [12_discrete_multiflip](projects/12_discrete_multiflip/) | `mcmc_stream` / `T2` | -0.269 / -0.323 | -0.209 / -0.275 | 2.53 | PoC ✅ |
| #13 | [13_triangular_transport](projects/13_triangular_transport/) | `tractable_density` / `T2` | -0.113 / -0.358 | -0.012 / -0.051 | 4.13 | PoC ✅ |
| #14 | [14_subposterior_fusion](projects/14_subposterior_fusion/) | `mcmc_stream` / `T4` | -0.153 / -0.087 | -0.097 / -0.063 | 1.65 | PoC ✅ |
| #15 | [15_parareal_mcmc](projects/15_parareal_mcmc/) | `mcmc_stream` / `T2` | 1.155 / 1.141 | 4.230 / 3.804 | 1.14 | PoC ✅ |
| #16 | [16_branchless_nested](projects/16_branchless_nested/) | `weighted_particles` / `T2` | -0.477 / -0.204 | -0.214 / -0.244 | 14.75 | PoC ✅ |
| #17 | [17_cross_dim_rjmcmc](projects/17_cross_dim_rjmcmc/) | `mcmc_stream` / `T2` | 0.126 / 0.044 | 0.533 / 0.651 | 4.16 | PoC ✅ |
| #18 | [18_fixed_point_vi](projects/18_fixed_point_vi/) | `tractable_density` / `T4` | -1.951 / -3.881 | -1.767 / -3.846 | 1.82 | PoC ✅ |
| #19 | [19_posterior_distillation](projects/19_posterior_distillation/) | `weighted_particles` / `T3` | -1.528 / -1.503 | -0.556 / -0.445 | 14.87 | PoC ✅ |
| #20 | [20_mixed_precision_mcmc](projects/20_mixed_precision_mcmc/) | `mcmc_stream` / `T2` | 0.502 / 3.499 | 59.011 / 65.972 | 34.20 | PoC ✅ |
| #21 | [21_manifold_billiards](projects/21_manifold_billiards/) | `mcmc_stream` / `T2` | 11.898 / 8.240 | 85.853 / 71.249 | 9.57 | PoC ✅ |
| #22 | [22_replica_graph](projects/22_replica_graph/) | `mcmc_stream` / `T2` | -0.255 / -0.492 | 0.966 / 0.913 | 7.98 | PoC ✅ |
| #23 | [23_posthoc_repair](projects/23_posthoc_repair/) | `tractable_density` / `T2` | 0.091 / 0.565 | 0.412 / 0.776 | 19.60 | PoC ✅ |
| #24 | [24_active_sbi](projects/24_active_sbi/) | `tractable_density` / `T5` | -0.118 / -0.425 | -0.100 / -0.324 | 0.27 | PoC ✅ |
| #25 | [25_ftt_cross](projects/25_ftt_cross/) | `tractable_density` / `T2` | 0.829 / 0.735 | 1.000 / 0.999 | 4.21 | PoC ✅ |
| #26 | [26_function_space](projects/26_function_space/) | `mcmc_stream` / `T2` | 15.805 / 24.056 | 904.220 / 968.606 | 6.37 | PoC ✅ |
| #27 | [27_gauge_quotient](projects/27_gauge_quotient/) | `mcmc_stream` / `T2` | 39.271 / 81.424 | 266.952 / 111.252 | 0.87 | PoC ✅ |
| #28 | [28_controlled_diffusions](projects/28_controlled_diffusions/) | `weighted_particles` / `T2` | -0.121 / -0.487 | -0.104 / -0.206 | 0.92 | PoC ✅ |
| #29 | [29_multifidelity_mcmc](projects/29_multifidelity_mcmc/) | `weighted_particles` / `T0` | 0.329 / -0.154 | 4261.748 / 3265.383 | 0.77 | PoC ✅ |
| #30 | [30_generative_twisting](projects/30_generative_twisting/) | `weighted_particles` / `T2` | 0.390 / 0.048 | 0.762 / 0.663 | 0.66 | PoC ✅ |
| #31 | [31_martingale_posteriors](projects/31_martingale_posteriors/) | `implicit_generator` / `T5` | -0.027 / -0.023 | -0.017 / -0.017 | 0.59 | PoC ✅ |
| #32 | [32_speculative_mcmc](projects/32_speculative_mcmc/) | `mcmc_stream` / `T2` | 3.739 / 3.580 | 1341.791 / 1127.513 | 2.07 | PoC ✅ |
| #33 | [33_thermo_hardware](projects/33_thermo_hardware/) | `mcmc_stream` / `T3` | -0.912 / -0.674 | -0.307 / -0.220 | 0.45 | PoC ✅ |
| #34 | [34_gibbs_posteriors](projects/34_gibbs_posteriors/) | `mcmc_stream` / `T5` | -2.031 / -1.815 | -2.015 / -1.796 | 1.01 | PoC ✅ |
| #35 | [35_rg_posterior_flows](projects/35_rg_posterior_flows/) | `tractable_density` / `T2` | -0.342 / -0.313 | 0.380 / -0.302 | 16.92 | PoC ✅ |
| #36 | [36_algebraic_blowup](projects/36_algebraic_blowup/) | `mcmc_stream` / `T2` | 19.565 / 43.718 | 110.048 / 47.772 | 7.91 | PoC ✅ |
| #37 | [37_topological_wormholes](projects/37_topological_wormholes/) | `mcmc_stream` / `T2` | -1.120 / -0.681 | 0.764 / 0.775 | 5.24 | PoC ✅ |
| #38 | [38_implicit_wgf](projects/38_implicit_wgf/) | `implicit_generator` / `T4` | -0.510 / -0.621 | -0.086 / -0.103 | 0.43 | PoC ✅ |
| #39 | [39_stein_game](projects/39_stein_game/) | `implicit_generator` / `T4` | -0.468 / -0.657 | -0.217 / -0.348 | 1.85 | PoC ✅ |
| #40 | [40_ring_polymer](projects/40_ring_polymer/) | `mcmc_stream` / `T2` | -0.082 / -0.387 | 0.990 / 0.988 | 4.18 | PoC ✅ |
| #41 | [41_hyperbolic_geodesic](projects/41_hyperbolic_geodesic/) | `mcmc_stream` / `T2` | -1.345 / -3.281 | 37.827 / 0.194 | 15.07 | PoC ✅ |
| #42 | [42_fractional_levy](projects/42_fractional_levy/) | `mcmc_stream` / `T2` | 5.837 / 1.181 | 202.215 / 272.308 | 2.07 | PoC ✅ |
| #43 | [43_dag_interventional](projects/43_dag_interventional/) | `mcmc_stream` / `T2` | 138.834 / 75.001 | 1869003.121 / 1635037.442 | 4.55 | PoC ✅ |
| #44 | [44_particle_bp](projects/44_particle_bp/) | `mcmc_stream` / `T4` | -0.072 / -0.068 | -0.037 / -0.039 | 2.01 | PoC ✅ |
| #45 | [45_streaming_assimilation](projects/45_streaming_assimilation/) | `weighted_particles` / `T2` | -11.140 / -11.576 | -2.621 / -2.622 | 0.05 | PoC ✅ |
| #46 | [46_rare_event_splitting](projects/46_rare_event_splitting/) | `weighted_particles` / `T2` | -0.221 / -0.041 | -0.004 / -0.007 | 0.40 | PoC ✅ |
| #47 | [47_meta_kernel](projects/47_meta_kernel/) | `mcmc_stream` / `T2` | 19.995 / 21.264 | 498.476 / 331.922 | 1.87 | PoC ✅ |
| #48 | [48_ot_ensemble_fusion](projects/48_ot_ensemble_fusion/) | `weighted_particles` / `T2` | 0.552 / 0.514 | 0.594 / 0.600 | 0.04 | PoC ✅ |
| #49 | [49_dual_sbvi](projects/49_dual_sbvi/) | `tractable_density` / `T4` | -0.510 / -0.118 | -0.157 / -0.118 | 0.44 | PoC ✅ |
| #50 | [50_adversarial_auditors](projects/50_adversarial_auditors/) | `certified_audit` / `T1` | 0.657 / 0.658 | 0.983 / 0.966 | 14.90 | PoC ✅ |
| #51 | [51_taylor_enclosures](projects/51_taylor_enclosures/) | `certified_audit` / `T1` | -4.483 / -1501.118 | -0.049 / -0.072 | 1.63 | PoC ✅ |
| #52 | [52_tropical_polytopes](projects/52_tropical_polytopes/) | `tractable_density` / `T2` | -0.064 / 0.081 | 0.705 / 0.453 | 0.60 | PoC ✅ |
| #53 | [53_compressive_recovery](projects/53_compressive_recovery/) | `tractable_density` / `T2` | 0.840 / 0.679 | 0.863 / 0.983 | 0.04 | PoC ✅ |
| #54 | [54_koopman_spectral](projects/54_koopman_spectral/) | `tractable_density` / `T2` | -0.190 / -0.122 | -0.146 / -0.196 | 13.54 | PoC ✅ |
| #55 | [55_lasserre_sos](projects/55_lasserre_sos/) | `certified_audit` / `T1` | -0.300 / -0.300 | -0.000 / -0.000 | 0.67 | PoC ✅ |
| #56 | [56_wfr_birth_death](projects/56_wfr_birth_death/) | `mcmc_stream` / `T3` | -0.871 / -2.785 | -0.742 / -2.664 | 4.59 | PoC ✅ |
| #57 | [57_picard_lefschetz](projects/57_picard_lefschetz/) | `weighted_particles` / `T2` | 0.391 / 0.011 | 1.000 / 1.000 | 0.01 | PoC ✅ |
| #58 | [58_shadow_hmc](projects/58_shadow_hmc/) | `mcmc_stream` / `T2` | 0.603 / 4.357 | 17.916 / 22.507 | 10.60 | PoC ✅ |
| #59 | [59_mirror_bregman](projects/59_mirror_bregman/) | `mcmc_stream` / `T2` | 999.971 / 621.715 | 999.974 / 999.969 | 6.92 | PoC ✅ |
| #60 | [60_wavelet_trees](projects/60_wavelet_trees/) | `tractable_density` / `T2` | 0.816 / 0.107 | 0.971 / 0.547 | 0.36 | PoC ✅ |
| #61 | [61_general_inla](projects/61_general_inla/) | `functional` / `T4` | -7.025 / -1.434 | -0.077 / -0.063 | 1.94 | PoC ✅ |
| #62 | [62_fourier_bayes](projects/62_fourier_bayes/) | `functional` / `T3` | -0.633 / -0.960 | -0.042 / -0.177 | 0.96 | PoC ✅ |
| #63 | [63_cma_mcmc](projects/63_cma_mcmc/) | `mcmc_stream` / `T2` | 4.848 / 3.724 | 7.162 / 4.968 | 1.87 | PoC ✅ |
| #64 | [64_proj_pursuit_bayes](projects/64_proj_pursuit_bayes/) | `tractable_density` / `T2` | 0.184 / 0.272 | 0.981 / 0.974 | 0.06 | PoC ✅ |
| #65 | [65_warp_bridge](projects/65_warp_bridge/) | `functional` / `T2` | -0.618 / -0.825 | -0.147 / -0.306 | 0.22 | PoC ✅ |
| #66 | [66_homotopy_bifurcation](projects/66_homotopy_bifurcation/) | `tractable_density` / `T2` | 1.464 / 1.439 | 1.484 / 1.484 | 0.30 | PoC ✅ |
| #67 | [67_hilbert_collapse](projects/67_hilbert_collapse/) | `tractable_density` / `T2` | 0.195 / 0.012 | 0.981 / 0.981 | 0.05 | PoC ✅ |
| #68 | [68_ricci_flatten](projects/68_ricci_flatten/) | `mcmc_stream` / `T2` | -4.011 / -7.834 | 450.961 / 507.554 | 4.09 | PoC ✅ |
| #69 | [69_suwa_todo_cont](projects/69_suwa_todo_cont/) | `mcmc_stream` / `T2` | 0.155 / 0.002 | 499.942 / 225.768 | 1.94 | PoC ✅ |
| #70 | [70_padic_ultrametric](projects/70_padic_ultrametric/) | `mcmc_stream` / `T2` | -0.524 / 0.021 | 0.963 / 0.924 | 3.62 | PoC ✅ |
| #71 | [71_cont_einsum](projects/71_cont_einsum/) | `functional` / `T2` | 2034.894 / 3153.105 | 11068174.554 / 9440865.517 | 2.60 | PoC ✅ |
| #72 | [72_lll_lattice](projects/72_lll_lattice/) | `mcmc_stream` / `T2` | 6.509 / 0.614 | 145.194 / 134.793 | 0.84 | PoC ✅ |
| #73 | [73_eikonal_ray](projects/73_eikonal_ray/) | `mcmc_stream` / `T2` | 1.622 / 0.859 | 394.681 / 745.209 | 3.35 | PoC ✅ |
| #74 | [74_syndrome_mcmc](projects/74_syndrome_mcmc/) | `mcmc_stream` / `T2` | -0.033 / -0.430 | 7884.704 / 6110.787 | 3.84 | PoC ✅ |
| #75 | [75_auction_mcmc](projects/75_auction_mcmc/) | `weighted_particles` / `T2` | 195.565 / 206.787 | 207.486 / 221.650 | 3.02 | PoC ✅ |
| #76 | [76_pade_continuation](projects/76_pade_continuation/) | `functional` / `T4` | -1.940 / -0.660 | -0.067 / -0.077 | 0.80 | PoC ✅ |
| #77 | [77_jet_radial_collapse](projects/77_jet_radial_collapse/) | `tractable_density` / `T2` | -1.602 / -2.240 | -0.923 / -1.575 | 17.73 | PoC ✅ |
| #78 | [78_zonotope_cftp](projects/78_zonotope_cftp/) | `mcmc_stream` / `T0` | -5.299 / -5.782 | -0.887 / -0.892 | 6.42 | PoC ✅ |
| #79 | [79_sheaf_atlas](projects/79_sheaf_atlas/) | `tractable_density` / `T2` | -0.130 / -0.135 | 0.986 / 0.984 | 0.25 | PoC ✅ |
| #80 | [80_matrix_sl](projects/80_matrix_sl/) | `weighted_particles` / `T2` | -0.842 / -0.952 | 0.807 / 0.594 | 14.02 | PoC ✅ |
| #81 | [81_continuous_wl](projects/81_continuous_wl/) | `weighted_particles` / `T2` | -0.720 / -1.298 | -0.548 / -1.056 | 2.36 | PoC ✅ |
| #82 | [82_laguerre_sdot](projects/82_laguerre_sdot/) | `tractable_density` / `T2` | -0.021 / -0.086 | 0.950 / 0.956 | 0.73 | PoC ✅ |
| #83 | [83_sph_euler_flow](projects/83_sph_euler_flow/) | `mcmc_stream` / `T3` | -0.678 / -1.505 | -0.200 / -0.642 | 2.55 | PoC ✅ |
| #84 | [84_krylov_magnus_hmc](projects/84_krylov_magnus_hmc/) | `mcmc_stream` / `T2` | -1.598 / 15.522 | 497.388 / 23.693 | 19.71 | PoC ✅ |
| #85 | [85_fleming_viot](projects/85_fleming_viot/) | `weighted_particles` / `T2` | -0.469 / -0.310 | -0.359 / -0.260 | 0.67 | PoC ✅ |
| #86 | [86_curl_liouville_fm](projects/86_curl_liouville_fm/) | `tractable_density` / `T2` | -0.574 / -2.101 | -0.200 / -1.725 | 5.09 | PoC ✅ |
| #87 | [87_discrete_energy_fm](projects/87_discrete_energy_fm/) | `weighted_particles` / `T2` | 0.616 / 0.647 | 0.994 / 0.994 | 5.00 | PoC ✅ |
| #88 | [88_energy_reflow](projects/88_energy_reflow/) | `tractable_density` / `T2` | -0.242 / -0.051 | 0.897 / 0.905 | 1.02 | PoC ✅ |
| #89 | [89_spectral_fp](projects/89_spectral_fp/) | `functional` / `T3` | -0.122 / -0.492 | -0.099 / -0.144 | 0.90 | PoC ✅ |
| #90 | [90_contact_sampler](projects/90_contact_sampler/) | `mcmc_stream` / `T2` | 22.966 / 14.588 | 87.146 / 28.694 | 3.98 | PoC ✅ |
| #91 | [91_active_subspace](projects/91_active_subspace/) | `tractable_density` / `T2` | -0.056 / -0.075 | 0.981 / 0.986 | 3.12 | PoC ✅ |
| #92 | [92_lanczos_pm_mcmc](projects/92_lanczos_pm_mcmc/) | `mcmc_stream` / `T2` | 1.402 / 0.476 | 15.234 / 8.903 | 5.10 | PoC ✅ |
| #93 | [93_chaotic_billiard](projects/93_chaotic_billiard/) | `mcmc_stream` / `T2` | 0.021 / -0.359 | 27.633 / 9.638 | 12.27 | PoC ✅ |
| #94 | [94_feynman_bayes](projects/94_feynman_bayes/) | `functional` / `T4` | -0.323 / -0.588 | -0.098 / -0.104 | 0.05 | PoC ✅ |
| #95 | [95_vector_tempering](projects/95_vector_tempering/) | `weighted_particles` / `T2` | 0.678 / 0.031 | 0.874 / 0.575 | 5.07 | PoC ✅ |
| #96 | [96_zero_waste_recycle](projects/96_zero_waste_recycle/) | `weighted_particles` / `T2` | -0.231 / -0.082 | -0.079 / -0.079 | 0.15 | PoC ✅ |
| #97 | [97_perturb_map](projects/97_perturb_map/) | `tractable_density` / `T2` | 0.052 / -0.018 | 0.986 / 0.980 | 1.02 | PoC ✅ |
| #98 | [98_levy_bridge](projects/98_levy_bridge/) | `weighted_particles` / `T2` | 0.406 / 0.572 | 0.887 / 0.795 | 0.06 | PoC ✅ |
| #99 | [99_alpha_manifold_flow](projects/99_alpha_manifold_flow/) | `tractable_density` / `T2` | 0.576 / 0.286 | 0.906 / 0.829 | 1.26 | PoC ✅ |
| #100 | [100_symbolic_dsl](projects/100_symbolic_dsl/) | `mcmc_stream` / `T2` | -2.366 / -2.456 | 1.956 / 8.880 | 16.22 | PoC ✅ |
| #101 | [101_continuous_wish](projects/101_continuous_wish/) | `weighted_particles` / `T2` | -0.423 / -0.249 | -0.005 / -0.007 | 15.79 | PoC ✅ |
| #102 | [102_bayessort](projects/102_bayessort/) | `weighted_particles` / `T2` | -165.099 / -95.811 | -67.981 / -26.029 | 30.22 | PoC ✅ |
| #103 | [103_query_planner](projects/103_query_planner/) | `weighted_particles` / `T2` | 2.953 / 3.714 | 5.865 / 7.652 | 17.76 | PoC ✅ |
| #104 | [104_incremental_diff](projects/104_incremental_diff/) | `weighted_particles` / `T2` | -14.830 / -10.121 | -1.542 / -1.656 | 5.08 | PoC ✅ |
| #105 | [105_spatial_jit](projects/105_spatial_jit/) | `mcmc_stream` / `T2` | -2.338 / -3.885 | 31.847 / -3.601 | 19.67 | PoC ✅ |
| #106 | [106_progressive_stream](projects/106_progressive_stream/) | `weighted_particles` / `T2` | -1.254 / -2.062 | -0.569 / -1.963 | 18.61 | PoC ✅ |
| #107 | [107_async_straggler_pool](projects/107_async_straggler_pool/) | `weighted_particles` / `T2` | -4.007 / -0.998 | -3.320 / -1.368 | 6.17 | PoC ✅ |
| #108 | [108_bayes_afl](projects/108_bayes_afl/) | `certified_audit` / `T1` | 1.098 / 1.110 | 2.488 / 1.507 | 48.56 | PoC ✅ |
| #109 | [109_romanesco](projects/109_romanesco/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.912 / 0.700 | 0.17 | PoC ✅ |
| #110 | [110_dark_lens](projects/110_dark_lens/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.903 / 0.769 | 0.18 | PoC ✅ |
| #111 | [111_quantum_slits](projects/111_quantum_slits/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.874 / 0.747 | 0.16 | PoC ✅ |
| #112 | [112_vinyl_grooves](projects/112_vinyl_grooves/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.819 / 0.007 | 0.19 | PoC ✅ |
| #113 | [113_ant_bridges](projects/113_ant_bridges/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.906 / 0.510 | 0.18 | PoC ✅ |
| #114 | [114_ice_fracture](projects/114_ice_fracture/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.920 / 0.668 | 1.24 | PoC ✅ |
| #115 | [115_spinning_baryons](projects/115_spinning_baryons/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.901 / 0.666 | 0.75 | PoC ✅ |
| #116 | [116_pulsar_clocks](projects/116_pulsar_clocks/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.865 / 0.635 | 0.23 | PoC ✅ |
| #117 | [117_maxwell_demon](projects/117_maxwell_demon/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.909 / 0.763 | 0.20 | PoC ✅ |
| #118 | [118_slime_mold](projects/118_slime_mold/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.911 / 0.782 | 0.26 | PoC ✅ |
| #119 | [119_cuttlefish_skin](projects/119_cuttlefish_skin/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.914 / 0.751 | 0.21 | PoC ✅ |
| #120 | [120_origami_universe](projects/120_origami_universe/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.891 / 0.322 | 0.18 | PoC ✅ |
| #121 | [121_fossil_migration](projects/121_fossil_migration/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.849 / 0.685 | 1.15 | PoC ✅ |
| #122 | [122_fermi_sea](projects/122_fermi_sea/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.922 / 0.811 | 0.18 | PoC ✅ |
| #123 | [123_sandpile](projects/123_sandpile/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.909 / 0.727 | 0.28 | PoC ✅ |
| #124 | [124_echo_chamber](projects/124_echo_chamber/) | `weighted_particles` / `T2` | 0.483 / 0.140 | 0.913 / 0.732 | 0.32 | PoC ✅ |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
