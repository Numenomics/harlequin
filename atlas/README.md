# Inference Atlas

[Inference Atlas](https://atlas.numenomics.com) runs Bayesian samplers on 2D posteriors side by side with NUTS in the browser. Engine and paper samplers compile the Rust crates in [`Numenomics/numenomics`](https://github.com/Numenomics/numenomics) directly to WebAssembly rather than re-implementing them in JavaScript. Additional 2D visualizers illustrate prototypes from [`projects/`](../projects) alongside baseline kernels.

Atlas is a 2D visual illustration tool for inspecting sampler geometry and micro-steps; it makes no benchmark claims. Quantitative multi-dimensional benchmarks and leaderboards live in [apin](https://apin.numenomics.com) ([`Numenomics/apin`](https://github.com/Numenomics/apin)) and the [evaluation archive](https://eval.numenomics.com) ([`eval/`](../eval)).

## Methods

| Group | Method | Source | Code executed |
| :-- | :-- | :-- | :-- |
| Engine | Numenomics v0.5 · SotaPlan | [Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html) | `numenomics_vnext::sota::run_sota_with_plan` |
| Engine | Numenomics v0.4 · Frozen Transport | `cascade-next` | `cascade_next::sample_guarded` |
| Engine | Numenomics v0.3 · Cascade (TCE) | [Paper 15](https://papers.numenomics.com/html/15-cascade.html) | `numenomics_vnext::tce::run_tce` |
| Engine | Numenomics v0.2 · Discrete Cascade | `numenomics` v0.2 | `numenomics_algo::cascade` |
| Engine | Microcanonical sampler (MAMS) | `numenomics` | `numenomics_algo::mams` |
| Paper 01 | Jet-IS | [Paper 01](https://papers.numenomics.com/html/01-jet-sheaf-atlas.html) | `numenomics_algo::jet_sheaf` |
| Paper 02 | Krylov–Magnus HMC | [Paper 02](https://papers.numenomics.com/html/02-spatial-jit-km.html) | `numenomics_gpu::spatial_jit_km` (CPU path) |
| Paper 04 | Lévy-curl transport | [Paper 04](https://papers.numenomics.com/html/04-levy-curl-transport.html) | `numenomics_algo::levy_curl` |
| Paper 05 | CROWN-OS\* | [Paper 05](https://papers.numenomics.com/html/05-crown-os-star.html) | `numenomics_algo::crown_os` |
| Paper 07 | Compiler reparameterisation + NUTS | [Paper 07](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) | `numenomics_algo::compiler_reparam` |
| Paper 08 | Polished black-box INLA | [Paper 08](https://papers.numenomics.com/html/08-polished-blackbox-inla.html) | `numenomics_algo::polished_inla` |
| Paper 10 | Coalescence unbiased HMC | [Paper 10](https://papers.numenomics.com/html/10-coalescence-unbiased-hmc.html) | `numenomics_algo::coalescence` |
| Paper 11 | Speculative parallel-in-time HMC | [Paper 11](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html) | `numenomics_gpu::speculative_hmc` (CPU path) |
| Paper 13 | MBAR path bridge | [Paper 13](https://papers.numenomics.com/html/13-single-pass-genbayes.html) | `numenomics_algo::genbayes` |
| Paper 14 | Hurwitz-debiased PSIS | [Paper 14](https://papers.numenomics.com/html/14-psis-hurwitz-concentration.html) | `numenomics_algo::importance`, `numenomics_diag::psis` |
| Harlequin 01 | Bouncy particle sampler | [`projects/01`](../projects/01_auto_bounding_pdmp) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 09 | Mode teleportation | [`projects/09`](../projects/09_involutive_teleport) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 16 | Nested sampling | [`projects/16`](../projects/16_branchless_nested) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 79 | Sheaf-glued local atlas | [`projects/79`](../projects/79_sheaf_atlas) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 82 | Laguerre SDOT | [`projects/82`](../projects/82_laguerre_sdot) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 118 | Windowed sticky Zig-Zag | [`projects/118`](../projects/118_windowed_sticky_zigzag) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 144 | Enzymatic induced-fit | [`projects/144`](../projects/144_enzyme_allosteric_catalysis) | Atlas `[f64; 2]` 2D teaching implementation |
| Harlequin 159 | Fermi Sea | [`projects/159`](../projects/159_fermi_sea) | Atlas `[f64; 2]` 2D teaching implementation |
| Baseline | NUTS, static HMC, random-walk Metropolis | — | Atlas `[f64; 2]` 2D teaching implementations |

Paper 03 (Bayes-AFL) appears as the *Fuzzed posterior* target: a seeded invertible warp of a mixture with an exact density. Papers 06, 09, and 12 compare models or bound expectations without emitting sample trajectories, so they have no sheet.

### Engine lineage

The five Engine entries show successive Numenomics designs side by side while keeping all existing deep-link keys (`sota`, `cascade_v04`, `cascade`, `cascade_v02`, `mams`) stable:

- **v0.5 SotaPlan (`sota`)** calls `run_sota_with_plan` once—fitting and freezing a `SotaPlan` across Pathfinder basin discovery, rotation-equivariant conditional subspace and 2D/pulled-back fiber CGTT certification, routed execution (WALNUTS-enabled NUTS or split-harmonic ROW-MHMC plus the multi-chart radial-tail DEO bridge), and a two-chain readout that can abstain when budget or diagnostic checks fail—and then replays the returned plan geometry and draws step by step.
- **v0.4 Frozen Transport (`cascade_v04`)** fits a guarded pilot proposal (`cascade_next::sample_guarded`) and runs frozen Metropolis-corrected independence moves.
- **v0.3 Cascade (`cascade`)** steps through the Tempered Coupled Ensemble (`run_tce`): multi-path Pathfinder `q₀`, pilot `k̂` gate, adaptive SMC ladder, frozen islands, MBAR + holonomy `χ²` StateGraph, stationary continuation, and optional `T0` coupled tail.
- **v0.2 Discrete Cascade (`cascade_v02`)** shows the earlier Phase-1 transform, pilot gate, and discrete routes A–F (`numenomics_algo::cascade`).
- **MAMS (`mams`)** runs the Metropolis-adjusted microcanonical sampler on the unit sphere.

Where an engine entry point runs a batch, the browser executes the real Rust batch in WASM and replays its recorded states step by step; each module's Rust doc comment notes which visual elements come from engine telemetry and which are drawn for illustration.

## Posteriors

All targets render highest-density contours at 50, 80, 95, and 99 %.

- **Planar query benchmarks:** [Crossing traces](https://atlas.numenomics.com/#posterior=crossing_traces&method=fermi_sea) and [Phase aliases](https://atlas.numenomics.com/#posterior=phase_aliases&method=fermi_sea) from the [256-query planar study](../projects/planar_posterior.md), mapped to log-odds coordinates with the logistic Jacobian included.
- **Canonical 2D geometries:** Banana, Neal's funnel, Eight Schools (`θ₁` vs `log τ`, other effects integrated out analytically), two moons, four modes, ring of eight, Student-t (`ν = 1.8`), donut, stiff Gaussian (`κ = 576`), squiggle, spike and slab, and the Bayes-AFL fuzzed posterior.
- **Catalog-inspired stress targets:** Moiré superlattice (cosine interference dimples, project 143), Rosensweig crown (central decoy basin with six outer spikes, project 138), induced-fit trio (two orthogonal 7:1 cigars plus a banana pocket, project 144), Miura-Ori pleat (W-shaped crease, project 136), and a five-sample sinusoid frequency comb.
- **Data-backed 2D marginals:** 16-point logistic regression, motorcycle-crash Gaussian process (`log ℓ` vs log noise-to-signal, latent curve and signal variance integrated out), periodic Gaussian process (`log P` vs `log ℓ`), six-point biochemical oxygen demand growth curve, Old Faithful two-component mixture means (mirror label-switching modes), `hmetad` confidence-rating meta-`d′`, four-level crossed random-effects ordinal regression (`β` vs `log σ_subject`), and two first-layer weights of a six-unit `tanh` network on two moons.

## Readouts

Every log-density or gradient call—including engine-internal calls—passes through one counting oracle (`rust/src/core.rs`, adapted to Numenomics traits in `rust/src/nmx.rs`). *Distance to posterior* reports total variation between the empirical (weighted) draw histogram and a numerical reference integrated over the current viewport on a 20 × 20 grid with 6 × 6 sub-cell quadrature. Top and right marginal strips compare the draw histograms against the marginal slices of that same viewport reference.

## Layout

```text
atlas/
├── build.sh            # cargo test, compile wasm32, run wasm-bindgen into web/pkg/
├── scripts/            # check-wasm-against-local-numenomics.sh (patched local build)
├── wrangler.toml       # Cloudflare Workers static-assets config (atlas.numenomics.com)
├── rust/
│   └── src/
│       ├── core.rs     # Sampler trait, counting Oracle, draws, ESS, 2x2 helpers, mode search
│       ├── nmx.rs      # Oracle -> numenomics DensityOracle/GradEvaluator adapter
│       ├── scene.rs    # semantic draw list consumed by the canvas renderer
│       ├── targets.rs  # posterior definitions and viewport metadata
│       ├── lib.rs      # wasm-bindgen Engine
│       ├── tests.rs    # contract tests across methods and posteriors
│       └── samplers/   # one module per method (26 total)
└── web/                # index.html, app.js (renderer), methods.js (catalog), styles.css
```

## Build, preview, deploy

Requires Rust with the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` 0.2.130 (matching `rust/Cargo.lock`).

```bash
./build.sh                                   # cargo test, then build web/pkg/
python3 -m http.server 8787 --directory web  # preview at http://localhost:8787
npx wrangler deploy                          # publish web/ to Cloudflare Workers
```

`rust/Cargo.toml` pins `Numenomics/numenomics` at revision `3b115b7` (v0.5.1), which includes `SotaPlan` v0.5.1, `cascade-next`, TCE (v0.3), and the v0.2 driver. `web/pkg/` is gitignored because the compiled `.wasm` exceeds the repository's 200 KB pre-commit blob guard. To test against uncommitted local changes in a sibling `numenomics` checkout:

```bash
NUMENOMICS_PATH=/path/to/numenomics ./scripts/check-wasm-against-local-numenomics.sh
```

Pushes to `main` build and deploy both Atlas and Eval via [`.github/workflows/deploy-cloudflare.yml`](../.github/workflows/deploy-cloudflare.yml) when Cloudflare credentials are configured. URL fragments preserve state (`#posterior=eight_schools&method=sota&speed=4`).
