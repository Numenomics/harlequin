# Inference Atlas

An interactive page that runs Bayesian samplers on 2D posteriors, each beside NUTS, entirely in the browser. The samplers come from the [Numenomics papers](https://github.com/Numenomics/papers), from the Cascade flagship in [`Numenomics/numenomics`](https://github.com/Numenomics/numenomics) (engine vNext, the Thermodynamic Continuation Engine), and from the ideas in this repository. For the engine and paper methods the page compiles the real engine to WebAssembly and calls it; it does not re-implement them.

Live: <https://numenomics-mcmc-viz.m0hawk.workers.dev>

## Methods

| Index | Method | Source | Engine code it calls |
| :-- | :-- | :-- | :-- |
| Engine | Numenomics Cascade (vNext) | `numenomics` vNext | `numenomics_vnext::tce::run_tce` |
| Engine | Numenomics Cascade (v0.2) | `numenomics` v0.2 (legacy) | `numenomics_algo::{transform, cascade}` |
| Engine | Microcanonical sampler (MAMS) | `numenomics` vNext | `numenomics_algo::mams` |
| 01 | Jet-IS | Paper 01 | `numenomics_algo::jet_sheaf` |
| 02 | Krylov–Magnus HMC | Paper 02 | `numenomics_gpu::spatial_jit_km` (CPU path) |
| 04 | Lévy-curl transport | Paper 04 | `numenomics_algo::levy_curl` |
| 05 | CROWN-OS\* | Paper 05 | `numenomics_algo::crown_os` |
| 07 | Compiler reparameterisation + NUTS | Paper 07 | `numenomics_algo::compiler_reparam` |
| 08 | Polished black-box INLA | Paper 08 | `numenomics_algo::polished_inla` |
| 10 | Coalescence unbiased HMC | Paper 10 | `numenomics_algo::coalescence` |
| 11 | Speculative parallel-in-time HMC | Paper 11 | `numenomics_gpu::speculative_hmc` (CPU path) |
| 13 | MBAR path bridge | Paper 13 | `numenomics_algo::genbayes` |
| 14 | Hurwitz-debiased PSIS | Paper 14 | `numenomics_algo::importance`, `numenomics_diag::psis` |
| harlequin 01 | Bouncy particle sampler | [`projects/01`](../projects/01_auto_bounding_pdmp) | atlas's own `[f64; 2]` (2D teaching demo) |
| harlequin 09 | Mode teleportation | [`projects/09`](../projects/09_involutive_teleport) | atlas's own `[f64; 2]` (2D teaching demo) |
| harlequin 16 | Nested sampling | [`projects/16`](../projects/16_branchless_nested) | atlas's own `[f64; 2]` (2D teaching demo) |
| harlequin 79 | Sheaf-glued local atlas | [`projects/79`](../projects/79_sheaf_atlas) | atlas's own `[f64; 2]` (2D teaching demo) |
| harlequin 82 | Laguerre SDOT | [`projects/82`](../projects/82_laguerre_sdot) | atlas's own `[f64; 2]` (2D teaching demo) |
| harlequin 118 | Windowed sticky Zig-Zag | [`projects/118`](../projects/118_windowed_sticky_zigzag) | atlas's own `[f64; 2]` (2D teaching demo) |
| Baseline | NUTS, static HMC, random-walk Metropolis | — | atlas's own `[f64; 2]` (2D teaching demo), so each leapfrog step can be shown |

> **2D teaching demos vs. `numenomics`-engine samplers:** The `harlequin` and `Baseline` entries (`nuts`, `hmc`, `rwm`, `bps`, `teleport`, `nested`, `sheaf_atlas`, `laguerre_sdot`, `sticky_zigzag`) are hand-rolled 2D `[f64; 2]` teaching visualizers written specifically for Atlas so individual micro-steps can be inspected. They are distinct from the `numenomics`-engine-backed samplers above and are **never** used for benchmark claims (all benchmark evaluation lives in [`Numenomics/apin`](https://github.com/Numenomics/apin)).

Paper 03 (Bayes-AFL) appears as the *Fuzzed posterior*: a random invertible warp of a mixture with an exact density. Papers 06, 09 and 12 compare models or bound expectations without drawing samples, so they have no sheet.

The Cascade vNext sheet follows Cascade vNext stage by stage: the multi-path Pathfinder reference `q₀`, the pilot importance run (`k̂` against the GPD `k = ½` boundary), the depth law (`T* = Λ² / (v* W)`, conditional-ESS fraction `1/(1 + u*)`), the tempered SMC ladder, the frozen production islands, the StateGraph (MBAR plus GLS holonomy `χ²`), the width and kernel law (ChEES-HMC vs pooled `BdLr`-NUTS), the stationary continuation, and the optional `T0` coupled tail. The depth menu can force `T = 0` or `T ≥ 1`, and the coupled tail can be switched off. The preserved `cascade_v02` sheet sits alongside it to show the v0.2 driver (Phase 1 transform, pilot gate, and discrete routes A–F) for direct comparison. The engine's sticky Zig-Zag sampler needs a model with local factors, which a black-box 2D density does not have, so it has no sheet; harlequin 118's windowed sticky Zig-Zag does have one, as a 2D teaching version that probes its conservative box bound instead of certifying it.

Most engine entry points run a whole batch. Where that is so, the page runs the batch and then replays its output one step at a time; each module's doc comment says which parts of the picture are engine output and which are drawn by the atlas for illustration.

## Posteriors

Banana, Neal's funnel, eight schools (θ₁ against log τ, everything else integrated out exactly), two moons, four modes, ring of eight, Student-t with ν = 1.8, donut, a stiff Gaussian (condition number 576), a 16-point logistic regression, squiggle, spike and slab (a needle and a broad Gaussian with half the mass each), a frequency comb (frequency against amplitude of a sinusoid read five times, once per time unit, so every alias is a mode), the fuzzed posterior, and seven posteriors from real or simulated data: a Gaussian-process fit to the motorcycle-crash data (log length-scale against log noise-to-signal, with the curve and the signal variance integrated out exactly), a periodic Gaussian process (log period against log length-scale, the signal variance integrated out), a saturating-growth fit to six oxygen-demand measurements, the two means of a mixture fitted to Old Faithful eruption lengths, which has two mirror-image modes (label switching), the meta-d′ model for confidence ratings in the hmetad parameterisation (log M against a log confidence-criterion gap), a four-level ordinal regression with crossed subject and item random intercepts integrated out by quadrature (fixed effect against log σ_subject), and two first-layer weights of a six-unit tanh network trained on two moons. Each is drawn with contours at the 50, 80, 95 and 99 % highest-density regions.

## Readouts

Every density or gradient call, including those made inside the engine, goes through one counting oracle (`rust/src/core.rs`, adapted to the engine's traits in `rust/src/nmx.rs`), so *evaluations* means the same thing for every method. *Distance to posterior* is the total-variation distance between the (weighted) draws and the exact posterior, both binned on a 20 × 20 grid over the view. The strips along the top and right of each map compare a histogram of the draws with the exact marginal. A method with several stages reports them through `Sampler::stages`, and the page draws them as an itinerary under the map.

## Layout

```text
atlas/
├── build.sh            # test, compile to wasm32, run wasm-bindgen into web/pkg/
├── wrangler.toml       # Cloudflare Workers static-assets deployment
├── rust/
│   └── src/
│       ├── core.rs     # Sampler trait, counting Oracle, draws, ESS, 2x2 helpers, mode search
│       ├── nmx.rs      # Oracle -> numenomics DensityOracle/GradEvaluator/... adapter
│       ├── scene.rs    # draw list: samplers describe their machinery, the page renders it
│       ├── targets.rs  # the 21 posteriors
│       ├── lib.rs      # wasm-bindgen Engine
│       ├── tests.rs    # contract tests every method must pass on every posterior
│       └── samplers/   # one module per method
└── web/                # index.html, app.js (renderer), methods.js (catalogue), styles.css
```

A sampler implements `core::Sampler`: `step` advances one micro-step, `draws` returns its draws, `metrics` adds readouts, and `scene` describes what to draw with semantic inks. The page has one generic renderer, so adding a method means one Rust module, one line in `samplers/mod.rs`, and one catalogue entry in `web/methods.js`.

## Build, preview, deploy

Needs Rust with the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` 0.2.130 (matching `rust/Cargo.lock`).

```bash
./build.sh                                   # cargo test, then build web/pkg/
python3 -m http.server 8787 --directory web  # open http://localhost:8787
npx wrangler deploy                          # publish web/ to Cloudflare Workers
```

`web/pkg/` is a build output and is not committed (the WASM file is over the repository's 200 KB blob limit). The engine is pinned by git revision in `rust/Cargo.toml`; bump it deliberately and re-run the tests, because several modules replay engine output and check it against the engine's own telemetry.

Links keep state: `#posterior=eight_schools&method=cascade` opens that pair; `&speed=0..8` sets playback; `&fuzz=N` picks a fuzzed posterior.
