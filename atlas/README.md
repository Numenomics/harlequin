# Inference Atlas

[Inference Atlas](https://atlas.numenomics.com) runs 27 Bayesian samplers on 27 two-dimensional posteriors. Pick a posterior and an algorithm, then pause the run to inspect a move. Rust computes the density, draws and sampler geometry in WebAssembly. JavaScript draws the plot and handles the controls.

## Read the plot

The contour labels give the share of posterior mass inside each boundary. Atlas ranks cells by density and adds their mass until it reaches 50%, 80%, 95% or 99%. The green strips show the target marginals on this grid. The plum lines show smoothed histograms of the draws. For weighted samples, larger dots carry more weight.

Switch between **2D** and **3D** without changing the chain or its playback state. In 3D the vertical axis is density relative to the peak. **Log height** uses `log(1 + 1000 × relative density) / log(1001)` to lift low ridges while keeping zero at the base. The bands are equally spaced in displayed height. The surface grid extends beyond the 2D viewport where tails are still visible. Draws and move geometry use the same height field and remain visible through peaks. **Opacity** controls only the surface.

Continuous moves follow the surface between recorded vertices. In 3D the grid uses the inverse fitted transform over the expanded viewport. Each line holds one latent coordinate constant. The renderer varies the spacing by powers of two to keep the grid legible across steep slopes and fades it near zero height. The 2D plot keeps the original fixed lattice. Raised arcs connect discrete proposals or recorded states with no intervening trajectory. Their extra height is a visual cue. Horizontal ellipses show fitted scales at the center’s density, with dotted lines to the posterior. CROWN-OS cells shade the surface. INLA shows a vertical section at the selected hyperparameter. Temperature, evidence and marginal diagnostics remain fixed as the camera turns.

Drag or focus the plot and use the arrow keys to turn it. Scroll over the 3D surface to zoom toward the pointer, or use the + and − controls for centered zoom. Click the percentage or press 0 to reset the camera. Zoom ranges from 50% to 500%. **Rotate** controls camera motion independently of sampler playback. Automatic rotation starts off when reduced motion is enabled. Return to 2D to inspect coordinates, mass contours and marginals.

Sampling runs in a Web Worker on its own clock. **Speed** defaults to 5× and ranges from 0.25× to 40×. It sets a target pace for micro-steps. Costly methods may run slower. The camera follows the browser’s refresh cycle. During playback the display takes the latest sampler snapshot up to 30 times per second, with immediate updates for stage changes and manual steps. Pause and step to inspect individual moves. Opening a chooser or hiding the tab suspends playback.

The 3D view uses WebGL 2 when available and falls back to Canvas. While rotating, the renderer simplifies the mesh and keeps extra detail near sharp peaks. Stopping rotation restores the full grid.

Click a stage to repeat the run from the same seed and pause there. **Reseed** changes the sampler’s random stream. **Reroll** changes the density of the fuzzed posterior, a warped mixture from Paper 03. The URL keeps both seeds, the posterior, the method and the speed. Try [Cascade v0.8 on eight schools](https://atlas.numenomics.com/#posterior=eight_schools&method=cascade_v08&speed=4).

| Key | Action |
| --- | --- |
| Space | Play or pause |
| S | Take one micro-step |
| D | Finish the next draw or particle group |
| R | Reseed |
| Escape | Close the chooser |

## How stepping works

`Engine::new` starts with zero draws. Some kernels evaluate their initial position once. The evaluation counter tracks calls to the sampler’s oracle. Plotting the target density and drawing the reference curves use separate evaluations.

- **Cascade v0.8** runs Phase-0 multi-start scouting and coordinate-symmetry folding, delegates verified heavy-tailed Student-$t$, separated multimodal, or constant-Hessian targets to specialized kernels (`FrozenStudentImh`, `MultiChartBridge`, `RowMhmc`), and otherwise runs expanding-window warmup with e-value basin screening, black-box funnel conditioning, Fisher / Reynolds-averaged preconditioning, and bounded soft-randomized WALNUTS. Production chains alternate between two chains and refill seamlessly for continuous stepping.
- **Cascade v0.5** runs one Pathfinder scout per step. The visible scouts show local curvature. The library then runs its own search as part of the plan fit. Inspect the fitted frame and frozen starts before advancing the chains. Each move alternates between two chains and keeps the previous state. The route chooses WALNUTS-NUTS, split-harmonic ROW-MHMC or a multi-chart bridge.
- **Cascade v0.4 · Frozen Transport** fits a frozen transport shell (conditional, cloud mixture or affine Gaussian) to a NUTS pilot. Atlas scores one proposal at a time, applies independence Metropolis and refills proposal batches from the same frozen pilot so the chain runs continuously.
- **Cascade v0.3 · TCE** searches for a starting point and solves the particle ensemble in one library call. The intermediate stage buttons inspect diagnostics from that solve. Atlas publishes the ensemble together, checks the optional coupled tail and continues with HMC moves from the ensemble members.
- **Cascade v0.2 · Discrete Cascade** exposes six views of the library’s transform fit. The gate selects an importance sampler, tempered SMC or a chain in the transformed coordinates.

A micro-step can finish a library operation that needs several evaluations. Lévy-curl publishes antithetic pairs. INLA publishes a weighted cloud. MBAR advances one temperature at a time and publishes the pooled draws when it knows their weights. The plot shows the latest 4,000 points. Marginals use the full run.

## Methods

| Group | Method | Source | Code executed |
| :-- | :-- | :-- | :-- |
| Engine | Cascade v0.8 | [Paper 23](https://papers.numenomics.com/html/23-cascade.html) | `numenomics_vnext::cascade::v06::run_cascade_v06` |
| Engine | Cascade v0.5 | [Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html) | `numenomics_vnext::cascade::fit_cascade_plan` |
| Engine | Cascade v0.4 · Frozen Transport | `cascade-next` | `cascade_next::shell_plan` |
| Engine | Cascade v0.3 · TCE | [Paper 15](https://papers.numenomics.com/html/15-cascade.html) | `numenomics_vnext::tce::run_tce` |
| Engine | Cascade v0.2 · Discrete Cascade | `numenomics` v0.2 | `numenomics_algo::cascade` |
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
| Harlequin 01 | Bouncy particle sampler | [`projects/01`](../projects/01_auto_bounding_pdmp) | 2D kernel |
| Harlequin 09 | Mode teleportation | [`projects/09`](../projects/09_involutive_teleport) | 2D kernel |
| Harlequin 16 | Nested sampling | [`projects/16`](../projects/16_branchless_nested) | 2D kernel |
| Harlequin 79 | Sheaf-glued local atlas | [`projects/79`](../projects/79_sheaf_atlas) | 2D kernel |
| Harlequin 82 | Laguerre SDOT | [`projects/82`](../projects/82_laguerre_sdot) | 2D kernel |
| Harlequin 118 | Windowed sticky Zig-Zag | [`projects/118`](../projects/118_windowed_sticky_zigzag) | 2D kernel |
| Harlequin 144 | Enzymatic induced-fit | [`projects/144`](../projects/144_enzyme_allosteric_catalysis) | 2D kernel |
| Harlequin 159 | Fermi Sea | [`projects/159`](../projects/159_fermi_sea) | 2D kernel |
| Baseline | NUTS, static HMC, random-walk Metropolis | — | 2D kernels |

## Build and preview

Install Python 3 and Rust with the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` 0.2.130. [Cargo.toml](rust/Cargo.toml) pins [Numenomics `c4965a9`](https://github.com/Numenomics/numenomics/tree/c4965a99ba85e19eaaab6e9a09f8cbab34bbd897).

```bash
./build.sh
node --check web/app.js
node --check web/surface.js
node --check web/sampler.worker.js
node --check web/terrain-gl.js
node scripts/check-geometry.mjs
node --check web/marginals.js
node --check web/methods.js
node --check web/palette.js
node --check web/theme.js
python3 -m http.server 8787 --directory web
```

Open [localhost on port 8787](http://localhost:8787). The build runs the Rust release tests and writes the WebAssembly module and its bindings to `web/pkg/`. Git ignores that directory. The [deployment workflow](../.github/workflows/deploy-cloudflare.yml) rebuilds it on pushes to `main`.

To check changes in a local Numenomics checkout, run

```bash
NUMENOMICS_PATH=/path/to/numenomics ./scripts/check-wasm-against-local-numenomics.sh
```

For benchmarks, see [apin](https://apin.numenomics.com).
