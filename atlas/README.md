# Inference Atlas

[Inference Atlas](https://atlas.numenomics.com) runs 37 Bayesian samplers on 19 two-dimensional posteriors. Pick a posterior and an algorithm, then pause or slow down the run to inspect individual moves. Rust computes the target densities, draws, and sampler geometry in WebAssembly; JavaScript renders the plot and handles the controls.

## Reading the plot

Each contour encloses the labeled share of posterior mass. Atlas ranks grid cells by density and accumulates mass until it reaches 50%, 80%, 95%, or 99%. Along the top and right edges, green strips show the exact target marginals on this grid and plum lines trace smoothed histograms of the draws. For weighted samples, larger dots carry more weight.

Switch between **2D** and **3D** at any time without resetting the chain or its playback state. In 3D, height represents potential energy U = −log π measured from the lowest point. High-density regions form valleys, so an HMC trajectory rolls downhill and slows as it climbs. Height is linear up to 7 nats with contours 1 nat apart, then bends smoothly into a flat rim. The renderer cuts away outer-facing walls so the near rim never hides a valley floor. Toggle **Linear density** to plot linear inverted density instead. The 3D surface extends beyond the 2D viewport wherever tails remain visible and covers the same ground on both height scales. Draws and sampler geometry stay visible through ridges. **Opacity** controls only the surface.

Continuous trajectories hug the surface between recorded vertices. For fitted transport maps in 3D, the grid evaluates the inverse transform over the expanded viewport so each line holds one latent coordinate constant, adapting spacing by powers of two across steep slopes and fading on the rim. The 2D plot keeps the fixed lattice. Raised arcs connect discrete proposals or recorded states without implying the sampler visited the space between them. Beckmann–Coulomb particles fall from a plane above the rim to the points where they land. Horizontal ellipses display fitted scales at the center's elevation with dotted drop lines to the surface. CROWN-OS* cells shade the surface, INLA draws a vertical section at the active hyperparameter, and slice billiards, HMC, NUTS, and the flat-histogram walk trace target level sets (the slice boundary, total energy, or energy-band walls). Captions and marginal ticks stay fixed as the camera orbits.

Each posterior defines three nested boxes in `rust/src/targets.rs`:

| Box | Extent | Used for |
|---|---|---|
| `bounds()` | The 2D viewport | Axes, contours, marginals, starting points, and proposal scales |
| `domain()` | The ground under the 3D surface, on both height scales | Overlays that fill space, the Fermi Sea tiles, and the uniform prior in nested sampling |
| `support()` | Everything except about one millionth of the posterior mass | The CROWN-OS* partition, which needs a finite box |

A sampler must not restrict its draws to `bounds()`: that box leaves out 1.6% of Neal's funnel and 4.7% of the Student-t. Nested sampling reports the evidence inside `domain()`, which still leaves out 1.3% of the Student-t. CROWN-OS* cells widen geometrically outside the view, so even 16 cells reach the bulk of the mass.

Drag or focus the plot and use the arrow keys to orbit. Scroll over the 3D surface to zoom toward the pointer, or use the **+** and **−** buttons for centered zoom (50% to 500%). Click the zoom percentage or press **0** to reset the camera. **Rotate** toggles automatic orbiting independently of sampler playback and starts off when reduced motion is enabled. Switch back to 2D to inspect probability contours, coordinates, and marginals.

Sampling runs in a Web Worker on its own clock. **Speed** defaults to 5× and ranges from 0.25× to 40×, setting a target rate for micro-steps (costly methods may run slower). The display takes the latest snapshot up to 30 times per second during playback, updating immediately on stage changes and manual steps. Opening a chooser or hiding the tab suspends playback.

The 3D view uses WebGL 2 when available and falls back to 2D Canvas. While rotating, the renderer simplifies the mesh while preserving extra detail near sharp peaks. If frames still take too long, it lowers the resolution as well. Both return to full detail when motion stops.

Click any stage in **Run stages** to replay from the same seed and pause there. **Reseed** picks a new random stream for the sampler; **Reroll** generates a new fuzzed posterior (a warped mixture in the style of Paper 03). The URL hash saves both seeds, the posterior, the method, and the speed. Links to posteriors or methods removed from the catalog redirect to the closest remaining entry. Try [HMC rolling through the banana](https://atlas.numenomics.com/#posterior=banana&method=hmc&view=3d&speed=0.5).

## Layout

From 1240×600 up, the atlas is one screen: the plot fills whatever the bars leave, and the rail beside it holds the algorithm, its parameters, and what it is doing. The rail shows one panel at a time. The rail opens **Readout** during fast runs and **This move** when you pause, step, or slow down, until you pick a tab yourself. From 1800×1050 up, every panel shows together. Windows below 1240×600 scroll.

## Stepping through a run

The **This move** panel explains the latest micro-step directly from the sampler's live state, including relevant numbers and a chart where applicable: leapfrog potential and kinetic energy for HMC and NUTS, effective sample size across temperatures for SMC, and energy-band visit counts for the flat-histogram walk.

At 1× or slower you can follow the marble: it rolls along each leapfrog step of HMC, NUTS, MAMS microcanonical orbits, and Cascade's WALNUTS kernel in the time until the next step. It jumps straight to the end if the system asks for reduced motion.

**Step** advances a single move, **Next phase** jumps to the next stage change or draw, and **Back** undoes a move by replaying deterministically from the seed. When paused or running at 1× or slower, the panel updates live on every move; at higher speeds it stays quiet until you pause or slow down.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| S | Advance one micro-step |
| B | Undo the last micro-step |
| N | Advance to the next phase or draw |
| R | Reseed |
| Escape | Close the catalog or the guide |

## How stepping works

`Engine::new` starts with zero draws; some kernels evaluate their initial position once. The evaluation counter tracks calls to the sampler's oracle, separate from plotting the target density and reference curves.

- **Cascade v0.8** runs Phase-0 multi-start scouting and coordinate-symmetry folding. Verified heavy-tailed Student-t, separated multimodal, or constant-Hessian targets route to specialized kernels (`FrozenStudentImh`, `MultiChartBridge`, `RowMhmc`); remaining targets run expanding-window warmup with e-value basin screening, black-box funnel conditioning, Fisher/Reynolds-averaged preconditioning, and bounded soft-randomized WALNUTS. Like every Markov method in the atlas, it runs one production chain. The engine returns draws only, so [`orbits.rs`](rust/src/orbits.rs) recovers the leapfrog steps behind each WALNUTS draw from the gradient evaluations that the engine made, and each micro-step then plays one of them. A trajectory is shown only if every evaluation in the batch fits. `FrozenStudentImh`, `MultiChartBridge` and `RowMhmc` draws appear one at a time, joined by a dashed arc.
- **Tempered SMC** initializes a particle cloud from a broad reference and anneals β from 0 to 1. Each step picks the largest β that preserves the target conditional ESS, reweights the cloud, resamples whenever ESS drops below half the cloud size, and moves all particles with three random-walk sweeps. Each completed cloud is published before an independent run starts.
- **Microcanonical sampler (MAMS)** runs `numenomics_algo::mams::run_mams_warmup` to adapt the step size, whitening metric, nominal orbit length, and partial velocity refresh rate, then advances one MN2 isokinetic substep per micro-step along the curved constant-speed orbit with exact spherical kick Jacobians and Metropolis–Hastings correction.
- **Methods on a frozen pilot.** Snell billiard, Kelvin–Möbius, Beckmann–Coulomb, the phase-shift mask, inverse lithography, and pupil steering share one 768-evaluation pilot ([`pilot.rs`](rust/src/samplers/pilot.rs)): a stratified survey, then four rounds of adaptive importance sampling. They fit their geometry to it, freeze it, and only then draw. The first two correct with Metropolis–Hastings, the other four with importance weights against an exact proposal density that includes a heavy tail. Their weighted settings refit from the same pilot while you drag.

A single micro-step may finish a library call that requires several evaluations. Lévy-curl publishes antithetic pairs and INLA publishes a weighted cloud. The plot displays the latest 4,000 draws; marginals accumulate the full run.

## Methods

| Group | Method | Source | Code executed |
| :-- | :-- | :-- | :-- |
| Engine | Cascade v0.8 | [Paper 23](https://papers.numenomics.com/html/23-cascade.html) | `numenomics_cascade::cascade::engine::run_cascade` |
| Engine | Microcanonical sampler (MAMS) | `numenomics` | `numenomics_algo::mams` warmup + sub-stepped MN2 orbits |
| Paper 01 | Jet-IS | [Paper 01](https://papers.numenomics.com/html/01-jet-sheaf-atlas.html) | `numenomics_algo::jet_sheaf` |
| Paper 04 | Lévy-curl transport | [Paper 04](https://papers.numenomics.com/html/04-levy-curl-transport.html) | `vendored::levy_curl` (`numenomics_core`) |
| Paper 05 | CROWN-OS\* | [Paper 05](https://papers.numenomics.com/html/05-crown-os-star.html) | `numenomics_algo::crown_os` |
| Paper 07 | Compiler reparameterization + NUTS | [Paper 07](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) | `vendored::compiler_reparam`, `numenomics_algo::nuts` |
| Paper 08 | Polished black-box INLA | [Paper 08](https://papers.numenomics.com/html/08-polished-blackbox-inla.html) | `numenomics_algo::polished_inla` |
| Paper 10 | Coalescence unbiased HMC | [Paper 10](https://papers.numenomics.com/html/10-coalescence-unbiased-hmc.html) | `numenomics_algo::coalescence` |
| Harlequin 01 | Bouncy particle sampler | [`projects/01`](../projects/01_auto_bounding_pdmp) | 2D kernel |
| Harlequin 02 | Stein variational gradient descent | [`projects/02`](../projects/02_highd_svgd) | 2D kernel |
| Harlequin 04 | Multi-path Pathfinder | [`projects/04`](../projects/04_beating_pathfinder) | 2D kernel |
| Harlequin 16 | Nested sampling | [`projects/16`](../projects/16_branchless_nested) | 2D kernel |
| Harlequin 21 | Slice billiards | [`projects/21`](../projects/21_manifold_billiards) | 2D kernel |
| Harlequin 40 | Ring-polymer HMC | [`projects/40`](../projects/40_ring_polymer) | 2D kernel |
| Harlequin 78 | Contractive zonotope CFTP | [`projects/78`](../projects/78_zonotope_cftp) | 2D kernel |
| Harlequin 81 | Flat-histogram walk (Wang–Landau) | [`projects/81`](../projects/81_continuous_wl) | 2D kernel |
| Harlequin 82 | Laguerre SDOT | [`projects/82`](../projects/82_laguerre_sdot) | 2D kernel |
| Harlequin 118 | Windowed sticky Zig-Zag | [`projects/118`](../projects/118_windowed_sticky_zigzag) | 2D kernel |
| Harlequin 126 | Romanesco phyllotaxis spirals | [`projects/126`](../projects/126_romanesco_phyllotaxis) | 2D kernel |
| Harlequin 128 | SU(3) quark color confinement | [`projects/128`](../projects/128_quark_chromodynamics) | 2D kernel |
| Harlequin 131 | Physarum slime-mold transport | [`projects/131`](../projects/131_physarum_slime_mold) | 2D kernel |
| Harlequin 159 | Fermi Sea | [`projects/159`](../projects/159_fermi_sea) | 2D kernel |
| Harlequin 166 | Snell billiard | [`projects/166`](../projects/166_snell_fresnel_billiard) | 2D kernel |
| Harlequin 167 | Kelvin–Möbius kaleidoscope | [`projects/167`](../projects/167_kelvin_mobius_kaleidoscope) | 2D kernel (circular & flat-limit mirrors) |
| Harlequin 168 | Breathing-mass barostat HMC | [`projects/168`](../projects/168_breathing_mass_barostat) | 2D kernel |
| Harlequin 169 | Lorentz–magnetic HMC | [`projects/169`](../projects/169_lorentz_magnetic_hmc) | 2D kernel |
| Harlequin 171 | Lifted ECMC & Wolff reflection | [`projects/171`](../projects/171_lifted_ecmc_wolff_cluster) | 2D kernel |
| Harlequin 174 | Beckmann–Coulomb flow | [`projects/174`](../projects/174_beckmann_coulomb_flow) | 2D kernel |
| Harlequin 175 | Bohmian pilot-wave flow | [`projects/175`](../projects/175_bohmian_pilot_wave) | 2D kernel |
| Harlequin 178 | Attenuated phase-shift mask | [`projects/178`](../projects/178_att_psm_interference) | 2D kernel |
| Harlequin 179 | Inverse lithography mask | [`projects/179`](../projects/179_litho_ilt_deconvolution) | 2D kernel |
| Harlequin 180 | Pupil steering and spacers | [`projects/180`](../projects/180_smo_sadp_spacers) | 2D kernel |
| Harlequin 185 | ALD/ALE conformal shell peeling | [`projects/185`](../projects/185_ald_ale_conformal_shells) | 2D kernel |
| Baseline | NUTS, static HMC, random-walk Metropolis, tempered SMC | — | 2D kernels |

## Build and preview

Install Python 3, Node 22+, Rust with the `wasm32-unknown-unknown` target, and `wasm-bindgen-cli` 0.2.130. [Cargo.toml](rust/Cargo.toml) pins [Numenomics `v0.8.0`](https://github.com/Numenomics/numenomics/releases/tag/v0.8.0).

```bash
./build.sh
for f in web/*.js; do node --check "$f"; done
node scripts/check-geometry.mjs
node scripts/check-marginals.mjs
python3 -m http.server 8787 --directory web
```

Open [localhost on port 8787](http://localhost:8787). The build runs the Rust release tests and writes the WebAssembly module and bindings to `web/pkg/`, which Git ignores. The [deployment workflow](../.github/workflows/deploy-cloudflare.yml) rebuilds and checks the bundle on pushes to `main`.

To test against a local Numenomics checkout, run:

```bash
NUMENOMICS_PATH=/path/to/numenomics ./scripts/check-wasm-against-local-numenomics.sh
```

For benchmarks, see [apin](https://apin.numenomics.com).
