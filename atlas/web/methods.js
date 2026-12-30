// Ordered as in the catalog. app.js groups the keys into families.
export const METHODS = [
  {
    key: "rwm",
    geometry: "Gaussian jumps",
    name: "Random-walk Metropolis",
    short: "RWM",
    engine: false,
    params: [
      {
        label: "Proposal scale",
        min: 0.05,
        max: 3,
        step: 0.05,
        def: 0.6,
      },
    ],
    summary:
      "Proposes a random Gaussian jump from the current point. Moves to higher density are always accepted; moves to lower density are accepted with probability π(y) / π(x).",
    formula: "α = min(1, π(y) / π(x))",
  },
  {
    key: "hmc",
    geometry: "Leapfrog path",
    name: "Static HMC",
    short: "HMC",
    engine: false,
    params: [
      {
        label: "Step size ε",
        min: 0.02,
        max: 0.6,
        step: 0.02,
        def: 0.16,
      },
      {
        label: "Leapfrog steps L",
        min: 1,
        max: 40,
        step: 1,
        def: 12,
      },
    ],
    summary:
      "Draws a random momentum and simulates Hamiltonian dynamics with fixed leapfrog steps. A Metropolis check on the energy error ΔH decides whether to accept the endpoint.",
    formula: "H(q, p) = −log π(q) + ½‖p‖²,  α = min(1, e<sup>−ΔH</sup>)",
  },
  {
    key: "nuts",
    geometry: "Trajectory tree",
    name: "No-U-Turn Sampler",
    short: "NUTS",
    engine: false,
    params: [
      {
        label: "Step size ε",
        min: 0.04,
        max: 0.45,
        step: 0.02,
        def: 0.16,
      },
      {
        label: "Max tree depth",
        min: 2,
        max: 8,
        step: 1,
        def: 5,
      },
    ],
    summary:
      "Extends a Hamiltonian trajectory forward and backward by doubling, then stops as soon as the path starts turning back on itself.",
    formula: "(q<sup>+</sup> − q<sup>−</sup>) · p<sup>±</sup> &lt; 0  stops the tree",
  },
  {
    key: "mams",
    geometry: "Adapted scales",
    name: "Microcanonical sampler (MAMS)",
    short: "MAMS",
    engine: true,
    params: [
      {
        label: "Target acceptance",
        min: 0.5,
        max: 0.95,
        step: 0.05,
        def: 0.75,
      },
      {
        label: "Steps (0 for auto)",
        min: 0,
        max: 24,
        step: 1,
        def: 0,
      },
    ],
    summary:
      "Moves a particle at constant speed while the density gradient steers its direction toward higher probability.",
    formula: "u̇ = (I − uuᵀ) ∇log π(x) / (d − 1),  ẋ = u,  ‖u‖ = 1",
  },
  {
    key: "slice_billiards",
    geometry: "Water line",
    name: "Slice billiards",
    short: "Slice billiards",
    engine: false,
    params: [
      {
        label: "Step scale",
        min: 0.05,
        max: 3,
        step: 0.05,
        def: 0.5,
      },
      {
        label: "Flights per draw",
        min: 1,
        max: 60,
        step: 1,
        def: 12,
      },
    ],
    summary:
      "Draws a random density threshold and sends a particle flying across the region above it, bouncing elastically off the boundary. Every point inside the slice is equally likely, so no accept-reject step is needed.",
    formula: "log y = log π(x) − Exp(1),  v′ = v − 2 (v·g) g / ‖g‖² where π(x + v) &lt; y",
  },
  {
    key: "snell_billiard",
    geometry: "Glass panes",
    name: "Snell billiard",
    short: "Snell billiard",
    engine: false,
    params: [
      {
        label: "Flight time T",
        min: 0.5,
        max: 5,
        step: 0.1,
        def: 2.5,
      },
      {
        label: "Optical strength β",
        min: 0.05,
        max: 1,
        step: 0.05,
        def: 0.35,
      },
    ],
    summary:
      "Cuts the plane into panes of glass, each with one flat potential from a frozen pilot. A ray flies straight inside a pane, then refracts or reflects totally at each facet. No gradient is needed, and one density reading at the end corrects the glass.",
    formula: "pₙ′ = sign(pₙ) √(pₙ² − 2Δ) if ½pₙ² &gt; Δ, else −pₙ,  α = min(1, e<sup>−Δ(U − Û)</sup>)",
  },
  {
    key: "bps",
    geometry: "Linear flights",
    name: "Bouncy particle sampler",
    short: "Bouncy particle",
    engine: false,
    params: [
      {
        label: "Velocity refresh rate",
        min: 0,
        max: 4,
        step: 0.1,
        def: 1,
      },
      {
        label: "Time between draws",
        min: 0.1,
        max: 2,
        step: 0.1,
        def: 0.5,
      },
    ],
    summary:
      "Flies in a straight line until a Poisson clock triggers a bounce off the density gradient. Moving into lower density raises the bounce rate, turning the particle back toward the bulk.",
    formula: "λ(t) = max(0, −v · ∇log π(x + t v)),  v′ = v − 2 (v·g) g / ‖g‖² at a bounce",
  },
  {
    key: "sticky_zigzag",
    geometry: "Velocity flips",
    name: "Windowed sticky Zig-Zag",
    short: "Sticky Zig-Zag",
    engine: false,
    params: [
      {
        label: "Window Δ",
        min: 0.02,
        max: 0.5,
        step: 0.01,
        def: 0.1,
      },
      {
        label: "Stickiness κ",
        min: 0,
        max: 1,
        step: 0.05,
        def: NaN,
      },
    ],
    summary:
      "Moves each coordinate at constant speed ±1 and flips its sign when climbing into lower density. With positive stickiness κ, a coordinate pauses at zero for an exponential wait time to produce exact zeros.",
    formula:
      "λ<sub>i</sub>(t) = [v<sub>i</sub> ∂<sub>i</sub>Ψ(x(t))]<sup>+</sup>,  stick at x<sub>i</sub> = 0, release ~ Exp(κ<sub>i</sub>)",
  },
  {
    key: "smc",
    geometry: "Weighted particles",
    name: "Tempered sequential Monte Carlo",
    short: "Tempered SMC",
    engine: false,
    params: [
      {
        label: "Particles",
        min: 32,
        max: 1024,
        step: 32,
        def: 256,
      },
      {
        label: "Target ESS overlap",
        min: 0.2,
        max: 0.95,
        step: 0.05,
        def: 0.6,
      },
    ],
    summary:
      "Starts a particle cloud on a broad reference distribution and anneals β from 0 to 1. At each step, it reweights the cloud, resamples when effective sample size drops too low, and moves every particle with random-walk sweeps.",
    formula: "π<sub>β</sub> ∝ q<sup>1−β</sup> π<sup>β</sup>,  w ← w (π/q)<sup>Δβ</sup>,  ESS = (Σw)² / Σw²",
  },
  {
    key: "svgd",
    geometry: "Interacting particles",
    name: "Stein variational gradient descent",
    short: "SVGD",
    engine: false,
    params: [
      {
        label: "Particles",
        min: 5,
        max: 200,
        step: 5,
        def: 80,
      },
      {
        label: "Updates per run",
        min: 10,
        max: 600,
        step: 10,
        def: 200,
      },
    ],
    summary:
      "Moves a set of particles together with deterministic updates: gradients pull particles toward high density while a kernel term pushes neighbors apart so they spread across the posterior. With a finite particle count, the result is an approximation.",
    formula: "φ(x) = (1/n) Σ<sub>j</sub> [k(x<sub>j</sub>, x) ∇log π(x<sub>j</sub>) + ∇<sub>x<sub>j</sub></sub> k(x<sub>j</sub>, x)]",
  },
  {
    key: "nested",
    geometry: "Live points",
    name: "Nested sampling",
    short: "Nested sampling",
    engine: false,
    params: [
      {
        label: "Live points",
        min: 50,
        max: 400,
        step: 25,
        def: 150,
      },
      {
        label: "Walk steps per replacement",
        min: 2,
        max: 30,
        step: 1,
        def: 12,
      },
    ],
    summary:
      "Draws live points uniformly over the box under the 3D surface, then repeatedly replaces the lowest-density point with a new point inside its density contour. Each discarded point weights a shrinking shell of prior volume, yielding both posterior draws and an evidence estimate.",
    formula:
      "w<sub>i</sub> = L<sub>i</sub> (X<sub>i−1</sub> − X<sub>i</sub>),  X<sub>i</sub> = e<sup>−i/N</sup>,  Z ≈ A Σ w<sub>i</sub>",
  },
  {
    key: "flat_histogram",
    geometry: "Energy bands",
    name: "Flat-histogram walk (Wang–Landau)",
    short: "Flat histogram",
    engine: false,
    params: [
      {
        label: "Local step",
        min: 0.05,
        max: 3,
        step: 0.05,
        def: 0.5,
      },
    ],
    summary:
      "Adds a penalty to frequently visited energy bands until the walker spends equal time across all energies and crosses barriers freely. Once the penalty freezes, importance weights remove the bias to recover the posterior.",
    formula: "π̃(x) ∝ π(x) e<sup>V(U(x))</sup>,  V(E) ← V(E) − f on each visit,  w ∝ e<sup>−V(U(x))</sup>",
  },
  {
    key: "teleport",
    geometry: "Reflections",
    name: "Mode teleportation",
    short: "Teleportation",
    engine: false,
    params: [
      {
        label: "Share of moves that teleport",
        min: 0,
        max: 0.9,
        step: 0.05,
        def: 0.3,
      },
      {
        label: "HMC step size ε",
        min: 0.02,
        max: 0.6,
        step: 0.02,
        def: 0.15,
      },
    ],
    summary:
      "Alternates local HMC moves with mirror reflections across the midplane between pairs of discovered modes. Because each reflection is its own inverse and preserves volume, the acceptance probability is simply the density ratio.",
    formula: "R(x) = x − 2 n nᵀ(x − m),  α = min(1, π(R x) / π(x))",
  },
  {
    key: "kelvin_mobius",
    geometry: "Curved mirrors",
    name: "Kelvin–Möbius kaleidoscope",
    short: "Kelvin–Möbius",
    engine: false,
    params: [
      {
        label: "Share of reflections",
        min: 0.05,
        max: 0.8,
        step: 0.05,
        def: 0.5,
      },
      {
        label: "Local step size",
        min: 0.1,
        max: 1.5,
        step: 0.05,
        def: 0.9,
      },
    ],
    summary:
      "Reflects points in a few circular mirrors, chosen on a frozen pilot, and takes random-walk steps in between. Unlike a flat mirror, a circular one changes scale, so one jump can join a narrow neck to a wide mouth.",
    formula: "x′ = c + R² (x − c) / ‖x − c‖²,  α = min(1, π(x′) / π(x) · (R / ‖x − c‖)⁴)",
  },
  {
    key: "mbar",
    geometry: "Temperature path",
    name: "MBAR path bridge",
    short: "MBAR bridge",
    engine: true,
    params: [
      {
        label: "Anchor temperatures",
        min: 2,
        max: 5,
        step: 1,
        def: 3,
      },
      {
        label: "Lowest η",
        min: 0.1,
        max: 0.9,
        step: 0.05,
        def: 0.3,
      },
    ],
    summary:
      "Runs NUTS chains across a ladder of temperatures η from a flatter target up to η = 1. MBAR pools all chains and computes importance weights for the full posterior.",
    formula:
      "w<sub>i</sub>(η) ∝ e<sup>η ℓ(θ<sub>i</sub>)</sup> / Σ<sub>k</sub> N<sub>k</sub> e<sup>η<sub>k</sub> ℓ(θ<sub>i</sub>) − f<sub>k</sub></sup>,  R(η̂*) = 1",
  },
  {
    key: "pathfinder",
    geometry: "Optimizer paths",
    name: "Multi-path Pathfinder",
    short: "Pathfinder",
    engine: false,
    params: [
      {
        label: "Optimizer paths",
        min: 1,
        max: 12,
        step: 1,
        def: 4,
      },
    ],
    summary:
      "Runs quasi-Newton optimization from several starts, fitting a local Gaussian from the BFGS curvature at each step. Keeps the highest-ELBO Gaussian from each path as a mixture proposal and corrects its draws with importance weights.",
    formula: "ELBO = E<sub>q</sub>[log π(x) − log q(x)],  w = π / q",
  },
  {
    key: "psis_is",
    geometry: "Student-t chart",
    name: "Hurwitz-debiased PSIS",
    short: "HZ-PSIS",
    engine: true,
    params: [
      {
        label: "Proposal inflation",
        min: 0.3,
        max: 6,
        step: 0.1,
        def: 1.6,
      },
      {
        label: "Proposal ν",
        min: 1,
        max: 60,
        step: 1,
        def: 5,
      },
    ],
    summary:
      "Draws from a Laplace-fitted Student-t proposal and fits a generalized Pareto distribution to the largest importance weights. Smoothing those tail weights lowers variance, and the shape parameter k̂ flags when the proposal is unreliable.",
    formula:
      "w̃<sub>(S−M+j)</sub> = u + F<sup>−1</sup><sub>k̂,σ̂</sub>((j − δ)/M),  δ = ½ → δ<sub>reg</sub> as k̂ passes 0.68",
  },
  {
    key: "jet_is",
    geometry: "Radial probes",
    name: "Jet-IS",
    short: "Jet-IS",
    engine: true,
    params: [
      {
        label: "Charts (max)",
        min: 1,
        max: 16,
        step: 1,
        def: 8,
      },
      {
        label: "Radial scale cap",
        min: 0.5,
        max: 8,
        step: 0.5,
        def: 8,
      },
    ],
    summary:
      "Fires random rays from discovered mode centers and uses a fourth-order Taylor jet along each ray to build a radial Student-t proposal, then weights draws across charts with a partition of unity.",
    formula: "θ = c + r L u,  r ~ t<sub>3</sub>(r*, s*) from the 4-jet of log π(c + t L u)",
  },
  {
    key: "laguerre_sdot",
    geometry: "Laguerre cells",
    name: "Laguerre SDOT",
    short: "Laguerre SDOT",
    engine: false,
    params: [
      {
        label: "Laguerre sites K",
        min: 4,
        max: 24,
        step: 1,
        def: 12,
      },
      {
        label: "Dual iterations",
        min: 10,
        max: 120,
        step: 1,
        def: 60,
      },
    ],
    summary:
      "Partitions the posterior into Laguerre cells and adjusts their dual potentials until each cell holds equal mass, then fits an anisotropic Gaussian per cell to form an importance proposal.",
    formula: "q(x) = Σ w<sub>k</sub> N(x | m<sub>k</sub>, Σ<sub>k</sub>), w = π / q",
  },
  {
    key: "fermi_sea",
    geometry: "Probe field",
    name: "Fermi Sea",
    short: "Fermi Sea",
    engine: false,
    params: [
      {
        label: "Exclusion length",
        min: 0.025,
        max: 0.1,
        step: 0.001,
        def: 0.063,
      },
      {
        label: "Extra probes",
        min: 16,
        max: 112,
        step: 8,
        def: 112,
      },
    ],
    summary:
      "Places density probes sequentially with a repulsive kernel so new probes avoid already-measured regions, then builds a tiled importance proposal from the probe values.",
    formula: "Kᵢⱼ = aᵢ aⱼ exp(−‖uᵢ − uⱼ‖² / 2ℓ²),   w ∝ π / q",
  },
  {
    key: "inla",
    geometry: "Conditional slices",
    name: "Polished black-box INLA",
    short: "INLA",
    engine: true,
    params: [
      {
        label: "Particles per cloud",
        min: 32,
        max: 512,
        step: 32,
        def: 64,
      },
      {
        label: "Hyperparameter t ν",
        min: 2,
        max: 30,
        step: 1,
        def: 5,
      },
    ],
    summary:
      "Splits the coordinates into a hyperparameter and a latent variable, fitting a Student-t marginal and conditional proposal. Importance weights correct the fit, and heavy tails (k̂ ≥ 0.7) trigger an independence Metropolis polish.",
    formula: "q(φ, x) = q(φ) q(x | φ), w = π / q",
  },
  {
    key: "crown_os",
    geometry: "Interval cells",
    name: "CROWN-OS*",
    short: "CROWN-OS*",
    engine: true,
    params: [
      {
        label: "Cells",
        min: 16,
        max: 4096,
        step: 16,
        def: 1024,
      },
      {
        label: "Tilted envelopes",
        type: "toggle",
        def: 0,
      },
    ],
    summary:
      "Splits a box around the whole posterior into cells and uses interval arithmetic to prove upper and lower density bounds on each cell. Rejection sampling under the certified upper envelope produces exact, independent draws. Outside the view the cells widen geometrically: they are equal steps in a stretched coordinate u.",
    formula:
      "π(x) |dx/du| ≤ e<sup>aᵀu + c</sup> on each cell B<sub>k</sub>,  Z ∈ [Σ Z<sub>k</sub><sup>lo</sup>, Σ Z<sub>k</sub><sup>hi</sup>]",
  },
  {
    key: "beckmann_coulomb",
    geometry: "Falling charges",
    name: "Beckmann–Coulomb flow",
    short: "Beckmann–Coulomb",
    engine: false,
    params: [
      {
        label: "Launch height z₀",
        min: 1,
        max: 6,
        step: 0.1,
        def: 3,
        live: true,
      },
      {
        label: "Charge depth ε",
        min: 0.02,
        max: 0.5,
        step: 0.01,
        def: 0.15,
        live: true,
      },
    ],
    summary:
      "Drops particles from a plane above the posterior along the electric field of charges placed on a frozen pilot. The field lines land in proportion to the charge. The exact volume change of each numerical step gives an importance weight. Switch to 3D to watch them fall.",
    formula: "dx/dz = Eₓ / E<sub>z</sub>,  E = Σ qₖ r / ‖r‖³,  w = π(x) |det ∂x/∂x₀| / q₀(x₀)",
  },
  {
    key: "att_psm",
    geometry: "Wave amplitudes",
    name: "Attenuated phase-shift mask",
    short: "Phase-shift mask",
    engine: false,
    params: [
      {
        label: "Phase shift φ",
        min: 0,
        max: 3.14,
        step: 0.01,
        def: 3.14,
        live: true,
      },
      {
        label: "Defensive tail ε",
        min: 0.01,
        max: 0.25,
        step: 0.01,
        def: 0.08,
        live: true,
      },
    ],
    summary:
      "Proposes from the intensity of a wave instead of a sum of bumps. Lobes in opposite phase cancel and leave a dark trough, which no mixture with positive weights can do. Drag φ from 0 to π to watch the troughs open.",
    formula: "q(x) = (1 − ε) |Σ cₖ e<sup>iφₖ</sup> √gₖ(x)|² / Z + ε t(x),  Z = Σ cⱼcₖ cos(φⱼ − φₖ) Gⱼₖ",
  },
  {
    key: "litho_ilt",
    geometry: "Mask pixels",
    name: "Inverse lithography mask",
    short: "Inverse lithography",
    engine: false,
    params: [
      {
        label: "Blur σ",
        min: 0.15,
        max: 1,
        step: 0.05,
        def: 0.4,
        live: true,
      },
      {
        label: "Mask corrections",
        min: 0,
        max: 50,
        step: 1,
        def: 20,
        live: true,
      },
    ],
    summary:
      "A kernel density estimate prints the pilot through a blurry lens and comes out too wide. This method corrects the pixels of the mask until the blurred print matches the pilot. At 0 corrections it is the plain estimate. Drag up to sharpen it.",
    formula: "q = K<sub>σ</sub> ∗ m,  mⱼ ← mⱼ Σᵢ wᵢ K<sub>σ</sub>(xᵢ − yⱼ) / q(xᵢ),  w = π / q",
  },
  {
    key: "smo_sadp",
    geometry: "Mandrel & spacers",
    name: "Pupil steering and spacers",
    short: "Pupil & spacers",
    engine: false,
    params: [
      {
        label: "Spacer distance δ",
        min: 0,
        max: 1.5,
        step: 0.05,
        def: 0.55,
        live: true,
      },
      {
        label: "Collar width",
        min: 0.25,
        max: 0.85,
        step: 0.05,
        def: 0.7,
        live: true,
      },
    ],
    summary:
      "Reads the diffraction pattern of a frozen pilot. Strong poles steer lobes onto separate modes. Otherwise it fits a curve through the mass, the mandrel, and grows a spacer along each wall. The collar stays inside the curve's reach, so the density is exact.",
    formula: "Φ(t, r) = γ(t) + r n(t),  |det DΦ| = ‖γ′(t)‖ |1 − κ(t) r|,  w = π / q",
  },
  {
    key: "cascade_v08",
    geometry: "WALNUTS path & basins",
    name: "Cascade v0.8 · Two-Layer Adaptive",
    short: "Cascade v0.8",
    engine: true,
    params: [
      {
        label: "Route",
        type: "choice",
        def: 0,
        options: [
          [0, "Automatic"],
          [1, "Adaptive WALNUTS"],
          [2, "Frozen Student-t IMH"],
          [3, "Multi-Chart Bridge"],
          [4, "Split-Harmonic ROW-MHMC"],
        ],
      },
      {
        label: "Symmetry & funnel conditioning",
        type: "toggle",
        def: 1,
      },
    ],
    summary:
      "Multi-start scouts map posterior basins and fold exact coordinate symmetries. Verified heavy-tailed, multimodal, or Gaussian targets route to specialized kernels; other targets run e-value basin screening, funnel conditioning, Fisher preconditioning, and bounded soft-randomized WALNUTS.",
    formula: "M_G⁻¹ = |G|⁻¹ ∑_{g∈G} Q_g M⁻¹ Q_gᵀ,  a_j = [1 + (e_j / δ)⁶]⁻¹",
  },
  {
    key: "cascade_v04",
    geometry: "Frozen map",
    name: "Cascade v0.4 · Frozen Transport",
    short: "Cascade v0.4",
    engine: true,
    params: [
      {
        label: "Pilot draws",
        min: 100,
        max: 1000,
        step: 50,
        def: 500,
      },
      {
        label: "Shell family",
        type: "choice",
        def: 0,
        options: [
          [0, "Conditional shell"],
          [1, "Cloud mixture"],
          [2, "Affine Gaussian"],
        ],
      },
    ],
    summary:
      "Runs a NUTS pilot chain, fits a fixed transport map to the pilot cloud, and uses it to propose independent jumps corrected by a Metropolis test.",
    formula: "α = min(1, π(y) q(x) / (π(x) q(y)))",
  },
  {
    key: "reparam_hmc",
    geometry: "Coordinate grid",
    name: "Compiler reparameterization",
    short: "Reparam NUTS",
    engine: true,
    params: [
      {
        label: "Target acceptance δ",
        min: 0.6,
        max: 0.95,
        step: 0.05,
        def: 0.8,
      },
      {
        label: "Max tree depth",
        min: 2,
        max: 10,
        step: 1,
        def: 8,
      },
    ],
    summary:
      "Applies an analytic change of coordinates to straighten ridges or flatten funnels, runs NUTS in the flattened space, and maps each draw back to the original coordinates.",
    formula: "θ = T(z),  log π̃(z) = log π(T(z)) + log |det DT(z)|",
  },
  {
    key: "coalescence",
    geometry: "Coupled paths",
    name: "Coalescence unbiased HMC",
    short: "CE-HMC",
    engine: true,
    params: [
      {
        label: "Lag L",
        min: 1,
        max: 12,
        step: 1,
        def: 4,
      },
      {
        label: "HMC share",
        min: 0,
        max: 1,
        step: 0.05,
        def: 0.5,
      },
    ],
    summary:
      "Runs two lagged chains with coupled randomness until they meet at the exact same point. Their differences before meeting remove finite-run bias from expectation estimates.",
    formula: "H = h(X<sub>k</sub>) + Σ<sub>t=k+L</sub><sup>τ−1</sup> [h(X<sub>t</sub>) − h(Y<sub>t−L</sub>)]",
  },
  {
    key: "speculative",
    geometry: "Draft paths",
    name: "Speculative parallel-in-time HMC",
    short: "Speculative HMC",
    engine: true,
    params: [
      {
        label: "Lookahead K",
        min: 1,
        max: 16,
        step: 1,
        def: 8,
      },
      {
        label: "Draft steps L",
        min: 1,
        max: 20,
        step: 1,
        def: 6,
      },
    ],
    summary:
      "Uses a quadratic Laplace surrogate to draft several HMC moves ahead, then verifies the batch in parallel against the true density and discards every draft after the first rejection.",
    formula: "αᵢ = min(1, exp(−ΔHᵢ))",
  },
  {
    key: "levy_curl",
    geometry: "Curl field",
    name: "Lévy-curl transport",
    short: "Lévy-curl",
    engine: true,
    params: [
      {
        label: "Stability α",
        min: 1.1,
        max: 2,
        step: 0.05,
        def: 1.6,
      },
      {
        label: "Curl strength",
        min: 0,
        max: 3,
        step: 0.1,
        def: 0.8,
      },
    ],
    summary:
      "Transports antithetic particle pairs with a curl drift that orbits along density contours and heavy-tailed Lévy steps that can jump across wide gaps.",
    formula: "x′ = x + (½h²I + hJ)∇log π<sub>β</sub>(x) + h ξ,  h = h<sub>0</sub>√S, S ~ (α/2)-stable",
  },
];
