export const METHODS = [
  {
    key: "cascade_v08",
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
      "Multi-start scouts map basins and fold exact coordinate symmetries. Verified heavy-tailed, multimodal or Gaussian targets delegate to specialized kernels; remaining targets run e-value basin screening, funnel conditioning, Fisher preconditioning and bounded soft-randomized WALNUTS.",
    formula: "M_G⁻¹ = |G|⁻¹ ∑_{g∈G} Q_g M⁻¹ Q_gᵀ,  a_j = [1 + (e_j / δ)⁶]⁻¹",
  },
  {
    key: "sota",
    name: "Cascade v0.5 · SotaPlan",
    short: "Cascade v0.5",
    engine: true,
    params: [
      {
        label: "Route",
        type: "choice",
        def: 0,
        options: [
          [0, "Automatic"],
          [1, "WALNUTS-NUTS"],
          [2, "Split-Harmonic ROW-MHMC"],
          [3, "Multi-Chart Bridge"],
        ],
      },
      {
        label: "CGTT coordinate warp",
        type: "toggle",
        def: 1,
      },
    ],
    summary:
      "Pathfinder climbs from several points to find likely regions. SotaPlan checks how curvature changes, then freezes a coordinate map and a sampler for two chains.",
    formula: "θ = CGTT(c + Ly)",
  },
  {
    key: "cascade_v04",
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
      "A pilot chain traces the posterior. A fixed transport map proposes independent jumps. Metropolis corrects for the shape of the proposal.",
    formula: "α = min(1, π(y) q(x) / (π(x) q(y)))",
  },
  {
    key: "cascade",
    name: "Cascade v0.3 · TCE",
    short: "Cascade v0.3",
    engine: true,
    params: [
      {
        label: "Depth",
        type: "choice",
        def: 0,
        options: [
          [0, "Let the depth law decide"],
          [1, "Force Depth-1 IS (T = 0)"],
          [2, "Force tempered SMC (T ≥ 1)"],
        ],
      },
      {
        label: "T0 coupled tail",
        type: "toggle",
        def: 1,
      },
    ],
    summary:
      "Particle islands start from a common reference. A pilot estimates how many temperature steps they need to reach the posterior.",
    formula: "π<sub>β</sub> ∝ q<sup>1−β</sup> π<sup>β</sup>, 0 ≤ β ≤ 1",
  },
  {
    key: "cascade_v02",
    name: "Cascade v0.2 · Discrete Cascade",
    short: "Cascade v0.2",
    engine: true,
    params: [
      {
        label: "Route",
        type: "choice",
        def: 0,
        options: [
          [0, "Let the gate decide"],
          [1, "A: Tier-0 defensive IS"],
          [2, "B: Tier-1 radial jet IS"],
          [3, "C: Tempered SMC"],
          [4, "D: Flattened NUTS"],
          [5, "E: Flattened MAMS"],
          [6, "F: Suwa–Todo pool"],
        ],
      },
      {
        label: "Funnel probe and ridge shear",
        type: "toggle",
        def: 1,
      },
    ],
    summary:
      "A pilot tests a change of coordinates. The gate picks importance sampling, tempering or a Markov chain in the new coordinates.",
    formula:
      "θ = T(z) = T<sub>nc</sub> ∘ T<sub>aff</sub> ∘ T<sub>qtm</sub>(z),  log π̃(z) = log π(T(z)) + log |det DT(z)|",
  },
  {
    key: "mams",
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
    summary: "A particle travels at constant speed. The gradient bends its path toward higher density.",
    formula: "u̇ = (I − uuᵀ) ∇log π(x) / (d − 1),  ẋ = u,  ‖u‖ = 1",
  },
  {
    key: "nuts",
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
    summary: "NUTS grows a path in both directions. It stops adding branches when the path turns back on itself.",
    formula: "(q<sup>+</sup> − q<sup>−</sup>) · p<sup>±</sup> &lt; 0  stops the tree",
  },
  {
    key: "hmc",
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
      "Leapfrog steps trace a path with fresh momentum. The energy change sets the chance of accepting the endpoint.",
    formula: "H(q, p) = −log π(q) + ½‖p‖²,  α = min(1, e<sup>−ΔH</sup>)",
  },
  {
    key: "rwm",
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
      "A Gaussian jump can land uphill or downhill. The chain always accepts an uphill jump and sometimes accepts a downhill one.",
    formula: "α = min(1, π(y) / π(x))",
  },
  {
    key: "jet_is",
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
    summary: "Each ray starts near a mode. Four derivatives along the ray help the sampler choose how far to go.",
    formula: "θ = c + r L u,  r ~ t<sub>3</sub>(r*, s*) from the 4-jet of log π(c + t L u)",
  },
  {
    key: "levy_curl",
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
      "A rotating drift follows the contours. Occasional long jumps let a pair of particles reach distant regions.",
    formula: "x′ = x + (½h²I + hJ)∇log π<sub>β</sub>(x) + h ξ,  h = h<sub>0</sub>√S, S ~ (α/2)-stable",
  },
  {
    key: "crown_os",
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
      "The sampler splits the plot into boxes and bounds the mass in each. It draws from the upper envelope and rejects points above the density.",
    formula:
      "π(x) ≤ e<sup>aᵀx + c</sup> on each box B<sub>k</sub>,  Z ∈ [Σ Z<sub>k</sub><sup>lo</sup>, Σ Z<sub>k</sub><sup>hi</sup>]",
  },
  {
    key: "psis_is",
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
      "A Student-t proposal can give a few points most of the weight. A Pareto fit smooths the largest weights.",
    formula:
      "w̃<sub>(S−M+j)</sub> = u + F<sup>−1</sup><sub>k̂,σ̂</sub>((j − δ)/M),  δ = ½ → δ<sub>reg</sub> as k̂ passes 0.68",
  },
  {
    key: "krylov_magnus",
    name: "Krylov–Magnus HMC",
    short: "KM-HMC",
    engine: true,
    params: [
      {
        label: "Step h",
        min: 0.02,
        max: 2,
        step: 0.02,
        def: 0.5,
      },
      {
        label: "Steps n",
        min: 1,
        max: 40,
        step: 1,
        def: 8,
      },
    ],
    summary:
      "The sampler solves the quadratic part of the motion exactly. Short kicks account for the remaining force.",
    formula: "q̈ = −A(q − a) + r(q)",
  },
  {
    key: "reparam_hmc",
    name: "Compiler reparameterisation",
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
      "An analytic change of coordinates can straighten a ridge or open a funnel. NUTS runs in those coordinates and maps each draw back.",
    formula: "θ = T(z),  log π̃(z) = log π(T(z)) + log |det DT(z)|",
  },
  {
    key: "inla",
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
      "INLA fits a marginal density for one coordinate and a conditional density for the other. Heavy importance weights trigger a Metropolis correction.",
    formula: "q(φ, x) = q(φ) q(x | φ), w = π / q",
  },
  {
    key: "mbar",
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
      "Chains run at different temperatures. MBAR estimates how much each draw should count at the posterior temperature.",
    formula:
      "w<sub>i</sub>(η) ∝ e<sup>η ℓ(θ<sub>i</sub>)</sup> / Σ<sub>k</sub> N<sub>k</sub> e<sup>η<sub>k</sub> ℓ(θ<sub>i</sub>) − f<sub>k</sub></sup>,  R(η̂*) = 1",
  },
  {
    key: "bps",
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
      "A particle flies in a straight line. The farther downhill it travels, the more likely it is to bounce off a contour.",
    formula: "λ(t) = max(0, −v · ∇log π(x + t v)),  v′ = v − 2 (v·g) g / ‖g‖² at a bounce",
  },
  {
    key: "teleport",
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
      "Local HMC moves alternate with reflections between modes. The density ratio decides whether the chain keeps a jump.",
    formula: "R(x) = x − 2 n nᵀ(x − m),  α = min(1, π(R x) / π(x))",
  },
  {
    key: "nested",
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
      "Each replacement has to beat the lowest density among the live points. The discarded points carry the mass of successive shells.",
    formula:
      "w<sub>i</sub> = L<sub>i</sub> (X<sub>i−1</sub> − X<sub>i</sub>),  X<sub>i</sub> = e<sup>−i/N</sup>,  Z ≈ A Σ w<sub>i</sub>",
  },
  {
    key: "laguerre_sdot",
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
      "The sampler adjusts cell boundaries to balance their masses. Each cell contributes a Gaussian proposal.",
    formula: "q(x) = Σ w<sub>k</sub> N(x | m<sub>k</sub>, Σ<sub>k</sub>), w = π / q",
  },
  {
    key: "coalescence",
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
      "Two chains share randomness until their positions agree at a fixed lag. Their differences before the meeting correct the estimate of the mean.",
    formula: "H = h(X<sub>k</sub>) + Σ<sub>t=k+L</sub><sup>τ−1</sup> [h(X<sub>t</sub>) − h(Y<sub>t−L</sub>)]",
  },
  {
    key: "speculative",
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
      "A quadratic approximation drafts several HMC moves. One density check per proposal tells the sampler where to stop and discard the remaining drafts.",
    formula: "αᵢ = min(1, exp(−ΔHᵢ))",
  },
  {
    key: "fermi_sea",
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
    summary: "Nearby probes compete for space. The sampler uses the spread of the survivors to build a proposal.",
    formula: "Kᵢⱼ = aᵢ aⱼ exp(−‖uᵢ − uⱼ‖² / 2ℓ²),   w ∝ π / q",
  },
  {
    key: "sheaf_atlas",
    name: "Sheaf-glued local atlas",
    short: "Sheaf atlas",
    engine: false,
    params: [
      {
        label: "Charts (max K)",
        min: 1,
        max: 12,
        step: 1,
        def: 6,
      },
      {
        label: "Refinement rounds",
        min: 0,
        max: 4,
        step: 1,
        def: 2,
      },
    ],
    summary:
      "Overlapping Gaussian charts describe different parts of the posterior. A mixture combines them and importance weights correct the fit.",
    formula: "q(θ) = Σ π<sub>j</sub> N(θ | μ<sub>j</sub>, Σ<sub>j</sub>), w = π / q",
  },
  {
    key: "sticky_zigzag",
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
      "Coordinates move at constant speed between velocity flips. A coordinate can stay on an axis before it starts moving again.",
    formula:
      "λ<sub>i</sub>(t) = [v<sub>i</sub> ∂<sub>i</sub>Ψ(x(t))]<sup>+</sup>,  stick at x<sub>i</sub> = 0, release ~ Exp(κ<sub>i</sub>)",
  },
  {
    key: "enzyme_catalysis",
    name: "Enzymatic induced-fit",
    short: "Induced-Fit MCMC",
    engine: false,
    params: [
      {
        label: "Holo catalysis λ",
        min: 0.15,
        max: 0.85,
        step: 0.05,
        def: 0.68,
      },
      {
        label: "Induced-fit jump share",
        min: 0,
        max: 0.85,
        step: 0.05,
        def: 0.35,
      },
    ],
    summary:
      "A jump between basins rotates and rescales the local coordinates. The acceptance test accounts for the change in volume.",
    formula:
      "y = μ<sub>j</sub> + L<sub>j</sub> H<sub>α</sub> L<sub>i</sub><sup>−1</sup>(x − μ<sub>i</sub>),  Δlog|J| = log|det L<sub>j</sub> / det L<sub>i</sub>|",
  },
];
