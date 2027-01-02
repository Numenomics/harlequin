// What the page says about each posterior and how both catalogs are grouped.
// Everything is keyed, so the order in Rust can change without breaking a caption.
export const POSTERIORS = {
  banana: ["x₂ ≈ 0.45(x₁² − 1)", "x₁ ∼ N(0, 1.6²),  x₂ | x₁ ∼ N(0.45(x₁² − 1), 0.35²)"],
  funnel: ["σ(x | y) = exp(y/2)", "y ∼ N(0, 1.35²),  x | y ∼ N(0, exp y)"],
  squiggle: ["x₂ ≈ 1.4 sin(1.5x₁)", "x₂ | x₁ ∼ N(1.4 sin(1.5x₁), 0.32²)"],
  stiff_gaussian: ["κ = 576", "σ₁ = 2.4,  σ₂ = 0.1,  κ = (σ₁/σ₂)² = 576"],
  student_t: ["ν = 1.8 · ρ = 0.72", "π(x) ∝ (1 + xᵀΣ⁻¹x / 1.8)^(−1.9),  ρ = 0.72"],
  donut: ["r ≈ 2.5", "log π(x) = −½((‖x‖ − 2.5) / 0.30)² + C"],
  two_moons: ["Two arcs · σ = 0.2", "π(x) ∝ exp(−‖x‖²/72) ∑ᵢ exp(−dᵢ(x)²/0.08)"],
  four_modes: ["K = 4 · unequal weights", "π(x) = ∑ᵢ wᵢ N(x | μᵢ, σᵢ² I),  ∑ᵢ wᵢ = 1"],
  induced_fit: ["K = 3 · aspect 7 : 1", "π = 0.36 π₁ + 0.34 π₂ + 0.30 π₃"],
  moire_lattice: ["Two cosine gratings", "log π = −‖x‖²/(2 × 1.4²) + 1.45 cos a₁ + 1.35 cos a₂ + C"],
  crossing_traces: ["logit u, logit v · 7 : 3", "v ≈ 0.5 ± 0.28 sin(2π(u + 0.08))"],
  phase_aliases: ["cos 2π(3u + v)", "log π(u,v) = 3 cos(2π(3u + v)) − ½((v − u² − 0.1)/0.09)² + C"],
  spike_slab: ["σ = 0.07, 1.6", "π(x) = ½ N(x | 0, 1.6² I) + ½ N(x | (1, −0.8), 0.07² I)"],
  logistic: ["β₁, β₂ · n = 16", "logit P(yᵢ = 1) = β₁aᵢ + β₂bᵢ"],
  bod: ["BOD · log θ₁, log θ₂", "E[y(t)] = θ₁(1 − exp(−θ₂ t))"],
  mixture: ["Mixture · μ₁, μ₂", "p(y) = ½ N(y | μ₁, σ²) + ½ N(y | μ₂, σ²)"],
  comb: ["f, A · n = 5", "E[y(t)] = A sin(2πft)"],
  gp_periodic: ["log p, log ℓ", "K(t,s) = exp(−2 sin²(π(t − s)/p) / ℓ²)"],
  fuzzed: ["Invertible flow · K = 2", "π(x) = p(z) / |det J(z)|,  x = f(z)"],
};

export const POSTERIOR_FAMILIES = [
  ["Curved, stiff, and heavy-tailed", ["banana", "funnel", "squiggle", "stiff_gaussian", "student_t", "donut"]],
  [
    "Several modes",
    ["two_moons", "four_modes", "induced_fit", "moire_lattice", "crossing_traces", "phase_aliases", "spike_slab"],
  ],
  ["From data", ["logistic", "bod", "mixture", "comb", "gp_periodic"]],
  ["Random", ["fuzzed"]],
];

export const METHOD_FAMILIES = [
  ["Markov chains", ["rwm", "hmc", "nuts", "mams", "lorentz_magnetic_hmc", "breathing_mass_barostat"]],
  ["Bouncing particles", ["slice_billiards", "snell_billiard", "bps", "sticky_zigzag", "lifted_ecmc_wolff_cluster"]],
  [
    "Populations and tempering",
    [
      "smc",
      "svgd",
      "nested",
      "flat_histogram",
      "kelvin_mobius",
      "bohmian_pilot_wave",
      "ring_polymer",
      "quark_chromodynamics",
      "zonotope_cftp",
    ],
  ],
  [
    "Fit, then draw",
    [
      "pathfinder",
      "jet_is",
      "laguerre_sdot",
      "fermi_sea",
      "inla",
      "crown_os",
      "beckmann_coulomb",
      "att_psm",
      "litho_ilt",
      "smo_sadp",
      "physarum_slime_mold",
      "romanesco_phyllotaxis",
      "ald_ale_conformal_shells",
    ],
  ],
  [
    "Numenomics engine",
    ["cascade_v08", "reparam_hmc", "coalescence", "levy_curl"],
  ],
];

// Links to entries removed from the catalog redirect to the closest remaining one.
const MOVED = {
  eight_schools: "funnel",
  motorcycle: "logistic",
  meta_d: "stiff_gaussian",
  ordinal: "logistic",
  neural_net: "mixture",
  miura_accordion: "squiggle",
  ring_of_eight: "four_modes",
  rosensweig_crown: "spike_slab",
  sota: "cascade_v08",
  cascade: "smc",
  cascade_v02: "cascade_v08",
  krylov_magnus: "hmc",
  sheaf_atlas: "laguerre_sdot",
  enzyme_catalysis: "kelvin_mobius",
  teleport: "kelvin_mobius",
  cascade_v04: "cascade_v08",
  mbar: "jet_is",
  psis_is: "jet_is",
  speculative: "cascade_v08",
};

export function indexOf(items, key, fallback) {
  const at = (k) => items.findIndex((v) => v.key === k);
  const id = at(MOVED[key] ?? key);
  return id < 0 ? at(fallback) : id;
}
