// Method catalogue: names, provenance, slider ranges and the explanation shown on the page.
// The engine decides which keys exist; entries here only describe them.
// `group` sets the index section. `num` is the paper number shown in the index.

export const GROUPS = [
  { key: 'flagship', title: 'Flagship' },
  { key: 'paper', title: 'From the papers' },
  { key: 'baseline', title: 'Baselines' },
];

export const METHODS = [
  {
    key: 'nuts', name: 'No-U-Turn Sampler', short: 'NUTS', group: 'baseline', source: 'Baseline', tier: 'T2',
    params: [
      { label: 'Step size ε', min: 0.04, max: 0.45, step: 0.02, def: 0.16 },
      { label: 'Max tree depth', min: 2, max: 8, step: 1, def: 5 },
    ],
    summary: 'HMC that grows its trajectory in both directions until the path starts to turn back.',
    body: '<p>Each draw starts with a random momentum. The tree doubles, each time in a random direction, adding 2<sup>depth</sup> leapfrog steps to the forward or backward end.</p><p>Building stops when any sub-span makes a U-turn, when the energy error passes 1000 (a divergence), or at the depth limit. The next state is picked from the trajectory in proportion to its weight.</p>',
    formula: '(q<sup>+</sup> − q<sup>−</sup>) · p<sup>±</sup> &lt; 0 &nbsp;stops the tree',
    legend: [
      { ink: 'primary', label: 'Forward branch' },
      { ink: 'secondary', label: 'Backward branch' },
      { ink: 'focus', label: 'U-turn chord and momentum' },
      { ink: 'accept', label: 'Current pick' },
      { ink: 'reject', label: 'Divergence or no move' },
      { ink: 'ghost', label: 'Recent trajectories that did not move' },
    ],
  },
  {
    key: 'hmc', name: 'Static HMC', short: 'HMC', group: 'baseline', source: 'Baseline', tier: 'T2',
    params: [
      { label: 'Step size ε', min: 0.02, max: 0.6, step: 0.02, def: 0.16 },
      { label: 'Leapfrog steps L', min: 1, max: 40, step: 1, def: 12 },
    ],
    summary: 'Hamiltonian dynamics for a fixed number of leapfrog steps, then a Metropolis test on the energy error.',
    body: '<p>A random momentum is drawn, and the position slides along the posterior for exactly <i>L</i> steps of size <i>ε</i>. The endpoint is kept with probability min(1, e<sup>−ΔH</sup>).</p><p>With a fixed <i>L</i> the path often doubles back or overshoots. On the stiff Gaussian, any <i>ε</i> above twice the short-axis scale makes the integrator unstable.</p>',
    formula: 'H(q, p) = −log π(q) + ½‖p‖², &nbsp;α = min(1, e<sup>−ΔH</sup>)',
    legend: [
      { ink: 'primary', label: 'Leapfrog path' },
      { ink: 'focus', label: 'Momentum' },
      { ink: 'accept', label: 'Accepted endpoint' },
      { ink: 'reject', label: 'Rejected path', dashed: true },
      { ink: 'ghost', label: 'Last three rejections', dashed: true },
    ],
  },
  {
    key: 'rwm', name: 'Random-walk Metropolis', short: 'RWM', group: 'baseline', source: 'Baseline', tier: 'T2',
    params: [{ label: 'Proposal scale', min: 0.05, max: 3, step: 0.05, def: 0.6 }],
    summary: 'Propose a Gaussian jump, keep it with probability given by the density ratio.',
    body: '<p>The oldest MCMC method and the slowest here. It uses no gradients, so it cannot see which way the posterior bends, and the steps must be small enough to land in the typical set.</p>',
    formula: 'α = min(1, π(y) / π(x))',
    legend: [
      { ink: 'primary', label: 'Recent path' },
      { ink: 'frame', label: 'Proposal (2σ)', dashed: true },
      { ink: 'focus', label: 'Proposed point' },
      { ink: 'accept', label: 'Accepted' },
      { ink: 'reject', label: 'Rejected' },
    ],
  },
  {
    key: 'jet_is', name: 'Jet-IS', short: 'Jet-IS', num: '01', group: 'paper', source: 'Paper 01', tier: 'T2', engine: 'numenomics_algo::jet_sheaf',
    params: [
      { label: 'Charts (max)', min: 1, max: 16, step: 1, def: 8 },
      { label: 'Radial scale cap', min: 0.5, max: 8, step: 0.5, def: 8 },
    ],
    summary: 'Rays fan out from each mode. A fourth-order Taylor expansion along each ray decides how far out to sample.',
    body: '<p>The page finds the modes and gives each one a chart. For every draw the engine picks a chart and a random direction, expands log π to fourth order along that ray, and turns the expansion into a Student-<i>t</i> distribution on the distance. A partition of unity over the charts keeps the weights exact.</p><p>It does well where the mass is roughly elliptical around each mode, as on four modes and ring of eight. On curved targets one expansion at the centre misses the bend, and the weights turn heavy-tailed. Unlike the paper, the engine has no Halley step in log-radius and no sinh-arcsinh tails yet.</p>',
    formula: 'θ = c + r L u, &nbsp;r ~ t<sub>3</sub>(r*, s*) from the 4-jet of log π(c + t L u)',
    legend: [
      { ink: 'frame', label: 'Charts (Laplace fit)' },
      { ink: 'secondary', label: 'Recent rays' },
      { ink: 'focus', label: 'Latest ray' },
      { ink: 'accept', label: 'Latest point' },
      { ink: 'ghost', label: 'Mode search' },
    ],
  },
  {
    key: 'levy_curl', name: 'Lévy-curl transport', short: 'Lévy-curl', num: '04', group: 'paper', source: 'Paper 04', tier: 'T0', engine: 'numenomics_algo::levy_curl',
    params: [
      { label: 'Stability α', min: 1.1, max: 2, step: 0.05, def: 1.6 },
      { label: 'Curl strength', min: 0, max: 3, step: 0.1, def: 0.8 },
    ],
    summary: 'An annealed bridge from a Gaussian to the target, with a rotating drift and occasional long jumps.',
    body: '<p>Pairs of mirrored particles start in a Gaussian base and move through 16 temperatures toward the target. Each move is a Metropolis-adjusted step whose drift adds a rotation <i>J</i> of the gradient and whose size is scaled by a stable random variable, so some steps are long jumps. The weights are exact annealed-importance weights, so the evidence estimate is unbiased.</p><p>The paper is a negative result: in its 10D study neither the jumps nor the curl beat the plain annealed bridge. The picture shows both mechanisms clearly. It does not make them better.</p>',
    formula: 'x′ = x + (½h²I + hJ)∇log π<sub>β</sub>(x) + h ξ, &nbsp;h = h<sub>0</sub>√S, S ~ (α/2)-stable',
    legend: [
      { ink: 'field', label: 'Curl field J∇log π' },
      { ink: 'frame', label: 'Base distribution' },
      { ink: 'focus', label: 'Latest pair, start to end' },
      { ink: 'secondary', label: 'Pair start and its mirror' },
      { ink: 'ghost', label: 'Earlier paths' },
      { ink: 'accept', label: 'Endpoint' },
    ],
  },
  {
    key: 'crown_os', name: 'CROWN-OS*', short: 'CROWN-OS*', num: '05', group: 'paper', source: 'Paper 05', tier: 'T1', engine: 'numenomics_algo::crown_os',
    params: [
      { label: 'Cells', min: 16, max: 4096, step: 16, def: 1024 },
      { label: 'Tilted envelopes', min: 0, max: 1, step: 1, def: 0 },
    ],
    summary: 'Boxes with proven bounds on the density give a certified interval for Z and exact independent draws.',
    body: '<p>The engine splits the view into boxes and bounds the density on each with interval arithmetic, always splitting where the bounds are furthest apart. An independent verifier re-checks every bound and sums them into a certified interval for <i>Z</i>. Only then does the engine draw, by rejection from the bounds, so every draw is exact.</p><p>The target here is the posterior cut off at the edges of the view. The draws are exact for that cut-off posterior, and the <i>Z</i> interval covers only the mass inside the view.</p>',
    formula: 'π(x) ≤ e<sup>aᵀx + c</sup> on each box B<sub>k</sub>, &nbsp;Z ∈ [Σ Z<sub>k</sub><sup>lo</sup>, Σ Z<sub>k</sub><sup>hi</sup>]',
    legend: [
      { ink: 'field', label: 'Boxes, shaded by mass' },
      { ink: 'focus', label: 'New boxes; box of the latest draw' },
      { ink: 'accept', label: 'Latest exact draw' },
      { ink: 'frame', label: 'Certified log Z' },
    ],
  },
  {
    key: 'psis_is', name: 'Hurwitz-debiased PSIS', short: 'HZ-PSIS', num: '14', group: 'paper', source: 'Paper 14', tier: 'T3', engine: 'numenomics_algo::importance + numenomics_diag::psis',
    params: [
      { label: 'Proposal inflation', min: 0.3, max: 6, step: 0.1, def: 1.6 },
      { label: 'Proposal ν', min: 1, max: 60, step: 1, def: 5 },
    ],
    summary: 'Importance sampling from a Student-t at the mode, with the largest weights replaced by a fitted Pareto tail.',
    body: '<p>The engine draws from a Student-<i>t</i> fitted at the highest mode and weights each draw by target over proposal. A few huge weights make the estimate noisy, so it fits a generalized Pareto distribution to the top <i>M</i> weights and replaces them with its quantiles. The fitted shape <i>k̂</i> says how far to trust the result: below 0.5 is reliable, 0.5 to 0.7 is slow, above 0.7 is unreliable.</p><p>When <i>k̂</i> is clearly above 0.68, plain smoothing is biased. The paper’s gate then moves the quantiles to a Hurwitz-zeta offset δ that removes most of that bias. The labels show how the share of a top weight changes.</p>',
    formula: 'w̃<sub>(S−M+j)</sub> = u + F<sup>−1</sup><sub>k̂,σ̂</sub>((j − δ)/M), &nbsp;δ = ½ → δ<sub>reg</sub> as k̂ passes 0.68',
    legend: [
      { ink: 'frame', label: 'Proposal (1, 2, 3 scales)' },
      { ink: 'secondary', label: 'Draws in the Pareto tail' },
      { ink: 'focus', label: 'Top weights, raw to smoothed' },
      { ink: 'primary', label: 'Latest draw' },
      { ink: 'ghost', label: 'Mode search, queued draws' },
    ],
  },
  {
    key: 'coalescence', name: 'Coalescence unbiased HMC', short: 'CE-HMC', num: '10', group: 'paper', source: 'Paper 10', tier: 'T0', engine: 'numenomics_algo::coalescence',
    params: [
      { label: 'Lag L', min: 1, max: 12, step: 1, def: 4 },
      { label: 'HMC share', min: 0, max: 1, step: 0.05, def: 0.5 },
    ],
    summary: 'Two coupled chains, L steps apart, run until they meet exactly. The meeting removes burn-in bias from the estimate.',
    body: '<p>The engine runs a chain <i>X</i> and a lagged copy <i>Y</i> with a coupled kernel. The kernel mixes synchronous HMC with reflection-maximal MALA. Once the chains meet, they move together for good.</p><p>Until they meet, the gap between them corrects the running average (the Glynn–Rhee estimator), so each pair gives an unbiased estimate of the posterior mean. The page replays each engine trace one step at a time. Pairs that have not met after 500 steps are censored.</p>',
    formula: 'H = h(X<sub>k</sub>) + Σ<sub>t=k+L</sub><sup>τ−1</sup> [h(X<sub>t</sub>) − h(Y<sub>t−L</sub>)]',
    legend: [
      { ink: 'primary', label: 'Chain X' },
      { ink: 'secondary', label: 'Lagged chain Y' },
      { ink: 'field', label: 'Gap between X and Y' },
      { ink: 'accept', label: 'Meeting point and unbiased mean' },
    ],
  },
  {
    key: 'speculative', name: 'Speculative parallel-in-time HMC', short: 'Speculative HMC', num: '11', group: 'paper', source: 'Paper 11', tier: 'T2', engine: 'numenomics_gpu::speculative_hmc',
    params: [
      { label: 'Lookahead K', min: 1, max: 16, step: 1, def: 8 },
      { label: 'Draft steps L', min: 1, max: 20, step: 1, def: 6 },
    ],
    summary: 'Drafts K HMC moves ahead with a cheap surrogate, checks them in one batch, and keeps the prefix that exact HMC would also have made.',
    body: '<p>A Gaussian surrogate fitted at the mode drafts K trajectories ahead without touching the posterior. The engine then evaluates every endpoint in one batch. On a GPU, that batch is the parallel part.</p><p>Drafts are committed up to the first one that exact HMC would have rejected. Everything after it started from the wrong state and is discarded. K changes the speed, not the posterior.</p>',
    formula: 'commit drafts 1…d−1, &nbsp;d = first i with u<sub>i</sub> &gt; e<sup>−ΔH<sub>i</sub></sup>',
    legend: [
      { ink: 'frame', label: 'Surrogate' },
      { ink: 'secondary', label: 'Drafts' },
      { ink: 'accept', label: 'Committed' },
      { ink: 'reject', label: 'First rejection' },
      { ink: 'focus', label: 'Disagreement' },
      { ink: 'ghost', label: 'Discarded drafts' },
      { ink: 'primary', label: 'Chain' },
    ],
  },
];

/** Fallback description for an engine key without a catalogue entry. */
export function describe(key) {
  return METHODS.find((m) => m.key === key) ?? {
    key, name: key, short: key, group: 'paper', source: '', tier: '', params: [],
    summary: '', body: '', formula: '', legend: [],
  };
}
