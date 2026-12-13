// Method catalogue: names, provenance, settings and the explanation shown on the page.
// The engine decides which keys exist; entries here only describe them.
// `group` sets the index section. `num` is the paper or harlequin project number shown in the index.
// A setting is a slider by default; `type: 'choice'` (with `options`) renders a menu and
// `type: 'toggle'` a checkbox. The engine always receives a number.

export const GROUPS = [
  { key: 'flagship', title: 'Engine' },
  { key: 'paper', title: 'From the papers' },
  { key: 'harlequin', title: 'From harlequin (2D teaching demos)' },
  { key: 'baseline', title: 'Baselines (2D teaching demos)' },
];

export const METHODS = [
  {
    key: 'sota', name: 'Numenomics v0.5 · SotaPlan', short: 'SotaPlan v0.5', num: '16', group: 'flagship', source: 'Paper 16', tier: 'T2', engine: 'numenomics_vnext::sota::run_sota_with_plan',
    params: [
      { label: 'Draws per chain', min: 100, max: 1000, step: 50, def: 500 },
      {
        label: 'Route', type: 'choice', def: 0,
        options: [[0, 'Auto (engine routes)'], [1, 'WALNUTS-NUTS'], [2, 'Split-Harmonic ROW-MHMC'], [3, 'Multi-Chart Bridge']],
      },
    ],
    summary: 'The newest engine generation: it discovers the geometry in a budgeted warmup — Pathfinder basins, then a CGTT conditional-subspace pullback — freezes one routed kernel, and samples. The page replays its draws.',
    body: '<p><b>1. Pathfinder Basins.</b> Multi-path Pathfinder spends about a tenth of the evaluation budget finding basins and estimating their weights. <b>2. CGTT Subspace.</b> The engine checks whether the Hessian varies along a low-dimensional driver subspace. If it does, a multi-driver CGTT map pulls the target back to near-isotropic latent coordinates. A constant Hessian ends this search at Stage 0.</p><p><b>3. Frozen Kernel.</b> The engine chooses WALNUTS-enabled NUTS in whitened coordinates, split-harmonic ROW-MHMC with a fitted DPLR harmonic model for constant-Hessian targets, or a multi-chart residual bridge with radial tails and a DEO ladder for separated basins or heavy tails. An HZ-PSIS <i>k̂</i> probe assesses the tails. The warped grid shows how the fitted CGTT map transforms a regular grid. For the bridge, the solid curves show up to 12 of the highest-weight mode charts. The dashed curve shows the defensive chart.</p><p><b>4. Readout.</b> The page alternates draws from two chains. Each color tracks one chain. The engine abstains if the evaluation budget runs out before it can produce two draws per chain. Use the route menu to compare a forced kernel with the automatic choice. This sheet is a 2D teaching illustration of the mechanism, not a benchmark: quantitative, high-dimensional evaluation lives in <a href="https://apin.numenomics.com">apin</a> (<a href="https://github.com/Numenomics/apin">github.com/Numenomics/apin</a>).</p>',
    formula: 'θ = CGTT(center + L y), &nbsp;kernel ∈ {WALNUTS-NUTS, ROW-MHMC, Multi-Chart Bridge}, &nbsp;warmup ≤ 25% of budget',
    legend: [
      { ink: 'frame', label: 'Mode charts (1σ), dashed defensive chart or warped CGTT grid' },
      { ink: 'primary', label: 'Chain 1 trajectory and head' },
      { ink: 'secondary', label: 'Chain 2 trajectory and head' },
      { ink: 'accept', label: 'Chart centers or exact ROW Gaussian ellipses (1σ, 2σ)' },
      { ink: 'focus', label: 'Latest readout draw' },
      { ink: 'reject', label: 'Abstention (see Note)' },
    ],
  },
  {
    key: 'cascade_v04', name: 'Numenomics v0.4 · Frozen Transport', short: 'Frozen Transport v0.4', group: 'flagship', source: 'Numenomics Cascade', tier: 'T2', engine: 'cascade_next::sample_guarded',
    params: [
      { label: 'Draws', min: 100, max: 4000, step: 100, def: 1000 },
      { label: 'Evaluation budget (×1000)', min: 10, max: 60, step: 5, def: 45 },
    ],
    summary: 'A pilot fits a transport proposal and freezes it; every production draw is then a fresh proposal from that frozen map, Metropolis-corrected against the target.',
    body: '<p>The previous generation\'s idea, carried to its frozen limit. A short pilot fits a proposal — a Gaussian chart at the mode, a conditional model, a radial mixture, or a grid — and checks it away from the typical set before trusting it. Only then does production start, and the proposal never changes again: each draw is an independent proposal from the frozen map, accepted or rejected by the exact Metropolis ratio, so a bad fit costs efficiency, not correctness.</p><p>If no proposal passes its checks, the engine falls back to a local-quadratic control chain (the <i>Trajectory</i> readouts name the proposal, the coordinates it acts in, the accepted moves, the refresh behaviour and the evaluations). The page reveals the engine\'s trajectory one draw at a time. This sheet is a 2D teaching illustration of the mechanism, not a benchmark: quantitative, high-dimensional evaluation lives in <a href="https://apin.numenomics.com">apin</a> (<a href="https://github.com/Numenomics/apin">github.com/Numenomics/apin</a>).</p>',
    formula: 'q frozen after pilot; &nbsp;α = min(1, π(y) q(x) / π(x) q(y))',
    legend: [
      { ink: 'secondary', label: 'Recent trajectory' },
      { ink: 'accept', label: 'Running mean' },
      { ink: 'focus', label: 'Latest draw' },
      { ink: 'frame', label: 'Frozen proposal kind' },
      { ink: 'reject', label: 'Engine failure (see Note)' },
    ],
  },
  {
    key: 'cascade', name: 'Numenomics v0.3 · Cascade (TCE)', short: 'Cascade v0.3', group: 'flagship', source: 'Numenomics Cascade', tier: 'T2', engine: 'numenomics_vnext::tce::run_tce',
    params: [
      {
        label: 'Depth', type: 'choice', def: 0,
        options: [[0, 'Let the depth law decide'], [1, 'Force Depth-1 IS (T = 0)'], [2, 'Force tempered SMC (T ≥ 1)']],
      },
      { label: 'T0 coupled tail', type: 'toggle', def: 1 },
    ],
    summary: 'One engine call runs the whole Cascade pipeline: a learned reference, a pilot that prices the depth, a tempered ladder on independent islands, then a stationary finish, each stage reporting its own decision.',
    body: '<p><b>Reference and pilot.</b> Multi-path Pathfinder starts from overdispersed points, merges paths that land in the same basin, and mixes one Gaussian per basin with a heavy-tailed defensive component. A pilot importance run from that reference measures the spread of the log weights and fits a generalized Pareto tail; the shape <i>k̂</i> is compared with the finite-variance boundary ½.</p><p><b>Depth law.</b> The pilot also measures the thermodynamic length Λ. With variance budget <i>v*</i> = α ε² and <i>W</i> free lanes, the optimal number of temperatures is <i>T*</i> = Λ² / (<i>v* W</i>); <i>T*</i> ≤ 1 keeps a single importance step (T = 0), otherwise the ladder runs at the conditional-ESS fraction 1/(1+<i>u*</i>). Tempered SMC runs a waste-free pilot ladder to tune it, then replays it frozen on independent islands. Each island gives an unbiased Ẑ, and their mean is the estimate; the page only calls it evidence when every island reached β = 1.</p><p><b>StateGraph.</b> Island stage increments become weighted edges over the rungs. MBAR pools every rung for ln Ẑ, and GLS reconciles the islands’ log-ratios; the cycle residual is a holonomy χ² with an exact p-value, so a bad ladder is visible instead of hidden.</p><p><b>Width, kernel and finish.</b> The width law reads the cost curve and picks <i>W</i> = argmax <i>B/c(B)</i>, then compares branchless ChEES-HMC with pooled <i>BdLr</i>-NUTS. Stationary chains continue until ESS ≥ <i>n</i><sub>req</sub> and nested R̂ is on target, or until a trap detector says more draws cannot help. Their pooled draws replace the ensemble’s only when they reproduce its moments, which is what <i>stationary consistent</i> reports. With the T0 tail on, L-lag coupled HMC pairs run to exact meetings and give an unbiased expectation plus a TV upper bound. The readout names the source of the draws: IS, SMC islands or stationary.</p>',
    formula: 'T* = Λ² / (v* W), &nbsp;v* = α ε², &nbsp;CESS = 1/(1 + u*), &nbsp;u* = √(2 c<sub>sync</sub> / c<sub>eq</sub>), &nbsp;W = argmax<sub>B</sub> B/c(B)',
    legend: [
      { ink: 'frame', label: 'Reference q₀ ellipse; kernel metric' },
      { ink: 'focus', label: 'Pilot particles; ladder diagnostics; latest readout draw' },
      { ink: 'primary', label: 'Island 1 particles and evidence path' },
      { ink: 'secondary', label: 'Island 2 particles; stationary chains' },
      { ink: 'accept', label: 'Reference centre; island means; coupled meetings; readout mean' },
      { ink: 'field', label: 'Coupled pair gap' },
      { ink: 'reject', label: 'Collapsed stage' },
    ],
  },
  {
    key: 'cascade_v02', name: 'Numenomics v0.2 · Discrete Cascade', short: 'Cascade v0.2', group: 'flagship', source: 'numenomics v0.2 (legacy)', tier: 'T2', engine: 'numenomics_algo::cascade',
    params: [
      {
        label: 'Route', type: 'choice', def: 0,
        options: [[0, 'Let the gate decide'], [1, 'A: Tier-0 defensive IS'], [2, 'B: Tier-1 radial jet IS'], [3, 'C: Tempered SMC'], [4, 'D: Flattened NUTS'], [5, 'E: Flattened MAMS'], [6, 'F: Suwa–Todo pool']],
      },
      { label: 'Funnel probe and ridge shear', type: 'toggle', def: 1 },
    ],
    summary: 'The preserved v0.2 Cascade driver: Phase 1 learns a frozen transform, a pilot gate scores k̂ and outer shells, and Phase 3 runs one of six discrete routes.',
    body: '<p>Preserved alongside Cascade to show the evolution of the engine. Phase 1 maps the posterior: a short scout finds the typical set, a probe looks for funnels and undoes them by non-centring, then the engine finds and whitens modes. A basin audit throws heavy-tailed starts far out from known modes and climbs back; a start that does not return has found a missed mode. Last, a curved ridge is bent straight when a check says that helps. The grid on the map is this frozen transform <i>T</i>, applied to a square grid.</p><p>Phase 2 draws a pilot from a defensive mixture with heavy-tailed parts and scores it. Importance sampling is allowed only if a conservative Pareto <i>k̂</i> is below 0.5, the pilot is efficient, and probes on the outer shells find no missing mass. Otherwise the engine uses tempered SMC when there are several modes or missing outer mass, and NUTS in the flattened coordinates for the rest. Phase 3 runs that route with fresh draws; an SMC pilot that fails its own checks escalates to NUTS.</p><p>The engine has three more routes that it no longer picks by itself: a radial importance sampler, MAMS, and a pool of independent candidates. Use the route menu to force any of the six and compare them with Cascade’s continuous depth/width laws and StateGraph.</p>',
    formula: 'θ = T(z) = T<sub>nc</sub> ∘ T<sub>aff</sub> ∘ T<sub>qtm</sub>(z), &nbsp;log π̃(z) = log π(T(z)) + log |det DT(z)|',
    legend: [
      { ink: 'frame', label: 'Frozen transform T; pilot gate' },
      { ink: 'secondary', label: 'Scout, whitening, basin audit; candidate pool' },
      { ink: 'focus', label: 'Funnel probe; SMC particles; active draw' },
      { ink: 'accept', label: 'Found modes; accepted move' },
      { ink: 'reject', label: 'Rejected move; failed check' },
      { ink: 'primary', label: 'Draws / chain' },
    ],
  },
  {
    key: 'mams', name: 'Microcanonical sampler (MAMS)', short: 'MAMS', group: 'flagship', source: 'Numenomics Cascade', tier: 'T2', engine: 'numenomics_algo::mams',
    params: [
      { label: 'Target acceptance', min: 0.5, max: 0.95, step: 0.05, def: 0.75 },
      { label: 'Steps per trajectory (0 lets the engine choose)', min: 0, max: 24, step: 1, def: 0 },
    ],
    summary: 'A particle that moves at constant speed and only changes direction, with a Metropolis test at the end of each short trajectory.',
    body: '<p>HMC draws a new momentum for every trajectory, so its speed keeps changing. The microcanonical sampler fixes the speed. The gradient only turns the velocity, and a partial refresh nudges the direction between trajectories instead of replacing it. Successive moves therefore tend to keep going the same way, which suits high dimensions, where a random restart wastes most of its steps.</p><p>The integrator alone would be slightly biased, so each trajectory ends with a Metropolis test that makes the chain exact. During warmup the engine tunes the step size to the target acceptance and learns a scale per coordinate; the dashed ellipse is that scale. The engine runs a whole chain at a time, and the page replays its draws. In Cascade the same kernel is the optional MAMS slot of the stationary continuation, alongside ChEES-HMC and pooled <i>BdLr</i>-NUTS.</p>',
    formula: 'u̇ = (I − uuᵀ) ∇log π(x) / (d − 1), &nbsp;ẋ = u, &nbsp;‖u‖ = 1',
    legend: [
      { ink: 'frame', label: 'Adapted scales', dashed: true },
      { ink: 'secondary', label: 'Recent draws' },
      { ink: 'primary', label: 'Latest move' },
    ],
  },
  {
    key: 'nuts', name: 'No-U-Turn Sampler (2D teaching demo)', short: 'NUTS (2D demo)', group: 'baseline', source: 'Baseline (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Step size ε', min: 0.04, max: 0.45, step: 0.02, def: 0.16 },
      { label: 'Max tree depth', min: 2, max: 8, step: 1, def: 5 },
    ],
    summary: 'HMC that grows its trajectory in both directions until the path starts to turn back.',
    body: '<p>Each draw starts with a random momentum. The tree doubles, each time in a random direction, adding 2<sup>depth</sup> leapfrog steps to the forward or backward end.</p><p>Building stops when any sub-span makes a U-turn, when the energy error passes 1000 (a divergence), or at the depth limit. The next state is picked from the trajectory in proportion to its weight.</p><p><i>2D teaching demo:</i> hand-rolled <code>[f64; 2]</code> visualizer written for Atlas to animate individual leapfrog steps; distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims.</p>',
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
    key: 'hmc', name: 'Static HMC (2D teaching demo)', short: 'HMC (2D demo)', group: 'baseline', source: 'Baseline (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Step size ε', min: 0.02, max: 0.6, step: 0.02, def: 0.16 },
      { label: 'Leapfrog steps L', min: 1, max: 40, step: 1, def: 12 },
    ],
    summary: 'Hamiltonian dynamics for a fixed number of leapfrog steps, then a Metropolis test on the energy error.',
    body: '<p>A random momentum is drawn, and the position slides along the posterior for exactly <i>L</i> steps of size <i>ε</i>. The endpoint is kept with probability min(1, e<sup>−ΔH</sup>).</p><p>With a fixed <i>L</i> the path often doubles back or overshoots. On the stiff Gaussian, any <i>ε</i> above twice the short-axis scale makes the integrator unstable.</p><p><i>2D teaching demo:</i> hand-rolled <code>[f64; 2]</code> visualizer written for Atlas to animate individual leapfrog steps; distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims.</p>',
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
    key: 'rwm', name: 'Random-walk Metropolis (2D teaching demo)', short: 'RWM (2D demo)', group: 'baseline', source: 'Baseline (2D teaching demo)', tier: 'T2',
    params: [{ label: 'Proposal scale', min: 0.05, max: 3, step: 0.05, def: 0.6 }],
    summary: 'Propose a Gaussian jump, keep it with probability given by the density ratio.',
    body: '<p>The oldest MCMC method and the slowest here. It uses no gradients, so it cannot see which way the posterior bends, and the steps must be small enough to land in the typical set.</p><p><i>2D teaching demo:</i> hand-rolled <code>[f64; 2]</code> visualizer written for Atlas; distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims.</p>',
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
      { label: 'Tilted envelopes', type: 'toggle', def: 0 },
    ],
    summary: 'Boxes with proven bounds on the density give a certified interval for Z and exact independent draws.',
    body: '<p>The engine splits the view into boxes and bounds the density on each with interval arithmetic, always splitting where the bounds are furthest apart. An independent verifier re-checks every bound and sums them into a certified interval for <i>Z</i>. Only then does the engine draw, by rejection from the bounds, so every draw is exact.</p><p>The target here is the posterior cut off at the edges of the view. The draws are exact for that cut-off posterior, and the <i>Z</i> interval covers only the mass inside the view. Posteriors whose density needs a Cholesky factor, a quadrature or a deep composition have no interval model, so this sheet declines them.</p>',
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
    key: 'krylov_magnus', name: 'Krylov–Magnus HMC', short: 'KM-HMC', num: '02', group: 'paper', source: 'Paper 02', tier: 'T2', engine: 'numenomics_gpu::spatial_jit_km',
    params: [
      { label: 'Step h', min: 0.02, max: 2, step: 0.02, def: 0.5 },
      { label: 'Steps n', min: 1, max: 40, step: 1, def: 8 },
    ],
    summary: 'HMC that integrates the stiff, locally quadratic part of the posterior exactly, so it can take steps past the leapfrog stability limit.',
    body: '<p>Each draw is one call to the engine’s step function. It measures the local curvature and picks a tier. Where the posterior is smooth, it takes plain leapfrog steps with forces in bfloat16 and every Metropolis test in float64. Where the posterior is stiff, it draws an anchor near the trajectory’s midpoint and integrates the quadratic part around it exactly; only the leftover force is handled by small kicks.</p><p>A reverse-tier check keeps the step reversible, and the final Metropolis test keeps the chain exact. On the stiff Gaussian it moves along the long axis with steps that make plain leapfrog diverge.</p>',
    formula: 'q̈ = −A(q − a) + r(q), &nbsp;the A part solved exactly by exp(hΩ); r handled by splitting',
    legend: [
      { ink: 'frame', label: 'Anchor Gaussian (1σ, 2σ)', dashed: true },
      { ink: 'focus', label: 'Anchor and momentum' },
      { ink: 'primary', label: 'Trajectory (replayed)' },
      { ink: 'field', label: 'Residual force kicks' },
      { ink: 'accept', label: 'Accepted' },
      { ink: 'reject', label: 'Rejected' },
      { ink: 'ghost', label: 'Earlier trajectories', dashed: true },
    ],
  },
  {
    key: 'reparam_hmc', name: 'Compiler reparameterisation', short: 'Reparam NUTS', num: '07', group: 'paper', source: 'Paper 07', tier: 'T2', engine: 'numenomics_algo::compiler_reparam',
    params: [
      { label: 'Target acceptance δ', min: 0.6, max: 0.95, step: 0.05, def: 0.8 },
      { label: 'Max tree depth', min: 2, max: 10, step: 1, def: 8 },
    ],
    summary: 'Rewrite the model so the posterior looks like a round Gaussian, then run NUTS in the new coordinates.',
    body: '<p>The engine reads the model as a graph. A scale that depends on another parameter is non-centred, and a quadratic ridge is sheared straight. Then it whitens at the mode, and keeps each layer only if a score check says it helps. The grid on the map is the frozen map <i>T</i>, applied to a square grid in the new coordinates <i>z</i>.</p><p>NUTS runs in <i>z</i>, where one step size fits everywhere, and every draw is mapped back through <i>T</i>. Funnel and banana are declared exactly as graphs; eight schools is given as an approximation; other posteriors get only the whitening.</p>',
    formula: 'θ = T(z), &nbsp;log π̃(z) = log π(T(z)) + log |det DT(z)|',
    legend: [
      { ink: 'frame', label: 'Map T (warped grid)' },
      { ink: 'focus', label: 'T(0)' },
      { ink: 'primary', label: 'Latest move, mapped from z' },
      { ink: 'ghost', label: 'Earlier moves' },
    ],
  },
  {
    key: 'inla', name: 'Polished black-box INLA', short: 'INLA', num: '08', group: 'paper', source: 'Paper 08', tier: 'T3', engine: 'numenomics_algo::polished_inla',
    params: [
      { label: 'Particles', min: 200, max: 5000, step: 100, def: 2000 },
      { label: 'Hyperparameter t ν', min: 2, max: 30, step: 1, def: 5 },
    ],
    summary: 'A nested Laplace approximation found from the density alone, then corrected by importance weights.',
    body: '<p>The engine finds the mode and its Hessian, and decides which coordinate acts as the hyperparameter φ and which as the latent <i>x</i>. It draws φ from a Student-<i>t</i> fitted to the marginal and <i>x</i> from a Student-<i>t</i> fitted to the conditional at that φ. Each pair is then weighted by target over proposal and Pareto-smoothed.</p><p>When <i>k̂</i> is 0.7 or more, the approximation is too far off for weights alone, and an independence Metropolis pass polishes the cloud. The rug marks where φ was drawn, and the curve is the exact conditional slice through the newest draw.</p>',
    formula: 'q(φ, x) = t<sub>ν</sub>(φ; φ̂, Σ<sub>φ</sub>) · t(x; x̂(φ), Σ<sub>x|φ</sub>), &nbsp;w = π / q',
    legend: [
      { ink: 'frame', label: 'Rug of φ draws; slice axis' },
      { ink: 'field', label: 'Exact conditional p(x | φ)' },
      { ink: 'focus', label: 'Newest particle' },
    ],
  },
  {
    key: 'mbar', name: 'MBAR path bridge', short: 'MBAR bridge', num: '13', group: 'paper', source: 'Paper 13', tier: 'T3', engine: 'numenomics_algo::genbayes',
    params: [
      { label: 'Anchor temperatures', min: 2, max: 5, step: 1, def: 3 },
      { label: 'Lowest η', min: 0.1, max: 0.9, step: 0.05, def: 0.3 },
    ],
    summary: 'Chains at several likelihood temperatures, pooled with MBAR weights; one run gives both the posterior and a calibrated learning rate.',
    body: '<p>Generalized Bayes raises the likelihood to a power η to widen or narrow the posterior. The engine runs one NUTS chain at each anchor η and pools all draws with MBAR, which weights each draw for any η in between. It then picks the η at which the posterior spread matches a sandwich estimate of the sampling spread, or explains why it will not.</p><p>The prior and likelihood split is natural for eight schools and the logistic regression. For the other posteriors the page uses a broad Gaussian prior and calls the rest the likelihood.</p>',
    formula: 'w<sub>i</sub>(η) ∝ e<sup>η ℓ(θ<sub>i</sub>)</sup> / Σ<sub>k</sub> N<sub>k</sub> e<sup>η<sub>k</sub> ℓ(θ<sub>i</sub>) − f<sub>k</sub></sup>, &nbsp;R(η̂*) = 1',
    legend: [
      { ink: 'primary', label: 'Chain at η = 1' },
      { ink: 'secondary', label: 'Chains at lower η' },
      { ink: 'focus', label: 'Draws at the calibrated η̂*' },
    ],
  },
  {
    key: 'bps', name: 'Bouncy particle sampler (2D teaching demo)', short: 'Bouncy particle', num: '01', group: 'harlequin', source: 'harlequin 01 (2D teaching demo)', tier: 'T3',
    params: [
      { label: 'Velocity refresh rate', min: 0, max: 4, step: 0.1, def: 1 },
      { label: 'Time between draws', min: 0.1, max: 2, step: 0.1, def: 0.5 },
    ],
    summary: 'A particle that flies in straight lines and bounces off the gradient. Nothing is ever rejected.',
    body: '<p>The particle moves at constant velocity. Bounces happen at the events of a clock that runs fast when the particle is heading downhill and stops when it is heading uphill. At a bounce the velocity is mirrored in the gradient. Now and then the velocity is replaced altogether, which keeps the particle from tracing the same loop for ever.</p><p>The clock cannot be simulated directly, so candidate events are drawn from a faster clock and most are thrown away (the small grey dots). The faster clock needs an upper bound on the true rate. Here the sampler builds that bound itself: it probes the rate at both ends of a window (the dashed line), fits a curve through the probes, and takes its peak plus a margin. The fit is not a proof. Where the true rate rises above the bound, the particle bounces too rarely there and the draws are slightly off; that is why this sheet is marked approximate. Every candidate checks the bound and the readouts count the violations it sees.</p><p>Draws are the position at regular time intervals. This is a hand-rolled <code>[f64; 2]</code> 2D teaching demo written for this page (distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims); the harlequin project fits a tighter bound from second-order probes.</p>',
    formula: 'λ(t) = max(0, −v · ∇log π(x + t v)), &nbsp;v′ = v − 2 (v·g) g / ‖g‖² at a bounce',
    legend: [
      { ink: 'primary', label: 'Flight path' },
      { ink: 'focus', label: 'Bounces; velocity' },
      { ink: 'secondary', label: 'Velocity refreshes' },
      { ink: 'ghost', label: 'Candidate events thinned away' },
      { ink: 'frame', label: 'Window covered by the current bound', dashed: true },
    ],
  },
  {
    key: 'teleport', name: 'Mode teleportation (2D teaching demo)', short: 'Teleportation', num: '09', group: 'harlequin', source: 'harlequin 09 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Share of moves that teleport', min: 0, max: 0.9, step: 0.05, def: 0.3 },
      { label: 'HMC step size ε', min: 0.02, max: 0.6, step: 0.02, def: 0.15 },
    ],
    summary: 'A chain that jumps between modes by mirroring itself across the line halfway between two of them.',
    body: '<p>Before sampling, a search from a grid of starts finds the mode centres (the numbered rings) and freezes them. A teleport picks two centres at random and reflects the current point in the perpendicular bisector of the pair, shown as the dashed line. Reflecting twice returns to the start, so the move is its own reverse and the acceptance is simply the density ratio between the two points.</p><p>The mirror maps one mode exactly onto the other when the two have the same shape. On four modes and ring of eight nearly every teleport that starts in one of the pair is accepted. Where modes differ in shape, as on two moons, the mirrored point lands off the mass and the move is rejected. Between teleports a short HMC move explores the current mode. This is a hand-rolled <code>[f64; 2]</code> 2D teaching demo written for this page (distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims).</p>',
    formula: 'R(x) = x − 2 n nᵀ(x − m), &nbsp;α = min(1, π(R x) / π(x))',
    legend: [
      { ink: 'frame', label: 'Mode centres; mirror line' },
      { ink: 'accept', label: 'Accepted teleport' },
      { ink: 'reject', label: 'Rejected move' },
      { ink: 'primary', label: 'Accepted HMC move' },
      { ink: 'ghost', label: 'Recent chain' },
    ],
  },
  {
    key: 'nested', name: 'Nested sampling (2D teaching demo)', short: 'Nested sampling', num: '16', group: 'harlequin', source: 'harlequin 16 (2D teaching demo)', tier: 'T3',
    params: [
      { label: 'Live points', min: 50, max: 400, step: 25, def: 150 },
      { label: 'Walk steps per replacement', min: 2, max: 30, step: 1, def: 12 },
    ],
    summary: 'A swarm of live points climbs the posterior by repeatedly throwing out its lowest member. The points thrown out, suitably weighted, are the draws.',
    body: '<p>The live points start spread evenly over the view. Each iteration removes the one with the lowest density (ringed) and replaces it with a new point drawn from inside that point’s contour. Each removal shrinks the enclosed volume by a known factor on average, about 1/<i>N</i>, so the removed point can be given the weight of the thin shell it stood on: its density times the volume lost.</p><p>The hard part is drawing the replacement. Here a copy of another live point takes a fixed number of random-walk steps, each kept only if it stays inside the contour; the dashed ellipse is the step shape, taken from the spread of the other live points. A short walk leaves the new point close to the one it copied, and the volume uses its average shrinkage, so the result is approximate; more live points and longer walks tighten it. Summing the weights and multiplying by the area <i>A</i> of the view gives the integral of the density over the view as a by-product. The view acts as a flat prior, so the answer is the posterior cut off at the edges of the view. This is a hand-rolled <code>[f64; 2]</code> 2D teaching demo written for this page (distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims).</p>',
    formula: 'w<sub>i</sub> = L<sub>i</sub> (X<sub>i−1</sub> − X<sub>i</sub>), &nbsp;X<sub>i</sub> = e<sup>−i/N</sup>, &nbsp;Z ≈ A Σ w<sub>i</sub>',
    legend: [
      { ink: 'frame', label: 'Live points; step shape' },
      { ink: 'reject', label: 'Lowest live point, about to leave' },
      { ink: 'focus', label: 'Walk of the replacement' },
    ],
  },
  {
    key: 'laguerre_sdot', name: 'Laguerre SDOT (2D teaching demo)', short: 'Laguerre SDOT', num: '82', group: 'harlequin', source: 'harlequin 82 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Laguerre sites K', min: 4, max: 24, step: 1, def: 12 },
      { label: 'Dual iterations', min: 10, max: 120, step: 1, def: 60 },
    ],
    summary: 'A Gaussian mixture whose cells are carved out by an optimal-transport dual, so each cell ends up carrying its own share of the target mass.',
    body: '<p>A single Gaussian wastes mass on the empty space between modes and on the inside of curved shells. This method partitions the view into Laguerre power cells around a set of sites. Each cell owns the points for which its adjusted squared distance is smallest, where the adjustment is a potential <i>ψ<sub>k</sub></i>. Watch the cell edges slide as the potentials change: they are being tuned so that every cell holds a <i>1/K</i> share of the target mass. That balancing is a concave optimisation, and each step of it is one frame of the animation.</p><p>Sites are found by climbing the density from a grid of starts and then spreading out with a farthest-point filter, so one site lands per mode on a mixture and many sites wrap around a curved shell. Once the cells are balanced, each is fitted with its own full-covariance Gaussian; the ellipses show that fit, tilted to follow the local curvature. A refinement redraw from an inflated mixture moves the sites to the cell centres, rebalances and refits.</p><p>The final draws come from the weighted mixture with its analytically normalised density, and each is weighted by target over proposal. That makes the importance weights exact and the estimate asymptotically unbiased. The readouts show the mass-balance error and the effective sample size; a Pareto <i>k̂</i> near zero means the weights are well behaved. This is a hand-rolled <code>[f64; 2]</code> 2D teaching demo written for this page (distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims); the harlequin project runs the same idea in 4D to 10D.</p>',
    formula: 'L<sub>k</sub>(ψ) = {x : ‖x − y<sub>k</sub>‖² − ψ<sub>k</sub> ≤ ‖x − y<sub>j</sub>‖² − ψ<sub>j</sub>}, &nbsp;q(x) = Σ<sub>k</sub> w<sub>k</sub> N(x; m<sub>k</sub>, Σ<sub>k</sub>), &nbsp;log w = log π − log q',
    legend: [
      { ink: 'frame', label: 'Clipped Laguerre power cells' },
      { ink: 'accept', label: 'Sites yₖ' },
      { ink: 'focus', label: 'Fitted cell Gaussian (1σ)' },
      { ink: 'secondary', label: 'Cell Gaussian (2σ) and mass', dashed: true },
      { ink: 'ghost', label: 'Site-discovery ascents' },
      { ink: 'primary', label: 'Importance-weighted draws' },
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
  {
    key: 'fermi_sea', name: 'Fermi Sea (2D teaching demo)', short: 'Fermi Sea', num: '159', group: 'harlequin', source: 'harlequin 159 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Exclusion length', min: 0.025, max: 0.1, step: 0.001, def: 0.063 },
      { label: 'Extra probes', min: 16, max: 112, step: 8, def: 112 },
    ],
    summary: 'A new probe has to reach probable terrain and bring information the earlier probes missed. Watch nearby candidates fade after each choice.',
    body: '<p><b>Survey.</b> Read a 12 × 12 grid. Interpolate the log density onto 1,024 possible probe sites. Each site gets a vector whose length grows with density. Nearby vectors point in similar directions.</p><p><b>Exclude.</b> Pick the longest remaining vector. Remove its projection from every other vector using pivoted Cholesky. The next probe can land on the same ridge, but it has to contribute a new direction. Increase the exclusion length to spread the probes farther apart.</p><p><b>Freeze and draw.</b> This 2D teaching version uses bilinear interpolation for the survey and the nearest measured density to assign mass to each of 32 × 32 cells. It jitters draws within cells and takes 5% from a broad Gaussian that reaches beyond the view. Each weight uses the full mixture density. The Python prototype uses cubic interpolation and a uniform component on a bounded square. A narrow, unseen peak can defeat either pilot.</p>',
    formula: 'Kᵢⱼ = aᵢ aⱼ exp(−‖uᵢ − uⱼ‖² / 2ℓ²), &nbsp; w ∝ π / q',
    legend: [
      { ink: 'frame', label: 'Initial grid' },
      { ink: 'secondary', label: 'Remaining information, then frozen cell mass' },
      { ink: 'primary', label: 'Selected probes' },
      { ink: 'focus', label: 'Latest probe' },
      { ink: 'accept', label: 'Latest weighted draw' },
    ],
  },
  {
    key: 'sheaf_atlas', name: 'Sheaf-glued local atlas (2D teaching demo)', short: 'Sheaf atlas', num: '79', group: 'harlequin', source: 'harlequin 79 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Charts (max K)', min: 1, max: 12, step: 1, def: 6 },
      { label: 'Refinement rounds', min: 0, max: 4, step: 1, def: 2 },
    ],
    summary: 'Overlapping local tangent charts glued into one normalized mixture. A pilot finds the mass, Cech overlap keeps the charts connected, and weighted EM does the gluing.',
    body: '<p>One Gaussian cannot cover a thin ring or a curved banana ridge, so this sheet covers the posterior with several. A defensive pilot — Laplace charts at the modes the page finds, plus a uniform over the view — explores the mass, and every pilot point is weighted by target over proposal. Weighted k-means++ plants <i>K</i> anchors in that cloud, each chart grows a local tangent covariance inside its Cech ball, and the pairwise Cech-nerve overlap matrix is checked: a chart whose best overlap falls below 0.15 is inflated so the nerve stays connected.</p><p>Importance-weighted EM then glues the charts into a single normalized mixture, and each refinement round draws a fresh cloud from the glued atlas and runs EM again. Final draws come from the frozen mixture with exact importance weights, so the sheet is asymptotically exact wherever the mixture covers the posterior; the readouts watch the price — the minimum Cech overlap, the effective sample fraction, and the Pareto <i>k̂</i>. This is a hand-rolled <code>[f64; 2]</code> 2D teaching demo written for this page (distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims); the harlequin project also handles radial shells and additive blocks exactly.</p>',
    formula: 'q(θ) = Σ π<sub>j</sub> N(θ; μ<sub>j</sub>, Σ<sub>j</sub>), &nbsp;O<sub>jk</sub> = e<sup>−½(c<sub>j</sub>−c<sub>k</sub>)ᵀ(Σ<sub>j</sub>+Σ<sub>k</sub>)<sup>−1</sup>(c<sub>j</sub>−c<sub>k</sub>)</sup>, &nbsp;w = π / q',
    legend: [
      { ink: 'frame', label: 'Charts (1σ); centres C1…' },
      { ink: 'focus', label: 'Charts (2σ)' },
      { ink: 'ghost', label: 'Cech overlap graph; pilot' },
      { ink: 'primary', label: 'Glued-mixture draws' },
      { ink: 'accept', label: 'Latest draw' },
    ],
  },
  {
    key: 'sticky_zigzag', name: 'Windowed sticky Zig-Zag (2D teaching demo)', short: 'Sticky Zig-Zag', num: '118', group: 'harlequin', source: 'harlequin 118 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Window Δ', min: 0.02, max: 0.5, step: 0.01, def: 0.1 },
      { label: 'Stickiness κ (auto on spike and slab)', min: 0, max: 1, step: 0.05, def: NaN },
    ],
    summary: 'Two coordinates fly at unit speed and flip one at a time at the events of a thinned clock. A coordinate that crosses zero sticks there and is released after an exponential spell.',
    body: '<p>Each coordinate carries a velocity of ±1 and flips it at the events of a clock running at rate [v<sub>i</sub> ∂<sub>i</sub>Ψ]<sup>+</sup>, so nothing is ever rejected: candidates are drawn from a faster clock (the small grey dots) and most are thinned away. Time is cut into windows of length Δ. The speed never exceeds 1, so every path of the window stays inside the dashed box drawn where the window started, and the largest |∂<sub>i</sub>Ψ| anywhere on that box dominates the rate for the whole window, which makes thinning against it exact. The project certifies that largest value from the local linearity of its gradients; a black-box density offers no such proof, so this sheet probes a 5 × 5 grid over the same box, multiplies by a guard, and re-checks every candidate against the true rate, counting the times the fit was exceeded, as the BPS sheet does.</p><p>Each coordinate proposes its own next event for the window, and a round hands the turn to the strictly earliest one, ties going to the lower index: a coordinate fires only when its event precedes every neighbour’s, which is what makes the windowed schedule agree with a plain event-at-a-time sampler. Here the two coordinates are always each other’s neighbour, so a round has one member and the rounds run in order; on the project’s image lattice the safe set is a genuine independent set that could run in parallel.</p><p>With κ &gt; 0 a coordinate that crosses 0 stops there — the accept-coloured segment along the axis — and is released after an Exp(κ) spell, which puts an atom κ<sup>−1</sup>δ<sub>0</sub> on that coordinate’s marginal. The readouts report the spells and their mean against 1/κ. κ switches itself on for the spike-and-slab and off elsewhere, because on a smooth posterior the atom is mass the posterior does not have. Honest about that posterior: on the project’s spike-and-slab lattice, chromatic Gibbs, which draws each coordinate from its exact conditional, is more than ten times more accurate at equal wall time (RMSE 0.0015 against 0.0235). The Zig-Zag needs no conditional and its atom is exact for the measure it targets, but here the atoms sit on the axes while the needle sits off them, so read the picture as the mechanism rather than as parity.</p><p><i>2D teaching demo:</i> hand-rolled <code>[f64; 2]</code> visualizer written for Atlas; distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims.</p>',
    formula: 'λ<sub>i</sub>(t) = [v<sub>i</sub> ∂<sub>i</sub>Ψ(x(t))]<sup>+</sup>, &nbsp;stick at x<sub>i</sub> = 0, release ~ Exp(κ<sub>i</sub>)',
    legend: [
      { ink: 'primary', label: 'Trajectory' },
      { ink: 'focus', label: 'Reflections; unit velocities' },
      { ink: 'ghost', label: 'Candidates thinned away' },
      { ink: 'accept', label: 'Stuck spells on the axes' },
      { ink: 'frame', label: 'Window box the bound covers', dashed: true },
    ],
  },
  {
    key: 'enzyme_catalysis', name: 'Enzymatic induced-fit (2D teaching demo)', short: 'Induced-Fit MCMC', num: '144', group: 'harlequin', source: 'harlequin 144 (2D teaching demo)', tier: 'T2',
    params: [
      { label: 'Holo catalysis λ', min: 0.15, max: 0.85, step: 0.05, def: 0.68 },
      { label: 'Induced-fit jump share', min: 0, max: 0.85, step: 0.05, def: 0.35 },
    ],
    summary: 'Couples an unmodified Apo chain with a saddle-bridged Holo walker and Jacobian-corrected Cholesky conformational jumps that rotate shapes mid-leap.',
    body: '<p>Plain mirror jumps (like <i>Mode teleportation</i>, harlequin 09) reflect an offset across the perpendicular bisector of two modes. Try that on <i>Induced-fit trio</i>: a draw from the vertical 7:1 cigar lands broadside across the narrow wall of the horizontal cigar and rejects almost every time.</p><p>Before sampling begins, this sheet climbs from a grid of starts, runs a short pocket probe inside each discovered basin to capture both thin cigars and curved banana arms, and freezes each pocket’s conformational factor <i>(μ<sub>k</sub>, L<sub>k</sub>)</i> alongside a transition-state bridge density <i>q<sub>enz</sub></i>. During sampling, the free-solution <b>Apo</b> walker (targeting the exact posterior) alternates three reversible moves: HMC preconditioned by a randomly drawn pocket factor, zero-extra-call replica swaps with an enzyme-bound <b>Holo</b> walker moving on the lowered barrier surface <i>(1 − λ) log π + λ log q<sub>enz</sub></i>, and an induced-fit jump <i>y = μ<sub>j</sub> + L<sub>j</sub> H<sub>α</sub> L<sub>i</sub><sup>−1</sup>(x − μ<sub>i</sub>)</i> whose Householder involution <i>H<sub>α</sub></i> and determinant ratio <i>|det L<sub>j</sub> / det L<sub>i</sub>|</i> rotate a vertical cigar straight into a horizontal cigar while keeping detailed balance exact. Only Apo states are published as draws.</p><p><i>2D teaching demo:</i> hand-rolled <code>[f64; 2]</code> visualizer written for Atlas; distinct from <code>numenomics</code>-engine-backed samplers and never used for benchmark claims.</p>',
    formula: 'y = μ<sub>j</sub> + L<sub>j</sub> H<sub>α</sub> L<sub>i</sub><sup>−1</sup>(x − μ<sub>i</sub>), &nbsp;Δlog|J| = log|det L<sub>j</sub> / det L<sub>i</sub>|, &nbsp;log π<sub>Holo</sub> = (1 − λ) log π + λ log q<sub>enz</sub>',
    legend: [
      { ink: 'frame', label: 'Frozen pocket conformations (1.5σ)' },
      { ink: 'ghost', label: 'Transition-state saddle bridges; recent Apo trace', dashed: true },
      { ink: 'secondary', label: 'Catalyzed Holo complex walker' },
      { ink: 'accept', label: 'Accepted induced-fit conformational jump' },
      { ink: 'focus', label: 'Allosteric Holo ↔ Apo release swap' },
      { ink: 'reject', label: 'Rejected jump or HMC move' },
      { ink: 'primary', label: 'Current Apo state and trajectory' },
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
