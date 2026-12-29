//! 2D posteriors. Each target is an unnormalized log-density with a gradient, a viewport,
//! an overdispersed start, and axis labels. Analytic gradients where they are short;
//! central differences elsewhere (cheap and accurate enough in 2D).

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetId {
    Banana,
    Funnel,
    FourModes,
    StudentT,
    Donut,
    TwoMoons,
    StiffGaussian,
    Logistic,
    Squiggle,
    CrossingTraces,
    PhaseAliases,
    Bod,
    Mixture,
    SpikeSlab,
    Comb,
    Fuzzed,
    GpPeriodic,
    MoireLattice,
    InducedFit,
}

/// Ordered as in the page's catalog.
pub const ALL_TARGETS: [TargetId; 19] = [
    TargetId::Banana,
    TargetId::Funnel,
    TargetId::Squiggle,
    TargetId::StiffGaussian,
    TargetId::StudentT,
    TargetId::Donut,
    TargetId::TwoMoons,
    TargetId::FourModes,
    TargetId::InducedFit,
    TargetId::MoireLattice,
    TargetId::CrossingTraces,
    TargetId::PhaseAliases,
    TargetId::SpikeSlab,
    TargetId::Logistic,
    TargetId::Bod,
    TargetId::Mixture,
    TargetId::Comb,
    TargetId::GpPeriodic,
    TargetId::Fuzzed,
];

impl TargetId {
    pub fn key(self) -> &'static str {
        match self {
            Self::Banana => "banana",
            Self::Funnel => "funnel",
            Self::FourModes => "four_modes",
            Self::StudentT => "student_t",
            Self::Donut => "donut",
            Self::TwoMoons => "two_moons",
            Self::StiffGaussian => "stiff_gaussian",
            Self::Logistic => "logistic",
            Self::Squiggle => "squiggle",
            Self::CrossingTraces => "crossing_traces",
            Self::PhaseAliases => "phase_aliases",
            Self::Bod => "bod",
            Self::Mixture => "mixture",
            Self::SpikeSlab => "spike_slab",
            Self::Comb => "comb",
            Self::Fuzzed => "fuzzed",
            Self::GpPeriodic => "gp_periodic",
            Self::MoireLattice => "moire_lattice",
            Self::InducedFit => "induced_fit",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        ALL_TARGETS.iter().copied().find(|t| t.key() == key)
    }
}

/// Biochemical oxygen demand (Bates and Watts 1988; R's `datasets::BOD`): days and mg/l.
pub const BOD_DAYS: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0];
pub const BOD_DEMAND: [f64; 6] = [8.3, 10.3, 19.0, 16.0, 15.6, 19.8];

/// Noise standard deviation of the BOD model in mg/l, fixed near the least-squares residual scale.
pub const BOD_SIGMA: f64 = 2.5;

/// The first-order BOD curve `demand = θ₁ (1 − exp(−θ₂ t))` with Gaussian noise of fixed scale
/// `BOD_SIGMA`. Parameters on log scales with priors log θ₁ ~ N(log 20, 1), log θ₂ ~ N(log 0.5, 1.5²).
fn bod_log_prob(log_t1: f64, log_t2: f64) -> f64 {
    let (t1, t2) = (log_t1.exp(), log_t2.exp());
    let mut s = 0.0;
    for (&t, &y) in BOD_DAYS.iter().zip(&BOD_DEMAND) {
        s += (y - t1 * (1.0 - (-t2 * t).exp())).powi(2);
    }
    if !s.is_finite() {
        return f64::NEG_INFINITY;
    }
    -0.5 * s / (BOD_SIGMA * BOD_SIGMA) - 0.5 * (log_t1 - 20.0f64.ln()).powi(2) - 0.5 * ((log_t2 - 0.5f64.ln()) / 1.5).powi(2)
}

/// Old Faithful eruption lengths in minutes (Azzalini and Bowman 1990; R's `datasets::faithful`),
/// every sixteenth of the 272 eruptions.
pub const FAITHFUL_MIN: [f64; 17] =
    [3.6, 1.75, 3.367, 4.633, 1.817, 4.133, 4.667, 4.9, 2.267, 4.333, 2.2, 4.5, 4.8, 1.933, 4.0, 4.15, 3.917];
/// Component standard deviation of the mixture model in minutes, fixed.
pub const MIXTURE_SIGMA: f64 = 0.5;

/// An equal-weight mixture of two Gaussians with a common fixed scale, fitted to the eruption
/// lengths. The two means have the same prior N(3.5, 1.5²), so swapping them changes nothing:
/// the posterior is symmetric about the diagonal μ₁ = μ₂ (label switching).
fn mixture_log_prob(mu1: f64, mu2: f64) -> f64 {
    let is2 = 1.0 / (MIXTURE_SIGMA * MIXTURE_SIGMA);
    let mut lp = -0.5 * ((mu1 - 3.5) / 1.5).powi(2) - 0.5 * ((mu2 - 3.5) / 1.5).powi(2);
    for &y in &FAITHFUL_MIN {
        lp += log_add_exp(-0.5 * (y - mu1).powi(2) * is2, -0.5 * (y - mu2).powi(2) * is2);
    }
    lp
}

/// Spike and slab: (weight, center x, center y, standard deviation) of the two round Gaussians.
pub const SPIKE_SLAB: [(f64, f64, f64, f64); 2] = [(0.5, 0.0, 0.0, 1.6), (0.5, 1.0, -0.8, 0.07)];

/// Five simulated readings of a sinusoid with frequency 0.31 and amplitude 1, taken about once
/// per unit of time with a little timing jitter and Gaussian noise of scale `COMB_SIGMA`.
pub const COMB_T: [f64; 5] = [0.0, 1.02, 1.98, 2.93, 3.96];
pub const COMB_Y: [f64; 5] = [-0.5, 0.94, 0.01, -0.79, 0.68];
pub const COMB_SIGMA: f64 = 0.5;

/// `y = A sin(2π f t)` plus noise, with priors f ~ N(0.75, 0.35²) and A ~ N(0, 1). Readings one
/// time unit apart cannot tell f from 1 − f or 1 + f (with the sign of A flipped where needed),
/// so the posterior is a row of teeth joined along A = 0, where f does not matter. Near f = ½
/// and f = 1 every reading falls on a zero crossing, which leaves A to its prior.
fn comb_log_prob(f: f64, a: f64) -> f64 {
    let mut s = 0.0;
    for (&t, &y) in COMB_T.iter().zip(&COMB_Y) {
        s += (y - a * (std::f64::consts::TAU * t * f).sin()).powi(2);
    }
    -0.5 * s / (COMB_SIGMA * COMB_SIGMA) - 0.5 * ((f - 0.75) / 0.35).powi(2) - 0.5 * a * a
}

/// Random pushforward of a two-component Gaussian mixture through invertible layers,
/// in the spirit of Bayes-AFL (Paper 03): the density is exact via change of variables.
#[derive(Clone, Debug)]
pub struct Flow {
    rot1: f64,
    shear_a: f64,
    shear_b: f64,
    shear_c: f64,
    bend: f64,
    eps: [f64; 2],
    delta: [f64; 2],
    rot2: f64,
    scale: f64,
}

impl Flow {
    fn from_seed(seed: u32) -> Self {
        let mut r = Rng::new(0xAF1 ^ ((seed as u64) << 17) ^ seed as u64);
        let mut u = |lo: f64, hi: f64| lo + (hi - lo) * r.uniform();
        Self {
            rot1: u(-1.6, 1.6),
            shear_a: u(0.5, 1.4) * if u(0.0, 1.0) < 0.5 { -1.0 } else { 1.0 },
            shear_b: u(0.9, 2.2),
            shear_c: u(-1.0, 1.0),
            bend: u(-0.35, 0.35),
            eps: [u(-0.5, 0.5), u(-0.5, 0.5)],
            delta: [u(0.62, 1.25), u(0.62, 1.25)],
            rot2: u(-1.6, 1.6),
            scale: u(1.0, 1.5),
        }
    }

    fn base_log_prob(z: [f64; 2]) -> f64 {
        let comps = [(0.6, -1.2, 0.0), (0.4, 1.2, 0.35)];
        let s2 = 0.55 * 0.55;
        let mut acc = f64::NEG_INFINITY;
        for (w, mx, my) in comps {
            let l = (w as f64).ln() - 0.5 * ((z[0] - mx).powi(2) + (z[1] - my).powi(2)) / s2;
            acc = log_add_exp(acc, l);
        }
        acc
    }

    fn sample_base(rng: &mut Rng) -> [f64; 2] {
        let (mx, my) = if rng.uniform() < 0.6 { (-1.2, 0.0) } else { (1.2, 0.35) };
        [mx + 0.55 * rng.normal(), my + 0.55 * rng.normal()]
    }

    fn forward(&self, z: [f64; 2]) -> [f64; 2] {
        let mut v = rotate(z, self.rot1);
        v[1] += self.shear_a * (self.shear_b * v[0] + self.shear_c).sin();
        v[0] += self.bend * v[1] * v[1];
        for j in 0..2 {
            v[j] = ((v[j].asinh() - self.eps[j]) / self.delta[j]).sinh();
        }
        let v = rotate(v, self.rot2);
        [v[0] * self.scale, v[1] * self.scale]
    }

    /// Returns (z, log|det dz/dx|).
    fn inverse(&self, x: [f64; 2]) -> ([f64; 2], f64) {
        let mut log_det = -2.0 * self.scale.ln();
        let mut v = rotate([x[0] / self.scale, x[1] / self.scale], -self.rot2);
        for j in 0..2 {
            let a = self.delta[j] * v[j].asinh() + self.eps[j];
            log_det += a.cosh().ln() + self.delta[j].ln() - 0.5 * (1.0 + v[j] * v[j]).ln();
            v[j] = a.sinh();
        }
        v[0] -= self.bend * v[1] * v[1];
        v[1] -= self.shear_a * (self.shear_b * v[0] + self.shear_c).sin();
        (rotate(v, -self.rot1), log_det)
    }

    fn log_prob(&self, x: [f64; 2]) -> f64 {
        let (z, log_det) = self.inverse(x);
        Self::base_log_prob(z) + log_det
    }
}

fn rotate(v: [f64; 2], a: f64) -> [f64; 2] {
    let (s, c) = a.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_sigmoid(t: f64) -> f64 {
    if t >= 0.0 {
        -(-t).exp().ln_1p()
    } else {
        t - t.exp().ln_1p()
    }
}


// ---------------------------------------------------------------------------
// Periodic Gaussian process
// ---------------------------------------------------------------------------

/// Ten readings of a noisy sine wave, standardized. The record spans 1.2 time units,
/// barely two cycles, so the period is only loosely identified.
pub const GP_PERIODIC_T: [f64; 10] = [
    0.0,
    0.1333333333,
    0.2666666667,
    0.4,
    0.5333333333,
    0.6666666667,
    0.8,
    0.9333333333,
    1.0666666667,
    1.2,
];
pub const GP_PERIODIC_Y: [f64; 10] = [
    0.8373810430,
    0.4699829994,
    1.2993676967,
    -0.9906788608,
    -1.8904217604,
    -0.6083012841,
    0.4445285917,
    1.3386619923,
    -0.6363958558,
    -0.2641245620,
];

/// `log p(log period, log length-scale)` for `y ~ N(0, α² (K + λ I))` with the periodic
/// squared-exponential kernel `K_ij = exp(-2 sin²(π Δt / p) / ℓ²)`, noise-to-signal
/// `λ = 0.2` fixed and `α² ~ InvGamma(1, 1)` integrated out.
fn gp_periodic_log_prob(log_period: f64, log_ell: f64) -> f64 {
    const N: usize = 10;
    const LAM: f64 = 0.2;
    let p = log_period.exp();
    let inv_ell2 = 1.0 / (log_ell.exp() * log_ell.exp());
    if !(p.is_finite() && inv_ell2.is_finite() && p > 0.0) {
        return f64::NEG_INFINITY;
    }
    let mut l = [[0.0f64; N]; N];
    let mut log_det = 0.0;
    for i in 0..N {
        for j in 0..=i {
            let s = (std::f64::consts::PI * (GP_PERIODIC_T[i] - GP_PERIODIC_T[j]) / p).sin();
            let mut v = (-2.0 * s * s * inv_ell2).exp();
            if i == j {
                v += LAM;
            }
            for k in 0..j {
                v -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(v > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l[i][i] = v.sqrt();
                log_det += 2.0 * l[i][i].ln();
            } else {
                l[i][j] = v / l[j][j];
            }
        }
    }
    let mut quad = 0.0;
    let mut w = [0.0f64; N];
    for i in 0..N {
        let mut v = GP_PERIODIC_Y[i];
        for k in 0..i {
            v -= l[i][k] * w[k];
        }
        w[i] = v / l[i][i];
        quad += w[i] * w[i];
    }
    let prior = -0.5 * ((log_period - 0.7f64.ln()) / 0.5).powi(2)
        - 0.5 * ((log_ell - 0.8f64.ln()) / 1.0).powi(2);
    -0.5 * log_det - (1.0 + 0.5 * N as f64) * (1.0 + 0.5 * quad).ln() + prior
}

/// Share of the posterior that `Target::support` may leave outside.
pub const SUPPORT_TAIL: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct Target {
    pub id: TargetId,
    pub seed: u32,
    flow: Option<Flow>,
    logistic: Vec<[f64; 3]>,
    bounds: [f64; 4],
}

impl Target {
    pub fn new(id: TargetId, seed: u32) -> Self {
        let mut t = Self { id, seed, flow: None, logistic: Vec::new(), bounds: [0.0; 4] };
        match id {
            TargetId::Fuzzed => t.flow = Some(Flow::from_seed(seed)),
            TargetId::Logistic => t.logistic = logistic_data(),
            _ => {}
        }
        t.bounds = t.compute_bounds();
        t
    }

    pub fn name(&self) -> &'static str {
        match self.id {
            TargetId::Banana => "Banana",
            TargetId::Funnel => "Neal's funnel",
            TargetId::FourModes => "Four modes",
            TargetId::StudentT => "Student-t, ν = 1.8",
            TargetId::Donut => "Donut",
            TargetId::TwoMoons => "Two moons",
            TargetId::StiffGaussian => "Stiff Gaussian",
            TargetId::Logistic => "Logistic regression",
            TargetId::Squiggle => "Squiggle",
            TargetId::CrossingTraces => "Crossing traces",
            TargetId::PhaseAliases => "Phase aliases",
            TargetId::Bod => "Oxygen demand",
            TargetId::Mixture => "Label switching",
            TargetId::SpikeSlab => "Spike and slab",
            TargetId::Comb => "Frequency comb",
            TargetId::Fuzzed => "Fuzzed posterior",
            TargetId::GpPeriodic => "Periodic GP",
            TargetId::MoireLattice => "Moiré superlattice",
            TargetId::InducedFit => "Induced-fit trio",
        }
    }

    pub fn blurb(&self) -> &'static str {
        match self.id {
            TargetId::Banana => "A curved valley where straight-line proposals keep cutting across the bend.",
            TargetId::Funnel => "The scale of x depends exponentially on y, so no single step size fits both the narrow neck and the wide mouth.",
            TargetId::FourModes => "Four separated modes with unequal weights. Local samplers get trapped in whichever mode they find first.",
            TargetId::StudentT => "A correlated Student-t distribution with polynomial tails so heavy that the variance is infinite.",
            TargetId::Donut => "Probability mass concentrated on a thin ring that curves away from every straight tangent.",
            TargetId::TwoMoons => "Two interleaved crescents, the classic shape of the two-moons simulator posterior.",
            TargetId::StiffGaussian => "A rotated Gaussian with condition number 576. Leapfrog stability forces ε below 0.24, so traversing the long axis takes hundreds of steps.",
            TargetId::Logistic => "Two coefficients of a logistic regression on 16 observations under a weak prior, skewed where the classes nearly separate.",
            TargetId::Squiggle => "A sine-shaped ridge whose curvature changes sign repeatedly along its length.",
            TargetId::CrossingTraces => "Two thin sine-shaped branches (70% and 30% weight) that cross twice, plotted in log-odds coordinates. Samplers must switch branches at the crossings without distorting their relative mass.",
            TargetId::PhaseAliases => "A periodic phase likelihood along a curved band, plotted in log-odds coordinates. Several separated peaks explain the same reading, testing whether a sampler can reach every alias.",
            TargetId::Bod => "A saturating curve fitted to six biochemical oxygen-demand measurements. Because the data cannot easily separate a high ceiling approached slowly from a lower one reached quickly, the posterior forms a long bent ridge.",
            TargetId::Mixture => "The two component means of a Gaussian mixture fitted to 17 Old Faithful eruption lengths. Swapping the labels leaves the likelihood unchanged, creating two mirror-image modes separated by a deep trough.",
            TargetId::SpikeSlab => "A tight spike holding half the mass inside a broad Gaussian holding the rest. A step size tuned for one is 23 times too large or too small for the other.",
            TargetId::Comb => "Frequency versus amplitude of a sinusoid sampled five times at roughly unit intervals. Aliasing makes nearby frequencies indistinguishable, carving a comb of alternating modes joined along zero amplitude.",
            TargetId::Fuzzed => "A two-component mixture pushed through random invertible layers (like a Bayes-AFL test case), with an exact change-of-variables density. Click Reroll for a new target.",
            TargetId::GpPeriodic => "Periodic Gaussian-process regression on ten noisy sine-wave readings, with signal variance integrated out. Because the record spans barely two cycles, multiple harmonic periods fit nearly as well.",
            TargetId::MoireLattice => "A Gaussian envelope modulated by two rotated cosine gratings (Harlequin 143). Interference carves roughly twenty isolated modes separated by deep troughs.",
            TargetId::InducedFit => "Two perpendicular 7:1 ridges and a curved banana mode separated by deep barriers (Harlequin 144). Simple mirror reflections between the two ridges land broadside across the narrow wall and reject.",
        }
    }

    pub fn axis_labels(&self) -> (&'static str, &'static str) {
        match self.id {
            TargetId::Funnel => ("x", "log scale y"),
            TargetId::Logistic => ("β₁", "β₂"),
            TargetId::Bod => ("log ceiling θ₁", "log rate θ₂"),
            TargetId::Mixture => ("mean μ₁ (min)", "mean μ₂ (min)"),
            TargetId::Comb => ("frequency f", "amplitude A"),
            TargetId::CrossingTraces | TargetId::PhaseAliases => ("logit u", "logit v"),
            TargetId::GpPeriodic => ("log period p", "log length-scale ℓ"),
            _ => ("x₁", "x₂"),
        }
    }

    /// Whether both axes share units (letterbox to equal aspect).
    pub fn equal_aspect(&self) -> bool {
        !matches!(
            self.id,
            TargetId::Funnel
                | TargetId::Bod
                | TargetId::Comb
                | TargetId::CrossingTraces
                | TargetId::GpPeriodic
        )
    }

    /// The 2D viewport [xmin, xmax, ymin, ymax]. It frames the bulk of the mass, sets the scale
    /// of starts and steps, and holds the mass contours and marginals. It is not an edge of the
    /// posterior: geometry clipped to it would stop short of the 3D surface. See `domain`.
    pub fn bounds(&self) -> [f64; 4] {
        self.bounds
    }

    /// The box that everything drawn over parameter space must cover: the ground of the 3D
    /// surface, on either height scale. It is the viewport, grown edge by edge while the density
    /// on that edge is within 8 nats of the peak. Growth stops after ten steps of an eighth of the
    /// view, so heavy tails don't use up all the resolution at the mode.
    pub fn domain(&self) -> [f64; 4] {
        let view = self.bounds;
        let (peak, _) = self.scale_in_view();
        self.grow(view, 10, |edge, _| edge > peak - 8., |_| [(view[1] - view[0]) / 8., (view[3] - view[2]) / 8.])
    }

    /// A box around `domain` that holds the posterior up to about `SUPPORT_TAIL` of its mass, for
    /// samplers that can only work on a bounded region. Each edge moves out until its density
    /// times the area of the box is negligible, which also bounds a power-law tail. Steps grow
    /// with the box, so heavy tails take tens of steps, not thousands.
    pub fn support(&self) -> [f64; 4] {
        let (_, log_mass) = self.scale_in_view();
        let limit = log_mass + SUPPORT_TAIL.ln();
        self.grow(
            self.domain(),
            200,
            |edge, b| edge + ((b[1] - b[0]) * (b[3] - b[2])).ln() > limit,
            |b| [(b[1] - b[0]) / 8., (b[3] - b[2]) / 8.],
        )
    }

    /// Push out every edge of `b` whose largest log-density is still `heavy`, one step at a time.
    fn grow(
        &self,
        mut b: [f64; 4],
        rounds: usize,
        heavy: impl Fn(f64, [f64; 4]) -> bool,
        step: impl Fn([f64; 4]) -> [f64; 2],
    ) -> [f64; 4] {
        for _ in 0..rounds {
            let old = b;
            let step = step(old);
            for side in 0..4 {
                if heavy(self.edge_max(old, side), old) {
                    b[side] += if side % 2 == 0 { -step[side / 2] } else { step[side / 2] };
                }
            }
            if old == b {
                break;
            }
        }
        b
    }

    /// Largest log-density and rough log-mass on a 25 x 25 lattice over the viewport.
    fn scale_in_view(&self) -> (f64, f64) {
        let b = self.bounds;
        let (dx, dy) = ((b[1] - b[0]) / 24., (b[3] - b[2]) / 24.);
        let (mut peak, mut mass) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for i in 0..=24 {
            for j in 0..=24 {
                let lp = self.log_prob([b[0] + dx * i as f64, b[2] + dy * j as f64]);
                peak = peak.max(lp);
                mass = log_add_exp(mass, lp);
            }
        }
        (peak, mass + (dx * dy).ln())
    }

    /// Largest log-density at 49 points along one side of `b`.
    fn edge_max(&self, b: [f64; 4], side: usize) -> f64 {
        let (axis, other) = (side / 2, 1 - side / 2);
        let (lo, hi) = (b[2 * other], b[2 * other + 1]);
        (0..=48)
            .map(|i| {
                let mut p = [0.; 2];
                p[axis] = b[side];
                p[other] = lo + (hi - lo) * i as f64 / 48.;
                self.log_prob(p)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn compute_bounds(&self) -> [f64; 4] {
        match self.id {
            TargetId::Banana => [-4.2, 4.2, -2.5, 5.9],
            TargetId::Funnel => [-5.0, 5.0, -4.5, 4.5],
            TargetId::FourModes => [-5.0, 5.0, -5.0, 5.0],
            TargetId::StudentT => [-6.0, 6.0, -6.0, 6.0],
            TargetId::Donut => [-4.2, 4.2, -4.2, 4.2],
            TargetId::TwoMoons => [-3.6, 3.6, -2.6, 2.6],
            TargetId::StiffGaussian => [-6.0, 6.0, -4.5, 4.5],
            TargetId::Logistic => [-1.5, 6.5, -6.0, 1.5],
            TargetId::Squiggle => [-6.0, 6.0, -4.0, 4.0],
            TargetId::CrossingTraces => [-5.0, 5.0, -2.0, 2.0],
            TargetId::PhaseAliases => [-5.5, 5.5, -5.5, 5.5],
            TargetId::Bod => [2.4, 4.2, -2.9, 1.7],
            TargetId::Mixture => [0.9, 5.5, 0.9, 5.5],
            TargetId::SpikeSlab => [-5.0, 5.0, -5.0, 5.0],
            TargetId::Comb => [-0.2, 1.7, -2.4, 2.4],
            TargetId::GpPeriodic => [-2.4, 1.4, -2.8, 2.3],
            TargetId::MoireLattice => [-4.8, 4.8, -4.8, 4.8],
            TargetId::InducedFit => [-4.8, 4.8, -4.4, 4.4],
            TargetId::Fuzzed => {
                let flow = self.flow.as_ref().expect("fuzzed target has a flow");
                let mut rng = Rng::new(7 + self.seed as u64);
                let n = 3000;
                let mut xs = Vec::with_capacity(n);
                let mut ys = Vec::with_capacity(n);
                for _ in 0..n {
                    let x = flow.forward(Flow::sample_base(&mut rng));
                    if x[0].is_finite() && x[1].is_finite() {
                        xs.push(x[0]);
                        ys.push(x[1]);
                    }
                }
                xs.sort_by(f64::total_cmp);
                ys.sort_by(f64::total_cmp);
                let q = |v: &Vec<f64>, p: f64| v[((v.len() as f64 - 1.0) * p) as usize];
                let (x0, x1) = (q(&xs, 0.01), q(&xs, 0.99));
                let (y0, y1) = (q(&ys, 0.01), q(&ys, 0.99));
                let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
                let half = 0.62 * (x1 - x0).max(y1 - y0).max(1.0);
                [cx - half, cx + half, cy - half, cy + half]
            }
        }
    }

    /// Deliberately off-center start for Markov chains.
    pub fn init_point(&self) -> [f64; 2] {
        match self.id {
            TargetId::Banana => [-2.0, 1.5],
            TargetId::Funnel => [1.5, 1.8],
            TargetId::FourModes => [-2.6, -2.4],
            TargetId::StudentT => [2.2, -1.8],
            TargetId::Donut => [2.6, 0.0],
            TargetId::TwoMoons => [-1.8, 0.6],
            TargetId::StiffGaussian => [-3.0, -0.5],
            TargetId::Logistic => [0.5, -0.5],
            TargetId::Squiggle => [-3.0, 1.0],
            TargetId::CrossingTraces => [-2.5, 0.65],
            TargetId::PhaseAliases => [-3.0, -1.5],
            TargetId::Bod => [3.5, -1.7],
            TargetId::Mixture => [3.2, 3.6],
            TargetId::SpikeSlab => [-2.4, 1.8],
            TargetId::Comb => [1.5, 0.3],
            TargetId::GpPeriodic => [0.6, -1.8],
            TargetId::MoireLattice => [-2.1, 1.8],
            TargetId::InducedFit => [-2.35, -0.2],
            TargetId::Fuzzed => {
                let b = self.bounds;
                [b[0] + 0.35 * (b[1] - b[0]), b[2] + 0.55 * (b[3] - b[2])]
            }
        }
    }

    /// Unnormalized log-density.
    pub fn log_prob(&self, p: [f64; 2]) -> f64 {
        let [x, y] = p;
        match self.id {
            TargetId::Banana => {
                let u = y - 0.45 * (x * x - 1.0);
                -0.5 * (x / 1.6).powi(2) - 0.5 * (u / 0.35).powi(2)
            }
            TargetId::Funnel => {
                let sig_y = 1.35;
                -0.5 * (y / sig_y).powi(2) - 0.5 * y - 0.5 * x * x * (-y).exp()
            }
            TargetId::FourModes => {
                const MODES: [(f64, f64, f64, f64); 4] = [
                    (-2.5, -2.2, 0.42, 0.30),
                    (2.5, -2.0, 0.42, 0.25),
                    (2.4, 2.3, 0.42, 0.25),
                    (-2.2, 2.5, 0.45, 0.20),
                ];
                let mut acc = f64::NEG_INFINITY;
                for (mx, my, s, w) in MODES {
                    let l = (w / (s * s)).ln() - 0.5 * ((x - mx).powi(2) + (y - my).powi(2)) / (s * s);
                    acc = log_add_exp(acc, l);
                }
                acc
            }
            TargetId::StudentT => {
                let (nu, rho) = (1.8, 0.72);
                let quad = (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho);
                -0.5 * (nu + 2.0) * (1.0 + quad / nu).ln()
            }
            TargetId::Donut => {
                let r = (x * x + y * y).sqrt();
                -0.5 * ((r - 2.5) / 0.30).powi(2)
            }
            TargetId::TwoMoons => {
                // Scaled sklearn moons: upper arc centred (-1, -0.5), lower arc centred (1, 0.5), radius 2.
                let s = 0.2;
                let d1 = arc_distance([x + 1.0, y + 0.5], 2.0, true);
                let d2 = arc_distance([x - 1.0, y - 0.5], 2.0, false);
                let l1 = -0.5 * (d1 / s).powi(2);
                let l2 = -0.5 * (d2 / s).powi(2);
                log_add_exp(l1, l2) - 0.5 * (x * x + y * y) / 36.0
            }
            TargetId::StiffGaussian => {
                let (s, c) = (0.5236f64).sin_cos();
                let u = c * x + s * y;
                let v = -s * x + c * y;
                -0.5 * ((u / 2.4).powi(2) + (v / 0.1).powi(2))
            }
            TargetId::Logistic => {
                let mut lp = -0.5 * (x * x + y * y) / (2.5 * 2.5);
                for &[a, b, label] in &self.logistic {
                    let t = a * x + b * y;
                    lp += if label > 0.5 { log_sigmoid(t) } else { log_sigmoid(-t) };
                }
                lp
            }
            TargetId::Squiggle => {
                let u = y - 1.4 * (1.5 * x).sin();
                -0.5 * (x / 2.2).powi(2) - 0.5 * (u / 0.32).powi(2)
            }
            TargetId::Bod => bod_log_prob(x, y),
            TargetId::Mixture => mixture_log_prob(x, y),
            TargetId::SpikeSlab => {
                let mut acc = f64::NEG_INFINITY;
                for (w, mx, my, s) in SPIKE_SLAB {
                    let l = (w / (s * s)).ln() - 0.5 * ((x - mx).powi(2) + (y - my).powi(2)) / (s * s);
                    acc = log_add_exp(acc, l);
                }
                acc
            }
            TargetId::Comb => comb_log_prob(x, y),
            TargetId::CrossingTraces | TargetId::PhaseAliases => {
                // Pull the unit-square experiments in templates/planar_posterior.py back
                // to the real plane. Evaluate the log Jacobian without subtracting from 1.
                let (u, v) = (log_sigmoid(x).exp(), log_sigmoid(y).exp());
                let jac = log_sigmoid(x) + log_sigmoid(-x) + log_sigmoid(y) + log_sigmoid(-y);
                let tau = std::f64::consts::TAU;
                if self.id == TargetId::CrossingTraces {
                    let wave = 0.28 * (tau * (u + 0.08)).sin();
                    let branch = |w: f64| -0.5 * ((v - 0.5 - w) / 0.029).powi(2);
                    jac + log_add_exp(0.7_f64.ln() + branch(wave), 0.3_f64.ln() + branch(-wave))
                } else {
                    jac + 3.0 * (tau * (3.0 * u + v)).cos() - 0.5 * ((v - u * u - 0.1) / 0.09).powi(2)
                }
            }
            TargetId::GpPeriodic => gp_periodic_log_prob(x, y),
            TargetId::MoireLattice => {
                let a1 = 2.90 * x + 1.05 * y + 0.30;
                let a2 = -1.10 * x + 2.85 * y - 0.50;
                -0.5 * ((x / 1.40).powi(2) + (y / 1.40).powi(2)) + 1.45 * a1.cos() + 1.35 * a2.cos()
            }
            TargetId::InducedFit => {
                let (s, c) = (0.26f64).sin_cos();
                let u0 = c * (x + 2.35) + s * (y + 0.75);
                let v0 = -s * (x + 2.35) + c * (y + 0.75);
                let l0 = (0.36f64 / (0.15 * 1.05)).ln() - 0.5 * ((u0 / 0.15).powi(2) + (v0 / 1.05).powi(2));

                let u1 = c * (x - 2.35) + s * (y + 0.75);
                let v1 = -s * (x - 2.35) + c * (y + 0.75);
                let l1 = (0.34f64 / (1.05 * 0.15)).ln() - 0.5 * ((u1 / 1.05).powi(2) + (v1 / 0.15).powi(2));

                let bx = x / 0.95;
                let by = (y - 2.05 + 0.42 * (bx * bx - 1.0)) / 0.19;
                let l2 = (0.30f64 / (0.95 * 0.19)).ln() - 0.5 * (bx * bx + by * by);
                log_add_exp(log_add_exp(l0, l1), l2)
            }
            TargetId::Fuzzed => self.flow.as_ref().map_or(f64::NEG_INFINITY, |f| f.log_prob(p)),
        }
    }

    /// Gradient of the log-density.
    pub fn grad_log_prob(&self, p: [f64; 2]) -> [f64; 2] {
        let [x, y] = p;
        match self.id {
            TargetId::Banana => {
                let u = y - 0.45 * (x * x - 1.0);
                let is2 = 1.0 / (0.35 * 0.35);
                [-x / (1.6 * 1.6) + u * is2 * 0.9 * x, -u * is2]
            }
            TargetId::Funnel => {
                let iv = (-y).exp();
                [-x * iv, -y / (1.35 * 1.35) - 0.5 + 0.5 * x * x * iv]
            }
            TargetId::StudentT => {
                let (nu, rho) = (1.8, 0.72);
                let id = 1.0 / (1.0 - rho * rho);
                let quad = (x * x - 2.0 * rho * x * y + y * y) * id;
                let f = -(nu + 2.0) / (nu + quad);
                [f * (x - rho * y) * id, f * (y - rho * x) * id]
            }
            TargetId::Donut => {
                let r = (x * x + y * y).sqrt().max(1e-9);
                let f = -((r - 2.5) / (0.30 * 0.30)) / r;
                [f * x, f * y]
            }
            TargetId::StiffGaussian => {
                let (s, c) = (0.5236f64).sin_cos();
                let u = c * x + s * y;
                let v = -s * x + c * y;
                let gu = -u / (2.4 * 2.4);
                let gv = -v / (0.1 * 0.1);
                [c * gu - s * gv, s * gu + c * gv]
            }
            TargetId::Squiggle => {
                let u = y - 1.4 * (1.5 * x).sin();
                let iu = u / (0.32 * 0.32);
                [-x / (2.2 * 2.2) + iu * 1.4 * 1.5 * (1.5 * x).cos(), -iu]
            }
            TargetId::MoireLattice => {
                let a1 = 2.90 * x + 1.05 * y + 0.30;
                let a2 = -1.10 * x + 2.85 * y - 0.50;
                let iv = 1.0 / (1.40 * 1.40);
                [
                    -x * iv - 1.45 * 2.90 * a1.sin() + 1.35 * 1.10 * a2.sin(),
                    -y * iv - 1.45 * 1.05 * a1.sin() - 1.35 * 2.85 * a2.sin(),
                ]
            }
            _ => self.fd_grad(p),
        }
    }

    fn fd_grad(&self, p: [f64; 2]) -> [f64; 2] {
        let mut g = [0.0; 2];
        for j in 0..2 {
            let h = 1e-5 * p[j].abs().max(1.0);
            let mut a = p;
            let mut b = p;
            a[j] += h;
            b[j] -= h;
            g[j] = (self.log_prob(a) - self.log_prob(b)) / (2.0 * h);
        }
        g
    }
}

/// Distance from `p` (relative to the arc center) to a half circle of radius `r`
/// (upper half if `upper`, else lower half).
fn arc_distance(p: [f64; 2], r: f64, upper: bool) -> f64 {
    let on_side = if upper { p[1] >= 0.0 } else { p[1] <= 0.0 };
    if on_side {
        ((p[0] * p[0] + p[1] * p[1]).sqrt() - r).abs()
    } else {
        let d1 = ((p[0] - r).powi(2) + p[1] * p[1]).sqrt();
        let d2 = ((p[0] + r).powi(2) + p[1] * p[1]).sqrt();
        d1.min(d2)
    }
}

fn logistic_data() -> Vec<[f64; 3]> {
    let mut rng = Rng::new(20_241_207);
    let beta = [2.2, -1.6];
    (0..16)
        .map(|_| {
            let a = rng.normal();
            let b = rng.normal();
            let t = beta[0] * a + beta[1] * b;
            let p = 1.0 / (1.0 + (-t).exp());
            let label = if rng.uniform() < p { 1.0 } else { 0.0 };
            [a, b, label]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Target> {
        let mut v: Vec<Target> = ALL_TARGETS.iter().map(|&id| Target::new(id, 1)).collect();
        v.push(Target::new(TargetId::Fuzzed, 9));
        v
    }

    #[test]
    fn planar_targets_match_python_after_change_of_variables() {
        // Independent values from the Python targets plus log(u(1-u)v(1-v)).
        let logit = |u: f64| (u / (1.0 - u)).ln();
        for (u, v, crossing, aliases) in [
            (0.25, 0.4, -16.868226283621173, -4.819604316285013),
            (0.59, 0.43, -21.465697829102044, -1.9184917061955598),
            (0.8, 0.72, -5.1150800061246064, -1.2718366822936882),
        ] {
            for (id, expected) in [(TargetId::CrossingTraces, crossing), (TargetId::PhaseAliases, aliases)] {
                let t = Target::new(id, 1);
                assert!((t.log_prob([logit(u), logit(v)]) - expected).abs() < 1e-10);
                assert!(t.log_prob([1000.0, -1000.0]).is_finite());
            }
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        for t in all() {
            let b = t.bounds();
            for i in 0..7 {
                for j in 0..7 {
                    let p = [
                        b[0] + (b[1] - b[0]) * (0.1 + 0.8 * i as f64 / 6.0),
                        b[2] + (b[3] - b[2]) * (0.1 + 0.8 * j as f64 / 6.0),
                    ];
                    let g = t.grad_log_prob(p);
                    let f = t.fd_grad(p);
                    for k in 0..2 {
                        assert!(
                            (g[k] - f[k]).abs() <= 1e-4 * (1.0 + g[k].abs()),
                            "{:?} at {:?}: {:?} vs {:?}",
                            t.id,
                            p,
                            g,
                            f
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mass_is_inside_bounds() {
        // At least ~97% of the grid mass over a 3x-wider window must fall inside the viewport.
        for t in all() {
            let b = t.bounds();
            let (w, h) = (b[1] - b[0], b[3] - b[2]);
            let big = [b[0] - w, b[1] + w, b[2] - h, b[3] + h];
            let n = 300;
            let mut lps = Vec::with_capacity(n * n);
            for iy in 0..n {
                for ix in 0..n {
                    let x = big[0] + (ix as f64 + 0.5) / n as f64 * (big[1] - big[0]);
                    let y = big[2] + (iy as f64 + 0.5) / n as f64 * (big[3] - big[2]);
                    lps.push(([x, y], t.log_prob([x, y])));
                }
            }
            let m = lps.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max);
            let (mut tot, mut inside) = (0.0, 0.0);
            for (p, lp) in lps {
                let w = (lp - m).exp();
                tot += w;
                if p[0] >= b[0] && p[0] <= b[1] && p[1] >= b[2] && p[1] <= b[3] {
                    inside += w;
                }
            }
            let frac = inside / tot;
            let floor = if t.id == TargetId::StudentT { 0.85 } else { 0.97 };
            assert!(frac > floor, "{:?}: only {:.3} of mass inside bounds", t.id, frac);
        }
    }

    #[test]
    fn label_switching_is_symmetric() {
        let t = Target::new(TargetId::Mixture, 1);
        for p in [[2.0, 4.3], [1.4, 3.0], [4.9, 2.2]] {
            assert!((t.log_prob(p) - t.log_prob([p[1], p[0]])).abs() < 1e-12);
        }
    }

    #[test]
    fn spike_and_slab_split_the_mass() {
        let t = Target::new(TargetId::SpikeSlab, 1);
        let (n, b) = (2000, t.bounds());
        let (mut tot, mut spike) = (0.0, 0.0);
        for iy in 0..n {
            for ix in 0..n {
                let x = b[0] + (ix as f64 + 0.5) / n as f64 * (b[1] - b[0]);
                let y = b[2] + (iy as f64 + 0.5) / n as f64 * (b[3] - b[2]);
                let w = t.log_prob([x, y]).exp();
                tot += w;
                if (x - 1.0).abs() < 0.4 && (y + 0.8).abs() < 0.4 {
                    spike += w;
                }
            }
        }
        assert!((spike / tot - 0.51).abs() < 0.03, "spike holds {:.3}", spike / tot);
    }

    #[test]
    fn comb_has_aliased_teeth() {
        // The data favour f = 0.31; the aliases at 1 − f and 1 + f must be local peaks too,
        // each far above the valley between them.
        let t = Target::new(TargetId::Comb, 1);
        let peak = |lo: f64, hi: f64| {
            let mut best = f64::NEG_INFINITY;
            for i in 0..=200 {
                for j in 0..=200 {
                    let f = lo + (hi - lo) * i as f64 / 200.0;
                    let a = -2.4 + 4.8 * j as f64 / 200.0;
                    best = best.max(t.log_prob([f, a]));
                }
            }
            best
        };
        let valley = t.log_prob([1.0, 1.0]).max(t.log_prob([1.0, -1.0]));
        for (lo, hi) in [(0.25, 0.37), (0.63, 0.75), (1.25, 1.37)] {
            assert!(peak(lo, hi) > valley + 2.0, "no tooth in [{lo}, {hi}]");
        }
    }

    #[test]
    fn fuzzed_inverse_roundtrips() {
        let f = Flow::from_seed(3);
        let mut rng = Rng::new(5);
        for _ in 0..50 {
            let z = Flow::sample_base(&mut rng);
            let (z2, _) = f.inverse(f.forward(z));
            assert!((z[0] - z2[0]).abs() < 1e-8 && (z[1] - z2[1]).abs() < 1e-8);
        }
    }

    #[test]
    fn boxes_nest_and_support_holds_the_whole_posterior() {
        let mut targets = all();
        targets.extend((10..30).map(|seed| Target::new(TargetId::Fuzzed, seed)));
        std::thread::scope(|scope| {
            for t in targets {
                scope.spawn(move || {
                    let (v, d, s) = (t.bounds(), t.domain(), t.support());
                    for k in 0..4 {
                        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                        assert!(sign * (v[k] - d[k]) >= 0.0 && sign * (d[k] - s[k]) >= 0.0, "{:?}: {v:?} {d:?} {s:?}", t.id);
                    }
                    if t.id == TargetId::StudentT {
                        // P(xᵀΣ⁻¹x > q) = (1 + q/ν)^(−ν/2), and the box holds the ellipse q = R².
                        let r = s.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min);
                        assert!((1.0 + r * r / 1.8).powf(-0.9) < 1e-6);
                        return;
                    }
                    // Everything within 1.5x the box, on a grid that resolves the narrowest spike.
                    let n = 1000;
                    let (w, h) = (s[1] - s[0], s[3] - s[2]);
                    let (mut inside, mut outside) = (0.0, 0.0);
                    for i in 0..n {
                        for j in 0..n {
                            let u = [i, j].map(|k| 1.5 * ((k as f64 + 0.5) / n as f64 - 0.5));
                            let p = t.log_prob([0.5 * (s[0] + s[1]) + w * u[0], 0.5 * (s[2] + s[3]) + h * u[1]]).exp();
                            if u.iter().all(|u| u.abs() <= 0.5) { inside += p } else { outside += p }
                        }
                    }
                    assert!(outside < 5e-6 * inside, "{:?} seed {}: {:.1e} outside {s:?}", t.id, t.seed, outside / inside);
                });
            }
        });
    }
}
