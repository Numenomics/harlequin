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
    EightSchools,
    StiffGaussian,
    Logistic,
    Squiggle,
    RingOfEight,
    Motorcycle,
    Bod,
    Mixture,
    SpikeSlab,
    Comb,
    Fuzzed,
}

pub const ALL_TARGETS: [TargetId; 17] = [
    TargetId::Banana,
    TargetId::Funnel,
    TargetId::EightSchools,
    TargetId::TwoMoons,
    TargetId::FourModes,
    TargetId::RingOfEight,
    TargetId::SpikeSlab,
    TargetId::StudentT,
    TargetId::Donut,
    TargetId::StiffGaussian,
    TargetId::Logistic,
    TargetId::Squiggle,
    TargetId::Motorcycle,
    TargetId::Bod,
    TargetId::Mixture,
    TargetId::Comb,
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
            Self::EightSchools => "eight_schools",
            Self::StiffGaussian => "stiff_gaussian",
            Self::Logistic => "logistic",
            Self::Squiggle => "squiggle",
            Self::RingOfEight => "ring_of_eight",
            Self::Motorcycle => "motorcycle",
            Self::Bod => "bod",
            Self::Mixture => "mixture",
            Self::SpikeSlab => "spike_slab",
            Self::Comb => "comb",
            Self::Fuzzed => "fuzzed",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        ALL_TARGETS.iter().copied().find(|t| t.key() == key)
    }
}

const SCHOOL_Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const SCHOOL_SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

/// The motorcycle crash-test data (Silverman 1985; `MASS::mcycle`), every fourth of the 133
/// observations: time after impact in ms and head acceleration in g.
pub const MCYCLE_MS: [f64; 34] = [
    2.4, 4.0, 7.8, 9.6, 11.0, 13.8, 14.6, 15.4, 15.6, 16.0, 16.2, 16.8, 17.6, 17.8, 19.4, 20.4, 22.0, 24.2, 25.0, 26.0,
    27.0, 27.6, 28.6, 31.2, 33.4, 35.2, 35.6, 38.0, 40.4, 42.8, 44.4, 47.8, 53.2, 57.6,
];
pub const MCYCLE_G: [f64; 34] = [
    0.0, -2.7, -2.7, -2.7, -5.4, 0.0, -9.3, -22.8, -40.2, -42.9, -61.7, -71.0, -85.6, -104.4, -85.6, -117.9, -123.1,
    -95.1, -57.6, -5.4, -16.0, 4.0, 46.9, 8.1, 16.0, -16.0, 32.1, 10.7, -13.3, 0.0, 0.0, -14.7, -14.7, 10.7,
];

/// Biochemical oxygen demand (Bates and Watts 1988; R's `datasets::BOD`): days and mg/l.
pub const BOD_DAYS: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0];
pub const BOD_DEMAND: [f64; 6] = [8.3, 10.3, 19.0, 16.0, 15.6, 19.8];

/// Gaussian-process regression on the motorcycle data with a squared-exponential kernel,
/// `y ~ N(0, α² (K_ρ + λ I))`. The latent curve is integrated out as usual, and so is the
/// signal variance `α² ~ InvGamma(1, 1)`, which leaves an exact two-parameter posterior over
/// the length-scale ρ (ms) and the noise-to-signal ratio λ.
#[derive(Clone, Debug)]
pub struct MotorcycleGp {
    /// Standardised accelerations.
    y: Vec<f64>,
    /// Squared time differences, row-major.
    d2: Vec<f64>,
}

impl MotorcycleGp {
    fn new() -> Self {
        let n = MCYCLE_MS.len();
        let mean = MCYCLE_G.iter().sum::<f64>() / n as f64;
        let sd = (MCYCLE_G.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt();
        let y = MCYCLE_G.iter().map(|a| (a - mean) / sd).collect();
        let mut d2 = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                d2[i * n + j] = (MCYCLE_MS[i] - MCYCLE_MS[j]).powi(2);
            }
        }
        Self { y, d2 }
    }

    /// log p(log ρ, log λ | y), up to a constant. Priors: log ρ ~ N(log 5, 1), log λ ~ N(log 0.2, 1.5²).
    fn log_prob(&self, log_rho: f64, log_lambda: f64) -> f64 {
        let n = self.y.len();
        let (rho, lambda) = (log_rho.exp(), log_lambda.exp());
        if !(rho.is_finite() && lambda.is_finite() && rho > 0.0) {
            return f64::NEG_INFINITY;
        }
        // Cholesky of A = K_ρ + (λ + jitter) I, in place in the lower triangle.
        let inv = -0.5 / (rho * rho);
        let mut l = vec![0.0; n * n];
        let mut log_det = 0.0;
        for i in 0..n {
            for j in 0..=i {
                let mut v = (self.d2[i * n + j] * inv).exp();
                if i == j {
                    v += lambda + 1e-9;
                }
                for k in 0..j {
                    v -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if !(v > 0.0) {
                        return f64::NEG_INFINITY;
                    }
                    l[i * n + i] = v.sqrt();
                    log_det += 2.0 * l[i * n + i].ln();
                } else {
                    l[i * n + j] = v / l[j * n + j];
                }
            }
        }
        // yᵀ A⁻¹ y = |L⁻¹ y|².
        let mut quad = 0.0;
        let mut w = vec![0.0; n];
        for i in 0..n {
            let mut v = self.y[i];
            for k in 0..i {
                v -= l[i * n + k] * w[k];
            }
            w[i] = v / l[i * n + i];
            quad += w[i] * w[i];
        }
        let prior = -0.5 * (log_rho - 5.0f64.ln()).powi(2) - 0.5 * ((log_lambda - 0.2f64.ln()) / 1.5).powi(2);
        -0.5 * log_det - (1.0 + 0.5 * n as f64) * (1.0 + 0.5 * quad).ln() + prior
    }
}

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

/// Spike and slab: (weight, centre x, centre y, standard deviation) of the two round Gaussians.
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

#[derive(Clone, Debug)]
pub struct Target {
    pub id: TargetId,
    pub seed: u32,
    flow: Option<Flow>,
    logistic: Vec<[f64; 3]>,
    gp: Option<MotorcycleGp>,
    bounds: [f64; 4],
}

impl Target {
    pub fn new(id: TargetId, seed: u32) -> Self {
        let mut t = Self { id, seed, flow: None, logistic: Vec::new(), gp: None, bounds: [0.0; 4] };
        match id {
            TargetId::Fuzzed => t.flow = Some(Flow::from_seed(seed)),
            TargetId::Logistic => t.logistic = logistic_data(),
            TargetId::Motorcycle => t.gp = Some(MotorcycleGp::new()),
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
            TargetId::EightSchools => "Eight schools",
            TargetId::StiffGaussian => "Stiff Gaussian",
            TargetId::Logistic => "Logistic regression",
            TargetId::Squiggle => "Squiggle",
            TargetId::RingOfEight => "Ring of eight",
            TargetId::Motorcycle => "Motorcycle GP",
            TargetId::Bod => "Oxygen demand",
            TargetId::Mixture => "Label switching",
            TargetId::SpikeSlab => "Spike and slab",
            TargetId::Comb => "Frequency comb",
            TargetId::Fuzzed => "Fuzzed posterior",
        }
    }

    pub fn blurb(&self) -> &'static str {
        match self.id {
            TargetId::Banana => "A curved valley. Straight-line proposals keep cutting the corner.",
            TargetId::Funnel => "The scale of x depends exponentially on y. One step size cannot fit both the neck and the mouth.",
            TargetId::FourModes => "Four separated modes with unequal weights. Local samplers get stuck in whichever they find first.",
            TargetId::StudentT => "Correlated, with polynomial tails so heavy that the variance is infinite.",
            TargetId::Donut => "Mass on a thin ring. Every direction is curved.",
            TargetId::TwoMoons => "Two interleaved crescents, the classic shape of the two-moons simulator posterior.",
            TargetId::EightSchools => "The centered eight-schools model: school 1's effect against log τ, with μ and the other seven schools integrated out exactly. Small τ makes a funnel.",
            TargetId::StiffGaussian => "A Gaussian with condition number 576. Leapfrog stability needs ε below 0.24, so the long axis takes hundreds of steps.",
            TargetId::Logistic => "Two coefficients of a logistic regression on 16 points with a weak prior. Skewed where the data nearly separate.",
            TargetId::Squiggle => "A sine-shaped ridge. Curvature changes sign along the valley.",
            TargetId::RingOfEight => "Eight equal modes on a circle, far apart. A test of whether a method finds all of them.",
            TargetId::Motorcycle => "Gaussian-process regression on the motorcycle crash-test data (every fourth of the 133 points). The curve and the signal variance are integrated out exactly, which leaves the kernel's length-scale against the noise-to-signal ratio.",
            TargetId::Bod => "A saturating curve fitted to six oxygen-demand measurements. The data cannot tell a high ceiling approached slowly from a low one reached fast, so the posterior is a long bent ridge.",
            TargetId::Mixture => "The two means of a two-component mixture fitted to 17 Old Faithful eruption lengths. Swapping the labels gives the same fit, so the posterior has two mirror-image modes with nothing between them.",
            TargetId::SpikeSlab => "A needle holding half the mass inside a broad Gaussian that holds the rest. A step size that suits one is 23 times wrong for the other.",
            TargetId::Comb => "Frequency against amplitude of a sinusoid read five times, about once per time unit (simulated). Such readings cannot tell a frequency from its aliases, so the posterior is a row of teeth, alternately up and down, joined along zero amplitude.",
            TargetId::Fuzzed => "A random invertible warp of a two-component mixture, generated like a Bayes-AFL test case. The density is exact. Reroll for a new one.",
        }
    }

    pub fn axis_labels(&self) -> (&'static str, &'static str) {
        match self.id {
            TargetId::Funnel => ("x", "log scale y"),
            TargetId::EightSchools => ("θ₁ / 10", "log τ"),
            TargetId::Logistic => ("β₁", "β₂"),
            TargetId::Motorcycle => ("log length-scale ρ (ms)", "log noise-to-signal λ"),
            TargetId::Bod => ("log ceiling θ₁", "log rate θ₂"),
            TargetId::Mixture => ("mean μ₁ (min)", "mean μ₂ (min)"),
            TargetId::Comb => ("frequency f", "amplitude A"),
            _ => ("x₁", "x₂"),
        }
    }

    /// Whether both axes share units (letterbox to equal aspect).
    pub fn equal_aspect(&self) -> bool {
        !matches!(self.id, TargetId::EightSchools | TargetId::Funnel | TargetId::Motorcycle | TargetId::Bod | TargetId::Comb)
    }

    /// Viewport [xmin, xmax, ymin, ymax].
    pub fn bounds(&self) -> [f64; 4] {
        self.bounds
    }

    fn compute_bounds(&self) -> [f64; 4] {
        match self.id {
            TargetId::Banana => [-4.2, 4.2, -2.5, 5.9],
            TargetId::Funnel => [-5.0, 5.0, -4.5, 4.5],
            TargetId::FourModes => [-5.0, 5.0, -5.0, 5.0],
            TargetId::StudentT => [-6.0, 6.0, -6.0, 6.0],
            TargetId::Donut => [-4.2, 4.2, -4.2, 4.2],
            TargetId::TwoMoons => [-3.6, 3.6, -2.6, 2.6],
            TargetId::EightSchools => [-2.6, 5.4, -6.0, 4.0],
            TargetId::StiffGaussian => [-6.0, 6.0, -4.5, 4.5],
            TargetId::Logistic => [-1.5, 6.5, -6.0, 1.5],
            TargetId::Squiggle => [-6.0, 6.0, -4.0, 4.0],
            TargetId::RingOfEight => [-4.6, 4.6, -4.6, 4.6],
            TargetId::Motorcycle => [0.2, 2.4, -4.4, 0.4],
            TargetId::Bod => [2.4, 4.2, -2.9, 1.7],
            TargetId::Mixture => [0.9, 5.5, 0.9, 5.5],
            TargetId::SpikeSlab => [-5.0, 5.0, -5.0, 5.0],
            TargetId::Comb => [-0.2, 1.7, -2.4, 2.4],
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

    /// Deliberately off-centre start for Markov chains.
    pub fn init_point(&self) -> [f64; 2] {
        match self.id {
            TargetId::Banana => [-2.0, 1.5],
            TargetId::Funnel => [1.5, 1.8],
            TargetId::FourModes => [-2.6, -2.4],
            TargetId::StudentT => [2.2, -1.8],
            TargetId::Donut => [2.6, 0.0],
            TargetId::TwoMoons => [-1.8, 0.6],
            TargetId::EightSchools => [1.2, 1.5],
            TargetId::StiffGaussian => [-3.0, -0.5],
            TargetId::Logistic => [0.5, -0.5],
            TargetId::Squiggle => [-3.0, 1.0],
            TargetId::RingOfEight => [3.0, 0.2],
            TargetId::Motorcycle => [1.9, -0.8],
            TargetId::Bod => [3.5, -1.7],
            TargetId::Mixture => [3.2, 3.6],
            TargetId::SpikeSlab => [-2.4, 1.8],
            TargetId::Comb => [1.5, 0.3],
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
            TargetId::EightSchools => eight_schools_log_prob(10.0 * x, y),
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
            TargetId::RingOfEight => {
                let mut acc = f64::NEG_INFINITY;
                for k in 0..8 {
                    let a = k as f64 * std::f64::consts::PI / 4.0;
                    let (mx, my) = (3.0 * a.cos(), 3.0 * a.sin());
                    let l = -0.5 * ((x - mx).powi(2) + (y - my).powi(2)) / (0.32 * 0.32);
                    acc = log_add_exp(acc, l);
                }
                acc
            }
            TargetId::Motorcycle => self.gp.as_ref().map_or(f64::NEG_INFINITY, |g| g.log_prob(x, y)),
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

/// Distance from `p` (relative to the arc centre) to a half circle of radius `r`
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

/// log p(θ₁, log τ | y) for the centred eight-schools model with μ ~ N(0, 5²), τ ~ half-Cauchy(0, 5),
/// integrating μ and θ₂..θ₈ out in closed form.
fn eight_schools_log_prob(theta1: f64, log_tau: f64) -> f64 {
    let tau2 = (2.0 * log_tau).exp();
    if !tau2.is_finite() {
        return f64::NEG_INFINITY;
    }
    // Integrate μ against schools 2..8 and the prior first (no 1/τ² terms), then
    // θ₁ | rest ~ N(L'/P', τ² + 1/P'). This stays accurate as τ → 0.
    let (mut sum_lv, mut p, mut l, mut q) = (25f64.ln(), 1.0 / 25.0, 0.0, 0.0);
    for j in 1..8 {
        let v = SCHOOL_SIGMA[j] * SCHOOL_SIGMA[j] + tau2;
        sum_lv += v.ln();
        p += 1.0 / v;
        l += SCHOOL_Y[j] / v;
        q += SCHOOL_Y[j] * SCHOOL_Y[j] / v;
    }
    let m = l / p;
    let marg = -0.5 * sum_lv - 0.5 * (q - l * m) - 0.5 * (1.0 + tau2 * p).ln()
        - 0.5 * (theta1 - m).powi(2) / (tau2 + 1.0 / p);
    let lik1 = -0.5 * ((SCHOOL_Y[0] - theta1) / SCHOOL_SIGMA[0]).powi(2);
    let tau_prior = log_tau - (1.0 + tau2 / 25.0).ln();
    marg + lik1 + tau_prior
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
    fn eight_schools_is_stable_in_the_neck() {
        // As log τ → −∞ the density tends to exp(log τ) times a fixed Gaussian in θ₁.
        let t = Target::new(TargetId::EightSchools, 1);
        let d = t.log_prob([0.44, -20.0]) - t.log_prob([0.44, -30.0]);
        assert!((d - 10.0).abs() < 1e-6, "slope in log τ should be 1, got {}", d / 10.0);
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
}
