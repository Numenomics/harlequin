//! What the frozen-proposal methods share: a scaled frame, a counted pilot, normalized
//! densities with exact samplers, and the store for importance-weighted draws.
//!
//! Everything a pilot learns is frozen before the first draw. The draws that follow never
//! change the proposal, so an importance weight or an accept test against it is exact.

use crate::core::{mat, DrawKind, Draws, Metric, Oracle};
use crate::rng::Rng;
use crate::samplers::psis_is::{log_sum_exp, push_log_weighted};
use crate::scene::{Ink, Scene};
use crate::targets::Target;
use std::f64::consts::{PI, TAU};

/// Coordinates in which the longer side of the view is 10 units, so that one slider range fits
/// every posterior. Axes with a shared unit share a scale, which keeps circles round.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    centre: [f64; 2],
    scale: [f64; 2],
}

impl Frame {
    pub fn new(t: &Target) -> Self {
        let b = t.bounds();
        let mut scale = [0.1 * (b[1] - b[0]), 0.1 * (b[3] - b[2])];
        if t.equal_aspect() {
            scale = [scale[0].max(scale[1]); 2];
        }
        Self { centre: [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])], scale }
    }

    pub fn to_x(&self, u: [f64; 2]) -> [f64; 2] {
        [self.centre[0] + self.scale[0] * u[0], self.centre[1] + self.scale[1] * u[1]]
    }

    pub fn to_u(&self, x: [f64; 2]) -> [f64; 2] {
        [(x[0] - self.centre[0]) / self.scale[0], (x[1] - self.centre[1]) / self.scale[1]]
    }

    /// `log |dx/du|`, the same everywhere.
    pub fn log_area(&self) -> f64 {
        (self.scale[0] * self.scale[1]).ln()
    }

    /// A box `[xmin, xmax, ymin, ymax]` in frame coordinates.
    pub fn box_u(&self, b: [f64; 4]) -> [f64; 4] {
        let (lo, hi) = (self.to_u([b[0], b[2]]), self.to_u([b[1], b[3]]));
        [lo[0], hi[0], lo[1], hi[1]]
    }

    /// Frame points as the flat world pairs a scene takes.
    pub fn flat<'a>(&self, us: impl IntoIterator<Item = &'a [f64; 2]>) -> Vec<f64> {
        us.into_iter().flat_map(|&u| self.to_x(u)).collect()
    }

    /// Frame points with weights as the flat world triples a scene takes.
    pub fn flat_weighted(&self, us: &[[f64; 2]], w: &[f64]) -> Vec<f64> {
        us.iter()
            .zip(w)
            .flat_map(|(&u, &w)| {
                let [x, y] = self.to_x(u);
                [x, y, w]
            })
            .collect()
    }

    /// A lower-triangular factor in frame units, mapped to world units.
    pub fn factor(&self, l: [f64; 3]) -> [f64; 3] {
        [l[0] * self.scale[0], l[1] * self.scale[1], l[2] * self.scale[1]]
    }
}

pub fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// Slider value, or its default when the page passes a non-finite number.
pub fn slider(v: f64, default: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

/// Stage names with their states: done before `now`, ahead after it.
pub fn itinerary(names: &[&str], now: usize) -> Vec<(String, u8)> {
    let state = |i: usize| match i.cmp(&now) {
        std::cmp::Ordering::Less => 2,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Greater => 0,
    };
    names.iter().enumerate().map(|(i, n)| (n.to_string(), state(i))).collect()
}

/// Index drawn with probability proportional to `w`.
pub fn categorical(w: impl Iterator<Item = f64> + Clone, rng: &mut Rng) -> usize {
    let mut r = rng.uniform() * w.clone().sum::<f64>();
    let mut last = 0;
    for (i, v) in w.enumerate() {
        if v > 0.0 {
            last = i;
            r -= v;
            if r <= 0.0 {
                break;
            }
        }
    }
    last
}

/// Weighted mean and covariance.
pub fn moments(points: &[[f64; 2]], w: &[f64]) -> ([f64; 2], [[f64; 2]; 2]) {
    let total: f64 = w.iter().sum::<f64>().max(1e-300);
    let mut m = [0.0; 2];
    for (p, w) in points.iter().zip(w) {
        m[0] += w * p[0] / total;
        m[1] += w * p[1] / total;
    }
    let mut c = [[0.0; 2]; 2];
    for (p, w) in points.iter().zip(w) {
        let d = [p[0] - m[0], p[1] - m[1]];
        for i in 0..2 {
            for j in 0..2 {
                c[i][j] += w * d[i] * d[j] / total;
            }
        }
    }
    (m, c)
}

// ---------------------------------------------------------------------------
// Pilot
// ---------------------------------------------------------------------------

/// Strata per side of the first survey.
const SIDE: usize = 16;
/// Kernel widths of the later rounds, in strata.
const WIDTHS: [f64; 4] = [0.5, 0.3, 0.18, 0.12];
/// Exact number of `Pilot::step` micro-steps needed to complete a pilot survey.
pub const PILOT_STEPS: u64 = (SIDE + WIDTHS.len()) as u64;
const KERNELS: usize = 128;
/// Kernels start from a tempered cloud with at least this effective size.
const SPREAD: f64 = 40.0;

/// A stratified survey of the whole surface, then rounds of kernels around the points that carry
/// mass. Each reading is weighted against the mixture of all rounds, so the weighted cloud
/// approximates the posterior whichever round found a point.
pub struct Pilot {
    pub frame: Frame,
    ground: [f64; 4],
    pub points: Vec<[f64; 2]>,
    /// Log-density at each point.
    pub lp: Vec<f64>,
    /// Sum over rounds of draws times density.
    cover: Vec<f64>,
    rounds: Vec<(Vec<[f64; 2]>, f64)>,
    /// Normalized weights, set once the pilot is done.
    pub weights: Vec<f64>,
}

impl Pilot {
    pub fn new(t: &Target) -> Self {
        let frame = Frame::new(t);
        Self {
            frame,
            ground: frame.box_u(t.domain()),
            points: Vec::new(),
            lp: Vec::new(),
            cover: Vec::new(),
            rounds: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// The area that reading `i` stands for: the inverse of how densely all rounds cover it.
    pub fn area(&self, i: usize) -> f64 {
        1.0 / self.cover[i]
    }

    pub fn done(&self) -> bool {
        !self.weights.is_empty()
    }

    /// One row of the survey, or one round of kernels. Returns `true` when the cloud is final.
    pub fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let [l, r, b, t] = self.ground;
        let (dx, dy) = ((r - l) / SIDE as f64, (t - b) / SIDE as f64);
        let surveyed = self.points.len();
        if surveyed < SIDE * SIDE {
            let row = (surveyed / SIDE) as f64;
            for i in 0..SIDE {
                let u = [l + dx * (i as f64 + rng.uniform()), b + dy * (row + rng.uniform())];
                self.read(o, u, 1.0 / (dx * dy));
            }
            return false;
        }
        let h = WIDTHS[self.rounds.len()] * (dx * dy).sqrt();
        let anchors: Vec<_> = self.resample(KERNELS, SPREAD, rng).into_iter().map(|i| self.points[i]).collect();
        for (p, c) in self.points.iter().zip(&mut self.cover) {
            *c += kernels(&anchors, h, *p);
        }
        self.rounds.push((anchors, h));
        for k in 0..KERNELS {
            let a = self.rounds.last().unwrap().0[k];
            let u = [a[0] + h * rng.normal(), a[1] + h * rng.normal()];
            let on_ground = u[0] >= l && u[0] <= r && u[1] >= b && u[1] <= t;
            let mut cover = if on_ground { 1.0 / (dx * dy) } else { 0.0 };
            cover += self.rounds.iter().map(|(a, h)| kernels(a, *h, u)).sum::<f64>();
            self.read(o, u, cover);
        }
        if self.rounds.len() < WIDTHS.len() {
            return false;
        }
        self.weights = self.tempered(1.0);
        true
    }

    fn read(&mut self, o: &Oracle, u: [f64; 2], cover: f64) {
        self.points.push(u);
        self.lp.push(o.lp(self.frame.to_x(u)));
        self.cover.push(cover);
    }

    /// Normalized weights `(π / cover)^β`.
    fn tempered(&self, beta: f64) -> Vec<f64> {
        let lw: Vec<f64> = self.lp.iter().zip(&self.cover).map(|(l, c)| beta * (l - c.ln())).collect();
        let total = log_sum_exp(&lw);
        if !total.is_finite() {
            return vec![1.0 / lw.len() as f64; lw.len()];
        }
        lw.iter().map(|l| (l - total).exp()).collect()
    }

    /// Systematic resampling of point indices. The weights are flattened just enough to keep an
    /// effective size of `spread`; pass 0 for the posterior weights themselves.
    pub fn resample(&self, n: usize, spread: f64, rng: &mut Rng) -> Vec<usize> {
        let ess = |w: &[f64]| 1.0 / w.iter().map(|v| v * v).sum::<f64>();
        let mut w = self.tempered(1.0);
        if ess(&w) < spread {
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..20 {
                let mid = 0.5 * (lo + hi);
                w = self.tempered(mid);
                if ess(&w) < spread {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut at = rng.uniform() / n as f64;
        let mut sum = 0.0;
        for (i, w) in w.iter().enumerate() {
            sum += w;
            while at < sum && out.len() < n {
                out.push(i);
                at += 1.0 / n as f64;
            }
        }
        while out.len() < n {
            out.push(w.len() - 1);
        }
        out
    }

    /// Distinct points that stand for the cloud, with the share of the mass each one carries.
    pub fn condense(&self, n: usize, rng: &mut Rng) -> (Vec<[f64; 2]>, Vec<f64>) {
        let (mut points, mut w, mut last) = (Vec::new(), Vec::new(), usize::MAX);
        for i in self.resample(n, 0.0, rng) {
            if i != last {
                points.push(self.points[i]);
                w.push(0.0);
                last = i;
            }
            *w.last_mut().unwrap() += 1.0 / n as f64;
        }
        (points, w)
    }

    /// Points that carry weight, for fitting.
    pub fn cloud(&self) -> (Vec<[f64; 2]>, Vec<f64>) {
        let top = self.weights.iter().copied().fold(0.0, f64::max);
        let keep = self.points.iter().zip(&self.weights).filter(|p| *p.1 > 1e-6 * top);
        keep.map(|(p, w)| (*p, *w)).unzip()
    }

    pub fn progress(&self) -> String {
        let n = self.points.len();
        if n < SIDE * SIDE {
            format!("Pilot survey {}/{SIDE}", n / SIDE)
        } else {
            format!("Pilot round {}/{}", self.rounds.len(), WIDTHS.len())
        }
    }

    /// The last pilot step in words, for the narration.
    pub fn tell(&self) -> String {
        match (self.points.len(), self.rounds.last()) {
            (0, _) => format!("The setup reads the density at {SIDE} points per step, one in each cell of a grid over the whole surface."),
            (_, None) => format!("Read the density at {SIDE} more points, one in each grid cell of this row."),
            (_, Some(_)) => format!("Read the density at {KERNELS} points scattered around the ones that carry the most mass so far."),
        }
    }

    pub fn scene(&self, s: &mut Scene) {
        s.dots(Ink::Frame, &self.frame.flat(&self.points), 1.3, 0.45);
        if !self.points.is_empty() {
            s.weighted_dots(Ink::Primary, &self.frame.flat_weighted(&self.points, &self.tempered(1.0)), 4.5, 0.8);
        }
    }
}

/// Sum of unit-mass Gaussian kernels of width `h` at the anchors.
fn kernels(anchors: &[[f64; 2]], h: f64, u: [f64; 2]) -> f64 {
    let k = -0.5 / (h * h);
    anchors.iter().map(|a| (k * dist2(*a, u)).exp()).sum::<f64>() / (TAU * h * h)
}

// ---------------------------------------------------------------------------
// Normalized densities
// ---------------------------------------------------------------------------

/// A broad Student-t with ν = 1.5 around the pilot cloud. Its tails are heavier than those of
/// every posterior here, so mixing in a small share keeps every importance weight bounded.
#[derive(Clone, Copy, Debug)]
pub struct Tail {
    pub mean: [f64; 2],
    pub l: [f64; 3],
}

impl Tail {
    const NU: f64 = 1.5;

    pub fn fit(p: &Pilot) -> Self {
        let (mean, c) = moments(&p.points, &p.weights);
        let c = [[c[0][0] + 0.25, c[0][1]], [c[1][0], c[1][1] + 0.25]];
        Self { mean, l: mat::chol(c).unwrap_or([2.0, 0.0, 2.0]) }
    }

    pub fn pdf(&self, u: [f64; 2]) -> f64 {
        let z = mat::lsolve(self.l, [u[0] - self.mean[0], u[1] - self.mean[1]]);
        let q = 1.0 + (z[0] * z[0] + z[1] * z[1]) / Self::NU;
        q.powf(-0.5 * (Self::NU + 2.0)) / (TAU * self.l[0] * self.l[2])
    }

    /// The radius has the closed-form survival function `(1 + r²/ν)^(−ν/2)`.
    pub fn sample(&self, rng: &mut Rng) -> [f64; 2] {
        let r = (Self::NU * (rng.uniform().powf(-2.0 / Self::NU) - 1.0)).sqrt();
        let (s, c) = (TAU * rng.uniform()).sin_cos();
        let d = mat::lmul(self.l, [r * c, r * s]);
        [self.mean[0] + d[0], self.mean[1] + d[1]]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lobe {
    pub weight: f64,
    pub mean: [f64; 2],
    /// Lower Cholesky factor of the covariance.
    pub l: [f64; 3],
}

impl Lobe {
    pub fn round(mean: [f64; 2], sd: f64) -> Self {
        Self { weight: 1.0, mean, l: [sd, 0.0, sd] }
    }

    pub fn cov(&self) -> [[f64; 2]; 2] {
        let [a, b, c] = self.l;
        [[a * a, a * b], [a * b, b * b + c * c]]
    }

    /// Log-density of the normalized Gaussian, without the weight.
    pub fn log_pdf(&self, u: [f64; 2]) -> f64 {
        let z = mat::lsolve(self.l, [u[0] - self.mean[0], u[1] - self.mean[1]]);
        -0.5 * (z[0] * z[0] + z[1] * z[1]) - (2.0 * PI).ln() - mat::log_det_l(self.l)
    }

    pub fn sample(&self, rng: &mut Rng) -> [f64; 2] {
        let d = mat::lmul(self.l, [rng.normal(), rng.normal()]);
        [self.mean[0] + d[0], self.mean[1] + d[1]]
    }
}

/// `k` round starting lobes spread over a cloud by a farthest-point rule.
pub fn spread_lobes(points: &[[f64; 2]], w: &[f64], k: usize, seeds: &[[f64; 2]]) -> Vec<Lobe> {
    let mut at: Vec<[f64; 2]> = seeds.to_vec();
    if at.is_empty() {
        let top = (0..w.len()).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap_or(0);
        at.push(points[top]);
    }
    while at.len() < k {
        let score = |i: usize| w[i].sqrt() * at.iter().map(|a| dist2(*a, points[i])).fold(f64::INFINITY, f64::min);
        let next = (0..w.len()).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap_or(0);
        at.push(points[next]);
    }
    let (_, c) = moments(points, w);
    let sd = (0.5 * (c[0][0] + c[1][1]) / k as f64).sqrt().max(0.15);
    at.into_iter().map(|m| Lobe { weight: 1.0 / k as f64, ..Lobe::round(m, sd) }).collect()
}

/// Refit lobes to weighted points, given each point's responsibility per lobe (row by row).
pub fn refit(lobes: &mut [Lobe], points: &[[f64; 2]], resp: &[f64], floor: f64) {
    let k = lobes.len();
    let total: f64 = resp.iter().sum::<f64>().max(1e-300);
    for (j, lobe) in lobes.iter_mut().enumerate() {
        let w: Vec<f64> = resp.iter().skip(j).step_by(k).copied().collect();
        let mass: f64 = w.iter().sum();
        lobe.weight = (mass / total).max(1e-6);
        if mass > 1e-6 * total {
            let (mean, mut c) = moments(points, &w);
            c[0][0] += floor * floor;
            c[1][1] += floor * floor;
            if let Some(l) = mat::chol(c) {
                (lobe.mean, lobe.l) = (mean, l);
            }
        }
    }
    let sum: f64 = lobes.iter().map(|l| l.weight).sum();
    lobes.iter_mut().for_each(|l| l.weight /= sum);
}

/// One EM step for a plain Gaussian mixture.
pub fn em_step(lobes: &mut [Lobe], points: &[[f64; 2]], w: &[f64], floor: f64) {
    let mut resp = Vec::with_capacity(points.len() * lobes.len());
    for (u, w) in points.iter().zip(w) {
        let l: Vec<f64> = lobes.iter().map(|c| c.weight.ln() + c.log_pdf(*u)).collect();
        let sum = log_sum_exp(&l);
        resp.extend(l.iter().map(|v| if sum.is_finite() { w * (v - sum).exp() } else { 0.0 }));
    }
    refit(lobes, points, &resp, floor);
}

// ---------------------------------------------------------------------------
// Importance-weighted draws
// ---------------------------------------------------------------------------

/// Weighted draws from a normalized proposal in frame coordinates.
pub struct Weighted {
    pub draws: Draws,
    reference: f64,
}

impl Weighted {
    pub fn new() -> Self {
        Self { draws: Draws::new(DrawKind::Weighted), reference: f64::NEG_INFINITY }
    }

    /// Score `u` once and store it with weight `π(x) / q(x)`.
    pub fn score(&mut self, o: &Oracle, f: &Frame, u: [f64; 2], log_q: f64) {
        let x = f.to_x(u);
        push_log_weighted(&mut self.draws, &mut self.reference, x, o.lp(x) - log_q + f.log_area());
    }

    /// The last draw and its weight relative to the largest so far.
    pub fn last(&self) -> Option<([f64; 2], f64)> {
        self.draws.xyw.chunks_exact(3).next_back().map(|d| ([d[0], d[1]], d[2]))
    }

    /// Unbiased for the integral of the unnormalized density before the logarithm.
    pub fn log_evidence(&self) -> f64 {
        let sum: f64 = self.draws.xyw.chunks_exact(3).map(|d| d[2]).sum();
        self.reference + (sum / self.draws.len() as f64).ln()
    }

    pub fn metrics(&self, out: &mut Vec<Metric>) {
        if !self.draws.is_empty() {
            out.push(Metric::new("ESS / draws", format!("{:.0}%", 100.0 * self.draws.ess() / self.draws.len() as f64)));
            out.push(Metric::new("Log evidence", format!("{:.2}", self.log_evidence()).replace('-', "−")));
        }
    }
}

#[cfg(test)]
pub(crate) mod check {
    //! Checks that every frozen-proposal method runs against its own density.
    use super::*;
    use crate::core::Sampler;
    use crate::targets::TargetId;

    /// Integral of a density over the plane, pulled back to a square so that tails count.
    pub fn mass(pdf: impl Fn([f64; 2]) -> f64) -> f64 {
        let n = 1200;
        let coordinate = |i: usize| {
            let v = 2.0 * (i as f64 + 0.5) / n as f64 - 1.0;
            let g = 1.0 - v * v;
            (4.0 * v / g, 4.0 * (1.0 + v * v) / (g * g))
        };
        let mut sum = 0.0;
        for i in 0..n {
            let (x, dx) = coordinate(i);
            for j in 0..n {
                let (y, dy) = coordinate(j);
                sum += pdf([x, y]) * dx * dy;
            }
        }
        sum * 4.0 / (n * n) as f64
    }

    /// `log ∫ π` by a fine Riemann sum over the support.
    pub fn log_evidence(t: &Target) -> f64 {
        let (b, n) = (t.support(), 2400);
        let (dx, dy) = ((b[1] - b[0]) / n as f64, (b[3] - b[2]) / n as f64);
        let mut rows = Vec::with_capacity(n);
        for j in 0..n {
            let y = b[2] + dy * (j as f64 + 0.5);
            let row: Vec<f64> = (0..n).map(|i| t.log_prob([b[0] + dx * (i as f64 + 0.5), y])).collect();
            rows.push(log_sum_exp(&row));
        }
        log_sum_exp(&rows) + (dx * dy).ln()
    }

    /// Importance weights average to the evidence only if the stated density is the density
    /// that the draws follow, so this catches a wrong Jacobian, normalizer or mixture share.
    pub fn weights_average_to_the_evidence<S: Sampler>(
        build: impl Fn(&Oracle) -> S,
        out: impl Fn(&S) -> &Weighted,
        tolerance: f64,
    ) {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes, TargetId::Funnel, TargetId::TwoMoons] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(11);
            let mut s = build(&o);
            while s.draws().len() < 20_000 {
                s.step(&o, &mut rng);
            }
            let (got, want) = (out(&s).log_evidence(), log_evidence(&o.target));
            assert!((got - want).abs() < tolerance, "{id:?}: log evidence {got:.4}, expected {want:.4}");
        }
    }

    #[test]
    fn tail_density_integrates_to_one_and_matches_its_draws() {
        let t = Tail { mean: [0.4, -0.7], l: [1.3, 0.5, 0.8] };
        assert!((mass(|u| t.pdf(u)) - 1.0).abs() < 2e-3);
        let mut rng = Rng::new(5);
        let n = 40_000;
        let inside = (0..n)
            .filter(|_| {
                let u = t.sample(&mut rng);
                let z = mat::lsolve(t.l, [u[0] - 0.4, u[1] + 0.7]);
                z[0].hypot(z[1]) < 1.0
            })
            .count();
        let expected = 1.0 - (1.0f64 + 1.0 / 1.5).powf(-0.75);
        assert!((inside as f64 / n as f64 - expected).abs() < 0.01);
    }

    #[test]
    fn the_pilot_cloud_has_the_moments_of_the_banana() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(4);
        let mut p = Pilot::new(&o.target);
        while !p.step(&o, &mut rng) {}
        assert_eq!(o.evals() as usize, p.points.len());
        let world: Vec<_> = p.points.iter().map(|u| p.frame.to_x(*u)).collect();
        let (m, c) = moments(&world, &p.weights);
        assert!(m[0].abs() < 0.3 && (m[1] - 0.702).abs() < 0.3, "{m:?}");
        assert!((c[0][0] - 2.56).abs() < 0.6, "{c:?}");
    }
}
