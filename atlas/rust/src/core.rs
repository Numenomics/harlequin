//! The sampler contract and what every sampler shares: an evaluation-counting oracle,
//! the draw store, phase reporting, and extra metrics.

use crate::rng::Rng;
use crate::scene::Scene;
use crate::targets::Target;
use std::sync::atomic::{AtomicU64, Ordering};

/// The target as samplers see it. Every density or gradient call is counted once,
/// so the "evaluations" readout is comparable across methods.
///
/// The counter is atomic rather than a `Cell` so `Oracle` is `Sync`: Cascade vNext's
/// `Target` trait is `Send + Sync`, and its engine may evaluate the target from worker
/// lanes (serially in the WASM build).
pub struct Oracle {
    pub target: Target,
    evals: AtomicU64,
}

impl Oracle {
    pub fn new(target: Target) -> Self {
        Self {
            target,
            evals: AtomicU64::new(0),
        }
    }

    pub fn evals(&self) -> u64 {
        self.evals.load(Ordering::Relaxed)
    }

    pub(crate) fn tick(&self, n: u64) {
        self.evals.fetch_add(n, Ordering::Relaxed);
    }

    /// Log-density. Costs one evaluation.
    pub fn lp(&self, x: [f64; 2]) -> f64 {
        self.tick(1);
        let v = self.target.log_prob(x);
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v
        }
    }

    /// Gradient. Costs one evaluation.
    pub fn grad(&self, x: [f64; 2]) -> [f64; 2] {
        self.tick(1);
        self.target.grad_log_prob(x)
    }

    /// Log-density and gradient together (one reverse-mode pass). Costs one evaluation.
    pub fn lp_grad(&self, x: [f64; 2]) -> (f64, [f64; 2]) {
        self.tick(1);
        let v = self.target.log_prob(x);
        (
            if v.is_nan() { f64::NEG_INFINITY } else { v },
            self.target.grad_log_prob(x),
        )
    }

    /// Hessian of the log-density by central differences of the gradient. Costs four evaluations.
    pub fn hessian(&self, x: [f64; 2]) -> [[f64; 2]; 2] {
        self.tick(4);
        let mut h = [[0.0; 2]; 2];
        for j in 0..2 {
            let e = 1e-4 * x[j].abs().max(1.0);
            let mut a = x;
            let mut b = x;
            a[j] += e;
            b[j] -= e;
            let ga = self.target.grad_log_prob(a);
            let gb = self.target.grad_log_prob(b);
            for i in 0..2 {
                h[i][j] = (ga[i] - gb[i]) / (2.0 * e);
            }
        }
        let off = 0.5 * (h[0][1] + h[1][0]);
        h[0][1] = off;
        h[1][0] = off;
        h
    }

    /// Unmetered density for drawing backgrounds and reference grids.
    pub fn lp_free(&self, x: [f64; 2]) -> f64 {
        self.target.log_prob(x)
    }
}

/// How draws relate to the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawKind {
    /// A Markov chain: correlated, equally weighted.
    Markov,
    /// Importance or particle draws: the third column is a (relative) weight.
    Weighted,
    /// Independent exact draws.
    Exact,
}

#[derive(Clone, Debug)]
pub struct Draws {
    pub kind: DrawKind,
    /// `[x, y, w]*`
    pub xyw: Vec<f64>,
    epoch: u64,
    rewrite_epoch: u64,
}

impl Draws {
    pub fn new(kind: DrawKind) -> Self {
        Self { kind, xyw: Vec::new(), epoch: 0, rewrite_epoch: 0 }
    }

    pub fn push(&mut self, x: [f64; 2], w: f64) {
        self.xyw.extend_from_slice(&[x[0], x[1], w]);
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub fn len(&self) -> usize {
        self.xyw.len() / 3
    }

    pub fn is_empty(&self) -> bool {
        self.xyw.is_empty()
    }

    pub fn clear(&mut self) {
        self.xyw.clear();
        self.epoch = self.epoch.wrapping_add(1);
        self.rewrite_epoch = self.rewrite_epoch.wrapping_add(1);
    }

    /// Mark existing draws/weights as rewritten in place (e.g. rescaled or smoothed) so
    /// renderers know they cannot reuse the previously stamped prefix incrementally.
    pub fn touch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.rewrite_epoch = self.rewrite_epoch.wrapping_add(1);
    }

    /// Monotonic counter incremented on every mutation of the draw store.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Monotonic counter incremented only when existing prefix entries are cleared or rewritten.
    pub fn rewrite_epoch(&self) -> u64 {
        self.rewrite_epoch
    }

    /// Effective sample size appropriate to the kind of draws.
    pub fn ess(&self) -> f64 {
        match self.kind {
            DrawKind::Exact => self.len() as f64,
            DrawKind::Weighted => kish_ess(&self.xyw),
            DrawKind::Markov => markov_ess(&self.xyw),
        }
    }
}

/// Colour code for the phase readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Idle = 0,
    Active = 1,
    Secondary = 2,
    Warning = 3,
    Good = 4,
    Bad = 5,
}

#[derive(Clone, Debug)]
pub struct Phase {
    pub label: String,
    pub tone: Tone,
}

impl Phase {
    pub fn new(label: impl Into<String>, tone: Tone) -> Self {
        Self {
            label: label.into(),
            tone,
        }
    }
}

/// An extra readout, e.g. ("Acceptance", "64%").
#[derive(Clone, Debug)]
pub struct Metric {
    pub label: &'static str,
    pub value: String,
}

impl Metric {
    pub fn new(label: &'static str, value: impl Into<String>) -> Self {
        Self {
            label,
            value: value.into(),
        }
    }
}

/// A small numeric picture that belongs to the last move.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Chart {
    #[default]
    None,
    /// Total energy at the start, then `[U, K]*` along the path in order. Each sum should match it.
    Energy { start: f64, steps: Vec<f64> },
    /// `[β, ESS / N]*`, one pair per completed tempering step.
    Ladder(Vec<f64>),
    /// Relative visits per energy band, lowest energy first.
    Bands(Vec<f64>),
}

/// What the last micro-step did, in words and in numbers read from the sampler's state.
/// `what` says what happened. `why` says why the method does it.
#[derive(Clone, Debug, Default)]
pub struct Narration {
    pub title: String,
    pub what: String,
    pub why: String,
    pub facts: Vec<Metric>,
    pub chart: Chart,
}

impl Narration {
    pub fn new(title: impl Into<String>, what: impl Into<String>, why: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            what: what.into(),
            why: why.into(),
            ..Self::default()
        }
    }

    pub fn fact(mut self, label: &'static str, value: impl Into<String>) -> Self {
        self.facts.push(Metric::new(label, value));
        self
    }

    pub fn chart(mut self, chart: Chart) -> Self {
        self.chart = chart;
        self
    }
}

/// `(x, y)` for narration text.
pub fn at(p: [f64; 2]) -> String {
    format!("({:.2}, {:.2})", p[0], p[1]).replace('-', "−")
}

/// A signed number for narration text.
pub fn signed(v: f64) -> String {
    format!("{v:+.2}").replace('-', "−")
}

/// A probability `min(1, e^log_ratio)` as a percentage.
pub fn chance(log_ratio: f64) -> String {
    let p = 100.0 * log_ratio.min(0.0).exp();
    if p > 0.0 && p < 0.1 {
        "<0.1%".into()
    } else if p < 1.0 {
        format!("{p:.1}%")
    } else {
        format!("{p:.0}%")
    }
}

/// Every method in the atlas implements this.
///
/// A *micro-step* is the smallest change worth watching (one leapfrog step, one box
/// split, one particle move). `step` returns `true` when it completes a draw, so the
/// engine can run "one draw" by stepping until `true`.
pub trait Sampler {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool;
    fn phase(&self) -> Phase;
    /// Explain the micro-step that just happened.
    fn narrate(&self) -> Narration;
    fn draws(&self) -> &Draws;
    /// Method-specific readouts beyond draws, ESS and evaluations.
    fn metrics(&self, _out: &mut Vec<Metric>) {}
    /// Draw the method's machinery (not the draws; the renderer draws those).
    fn scene(&self, s: &mut Scene);
    /// True once the method hit an error it cannot recover from; it then publishes no more draws.
    fn halted(&self) -> bool {
        false
    }
    fn ess(&self) -> f64 {
        self.draws().ess()
    }
    /// For a method that works through named stages in order: every stage with its state
    /// (0 = ahead, 1 = now, 2 = done, 3 = skipped). The page draws it as an itinerary.
    fn checkpoint(&mut self, index: usize) -> bool {
        self.stages().get(index).is_some_and(|s| s.1 == 1)
    }
    fn stages(&self) -> Vec<(String, u8)> {
        Vec::new()
    }
    /// Update live slider parameters in-place while preserving expensive frozen setup (such as
    /// a completed pilot) whenever possible. Returns `Some(base_micro_steps)` — the exact
    /// micro-step count matching a fresh run replayed to the start of the Draw stage with the
    /// updated parameters (having restored `rng` to the exact post-setup state) — or `None` if
    /// the caller should fall back to rebuilding the sampler from scratch.
    fn refit_params(&mut self, _params: [f64; 2], _o: &Oracle, _rng: &mut Rng) -> Option<u64> {
        None
    }
}

pub fn kish_ess(xyw: &[f64]) -> f64 {
    let (mut s, mut s2) = (0.0, 0.0);
    for c in xyw.chunks_exact(3) {
        let w = c[2].max(0.0);
        s += w;
        s2 += w * w;
    }
    if s2 > 0.0 {
        s * s / s2
    } else {
        0.0
    }
}

/// Minimum over coordinates of n / τ, with τ from Geyer's initial positive sequence.
pub fn markov_ess(xyw: &[f64]) -> f64 {
    let n = xyw.len() / 3;
    if n < 8 {
        return n as f64;
    }
    let mut best = n as f64;
    for d in 0..2 {
        let v: Vec<f64> = xyw.chunks_exact(3).map(|c| c[d]).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        let var = v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / n as f64;
        if var < 1e-14 {
            best = best.min(1.0);
            continue;
        }
        let max_lag = (n / 2).min(250);
        let rho = |lag: usize| -> f64 {
            let mut c = 0.0;
            for i in 0..n - lag {
                c += (v[i] - mean) * (v[i + lag] - mean);
            }
            c / n as f64 / var
        };
        let mut tau = -1.0;
        let mut lag = 0;
        while lag + 1 <= max_lag {
            let pair = rho(lag) + rho(lag + 1);
            if pair <= 0.0 {
                break;
            }
            tau += 2.0 * pair;
            lag += 2;
        }
        best = best.min(n as f64 / tau.max(1.0));
    }
    best
}

/// Small dense 2x2 helpers shared by samplers that build local Gaussian charts.
pub mod mat {
    /// Lower Cholesky factor `[l00, l10, l11]` of an SPD 2x2 matrix, or `None`.
    pub fn chol(a: [[f64; 2]; 2]) -> Option<[f64; 3]> {
        if !(a[0][0] > 0.0) {
            return None;
        }
        let l00 = a[0][0].sqrt();
        let l10 = a[1][0] / l00;
        let d = a[1][1] - l10 * l10;
        if !(d > 0.0) {
            return None;
        }
        Some([l00, l10, d.sqrt()])
    }

    pub fn inv(a: [[f64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if det.abs() < 1e-300 || !det.is_finite() {
            return None;
        }
        Some([[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]])
    }

    /// Symmetric eigendecomposition: (eigenvalues ascending, eigenvectors as columns).
    pub fn eig_sym(a: [[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let (p, q, r) = (a[0][0], a[0][1], a[1][1]);
        let tr = 0.5 * (p + r);
        let disc = (0.25 * (p - r).powi(2) + q * q).sqrt();
        let (l0, l1) = (tr - disc, tr + disc);
        let theta = 0.5 * (2.0 * q).atan2(p - r);
        let (s, c) = theta.sin_cos();
        // Column for l1 is (c, s); for l0 is (-s, c).
        ([l0, l1], [[-s, c], [c, s]])
    }

    /// Covariance from a negative log-density Hessian `-H`, with eigenvalues floored at
    /// `floor` (relative to the largest) so saddles and flat directions stay usable.
    pub fn cov_from_neg_hessian(h: [[f64; 2]; 2], floor: f64) -> [[f64; 2]; 2] {
        let neg = [[-h[0][0], -h[0][1]], [-h[1][0], -h[1][1]]];
        let (l, v) = eig_sym(neg);
        let top = l[1].abs().max(1e-12);
        let lam = [l[0].max(floor * top).max(1e-8), l[1].max(floor * top).max(1e-8)];
        let mut c = [[0.0; 2]; 2];
        for k in 0..2 {
            let vk = [v[0][k], v[1][k]];
            for i in 0..2 {
                for j in 0..2 {
                    c[i][j] += vk[i] * vk[j] / lam[k];
                }
            }
        }
        c
    }

    /// `L u` for lower-triangular `L = [l00, l10, l11]`.
    pub fn lmul(l: [f64; 3], u: [f64; 2]) -> [f64; 2] {
        [l[0] * u[0], l[1] * u[0] + l[2] * u[1]]
    }

    /// Solve `L u = v`.
    pub fn lsolve(l: [f64; 3], v: [f64; 2]) -> [f64; 2] {
        let u0 = v[0] / l[0];
        [u0, (v[1] - l[1] * u0) / l[2]]
    }

    pub fn log_det_l(l: [f64; 3]) -> f64 {
        l[0].abs().ln() + l[2].abs().ln()
    }
}

/// Mode finding shared by the charting and Laplace-based methods.
pub mod modes {
    use super::{mat, Oracle};

    /// Damped Newton ascent with backtracking, falling back to gradient steps where the
    /// Hessian is not negative definite. Returns (mode, log p at mode).
    pub fn ascend(o: &Oracle, x0: [f64; 2], iters: usize) -> ([f64; 2], f64) {
        let mut x = x0;
        let mut f = o.lp(x);
        for _ in 0..iters {
            let g = o.grad(x);
            let h = o.hessian(x);
            let neg = [[-h[0][0], -h[0][1]], [-h[1][0], -h[1][1]]];
            let (l, _) = mat::eig_sym(neg);
            let dir = if l[0] > 1e-8 {
                let inv = mat::inv(neg).unwrap();
                [inv[0][0] * g[0] + inv[0][1] * g[1], inv[1][0] * g[0] + inv[1][1] * g[1]]
            } else {
                let gn = (g[0] * g[0] + g[1] * g[1]).sqrt().max(1e-12);
                let s = (0.5 / gn).min(1.0);
                [g[0] * s, g[1] * s]
            };
            let mut t = 1.0;
            let mut improved = false;
            for _ in 0..20 {
                let y = [x[0] + t * dir[0], x[1] + t * dir[1]];
                let fy = o.lp(y);
                if fy > f {
                    x = y;
                    f = fy;
                    improved = true;
                    break;
                }
                t *= 0.5;
            }
            if !improved || (dir[0].abs() + dir[1].abs()) * t < 1e-7 {
                break;
            }
        }
        (x, f)
    }

    /// One independent climb per step. Keep the same merge order as a serial fit.
    pub struct Search {
        starts: std::vec::IntoIter<[f64; 2]>,
        merge: f64,
        found: Vec<([f64; 2], f64)>,
        paths: Vec<f64>,
    }

    impl Search {
        /// Whether a descent has run yet.
        pub fn started(&self) -> bool {
            !self.paths.is_empty()
        }

        pub fn new(starts: Vec<[f64; 2]>, merge: f64) -> Self {
            Self {
                starts: starts.into_iter(),
                merge,
                found: vec![],
                paths: vec![],
            }
        }

        pub fn finished(&self) -> bool {
            self.starts.len() == 0
        }

        pub fn step(&mut self, o: &Oracle) -> Option<Vec<([f64; 2], f64)>> {
            if let Some(s) = self.starts.next() {
                let (m, f) = ascend(o, s, 40);
                if f.is_finite() {
                    self.paths.extend([s[0], s[1], m[0], m[1]]);
                    let c = mat::cov_from_neg_hessian(o.hessian(m), 1e-3);
                    let scale = (c[0][0] + c[1][1]).sqrt().max(1e-6);
                    if !self
                        .found
                        .iter()
                        .any(|(q, _)| (q[0] - m[0]).hypot(q[1] - m[1]) < self.merge * scale)
                    {
                        self.found.push((m, f));
                    }
                }
                return None;
            }
            self.found.sort_by(|a, b| b.1.total_cmp(&a.1));
            Some(std::mem::take(&mut self.found))
        }

        pub fn scene(&self, s: &mut crate::scene::Scene) {
            use crate::scene::Ink;
            s.segments(Ink::Frame, &self.paths, 1.2, 0.6);
            for (p, _) in &self.found {
                s.ring(Ink::Frame, *p, 5.0, 0.9);
            }
        }
    }

    /// A coarse grid of overdispersed starts across the viewport.
    pub fn grid_starts(bounds: [f64; 4], n: usize) -> Vec<[f64; 2]> {
        let mut v = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                v.push([
                    bounds[0] + (bounds[1] - bounds[0]) * (i as f64 + 0.5) / n as f64,
                    bounds[2] + (bounds[3] - bounds[2]) * (j as f64 + 0.5) / n as f64,
                ]);
            }
        }
        v
    }
}
