//! Paper 10, CE-HMC: unbiased MCMC from L-lag coupled chains.
//!
//! Phase 1 (frozen pilot): a short isotropic HMC pilot with Robbins–Monro step-size
//! adaptation gives a mean μ₀ and a shrunk covariance Σ₀ = 0.85 Σ̂ + 0.15 diag Σ̂ with
//! Cholesky factor S; 40 more Robbins–Monro steps tune the whitened HMC step ε and the two
//! MALA scales σ_small = 0.95 ε, σ_big = 2.4 ε. Everything is then frozen.
//!
//! Phase 2: pairs (X_t, Y_{t−L}) start i.i.d. from N(μ₀, S Sᵀ). Each coupled step shares one
//! move selector: synchronous whitened HMC (shared momentum, shared T ∈ {4, 5, 6}, shared
//! uniform) or two-scale reflection-maximal MALA with a clipped drift. Once X_t = Y_{t−L}
//! exactly, the chains stay together. The streaming Glynn–Rhee estimator H_{k:m} of E[x]
//! (paper's Remark 1) is unbiased for every pair.

use crate::core::{mat, Draws, DrawKind, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

const PILOT_ITERS: usize = 160;
const PILOT_BURN: usize = 40;
const CALIB_ITERS: usize = 40;
const ITERS_PER_MICRO: usize = 10;
const WINDOW_K: usize = 10;
const WINDOW_M: usize = 50;
const PAIR_CAP: usize = 600;
const P_BIG: f64 = 0.35;
const C_DRIFT: f64 = 1.5;
const TAIL: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pilot,
    Calibrate,
    /// Waiting to choose the next coupled move.
    Idle,
    Hmc,
    Mala,
    /// Pair finished (met and window complete, or capped); next micro-step starts a new pair.
    PairDone { capped: bool },
}

#[derive(Clone, Copy)]
struct Chain {
    q: [f64; 2],
    p: [f64; 2],
    g: [f64; 2],
    h0: f64,
    ok: bool,
}

pub struct Coalescence {
    lag: usize,
    p_mala: f64,
    stage: Stage,

    // Phase 1.
    pilot_q: [f64; 2],
    pilot_lp: f64,
    pilot_g: [f64; 2],
    log_eps: f64,
    pilot_iter: usize,
    pilot_draws: Vec<f64>,
    mu0: [f64; 2],
    s: [f64; 3],
    eps: f64,
    sig_small: f64,
    sig_big: f64,

    // Phase 2: the current pair.
    t: usize,
    x: [f64; 2],
    y: [f64; 2],
    met: bool,
    meet_t: usize,
    acc_a: [f64; 2],
    acc_b: [f64; 2],
    tail_x: Vec<f64>,
    tail_y: Vec<f64>,
    // The move in flight.
    hx: Chain,
    hy: Chain,
    steps_left: usize,
    steps_total: usize,
    traj_x: Vec<f64>,
    traj_y: Vec<f64>,
    mala_sigma: f64,
    prop_x: [f64; 2],
    prop_y: [f64; 2],
    mala_coupled: bool,

    // Output.
    draws: Draws,
    pairs: u64,
    capped_pairs: u64,
    sum_h: [f64; 2],
    sum_h2: [f64; 2],
    sum_meet: u64,
}

fn whiten(s: [f64; 3], v: [f64; 2]) -> [f64; 2] {
    mat::lsolve(s, v)
}

fn st_mul(s: [f64; 3], g: [f64; 2]) -> [f64; 2] {
    // Sᵀ g for lower-triangular S = [l00, l10, l11].
    [s[0] * g[0] + s[1] * g[1], s[2] * g[1]]
}

impl Coalescence {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let (lp, g) = o.lp_grad(q);
        let blank = Chain { q, p: [0.0; 2], g, h0: 0.0, ok: true };
        Self {
            lag: if params[0].is_finite() { (params[0] as usize).clamp(1, 12) } else { 4 },
            p_mala: if params[1].is_finite() { params[1].clamp(0.0, 1.0) } else { 0.5 },
            stage: Stage::Pilot,
            pilot_q: q,
            pilot_lp: lp,
            pilot_g: g,
            log_eps: (0.2f64).ln(),
            pilot_iter: 0,
            pilot_draws: Vec::new(),
            mu0: q,
            s: [1.0, 0.0, 1.0],
            eps: 0.5,
            sig_small: 0.5,
            sig_big: 1.0,
            t: 0,
            x: q,
            y: q,
            met: false,
            meet_t: 0,
            acc_a: [0.0; 2],
            acc_b: [0.0; 2],
            tail_x: Vec::new(),
            tail_y: Vec::new(),
            hx: blank,
            hy: blank,
            steps_left: 0,
            steps_total: 0,
            traj_x: Vec::new(),
            traj_y: Vec::new(),
            mala_sigma: 0.5,
            prop_x: q,
            prop_y: q,
            mala_coupled: false,
            draws: Draws::new(DrawKind::Markov),
            pairs: 0,
            capped_pairs: 0,
            sum_h: [0.0; 2],
            sum_h2: [0.0; 2],
            sum_meet: 0,
        }
    }

    /// One HMC transition with preconditioner `s` (whitened momentum). Returns (accepted, alpha).
    fn hmc_once(&mut self, o: &Oracle, rng: &mut Rng, s: [f64; 3], eps: f64, n: usize) -> f64 {
        let p0 = [rng.normal(), rng.normal()];
        let mut q = self.pilot_q;
        let mut g = self.pilot_g;
        let mut p = p0;
        let h0 = -self.pilot_lp + 0.5 * (p0[0] * p0[0] + p0[1] * p0[1]);
        let mut lp = f64::NEG_INFINITY;
        for _ in 0..n {
            let sg = st_mul(s, g);
            p = [p[0] + 0.5 * eps * sg[0], p[1] + 0.5 * eps * sg[1]];
            let sp = mat::lmul(s, p);
            q = [q[0] + eps * sp[0], q[1] + eps * sp[1]];
            if !(q[0].is_finite() && q[1].is_finite()) || q[0].abs() > 1e3 || q[1].abs() > 1e3 {
                lp = f64::NEG_INFINITY;
                break;
            }
            let r = o.lp_grad(q);
            lp = r.0;
            g = r.1;
            let sg = st_mul(s, g);
            p = [p[0] + 0.5 * eps * sg[0], p[1] + 0.5 * eps * sg[1]];
        }
        let h1 = -lp + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        let log_a = if h1.is_finite() { h0 - h1 } else { f64::NEG_INFINITY };
        if rng.uniform().ln() < log_a {
            self.pilot_q = q;
            self.pilot_lp = lp;
            self.pilot_g = g;
        }
        log_a.min(0.0).exp()
    }

    fn run_pilot_chunk(&mut self, o: &Oracle, rng: &mut Rng) {
        for _ in 0..ITERS_PER_MICRO {
            let i = self.pilot_iter;
            let alpha = self.hmc_once(o, rng, [1.0, 0.0, 1.0], self.log_eps.exp(), 4);
            self.log_eps = (self.log_eps + (alpha - 0.75) / ((i + 1) as f64).powf(0.6)).clamp(-9.0, 0.5);
            if i >= PILOT_BURN {
                self.pilot_draws.extend_from_slice(&self.pilot_q);
            }
            self.pilot_iter += 1;
        }
        if self.pilot_iter >= PILOT_ITERS {
            self.freeze_pilot();
            self.stage = Stage::Calibrate;
            self.pilot_iter = 0;
            self.log_eps = (0.5f64).ln();
        }
    }

    fn freeze_pilot(&mut self) {
        let n = (self.pilot_draws.len() / 2).max(1) as f64;
        let mut m = [0.0; 2];
        for c in self.pilot_draws.chunks_exact(2) {
            m[0] += c[0] / n;
            m[1] += c[1] / n;
        }
        let mut c = [[0.0; 2]; 2];
        for v in self.pilot_draws.chunks_exact(2) {
            let d = [v[0] - m[0], v[1] - m[1]];
            for i in 0..2 {
                for j in 0..2 {
                    c[i][j] += d[i] * d[j] / n;
                }
            }
        }
        let lam = 0.15;
        let shrunk = [
            [c[0][0] + 1e-6, (1.0 - lam) * c[0][1]],
            [(1.0 - lam) * c[1][0], c[1][1] + 1e-6],
        ];
        self.mu0 = m;
        self.s = mat::chol(shrunk).unwrap_or([1.0, 0.0, 1.0]);
        if !(self.s.iter().all(|v| v.is_finite()) && self.s[0] > 1e-6 && self.s[2] > 1e-6) {
            self.s = [1.0, 0.0, 1.0];
        }
    }

    fn run_calibration_chunk(&mut self, o: &Oracle, rng: &mut Rng) {
        for _ in 0..ITERS_PER_MICRO {
            let i = self.pilot_iter;
            let alpha = self.hmc_once(o, rng, self.s, self.log_eps.exp(), 5);
            self.log_eps = (self.log_eps + (alpha - 0.75) / ((i + 1) as f64).powf(0.6)).clamp((1e-4f64).ln(), (0.8f64).ln());
            self.pilot_iter += 1;
        }
        if self.pilot_iter >= CALIB_ITERS {
            self.eps = self.log_eps.exp().clamp(1e-4, 0.8);
            self.sig_small = (0.95 * self.eps).clamp(1e-4, 0.7);
            self.sig_big = (2.4 * self.eps).clamp(1e-4, 1.5);
            self.spawn_pair(o, rng);
        }
    }

    fn spawn_pair(&mut self, o: &Oracle, rng: &mut Rng) {
        let draw = |rng: &mut Rng| loop {
            let z = mat::lmul(self.s, [rng.normal(), rng.normal()]);
            let q = [self.mu0[0] + z[0], self.mu0[1] + z[1]];
            let (lp, g) = o.lp_grad(q);
            if lp.is_finite() && g[0].is_finite() && g[1].is_finite() {
                return q;
            }
        };
        self.x = draw(rng);
        self.y = draw(rng);
        self.t = 0;
        self.met = false;
        self.meet_t = 0;
        self.acc_a = [0.0; 2];
        self.acc_b = [0.0; 2];
        self.tail_x = self.x.to_vec();
        self.tail_y = self.y.to_vec();
        self.traj_x.clear();
        self.traj_y.clear();
        self.record();
        self.stage = Stage::Idle;
    }

    /// Streaming H_{k:m} update for the state at time t.
    fn record(&mut self) {
        let (k, m, l, t) = (WINDOW_K, WINDOW_M, self.lag, self.t);
        let width = (m - k + 1) as f64;
        if t >= k && t <= m {
            self.acc_a[0] += self.x[0] / width;
            self.acc_a[1] += self.x[1] / width;
            self.draws.push(self.x, 1.0);
        }
        if !self.met && t >= k + l {
            let hi = (t - k) / l;
            let lo = if t > m { ((t - m) + l - 1) / l } else { 0 }.max(1);
            let c = (hi + 1).saturating_sub(lo) as f64;
            self.acc_b[0] += c / width * (self.x[0] - self.y[0]);
            self.acc_b[1] += c / width * (self.x[1] - self.y[1]);
        }
    }

    fn y_moves(&self) -> bool {
        self.t >= self.lag && !self.met
    }

    fn drift(&self, g: [f64; 2], sigma: f64) -> [f64; 2] {
        let sg = st_mul(self.s, g);
        let cap = C_DRIFT * sigma;
        [(0.5 * sigma * sigma * sg[0]).clamp(-cap, cap), (0.5 * sigma * sigma * sg[1]).clamp(-cap, cap)]
    }

    fn mala_log_q(&self, to: [f64; 2], from: [f64; 2], d_from: [f64; 2], sigma: f64) -> f64 {
        let w = whiten(self.s, [to[0] - from[0], to[1] - from[1]]);
        -0.5 * ((w[0] - d_from[0]).powi(2) + (w[1] - d_from[1]).powi(2)) / (sigma * sigma)
    }

    fn begin_move(&mut self, o: &Oracle, rng: &mut Rng) {
        self.traj_x.clear();
        self.traj_y.clear();
        self.traj_x.extend_from_slice(&self.x);
        let ym = self.y_moves();
        if ym {
            self.traj_y.extend_from_slice(&self.y);
        }
        if rng.uniform() >= self.p_mala {
            let p0 = [rng.normal(), rng.normal()];
            let n = 4 + (rng.next_u64() % 3) as usize;
            let start = |q: [f64; 2]| {
                let (lp, g) = o.lp_grad(q);
                Chain { q, p: p0, g, h0: -lp + 0.5 * (p0[0] * p0[0] + p0[1] * p0[1]), ok: lp.is_finite() }
            };
            self.hx = start(self.x);
            if ym {
                self.hy = start(self.y);
            }
            self.steps_left = n;
            self.steps_total = n;
            self.stage = Stage::Hmc;
        } else {
            let sigma = if rng.uniform() < P_BIG { self.sig_big } else { self.sig_small };
            self.mala_sigma = sigma;
            let z = [rng.normal(), rng.normal()];
            let dx = self.drift(o.grad(self.x), sigma);
            let sx = mat::lmul(self.s, [dx[0] + sigma * z[0], dx[1] + sigma * z[1]]);
            self.prop_x = [self.x[0] + sx[0], self.x[1] + sx[1]];
            self.mala_coupled = false;
            if ym {
                let dy = self.drift(o.grad(self.y), sigma);
                let wx = whiten(self.s, [self.x[0] - self.y[0], self.x[1] - self.y[1]]);
                let beta = [(wx[0] + dx[0] - dy[0]) / sigma, (wx[1] + dx[1] - dy[1]) / sigma];
                let b2 = beta[0] * beta[0] + beta[1] * beta[1];
                let log_overlap = -(z[0] * beta[0] + z[1] * beta[1]) - 0.5 * b2;
                if b2 == 0.0 || rng.uniform().ln() < log_overlap {
                    self.prop_y = self.prop_x;
                    self.mala_coupled = true;
                } else {
                    let nb = b2.sqrt();
                    let e = [beta[0] / nb, beta[1] / nb];
                    let dot = e[0] * z[0] + e[1] * z[1];
                    let zr = [z[0] - 2.0 * dot * e[0], z[1] - 2.0 * dot * e[1]];
                    let sy = mat::lmul(self.s, [dy[0] + sigma * zr[0], dy[1] + sigma * zr[1]]);
                    self.prop_y = [self.y[0] + sy[0], self.y[1] + sy[1]];
                }
                self.traj_y.extend_from_slice(&self.prop_y);
            }
            self.traj_x.extend_from_slice(&self.prop_x);
            self.stage = Stage::Mala;
        }
    }

    fn leapfrog(o: &Oracle, s: [f64; 3], eps: f64, c: &mut Chain) {
        if !c.ok {
            return;
        }
        let sg = st_mul(s, c.g);
        let ph = [c.p[0] + 0.5 * eps * sg[0], c.p[1] + 0.5 * eps * sg[1]];
        let sp = mat::lmul(s, ph);
        let q = [c.q[0] + eps * sp[0], c.q[1] + eps * sp[1]];
        if !(q[0].is_finite() && q[1].is_finite()) || q[0].abs() > 1e3 || q[1].abs() > 1e3 {
            c.ok = false;
            c.q = q;
            return;
        }
        let (_, g) = o.lp_grad(q);
        let sg = st_mul(s, g);
        c.q = q;
        c.g = g;
        c.p = [ph[0] + 0.5 * eps * sg[0], ph[1] + 0.5 * eps * sg[1]];
    }

    fn hmc_log_accept(o: &Oracle, c: &Chain) -> f64 {
        if !c.ok {
            return f64::NEG_INFINITY;
        }
        let lp = o.lp(c.q);
        let h1 = -lp + 0.5 * (c.p[0] * c.p[0] + c.p[1] * c.p[1]);
        if h1.is_finite() {
            c.h0 - h1
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Accept or reject the move in flight with a common uniform, then advance time.
    fn complete_move(&mut self, o: &Oracle, rng: &mut Rng) {
        let ym = self.y_moves();
        let log_u = rng.uniform().ln();
        match self.stage {
            Stage::Hmc => {
                if log_u < Self::hmc_log_accept(o, &self.hx) {
                    self.x = self.hx.q;
                }
                if ym && log_u < Self::hmc_log_accept(o, &self.hy) {
                    self.y = self.hy.q;
                }
            }
            Stage::Mala => {
                let sigma = self.mala_sigma;
                let la = |me: &Self, from: [f64; 2], to: [f64; 2]| -> f64 {
                    let (lp0, g0) = o.lp_grad(from);
                    let (lp1, g1) = o.lp_grad(to);
                    if !lp1.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    let d0 = me.drift(g0, sigma);
                    let d1 = me.drift(g1, sigma);
                    lp1 + me.mala_log_q(from, to, d1, sigma) - lp0 - me.mala_log_q(to, from, d0, sigma)
                };
                if log_u < la(self, self.x, self.prop_x) {
                    self.x = self.prop_x;
                }
                if ym && log_u < la(self, self.y, self.prop_y) {
                    self.y = self.prop_y;
                }
            }
            _ => {}
        }
        self.t += 1;
        if self.met {
            self.y = self.x;
        } else if self.t == self.lag {
            // Y_0 was drawn at spawn; the lag phase ends here.
            self.met = self.x == self.y;
        } else if self.t > self.lag {
            self.met = self.x == self.y;
        }
        if self.met && self.meet_t == 0 {
            self.meet_t = self.t;
        }
        self.record();
        self.tail_x.extend_from_slice(&self.x);
        self.tail_y.extend_from_slice(&self.y);
        if self.tail_x.len() > 2 * TAIL {
            self.tail_x.drain(..2);
        }
        if self.tail_y.len() > 2 * TAIL {
            self.tail_y.drain(..2);
        }
        let finished = self.met && self.t >= WINDOW_M;
        if finished {
            let h = [self.acc_a[0] + self.acc_b[0], self.acc_a[1] + self.acc_b[1]];
            self.pairs += 1;
            self.sum_meet += self.meet_t as u64;
            for d in 0..2 {
                self.sum_h[d] += h[d];
                self.sum_h2[d] += h[d] * h[d];
            }
            self.stage = Stage::PairDone { capped: false };
        } else if self.t >= PAIR_CAP {
            self.capped_pairs += 1;
            self.stage = Stage::PairDone { capped: true };
        } else {
            self.stage = Stage::Idle;
        }
    }

    pub fn unbiased_mean(&self) -> Option<[f64; 2]> {
        (self.pairs > 0).then(|| [self.sum_h[0] / self.pairs as f64, self.sum_h[1] / self.pairs as f64])
    }
}

impl Sampler for Coalescence {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Pilot => {
                self.run_pilot_chunk(o, rng);
                false
            }
            Stage::Calibrate => {
                self.run_calibration_chunk(o, rng);
                false
            }
            Stage::PairDone { .. } => {
                self.spawn_pair(o, rng);
                false
            }
            Stage::Idle => {
                self.begin_move(o, rng);
                if self.stage == Stage::Hmc {
                    // Take the first leapfrog step now so every micro-step visibly moves.
                    self.advance_hmc(o);
                }
                false
            }
            Stage::Hmc => {
                if self.steps_left > 0 {
                    self.advance_hmc(o);
                    false
                } else {
                    self.complete_move(o, rng);
                    true
                }
            }
            Stage::Mala => {
                self.complete_move(o, rng);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Pilot => Phase::new(format!("Pilot HMC {}/{}", self.pilot_iter, PILOT_ITERS), Tone::Idle),
            Stage::Calibrate => Phase::new(format!("Calibrating ε {}/{}", self.pilot_iter, CALIB_ITERS), Tone::Idle),
            Stage::PairDone { capped: false } => {
                Phase::new(format!("Pair done, met at t = {}", self.meet_t), Tone::Good)
            }
            Stage::PairDone { capped: true } => Phase::new("Pair hit the cap", Tone::Bad),
            _ if self.met => Phase::new(format!("Met at t = {}, finishing window", self.meet_t), Tone::Good),
            _ if self.t < self.lag => Phase::new(format!("Lag phase, t = {}", self.t), Tone::Secondary),
            Stage::Hmc => Phase::new(
                format!("Synchronous HMC {}/{}", self.steps_total - self.steps_left, self.steps_total),
                Tone::Active,
            ),
            Stage::Mala if self.mala_coupled => Phase::new("MALA, proposals coupled", Tone::Warning),
            Stage::Mala => Phase::new("MALA, proposals reflected", Tone::Secondary),
            _ => Phase::new(format!("Coupled, t = {}", self.t), Tone::Active),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pairs finished", format!("{}", self.pairs)));
        if self.pairs > 0 {
            out.push(Metric::new("Mean meeting time", format!("{:.1}", self.sum_meet as f64 / self.pairs as f64)));
            let m = self.unbiased_mean().unwrap();
            let n = self.pairs as f64;
            let se = |d: usize| ((self.sum_h2[d] / n - m[d] * m[d]).max(0.0) / n).sqrt();
            out.push(Metric::new("Unbiased E[x₁]", format!("{:.2} ± {:.2}", m[0], se(0))));
            out.push(Metric::new("Unbiased E[x₂]", format!("{:.2} ± {:.2}", m[1], se(1))));
        }
        if self.capped_pairs > 0 {
            out.push(Metric::new("Capped pairs", format!("{}", self.capped_pairs)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        match self.stage {
            Stage::Pilot | Stage::Calibrate => {
                s.dots(Ink::Frame, &self.pilot_draws, 1.6, 0.55);
                s.marker(Ink::Secondary, self.pilot_q, 4.0);
                if self.stage == Stage::Calibrate {
                    s.ellipse(Ink::Frame, self.mu0, self.s, 1.0, 0.8, 0);
                    s.ellipse(Ink::Frame, self.mu0, self.s, 2.0, 0.6, flag::DASHED);
                }
                return;
            }
            _ => {}
        }
        s.ellipse(Ink::Frame, self.mu0, self.s, 1.0, 0.45, 0);
        s.ellipse(Ink::Frame, self.mu0, self.s, 2.0, 0.35, flag::DASHED);
        s.path(Ink::Primary, &self.tail_x, 1.0, 0.35);
        if !self.met {
            s.path(Ink::Secondary, &self.tail_y, 1.0, 0.35);
        }
        match self.stage {
            Stage::Hmc => {
                s.path(Ink::Primary, &self.traj_x, 2.0, 0.95);
                s.path(Ink::Secondary, &self.traj_y, 2.0, 0.95);
            }
            Stage::Mala => {
                s.dashed(Ink::Primary, &self.traj_x, 1.6, 0.95);
                s.dashed(Ink::Secondary, &self.traj_y, 1.6, 0.95);
                if self.y_moves() {
                    if self.mala_coupled {
                        s.ring(Ink::Focus, self.prop_x, 9.0, 1.0);
                    } else {
                        let mid = [0.5 * (self.prop_x[0] + self.prop_y[0]), 0.5 * (self.prop_x[1] + self.prop_y[1])];
                        s.dashed(Ink::Field, &[self.prop_x[0], self.prop_x[1], self.prop_y[0], self.prop_y[1]], 1.0, 0.7);
                        s.ring(Ink::Field, mid, 3.0, 0.8);
                    }
                }
            }
            _ => {}
        }
        if let Some(m) = self.unbiased_mean() {
            s.ring(Ink::Accept, m, 7.0, 0.9);
            s.label(Ink::Accept, m, "unbiased mean");
        }
        if self.met {
            s.ring(Ink::Accept, self.x, 12.0, 1.0);
            s.marker(Ink::Accept, self.x, 5.5);
        } else {
            s.marker(Ink::Secondary, self.y, 4.5);
            s.marker(Ink::Primary, self.x, 5.0);
        }
    }
}

impl Coalescence {
    fn advance_hmc(&mut self, o: &Oracle) {
        let (s, eps) = (self.s, self.eps);
        Self::leapfrog(o, s, eps, &mut self.hx);
        self.traj_x.extend_from_slice(&self.hx.q);
        if self.y_moves() {
            Self::leapfrog(o, s, eps, &mut self.hy);
            self.traj_y.extend_from_slice(&self.hy.q);
        }
        self.steps_left -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn pairs_meet_exactly_and_estimate_is_unbiased_on_donut() {
        // The donut is symmetric about the origin, so E[x] = 0.
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(2025);
        let mut s = Coalescence::new(&o, [4.0, 0.5]);
        for _ in 0..400_000 {
            s.step(&o, &mut rng);
            if s.met {
                assert_eq!(s.x, s.y);
            }
            if s.pairs >= 300 {
                break;
            }
        }
        assert!(s.pairs >= 100, "only {} pairs met", s.pairs);
        let m = s.unbiased_mean().unwrap();
        assert!(m[0].abs() < 0.35 && m[1].abs() < 0.35, "{m:?} over {} pairs", s.pairs);
    }

    #[test]
    fn multiplicity_matches_definition() {
        // c_{k,m,L}(t) counts s in [k, m], j >= 1 with s + jL = t.
        for l in 1..5usize {
            for t in 0..80usize {
                let brute = (WINDOW_K..=WINDOW_M).filter(|&s| t > s && (t - s) % l == 0).count();
                let hi = if t >= WINDOW_K { (t - WINDOW_K) / l } else { 0 };
                let lo = if t > WINDOW_M { ((t - WINDOW_M) + l - 1) / l } else { 0 }.max(1);
                let c = if t >= WINDOW_K + l { (hi + 1).saturating_sub(lo) } else { 0 };
                assert_eq!(c, brute, "l={l} t={t}");
            }
        }
    }
}
