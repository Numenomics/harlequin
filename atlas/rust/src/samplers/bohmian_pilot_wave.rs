//! Bohmian Quantum-Potential Score-Matching Trajectories, after harlequin project 175
//! (`projects/175_bohmian_pilot_wave`).
//!
//! Evolves an ensemble of `N` particles under damped Madelung / de Broglie–Bohm hydrodynamics:
//!   `dv_i/dt = −∇U(x_i) − ∇Q[ρ](x_i) − γ v_i`,
//! where the Bohmian quantum potential `Q[ρ]` is computed via the exact score-matching identity:
//!   `Q(x) = −(ℏ² / 4m) (∇·s(x) + ½‖s(x)‖²)`,   `s(x) = ∇log ρ(x)`.
//!
//! A smooth macroscopic score model `s_W(x) = A(x − x̄) + b + Σ_m c_m exp(−‖x − z_m‖² / 2ℓ²)`
//! is fit at every step in one closed-form Hyvärinen score-matching linear solve. Synchronized
//! semi-implicit integration with pairwise CFL disk-non-overlap control guarantees strictly
//! zero 2D trajectory crossings. Once the wavepacket settles, its variable-bandwidth `k`-NN
//! KDE plus a defensive Student-t tail provides exact importance-weighted draws.

use crate::core::{at, mat, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{dist2, itinerary, moments, slider, Frame, Tail, Weighted};
use crate::samplers::weights::{log_sum_exp, CachedParetoK};
use crate::scene::{Ink, Scene};
use std::f64::consts::{PI, TAU};

const STAGES: [&str; 2] = ["Pilot-wave flow", "IS polish"];
const FLOW_STEPS: usize = 36;
const TRAIL_CAP: usize = 10;
const N_RBF: usize = 8;
const RASTER_N: usize = 22;
const TAIL_SHARE: f64 = 0.12;
const DAMPING: f64 = 2.2;
const CFL: f64 = 0.25;
const DT_MAX: f64 = 0.16;
const FORCE_CLIP: f64 = 25.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Flow,
    Polish,
}

struct ScoreModel {
    mean: [f64; 2],
    a: [[f64; 2]; 2],
    b: [f64; 2],
    centers: Vec<[f64; 2]>,
    c: Vec<[f64; 2]>, // c[m] = [C_{0,m}, C_{1,m}]
    ell: f64,
}

impl ScoreModel {
    fn fit(xs: &[[f64; 2]], n_rbf: usize, ridge: f64) -> Self {
        let n = xs.len();
        let inv_n = 1.0 / n as f64;
        let mut mean = [0.0; 2];
        for x in xs {
            mean[0] += x[0] * inv_n;
            mean[1] += x[1] * inv_n;
        }
        let mut var = 0.0;
        for x in xs {
            var += 0.5 * ((x[0] - mean[0]).powi(2) + (x[1] - mean[1]).powi(2)) * inv_n;
        }
        let std = (var + 1e-6).sqrt();
        let ell = (1.35 * std * 2.0f64.powf(0.25)).max(0.35);
        let ell2 = ell * ell;

        // Deterministic strided RBF center selection sorted along a fixed oblique axis.
        let m_cnt = n_rbf.min(n / 6);
        let mut centers = Vec::with_capacity(m_cnt);
        if m_cnt > 0 {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| {
                let pi = (xs[i][0] - mean[0]) + 1.37 * (xs[i][1] - mean[1]);
                let pj = (xs[j][0] - mean[0]) + 1.37 * (xs[j][1] - mean[1]);
                pi.total_cmp(&pj)
            });
            for k in 0..m_cnt {
                let idx = if m_cnt == 1 { 0 } else { k * (n - 1) / (m_cnt - 1) };
                centers.push(xs[order[idx]]);
            }
        }

        let p = 3 + m_cnt; // [dx0, dx1, 1, rbf_0..rbf_{M-1}]
        let mut gram = vec![0.0; p * p];
        let mut rhs = [vec![0.0; p], vec![0.0; p]]; // -J_bar^T rows (2 x P)
        rhs[0][0] = -1.0;
        rhs[1][1] = -1.0;

        let mut phi = vec![0.0; p];
        for x in xs {
            phi[0] = x[0] - mean[0];
            phi[1] = x[1] - mean[1];
            phi[2] = 1.0;
            for m in 0..m_cnt {
                let u0 = x[0] - centers[m][0];
                let u1 = x[1] - centers[m][1];
                let g = (-0.5 * (u0 * u0 + u1 * u1) / ell2).exp();
                phi[3 + m] = g;
                // d g_m / d x_a = -(u_a / ell^2) g_m; rhs has -mean(dg_m / dx_a)
                rhs[0][3 + m] += inv_n * (u0 / ell2) * g;
                rhs[1][3 + m] += inv_n * (u1 / ell2) * g;
            }
            for r in 0..p {
                let pr = phi[r] * inv_n;
                for c in r..p {
                    gram[r * p + c] += pr * phi[c];
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                gram[r * p + c] = gram[c * p + r];
            }
            let reg = if r < 3 { ridge * 0.25 } else { ridge * 2.5 };
            gram[r * p + r] += reg;
        }

        let w0 = solve_spd(&gram, &rhs[0], p);
        let w1 = solve_spd(&gram, &rhs[1], p);
        let off = 0.5 * (w0[1] + w1[0]);
        let a = [[w0[0], off], [off, w1[1]]];
        let b = [w0[2], w1[2]];
        let c = (0..m_cnt).map(|m| [w0[3 + m], w1[3 + m]]).collect();
        ScoreModel { mean, a, b, centers, c, ell }
    }

    /// Evaluate `(score, Q, grad_Q)` analytically at a single point `x`.
    fn eval(&self, x: [f64; 2], hbar: f64) -> ([f64; 2], f64, [f64; 2]) {
        let dx = [x[0] - self.mean[0], x[1] - self.mean[1]];
        let mut s = [
            self.a[0][0] * dx[0] + self.a[0][1] * dx[1] + self.b[0],
            self.a[1][0] * dx[0] + self.a[1][1] * dx[1] + self.b[1],
        ];
        let mut js = self.a; // js[row][col] = d s_row / d x_col
        let mut grad_div_s = [0.0; 2];

        let ell2 = self.ell * self.ell;
        let ell4 = ell2 * ell2;
        for (cen, cm) in self.centers.iter().zip(&self.c) {
            let u0 = x[0] - cen[0];
            let u1 = x[1] - cen[1];
            let g = (-0.5 * (u0 * u0 + u1 * u1) / ell2).exp();
            s[0] += g * cm[0];
            s[1] += g * cm[1];
            let ug0 = -g * u0 / ell2;
            let ug1 = -g * u1 / ell2;
            js[0][0] += cm[0] * ug0;
            js[0][1] += cm[0] * ug1;
            js[1][0] += cm[1] * ug0;
            js[1][1] += cm[1] * ug1;
            let c_dot_u = cm[0] * u0 + cm[1] * u1;
            grad_div_s[0] += g * (c_dot_u / ell4 * u0 - cm[0] / ell2);
            grad_div_s[1] += g * (c_dot_u / ell4 * u1 - cm[1] / ell2);
        }

        let div_s = js[0][0] + js[1][1];
        let coef = -0.25 * hbar * hbar;
        let q = coef * (div_s + 0.5 * (s[0] * s[0] + s[1] * s[1]));
        let grad_half_s2 = [
            s[0] * js[0][0] + s[1] * js[1][0],
            s[0] * js[0][1] + s[1] * js[1][1],
        ];
        let grad_q = [coef * (grad_div_s[0] + grad_half_s2[0]), coef * (grad_div_s[1] + grad_half_s2[1])];
        (s, q, grad_q)
    }
}

fn solve_spd(a_in: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a_in[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-10).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

pub struct BohmianPilotWave {
    frame: Frame,
    bounds: [f64; 4],
    hbar: f64,
    n_particles: usize,
    stage: Stage,
    flow_step: usize,
    time: f64,
    xs: Vec<[f64; 2]>,
    vs: Vec<[f64; 2]>,
    trails: Vec<Vec<[f64; 2]>>,
    /// Cached `RASTER_N × RASTER_N` quantum potential field over viewport bounds.
    q_raster: Vec<f64>,
    mean_q: f64,
    crossings: u64,
    /// Variable-bandwidth k-NN KDE widths `h_j` and defensive tail frozen at Stage 2.
    h_local: Vec<f64>,
    tail: Tail,
    last_lobe: Option<usize>,
    last_from_tail: bool,
    out: Weighted,
    log_w: Vec<f64>,
    k_hat: CachedParetoK,
}

impl BohmianPilotWave {
    /// `params[0]`: Planck scale `ℏ`; `params[1]`: particle count `N`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let bounds = o.target.bounds();
        let hbar = slider(params[0], 1.6, 0.4, 4.0);
        let n_particles = slider(params[1], 64.0, 24.0, 96.0).round() as usize;
        Self {
            frame,
            bounds,
            hbar,
            n_particles,
            stage: Stage::Flow,
            flow_step: 0,
            time: 0.0,
            xs: Vec::new(),
            vs: Vec::new(),
            trails: Vec::new(),
            q_raster: Vec::new(),
            mean_q: 0.0,
            crossings: 0,
            h_local: Vec::new(),
            tail: Tail { mean: [0.0, 0.0], l: [3.0, 0.0, 3.0] },
            last_lobe: None,
            last_from_tail: false,
            out: Weighted::new(),
            log_w: Vec::new(),
            k_hat: CachedParetoK::default(),
        }
    }

    fn init_wavepacket(&mut self) {
        // Place particles in a clean concentric Vogel-Fibonacci wavepacket near the center
        // so streamlines fan outward symmetrically without initial overlaps.
        let n = self.n_particles;
        let golden = PI * (3.0 - 5.0f64.sqrt());
        self.xs.clear();
        self.vs.clear();
        self.trails.clear();
        for i in 0..n {
            let r = 1.35 * ((i as f64 + 0.5) / n as f64).sqrt();
            let theta = i as f64 * golden;
            let u = [r * theta.cos(), r * theta.sin()];
            self.xs.push(u);
            self.vs.push([0.0, 0.0]);
            self.trails.push(vec![self.frame.to_x(u)]);
        }
    }

    fn grad_u(&self, o: &Oracle, u: [f64; 2]) -> [f64; 2] {
        let x = self.frame.to_x(u);
        let gx = o.grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        let g = [-gx[0] * (x1[0] - x[0]), -gx[1] * (x1[1] - x[1])];
        if g[0].is_finite() && g[1].is_finite() { g } else { [0.0, 0.0] }
    }

    /// Pairwise CFL disk-non-overlap bound guaranteeing strictly zero 2D segment crossings.
    /// Never overrides the CFL bound with a positive floor; returns 0.0 on degenerate contact.
    fn cfl_dt(xs: &[[f64; 2]], vs: &[[f64; 2]], dt_cap: f64) -> f64 {
        let n = xs.len();
        let speeds: Vec<f64> = vs.iter().map(|v| v[0].hypot(v[1])).collect();
        let mut min_t = f64::INFINITY;
        for i in 0..n {
            for j in i + 1..n {
                let d = (xs[i][0] - xs[j][0]).hypot(xs[i][1] - xs[j][1]);
                let s = speeds[i] + speeds[j];
                if s > 1e-12 {
                    min_t = min_t.min(d / s);
                }
            }
        }
        if min_t <= 0.0 || !min_t.is_finite() {
            if min_t.is_infinite() { dt_cap } else { 0.0 }
        } else {
            dt_cap.min(CFL * min_t)
        }
    }

    fn update_raster(&mut self, sm: &ScoreModel) {
        let b = self.bounds;
        self.q_raster.clear();
        self.q_raster.reserve(RASTER_N * RASTER_N);
        let mut q_vals = Vec::with_capacity(RASTER_N * RASTER_N);
        let mut q_max = f64::NEG_INFINITY;
        for j in 0..RASTER_N {
            let y = b[2] + (j as f64 + 0.5) / RASTER_N as f64 * (b[3] - b[2]);
            for i in 0..RASTER_N {
                let x = b[0] + (i as f64 + 0.5) / RASTER_N as f64 * (b[1] - b[0]);
                let (_, q, _) = sm.eval(self.frame.to_u([x, y]), self.hbar);
                let v = (-q).max(0.0);
                if v > q_max {
                    q_max = v;
                }
                q_vals.push(v);
            }
        }
        let inv = if q_max > 1e-9 { 1.0 / q_max } else { 0.0 };
        for v in q_vals {
            self.q_raster.push((v * inv).clamp(0.0, 1.0));
        }
    }

    fn flow_one_step(&mut self, o: &Oracle) {
        if self.xs.is_empty() {
            self.init_wavepacket();
        }
        let n = self.xs.len();
        let sm = ScoreModel::fit(&self.xs, N_RBF, 1.5e-2);
        let mut forces = Vec::with_capacity(n);
        let mut q_sum = 0.0;
        for i in 0..n {
            let gu = self.grad_u(o, self.xs[i]);
            let (_, q, gq) = sm.eval(self.xs[i], self.hbar);
            q_sum += q;
            let mut f = [-gu[0] - gq[0], -gu[1] - gq[1]];
            let fnm = f[0].hypot(f[1]);
            if fnm > FORCE_CLIP {
                let s = FORCE_CLIP / fnm;
                f[0] *= s;
                f[1] *= s;
            }
            forces.push(f);
        }
        self.mean_q = q_sum / n as f64;

        let mut v_try = vec![[0.0; 2]; n];
        for i in 0..n {
            let den = 1.0 + DAMPING * DT_MAX;
            v_try[i] = [(self.vs[i][0] + DT_MAX * forces[i][0]) / den, (self.vs[i][1] + DT_MAX * forces[i][1]) / den];
        }
        let mut dt = Self::cfl_dt(&self.xs, &v_try, DT_MAX);
        if dt < DT_MAX {
            let den = 1.0 + DAMPING * dt;
            for i in 0..n {
                self.vs[i] = [(self.vs[i][0] + dt * forces[i][0]) / den, (self.vs[i][1] + dt * forces[i][1]) / den];
            }
            dt = Self::cfl_dt(&self.xs, &self.vs, dt);
        } else {
            self.vs = v_try;
        }

        let prev = self.xs.clone();
        for i in 0..n {
            let next = [self.xs[i][0] + dt * self.vs[i][0], self.xs[i][1] + dt * self.vs[i][1]];
            if next[0].is_finite() && next[1].is_finite() {
                self.xs[i] = next;
            }
            let xw = self.frame.to_x(self.xs[i]);
            let tr = &mut self.trails[i];
            tr.push(xw);
            if tr.len() > TRAIL_CAP {
                tr.remove(0);
            }
        }
        self.crossings += count_segment_crossings(&prev, &self.xs);
        self.time += dt;
        self.flow_step += 1;

        // Refresh quantum-potential heatmap every 3 steps and at freeze for <0.5 ms/frame.
        if self.flow_step == 1 || self.flow_step % 3 == 0 || self.flow_step >= FLOW_STEPS {
            self.update_raster(&sm);
        }
        if self.flow_step >= FLOW_STEPS {
            self.freeze_kde();
        }
    }

    fn freeze_kde(&mut self) {
        let n = self.xs.len();
        let k_nn = (n / 8).clamp(4, 10).min(n - 1);
        self.h_local = Vec::with_capacity(n);
        let mut d_buf = Vec::with_capacity(n);
        for i in 0..n {
            d_buf.clear();
            for j in 0..n {
                d_buf.push(dist2(self.xs[i], self.xs[j]).sqrt());
            }
            d_buf.sort_by(f64::total_cmp);
            self.h_local.push((1.15 * d_buf[k_nn]).clamp(0.22, 2.5));
        }
        // Broad defensive Student-t tail spanning both ensemble and viewport.
        let uniform = vec![1.0 / n as f64; n];
        let (mean, mut c) = moments(&self.xs, &uniform);
        c[0][0] = c[0][0].max(1.5) + 1.2;
        c[1][1] = c[1][1].max(1.5) + 1.2;
        self.tail = Tail { mean, l: mat::chol(c).unwrap_or([2.5, 0.0, 2.5]) };
        self.stage = Stage::Polish;
    }

    fn log_q(&self, u: [f64; 2]) -> f64 {
        let log_tail = self.tail.pdf(u).max(1e-300).ln();
        if self.xs.is_empty() {
            return log_tail;
        }
        let n = self.xs.len() as f64;
        let mut terms = Vec::with_capacity(self.xs.len());
        for (cen, &h) in self.xs.iter().zip(&self.h_local) {
            let h2 = h * h;
            terms.push(-0.5 * dist2(u, *cen) / h2 - (TAU * h2).ln());
        }
        let log_kde = log_sum_exp(&terms) - n.ln();
        log_sum_exp(&[(1.0 - TAIL_SHARE).ln() + log_kde, TAIL_SHARE.ln() + log_tail])
    }

    fn sample_one(&mut self, o: &Oracle, rng: &mut Rng) {
        let u = if self.xs.is_empty() || rng.uniform() < TAIL_SHARE {
            self.last_from_tail = true;
            self.last_lobe = None;
            self.tail.sample(rng)
        } else {
            let idx = (rng.uniform() * self.xs.len() as f64) as usize % self.xs.len();
            let h = self.h_local[idx];
            self.last_from_tail = false;
            self.last_lobe = Some(idx);
            [self.xs[idx][0] + h * rng.normal(), self.xs[idx][1] + h * rng.normal()]
        };
        let lq = self.log_q(u);
        self.out.score(o, &self.frame, u, lq);
        let lw = o.lp_free(self.frame.to_x(u)) - lq + self.frame.log_area();
        self.log_w.push(lw);
        self.k_hat.update(&self.log_w);
    }
}

/// Exact pairwise 2D segment intersection count between consecutive flow positions.
fn count_segment_crossings(prev: &[[f64; 2]], next: &[[f64; 2]]) -> u64 {
    let n = prev.len();
    let mut hits = 0u64;
    for i in 0..n {
        let dpx = next[i][0] - prev[i][0];
        let dpy = next[i][1] - prev[i][1];
        for j in i + 1..n {
            let dqx = next[j][0] - prev[j][0];
            let dqy = next[j][1] - prev[j][1];
            let den = dpx * dqy - dpy * dqx;
            if den.abs() <= 1e-14 {
                continue;
            }
            let rx = prev[j][0] - prev[i][0];
            let ry = prev[j][1] - prev[i][1];
            let a = (rx * dqy - ry * dqx) / den;
            let b = (rx * dpy - ry * dpx) / den;
            if a > 0.0 && a < 1.0 && b > 0.0 && b < 1.0 {
                hits += 1;
            }
        }
    }
    hits
}

impl Sampler for BohmianPilotWave {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Flow => {
                self.flow_one_step(o);
                false
            }
            Stage::Polish => {
                self.sample_one(o, rng);
                true
            }
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let idx = match self.stage {
            Stage::Flow => 0,
            Stage::Polish => 1,
        };
        itinerary(&STAGES, idx)
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Flow => Phase::new(format!("Pilot-wave {}/{FLOW_STEPS}", self.flow_step), Tone::Active),
            Stage::Polish => Phase::new(
                format!("IS polish ({} particles, {} crossings)", self.n_particles, self.crossings),
                Tone::Good,
            ),
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Flow => Narration::new(
                format!("Bohmian pilot-wave flow ({}/{FLOW_STEPS})", self.flow_step),
                format!(
                    "Evolved {} particles under −∇U − ∇Q[ρ] to t = {:.2} with {} trajectory crossings.",
                    self.n_particles, self.time, self.crossings
                ),
                "Hyvärinen score matching fits a smooth macroscopic score s(x) = ∇log ρ(x) in one linear solve; its Bohmian quantum potential Q[ρ] pushes particles outward while CFL step control prevents trajectories from crossing.",
            )
            .fact("Mean Q[ρ]", format!("{:.2}", self.mean_q).replace('-', "−"))
            .fact("Crossings", format!("{}", self.crossings))
            .fact("Planck ℏ", format!("{:.2}", self.hbar)),
            Stage::Polish => {
                let last_txt = self
                    .out
                    .last()
                    .map(|(x, w)| {
                        format!(
                            "Drew {} from the {} with relative weight {:.2}.",
                            at(x),
                            if self.last_from_tail { "defensive tail" } else { "local k-NN KDE kernel" },
                            w
                        )
                    })
                    .unwrap_or_else(|| "Frozen non-crossing wavepacket into a local k-NN KDE + defensive tail.".into());
                let mut n = Narration::new(
                    "Importance-polished pilot-wave draw",
                    last_txt,
                    "Fixed-ℏ Bohmian equilibrium carries finite-ensemble bias on multiscale targets; weighting draws by π(x) / q(x) against the frozen variable-bandwidth KDE removes it cleanly.",
                )
                .fact("Crossings", format!("{}", self.crossings))
                .fact("Planck ℏ", format!("{:.2}", self.hbar));
                if let Some(k) = self.k_hat.get() {
                    n = n.fact("Pareto k̂", format!("{k:.2}"));
                }
                n
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.out.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Crossings", format!("{}", self.crossings)));
        out.push(Metric::new("Planck ℏ", format!("{:.2}", self.hbar)));
        if let Some(k) = self.k_hat.get() {
            out.push(Metric::new("Pareto k̂", format!("{k:.2}")));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        if !self.q_raster.is_empty() {
            let alpha = if self.stage == Stage::Flow { 0.42 } else { 0.22 };
            s.raster(Ink::Secondary, self.bounds, RASTER_N, RASTER_N, &self.q_raster, alpha);
        }
        if !self.trails.is_empty() {
            // Batch all streamline segments into a single SEGS op for <0.5 ms/frame paint.
            let mut segs = Vec::with_capacity(self.trails.len() * TRAIL_CAP * 4);
            for tr in &self.trails {
                for w in tr.windows(2) {
                    segs.extend_from_slice(&[w[0][0], w[0][1], w[1][0], w[1][1]]);
                }
            }
            let a = if self.stage == Stage::Flow { 0.78 } else { 0.42 };
            s.segments(Ink::Primary, &segs, 1.35, a);
        }
        if !self.xs.is_empty() {
            let pts = self.frame.flat(&self.xs);
            s.dots(
                if self.stage == Stage::Flow { Ink::Focus } else { Ink::Primary },
                &pts,
                if self.stage == Stage::Flow { 3.0 } else { 2.3 },
                0.85,
            );
        }
        if let Some(idx) = self.last_lobe {
            let c = self.frame.to_x(self.xs[idx]);
            let h = self.h_local[idx];
            s.ellipse(Ink::Focus, c, self.frame.factor([h, 0.0, h]), 1.2, 0.75, crate::scene::flag::LOCAL);
        }
        if let Some((x, _)) = self.out.last() {
            s.ring(Ink::Accept, x, 6.0, 0.9);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn score_matched_grad_q_matches_finite_differences_and_has_zero_crossings() {
        let mut rng = Rng::new(42);
        let pts: Vec<[f64; 2]> = (0..64).map(|_| [rng.normal(), 0.7 * rng.normal()]).collect();
        let sm = ScoreModel::fit(&pts, N_RBF, 1.5e-2);
        let h = 1e-6;
        let p = [0.35, -0.42];
        let (_, _, gq) = sm.eval(p, 1.8);
        let (_, qp0, _) = sm.eval([p[0] + h, p[1]], 1.8);
        let (_, qm0, _) = sm.eval([p[0] - h, p[1]], 1.8);
        let (_, qp1, _) = sm.eval([p[0], p[1] + h], 1.8);
        let (_, qm1, _) = sm.eval([p[0], p[1] - h], 1.8);
        let fd = [(qp0 - qm0) / (2.0 * h), (qp1 - qm1) / (2.0 * h)];
        assert!((gq[0] - fd[0]).abs() < 1e-6 && (gq[1] - fd[1]).abs() < 1e-6, "grad_Q {gq:?} vs fd {fd:?}");

        for id in [TargetId::FourModes, TargetId::Funnel] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(17);
            let mut s = BohmianPilotWave::new(&o, [1.6, 48.0]);
            while s.draws().len() < 20 {
                s.step(&o, &mut rng);
            }
            assert_eq!(s.crossings, 0, "{id:?}: Bohmian trajectories crossed!");
            assert!(s.out.log_evidence().is_finite());
        }
    }
}
