//! Metropolis-Adjusted Microcanonical Sampler (MAMS / Adjusted MCLMC; Robnik & Seljak 2024).
//!
//! Warmup uses `numenomics_algo::mams::run_mams_warmup` to adapt the step size `ε`, diagonal-plus-
//! low-rank whitening metric `S_lr`, nominal step count `L`, and partial spherical refresh rate `ν`.
//! Production then runs the exact palindromic Omelyan–Mryglod–Folk minimal-norm 2nd-order (`MN2`)
//! isokinetic integrator one substep per micro-step, recording every intermediate drift and
//! spherical kick along the curved microcanonical orbit, applying the exact Metropolis–Hastings
//! acceptance check with the spherical kick log-Jacobian, and preserving persistent non-reversible
//! velocity across transitions via partial geodesic refresh on `S¹`.

use crate::core::{at, chance, mat, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::samplers::pilot::itinerary;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::mams::{run_mams_warmup, MamsConfig, MamsWarmupState};
use numenomics_algo::nuts::LowRankDiagMetric;
use std::f64::consts::TAU;

const WARMUP: usize = 300;
const MAX_GHOSTS: usize = 3;
const MAX_DELTA_E: f64 = 1000.0;
const MAX_KICK_RAPIDITY: f64 = 16.0;
const LAMBDA_MN2: f64 = 0.193_183_327_503_783_6;
const MID_MN2: f64 = 1.0 - 2.0 * LAMBDA_MN2;
const STAGES: [&str; 2] = ["Warmup", "Sample"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Warmup,
    Ready,
    Integrating,
    Accepted,
    Rejected,
    Diverged,
}

#[inline]
const fn mn2_macro_steps(n_grad_steps: usize) -> usize {
    let clamped = if n_grad_steps < 2 { 2 } else { n_grad_steps };
    clamped.div_ceil(2)
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let lo = a.min(b);
    if !hi.is_finite() {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Exact 2D lower-triangular Cholesky factor of `M⁻¹ = S_lr S_lrᵀ` for drawing the metric ellipse.
fn metric_chol_2d(metric: &LowRankDiagMetric) -> [f64; 3] {
    let mut c0 = [0.0; 2];
    let mut c1 = [0.0; 2];
    metric.apply_whiten_forward(&[1.0, 0.0], &mut c0);
    metric.apply_whiten_forward(&[0.0, 1.0], &mut c1);
    let cov = [
        [c0[0] * c0[0] + c1[0] * c1[0], c0[0] * c0[1] + c1[0] * c1[1]],
        [c0[0] * c0[1] + c1[0] * c1[1], c0[1] * c0[1] + c1[1] * c1[1]],
    ];
    mat::chol(cov).unwrap_or_else(|| {
        let s = metric.diag_scales();
        [s.first().copied().unwrap_or(1.0), 0.0, s.get(1).copied().unwrap_or(1.0)]
    })
}

/// Uniform unit vector on `S¹`.
fn draw_unit_circle(rng: &mut Rng) -> [f64; 2] {
    let (s, c) = (rng.uniform() * TAU).sin_cos();
    [c, s]
}

/// Exact `Unif(S¹)`-preserving partial geodesic refresh with optional sign flip on rejection.
fn partial_refresh_2d(u: &mut [f64; 2], signed_cos: f64, sin_gamma: f64, rng: &mut Rng) {
    if signed_cos == 0.0 {
        *u = draw_unit_circle(rng);
        return;
    }
    if sin_gamma <= 0.0 {
        if signed_cos < 0.0 {
            u[0] = -u[0];
            u[1] = -u[1];
        }
        return;
    }
    let sign = if rng.uniform() < 0.5 { 1.0 } else { -1.0 };
    let perp = [-u[1] * sign, u[0] * sign];
    let next = [signed_cos * u[0] + sin_gamma * perp[0], signed_cos * u[1] + sin_gamma * perp[1]];
    let norm = next[0].hypot(next[1]);
    if norm.is_finite() && norm > 0.0 {
        *u = [next[0] / norm, next[1] / norm];
    } else {
        *u = draw_unit_circle(rng);
    }
}

#[inline]
fn refresh_trig(traj_len: f64, refresh_rate: f64) -> (f64, f64) {
    let decay = (traj_len * refresh_rate).max(0.0);
    if !decay.is_finite() || decay > 40.0 {
        return (0.0, 1.0);
    }
    if decay == 0.0 {
        return (1.0, 0.0);
    }
    let cos_gamma = (-decay).exp();
    let sin_gamma = (-(-2.0 * decay).exp_m1()).max(0.0).sqrt();
    (cos_gamma, sin_gamma)
}

/// Exact spherical isokinetic velocity kick on `S¹` (`d = 2`, so `d - 1 = 1`), matching
/// `numenomics_algo::mams::isokinetic_kick_from_stats` bit-for-bit in its hyperbolic branches.
///
/// Updates `u` in-place to unit vector `u'` and returns the exact spherical surface log-Jacobian
/// `log |det D_{S¹} B_ε(u)| = -log(cosh(δ) + ⟨e, u⟩ sinh(δ))`.
fn isokinetic_kick_2d(u: &mut [f64; 2], force: [f64; 2], eps: f64) -> f64 {
    let force_norm = force[0].hypot(force[1]);
    if !force_norm.is_finite() {
        return f64::NAN;
    }
    if force_norm == 0.0 {
        return 0.0;
    }
    let delta = eps * force_norm;
    if !delta.is_finite() {
        return f64::NAN;
    }
    if delta == 0.0 {
        return 0.0;
    }
    let inv_fn = 1.0 / force_norm;
    let e = [force[0] * inv_fn, force[1] * inv_fn];
    let cos_angle = (e[0] * u[0] + e[1] * u[1]).clamp(-1.0, 1.0);

    let log_denom = if delta <= 1.0 {
        let sinh_d = delta.sinh();
        let half_sinh = (0.5 * delta).sinh();
        let cosh_m1 = 2.0 * half_sinh * half_sinh;
        let denom = 1.0 + cosh_m1 + cos_angle * sinh_d;
        let coeff_e = sinh_d + cos_angle * cosh_m1;
        let inv_denom = 1.0 / denom;
        u[0] = (u[0] + coeff_e * e[0]) * inv_denom;
        u[1] = (u[1] + coeff_e * e[1]) * inv_denom;
        (cosh_m1 + cos_angle * sinh_d).ln_1p()
    } else {
        let sp = [u[0] + e[0], u[1] + e[1]];
        let sm = [u[0] - e[0], u[1] - e[1]];
        let perp = [u[0] - cos_angle * e[0], u[1] - cos_angle * e[1]];
        let a_half = 0.25 * (sp[0] * sp[0] + sp[1] * sp[1]);
        let b_half = 0.25 * (sm[0] * sm[0] + sm[1] * sm[1]);
        let perp_norm = perp[0].hypot(perp[1]);
        if !a_half.is_finite() || !b_half.is_finite() || !perp_norm.is_finite() {
            return f64::NAN;
        }
        if a_half <= 0.0 || b_half <= 0.0 || perp_norm <= 0.0 {
            if (u[0] - e[0] == 0.0) && (u[1] - e[1] == 0.0) {
                *u = e;
                return -delta;
            }
            if (u[0] + e[0] == 0.0) && (u[1] + e[1] == 0.0) {
                *u = [-e[0], -e[1]];
                return delta;
            }
            return f64::NAN;
        }
        let eta_start = 0.5 * (a_half / b_half).ln();
        let eta_prime = eta_start + delta;
        if !eta_start.is_finite()
            || !eta_prime.is_finite()
            || eta_start.abs() > MAX_KICK_RAPIDITY
            || eta_prime.abs() > MAX_KICK_RAPIDITY
        {
            return f64::NAN;
        }
        let log_d = log_add_exp(a_half.ln() + delta, b_half.ln() - delta);
        let c_prime = eta_prime.tanh();
        let s_prime = 1.0 / eta_prime.cosh();
        let scale_perp = s_prime / perp_norm;
        u[0] = scale_perp * perp[0] + c_prime * e[0];
        u[1] = scale_perp * perp[1] + c_prime * e[1];
        log_d
    };

    let u_norm = u[0].hypot(u[1]);
    if !u_norm.is_finite() || u_norm == 0.0 {
        return f64::NAN;
    }
    u[0] /= u_norm;
    u[1] /= u_norm;
    -log_denom
}

/// State-independent jittered even gradient-step count `2 * m` in `[max(2, L - L/2), L + L/2]`.
fn jitter_even_steps(n_leapfrog: usize, rng: &mut Rng) -> usize {
    let half = n_leapfrog / 2;
    let lo_raw = n_leapfrog.saturating_sub(half).max(2);
    let hi_raw = n_leapfrog.saturating_add(half).max(2);
    let m_min = lo_raw.div_ceil(2).max(1);
    let m_max = (hi_raw / 2).max(m_min);
    let span = (m_max - m_min + 1) as u64;
    let offset = if span <= 1 { 0 } else { (rng.next_u64() % span) as usize };
    2 * (m_min + offset)
}

pub struct Mams {
    config: MamsConfig,
    seed: u64,
    start: [f64; 2],
    warm: Option<MamsWarmupState>,
    metric_l: [f64; 3],
    eps: f64,
    nominal_steps: usize,
    refresh_rate: f64,

    // Persistent production chain state in both whitened (x, u) and target (theta) coordinates.
    stage: Stage,
    x_cur: [f64; 2],
    u_cur: [f64; 2],
    theta_cur: [f64; 2],
    lp_cur: f64,

    // Active sub-stepped MN2 microcanonical orbit.
    q0: [f64; 2],
    x_prop: [f64; 2],
    u_prop: [f64; 2],
    theta_prop: [f64; 2],
    cur_lp: f64,
    log_jac: f64,
    total_kicks: usize,
    done_kicks: usize,
    traj: Vec<f64>,
    ghosts: Vec<Vec<f64>>,

    // Last completed transition diagnostics.
    last_du: f64,
    last_log_jac: f64,
    last_de: f64,
    proposed: u64,
    accepted: u64,
    n_divergent: u64,

    draws: Draws,
    error: Option<String>,
}

impl Mams {
    /// `params[0]`: target acceptance; `params[1]`: steps per trajectory (0 = warmup-adapted).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let start = o.target.init_point();
        let config = MamsConfig {
            n_warmup: WARMUP,
            n_draws: 1,
            target_accept: if params[0].is_finite() {
                params[0].clamp(0.5, 0.95)
            } else {
                0.75
            },
            n_leapfrog_steps: if params[1].is_finite() {
                params[1].round().clamp(0.0, 24.0) as usize
            } else {
                0
            },
            ..MamsConfig::default()
        };
        Self {
            config,
            seed: rng.next_u64(),
            start,
            warm: None,
            metric_l: [1.0, 0.0, 1.0],
            eps: 0.15,
            nominal_steps: 4,
            refresh_rate: 0.5,
            stage: Stage::Warmup,
            x_cur: [0.0; 2],
            u_cur: [1.0, 0.0],
            theta_cur: start,
            lp_cur: 0.0,
            q0: start,
            x_prop: [0.0; 2],
            u_prop: [1.0, 0.0],
            theta_prop: start,
            cur_lp: 0.0,
            log_jac: 0.0,
            total_kicks: 4,
            done_kicks: 0,
            traj: Vec::new(),
            ghosts: Vec::new(),
            last_du: 0.0,
            last_log_jac: 0.0,
            last_de: 0.0,
            proposed: 0,
            accepted: 0,
            n_divergent: 0,
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn metric(&self) -> Option<&LowRankDiagMetric> {
        self.warm.as_ref().map(|w| &w.metric)
    }

    fn whiten_forward(&self, x: [f64; 2]) -> [f64; 2] {
        let mut out = [0.0; 2];
        if let Some(m) = self.metric() {
            m.apply_whiten_forward(&x, &mut out);
        } else {
            out = x;
        }
        out
    }

    fn whiten_force(&self, g: [f64; 2]) -> [f64; 2] {
        let mut out = [0.0; 2];
        if let Some(m) = self.metric() {
            m.apply_whiten_force(&g, &mut out);
        } else {
            out = g;
        }
        out
    }

    fn push_ghost(&mut self) {
        if self.traj.len() >= 4 {
            if self.ghosts.len() == MAX_GHOSTS {
                self.ghosts.remove(0);
            }
            self.ghosts.push(self.traj.clone());
        }
    }

    fn begin(&mut self, rng: &mut Rng) {
        let l_step = jitter_even_steps(self.nominal_steps, rng);
        self.total_kicks = 2 * mn2_macro_steps(l_step);
        self.done_kicks = 0;
        self.q0 = self.theta_cur;
        self.x_prop = self.x_cur;
        self.u_prop = self.u_cur;
        self.theta_prop = self.theta_cur;
        self.cur_lp = self.lp_cur;
        self.log_jac = 0.0;
        self.traj.clear();
        self.traj.extend_from_slice(&self.theta_cur);
        self.stage = Stage::Integrating;
    }

    fn refresh_velocity(&mut self, accepted: bool, rng: &mut Rng) {
        let traj_len = self.eps * (self.total_kicks as f64);
        let (cos_gamma, sin_gamma) = refresh_trig(traj_len, self.refresh_rate);
        let signed_cos = if cos_gamma <= 0.0 {
            0.0
        } else if accepted {
            cos_gamma
        } else {
            -cos_gamma
        };
        partial_refresh_2d(&mut self.u_cur, signed_cos, sin_gamma, rng);
    }

    fn finish_invalid(&mut self, rng: &mut Rng, divergent: bool) {
        self.proposed += 1;
        if divergent {
            self.n_divergent += 1;
        }
        self.last_du = f64::INFINITY;
        self.last_log_jac = self.log_jac;
        self.last_de = f64::INFINITY;
        self.push_ghost();
        self.stage = if divergent { Stage::Diverged } else { Stage::Rejected };
        self.refresh_velocity(false, rng);
        self.draws.push(self.theta_cur, 1.0);
    }

    fn finish(&mut self, lp_prop: f64, rng: &mut Rng) {
        let log_alpha = (lp_prop - self.lp_cur) + self.log_jac;
        let delta_e = -log_alpha;
        self.last_du = -(lp_prop - self.lp_cur);
        self.last_log_jac = self.log_jac;
        self.last_de = delta_e;
        self.proposed += 1;

        if !log_alpha.is_finite() || delta_e > MAX_DELTA_E {
            self.n_divergent += 1;
            self.push_ghost();
            self.stage = Stage::Diverged;
            self.refresh_velocity(false, rng);
            self.draws.push(self.theta_cur, 1.0);
            return;
        }

        let prob = if log_alpha >= 0.0 { 1.0 } else { log_alpha.exp().min(1.0) };
        let accepted = rng.uniform() < prob;
        if accepted {
            self.x_cur = self.x_prop;
            self.u_cur = self.u_prop;
            self.theta_cur = self.theta_prop;
            self.lp_cur = lp_prop;
            self.accepted += 1;
            self.stage = Stage::Accepted;
        } else {
            self.push_ghost();
            self.stage = Stage::Rejected;
        }
        self.refresh_velocity(accepted, rng);
        self.draws.push(self.theta_cur, 1.0);
    }
}

impl Sampler for Mams {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.error.is_some() {
            return false;
        }
        if self.warm.is_none() {
            let mut eval = NmxTarget::new(o).eval();
            match run_mams_warmup(&mut eval, &self.start, &self.config, self.seed, 0) {
                Ok(w) => {
                    let theta = [w.theta[0], w.theta[1]];
                    let mut x = [0.0; 2];
                    w.metric.apply_sqrt_mass_transpose(&theta, &mut x);
                    self.metric_l = metric_chol_2d(&w.metric);
                    self.eps = w.step_size;
                    self.nominal_steps = w.n_leapfrog.max(2);
                    self.refresh_rate = w.refresh_rate;
                    self.x_cur = x;
                    self.u_cur = draw_unit_circle(rng);
                    self.theta_cur = theta;
                    self.theta_prop = theta;
                    self.q0 = theta;
                    self.lp_cur = w.lp;
                    self.cur_lp = w.lp;
                    self.warm = Some(w);
                    self.stage = Stage::Ready;
                }
                Err(e) => self.error = Some(e.to_string()),
            }
            return false;
        }

        if self.stage != Stage::Integrating {
            self.begin(rng);
            return false;
        }

        let eps_macro = 2.0 * self.eps;
        let drift_edge = LAMBDA_MN2 * eps_macro;
        let drift_mid = MID_MN2 * eps_macro;
        let drift_merge = (2.0 * LAMBDA_MN2) * eps_macro;

        if self.done_kicks < self.total_kicks {
            let drift = if self.done_kicks == 0 {
                drift_edge
            } else if self.done_kicks % 2 == 1 {
                drift_mid
            } else {
                drift_merge
            };
            self.x_prop = [
                self.x_prop[0] + drift * self.u_prop[0],
                self.x_prop[1] + drift * self.u_prop[1],
            ];
            let theta = self.whiten_forward(self.x_prop);
            self.theta_prop = theta;
            if !(theta[0].is_finite() && theta[1].is_finite()) {
                self.finish_invalid(rng, true);
                return true;
            }
            self.traj.extend_from_slice(&theta);

            let (lp, g) = o.lp_grad(theta);
            if !lp.is_finite() || !(g[0].is_finite() && g[1].is_finite()) {
                // Matches `NmxEval::log_density_grad` -> `EvalOutcome::OutsideSupport`:
                // valid zero-density MH rejection rather than a numerical divergence.
                self.finish_invalid(rng, false);
                return true;
            }
            let force_x = self.whiten_force(g);
            let step_lj = isokinetic_kick_2d(&mut self.u_prop, force_x, self.eps);
            if !step_lj.is_finite() {
                self.finish_invalid(rng, true);
                return true;
            }
            self.cur_lp = lp;
            self.log_jac += step_lj;
            self.done_kicks += 1;
            return false;
        }

        // Final trailing drift of the palindromic MN2 trajectory + endpoint density & MH check.
        self.x_prop = [
            self.x_prop[0] + drift_edge * self.u_prop[0],
            self.x_prop[1] + drift_edge * self.u_prop[1],
        ];
        let theta = self.whiten_forward(self.x_prop);
        self.theta_prop = theta;
        if !(theta[0].is_finite() && theta[1].is_finite()) {
            self.finish_invalid(rng, true);
            return true;
        }
        self.traj.extend_from_slice(&theta);

        let lp_prop = o.lp(theta);
        if !lp_prop.is_finite() {
            self.finish_invalid(rng, false);
            return true;
        }
        self.cur_lp = lp_prop;
        self.finish(lp_prop, rng);
        true
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, usize::from(self.warm.is_some()))
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(format!("Stopped: {e}"), Tone::Bad);
        }
        match self.stage {
            Stage::Warmup => Phase::new("Ready for warmup", Tone::Idle),
            Stage::Ready => Phase::new(format!("Metric frozen at ε = {:.3}", self.eps), Tone::Secondary),
            Stage::Integrating if self.done_kicks == 0 => {
                Phase::new(format!("Orbit launch (L = {})", self.total_kicks), Tone::Active)
            }
            Stage::Integrating => Phase::new(
                format!("Microcanonical kick {}/{}", self.done_kicks, self.total_kicks),
                Tone::Active,
            ),
            Stage::Accepted => Phase::new(format!("Accepted, ΔE = {:+.2}", self.last_de), Tone::Good),
            Stage::Rejected if self.last_de.is_finite() => Phase::new(
                format!("Rejected, α = {:.0}%", 100.0 * (-self.last_de).min(0.0).exp()),
                Tone::Bad,
            ),
            Stage::Rejected => Phase::new("Rejected (outside support)", Tone::Bad),
            Stage::Diverged => Phase::new("Diverged", Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "The engine could not continue from this state.");
        }
        match self.stage {
            Stage::Warmup => Narration::new(
                "Ready for warmup",
                "The first step runs MAMS warmup to tune the step size, whitening metric, orbit length, and partial velocity refresh.",
                "Preconditioning aligns the constant-speed sphere with the posterior's scales before production orbits begin.",
            ),
            Stage::Ready => Narration::new(
                "Warmup complete",
                format!(
                    "Froze step size ε = {:.3}, nominal length L = {}, and the whitening metric.",
                    self.eps, self.nominal_steps
                ),
                "Warmup states are discarded so every subsequent microcanonical orbit comes from a fixed, reversible-up-to-flip kernel.",
            )
            .fact("Step size ε", format!("{:.3}", self.eps))
            .fact("Nominal steps L", self.nominal_steps.to_string()),
            Stage::Integrating if self.done_kicks == 0 => Narration::new(
                "Launched microcanonical orbit",
                format!(
                    "Starting at {} with unit speed in whitened coordinates for a {}-kick MN2 orbit.",
                    at(self.q0),
                    self.total_kicks
                ),
                "MAMS carries a persistent unit velocity across accepted orbits and only partially refreshes its direction, suppressing random-walk diffusion.",
            )
            .fact("Step size ε", format!("{:.3}", self.eps))
            .fact("Orbit kicks", self.total_kicks.to_string()),
            Stage::Integrating => {
                let du = -(self.cur_lp - self.lp_cur);
                let de = du - self.log_jac;
                Narration::new(
                    format!("Microcanonical kick {} of {}", self.done_kicks, self.total_kicks),
                    format!(
                        "Drifted at unit speed to {} and bent the velocity along the whitened gradient via an exact spherical kick.",
                        at(self.theta_prop)
                    ),
                    "Unlike HMC, speed stays identically 1 on the metric ellipse; the spherical kick's log-Jacobian compensates the change in potential energy.",
                )
                .fact("Potential ΔU", signed(du))
                .fact("Log-Jacobian", signed(self.log_jac))
                .fact("Microcanonical ΔE", signed(de))
            }
            Stage::Accepted => Narration::new(
                "Accepted microcanonical orbit",
                format!(
                    "Completed the {}-kick MN2 orbit from {} to {} with acceptance probability {}.",
                    self.total_kicks,
                    at(self.q0),
                    at(self.theta_cur),
                    chance(-self.last_de)
                ),
                "The Metropolis check removes MN2 discretization error using ΔE = ΔU − log |det J|. Accepting keeps the outgoing direction before a partial spherical refresh.",
            )
            .fact("Potential ΔU", signed(self.last_du))
            .fact("Log-Jacobian", signed(self.last_log_jac))
            .fact("Energy error ΔE", signed(self.last_de)),
            Stage::Rejected => {
                let what = if self.last_de.is_finite() {
                    format!(
                        "Completed the {}-kick orbit with ΔE = {} (acceptance {}), rejected it, and stayed at {}.",
                        self.total_kicks,
                        signed(self.last_de),
                        chance(-self.last_de),
                        at(self.theta_cur)
                    )
                } else {
                    format!(
                        "The orbit stepped outside the posterior support, was rejected, and stayed at {}.",
                        at(self.theta_cur)
                    )
                };
                let mut n = Narration::new(
                    "Rejected microcanonical orbit",
                    what,
                    "On rejection, MAMS flips the persistent velocity u → −u before the Unif(S¹)-invariant partial spherical refresh; together they preserve exact stationarity of the extended target distribution.",
                );
                if self.last_de.is_finite() {
                    n = n
                        .fact("Potential ΔU", signed(self.last_du))
                        .fact("Log-Jacobian", signed(self.last_log_jac))
                        .fact("Energy error ΔE", signed(self.last_de));
                }
                n
            }
            Stage::Diverged => Narration::new(
                "Microcanonical orbit diverged",
                "The step size exceeded local stability along this orbit; the chain stayed at its starting point, flipped velocity u → −u, and applied the partial spherical refresh.",
                "Sharp local curvature can amplify finite MN2 kicks; lowering the step size or raising target acceptance restores stability.",
            )
            .fact("Step size ε", format!("{:.3}", self.eps))
            .fact("Divergences", self.n_divergent.to_string()),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn halted(&self) -> bool {
        self.error.is_some()
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        if let Some(w) = &self.warm {
            out.push(Metric::new("Step size ε", format!("{:.3}", self.eps)));
            out.push(Metric::new("Nominal kicks L", self.nominal_steps.to_string()));
            let rate = if self.proposed > 0 {
                format!("{:.0}%", 100.0 * self.accepted as f64 / self.proposed as f64)
            } else {
                "–".into()
            };
            out.push(Metric::new("Acceptance", rate));
            out.push(Metric::new("Divergences", self.n_divergent.to_string()));
            if let [a, b] = w.metric.diag_scales()[..] {
                out.push(Metric::new("Adapted scales", format!("{a:.2}, {b:.2}")));
            }
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.warm.is_none() {
            s.marker(Ink::Primary, self.start, 5.0);
            return;
        }
        for (i, g) in self.ghosts.iter().enumerate() {
            let a = 0.18 + 0.12 * i as f64;
            s.dashed(Ink::Ghost, g, 1.2, a);
        }
        let anchor = if self.stage == Stage::Integrating {
            self.q0
        } else {
            self.theta_cur
        };
        // Unit-speed metric ellipse `{ θ : (θ − anchor)ᵀ M (θ − anchor) = 1 }`.
        s.ellipse(Ink::Frame, anchor, self.metric_l, 1.0, 0.45, flag::DASHED);

        match self.stage {
            Stage::Integrating => {
                let tip = self.theta_prop;
                let v = self.whiten_forward(self.u_prop);
                let arrow_end = [tip[0] + 0.45 * v[0], tip[1] + 0.45 * v[1]];
                s.rolling(|s| {
                    s.path(Ink::Primary, &self.traj, 2.0, 0.95);
                    s.dots(Ink::Primary, &self.traj, 1.8, 0.8);
                    s.arrow(Ink::Focus, tip, arrow_end, 1.7, 0.92);
                });
                s.ring(Ink::Secondary, self.q0, 6.0, 0.7);
            }
            Stage::Accepted => {
                s.rolling(|s| s.path(Ink::Accept, &self.traj, 2.0, 0.75));
                s.ring(Ink::Accept, self.theta_cur, 9.0, 0.9);
            }
            Stage::Rejected | Stage::Diverged => {
                s.dashed(Ink::Reject, &self.traj, 1.6, 0.8);
                if self.traj.len() >= 2 {
                    let n = self.traj.len();
                    s.ring(Ink::Reject, [self.traj[n - 2], self.traj[n - 1]], 6.0, 0.9);
                }
            }
            Stage::Ready | Stage::Warmup => {}
        }

        match (self.stage, self.traj.last_chunk::<4>()) {
            (Stage::Integrating | Stage::Accepted, Some(step)) => s.head(Ink::Primary, step, 5.0),
            _ => s.marker(Ink::Primary, self.theta_cur, 5.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{op, Scene};
    use crate::targets::{Target, TargetId};

    #[test]
    fn isokinetic_kick_is_reversible_with_exact_jacobian() {
        let mut rng = Rng::new(11);
        for _ in 0..200 {
            let u0 = draw_unit_circle(&mut rng);
            let force = [2.5 * rng.normal(), 2.5 * rng.normal()];
            let eps = 0.05 + 0.8 * rng.uniform();
            let mut u1 = u0;
            let lj_fwd = isokinetic_kick_2d(&mut u1, force, eps);
            assert!(lj_fwd.is_finite());
            assert!((u1[0].hypot(u1[1]) - 1.0).abs() < 1e-12);
            // Time reversal: flip u1 -> -u1, apply the same kick, flip back -> u0,
            // and the forward + backward log-Jacobians sum to 0.
            let mut u_rev = [-u1[0], -u1[1]];
            let lj_bwd = isokinetic_kick_2d(&mut u_rev, force, eps);
            assert!(((-u_rev[0]) - u0[0]).abs() < 1e-10 && ((-u_rev[1]) - u0[1]).abs() < 1e-10);
            assert!((lj_fwd + lj_bwd).abs() < 1e-10, "lj_fwd={lj_fwd}, lj_bwd={lj_bwd}");
        }
    }

    #[test]
    fn mams_emits_genuine_curved_multi_substep_orbits() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(42);
        let mut mams = Mams::new(&o, [f64::NAN, f64::NAN], &mut rng);

        // Complete warmup.
        assert!(!mams.step(&o, &mut rng));
        assert!(mams.warm.is_some());

        // Integrate several full orbits and verify that emitted trajectories have multiple
        // intermediate substeps and genuine curvature (non-collinear intermediate vertices).
        let mut max_vertices = 0usize;
        let mut max_curvature_ratio = 0.0f64;
        let mut saw_tangent_arrow = false;
        let mut draws = 0;

        for _ in 0..400 {
            let drew = mams.step(&o, &mut rng);
            let mut scene = Scene::new();
            mams.scene(&mut scene);
            let ops = &scene.ops;
            let mut i = 0;
            while i < ops.len() {
                let kind = ops[i] as u32;
                let n = ops[i + 5] as usize;
                let payload = &ops[i + 6..i + 6 + n];
                if kind == op::ARROW {
                    saw_tangent_arrow = true;
                }
                if kind == op::PATH && n >= 8 {
                    let verts = n / 2;
                    max_vertices = max_vertices.max(verts);
                    let p0 = [payload[0], payload[1]];
                    let pn = [payload[n - 2], payload[n - 1]];
                    let chord = (pn[0] - p0[0]).hypot(pn[1] - p0[1]);
                    if chord > 1e-3 {
                        for k in 1..verts - 1 {
                            let pk = [payload[2 * k], payload[2 * k + 1]];
                            let cross = ((pk[0] - p0[0]) * (pn[1] - p0[1]) - (pk[1] - p0[1]) * (pn[0] - p0[0])).abs();
                            let dev = cross / chord;
                            max_curvature_ratio = max_curvature_ratio.max(dev / chord);
                        }
                    }
                }
                i += 6 + n;
            }
            if drew {
                draws += 1;
                if draws >= 10 {
                    break;
                }
            }
        }

        assert!(draws >= 10, "expected >= 10 completed draws, got {draws}");
        assert!(
            max_vertices >= 4,
            "expected multi-substep orbit polylines (>= 4 vertices), got {max_vertices}"
        );
        assert!(
            max_curvature_ratio > 0.02,
            "expected genuinely curved non-collinear orbit segments, max deviation/chord = {max_curvature_ratio:.5}"
        );
        assert!(saw_tangent_arrow, "expected velocity tangent arrow during orbit integration");
    }

    #[test]
    fn outside_support_is_non_divergent_rejection_and_preserves_stationarity_copy() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(7);
        let mut mams = Mams::new(&o, [f64::NAN, f64::NAN], &mut rng);
        assert!(!mams.step(&o, &mut rng)); // warmup
        mams.begin(&mut rng);
        mams.finish_invalid(&mut rng, false);
        assert!(mams.stage == Stage::Rejected);
        assert_eq!(mams.n_divergent, 0);
        let rej = mams.narrate();
        assert!(rej.why.contains("stationarity"), "rejection why: {}", rej.why);
        assert!(!rej.why.contains("detailed balance"), "non-reversible chain must not claim detailed balance: {}", rej.why);

        mams.begin(&mut rng);
        mams.finish_invalid(&mut rng, true);
        assert!(mams.stage == Stage::Diverged);
        assert_eq!(mams.n_divergent, 1);
        let div = mams.narrate();
        assert!(div.what.contains("partial spherical refresh"), "divergence what: {}", div.what);
    }
}
