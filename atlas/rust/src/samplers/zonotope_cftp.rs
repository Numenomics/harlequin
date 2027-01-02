//! Set-Valued Contractive Zonotope CFTP, after harlequin project 78
//! (`projects/78_zonotope_cftp`).
//!
//! Calibrates local mode curvature and pushes a bounding zonotope
//! `Z_t = c_t + G_t [-1, 1]^2 + e_t B_2` together with 4 coupled extremal corners forward
//! from backward horizon `-T` to `0` through the Implicit Midpoint Langevin map:
//!   `y − (h/2) ∇log π(y) = x + (h/2) ∇log π(x) + √(2h) ξ_t`.
//!
//! When the enclosing radius at `t = 0` exceeds `ε_coal`, the sampler doubles the backward
//! horizon `T → 2T` while reusing the stored noise tape `ξ_{-T}, ..., ξ_{-1}` until the
//! local zonotope contracts below `ε_coal` or reaches `MAX_HORIZON`. On strongly log-concave
//! basins it contracts rapidly; on non-log-concave or multimodal posteriors it is a heuristic
//! local backward coupling and reports horizon-capped draws explicitly.

use crate::core::{at, mat, modes, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{itinerary, slider, Frame};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::TAU;

const STAGES: [&str; 2] = ["Calibrate", "CFTP sweep"];
const MAX_HORIZON: usize = 64;
const MAX_GHOSTS: usize = 4;
const SOLVE_ITERS: usize = 12;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Calibrate,
    Sweep,
}

pub struct ZonotopeCftp {
    frame: Frame,
    eps_coal: f64,
    h_scale: f64,
    stage: Stage,
    // Calibrated local geometry in frame coordinates.
    mode: [f64; 2],
    evecs: [[f64; 2]; 2],
    precond_inv: [[f64; 2]; 2],
    j_mode: [[f64; 2]; 2],
    rho_rem: f64,
    nonlin_factor: f64,
    step_size: f64,
    r_init: f64,
    base_horizon: usize,
    // Active CFTP backward-doubling state.
    horizon: usize,
    /// `noise_tape[idx]` is `ξ_{-(idx+1)}` so doubling `T → 2T` reuses `0..T` identically.
    noise_tape: Vec<[f64; 2]>,
    step_idx: usize, // 0..horizon (step_idx = 0 starts at time -horizon)
    center: [f64; 2],
    gmat: [[f64; 2]; 2],
    rem: f64,
    /// 4 coupled extremal corners of `Z_{-T}` pushed through the exact same noise tape.
    corners: [[f64; 2]; 4],
    corner_prev: [[f64; 2]; 4],
    ghost_polys: Vec<Vec<f64>>,
    last_radius: f64,
    last_horizon: usize,
    last_coalesced: bool,
    coalesced_count: u64,
    total_draws: u64,
    doubled_last: bool,
    draws: Draws,
}

impl ZonotopeCftp {
    /// `params[0]`: coalescence radius `ε`; `params[1]`: step-size multiplier.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let init_u = frame.to_u(o.target.init_point());
        Self {
            frame,
            eps_coal: slider(params[0], 0.12, 0.03, 0.4),
            h_scale: slider(params[1], 1.0, 0.3, 2.0),
            stage: Stage::Calibrate,
            mode: init_u,
            evecs: [[1.0, 0.0], [0.0, 1.0]],
            precond_inv: [[1.0, 0.0], [0.0, 1.0]],
            j_mode: [[0.5, 0.0], [0.0, 0.5]],
            rho_rem: 0.7,
            nonlin_factor: 0.02,
            step_size: 0.25,
            r_init: 3.6,
            base_horizon: 6,
            horizon: 6,
            noise_tape: Vec::new(),
            step_idx: 0,
            center: init_u,
            gmat: [[3.6, 0.0], [0.0, 3.6]],
            rem: 0.0,
            corners: [init_u; 4],
            corner_prev: [init_u; 4],
            ghost_polys: Vec::new(),
            last_radius: 3.6,
            last_horizon: 6,
            last_coalesced: false,
            coalesced_count: 0,
            total_draws: 0,
            doubled_last: false,
            draws: Draws::new(DrawKind::Markov),
        }
    }

    fn grad_u(&self, o: &Oracle, u: [f64; 2]) -> [f64; 2] {
        let x = self.frame.to_x(u);
        let gx = o.grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        let g = [gx[0] * (x1[0] - x[0]), gx[1] * (x1[1] - x[1])];
        if g[0].is_finite() && g[1].is_finite() { g } else { [0.0, 0.0] }
    }

    fn neg_hessian_u(&self, o: &Oracle, u: [f64; 2]) -> [[f64; 2]; 2] {
        let e = 1e-3;
        let gp0 = self.grad_u(o, [u[0] + e, u[1]]);
        let gm0 = self.grad_u(o, [u[0] - e, u[1]]);
        let gp1 = self.grad_u(o, [u[0], u[1] + e]);
        let gm1 = self.grad_u(o, [u[0], u[1] - e]);
        let off = -0.5 * ((gp1[0] - gm1[0]) / (2.0 * e) + (gp0[1] - gm0[1]) / (2.0 * e));
        [[-(gp0[0] - gm0[0]) / (2.0 * e), off], [off, -(gp1[1] - gm1[1]) / (2.0 * e)]]
    }

    fn calibrate(&mut self, o: &Oracle) {
        let (mode_x, _) = modes::ascend(o, o.target.init_point(), 20);
        let mode_u = self.frame.to_u(mode_x);
        let neg_h = self.neg_hessian_u(o, mode_u);
        let (evals, evecs) = mat::eig_sym(neg_h);
        let m_curv = evals[0].max(0.08);
        let l_curv = evals[1].max(m_curv);
        let reg_h = recon_sym([m_curv, l_curv], evecs);

        // Probe nonlinearity along the two principal axes.
        let mut lip = 0.0f64;
        for col in 0..2 {
            let dir = [evecs[0][col], evecs[1][col]];
            let delta = (1.0 / evals[col].max(0.1).sqrt()).clamp(0.2, 1.5);
            for sign in [-1.0, 1.0] {
                let pt = [mode_u[0] + sign * delta * dir[0], mode_u[1] + sign * delta * dir[1]];
                let nh = self.neg_hessian_u(o, pt);
                let diff = [
                    [nh[0][0] - neg_h[0][0], nh[0][1] - neg_h[0][1]],
                    [nh[1][0] - neg_h[1][0], nh[1][1] - neg_h[1][1]],
                ];
                let fro = (diff[0][0].powi(2) + 2.0 * diff[0][1].powi(2) + diff[1][1].powi(2)).sqrt();
                lip = lip.max(fro / delta);
            }
        }
        let is_near_gauss = lip < 1e-2;
        let h_opt = 2.0 / (m_curv * l_curv).sqrt();
        let h_base = if is_near_gauss {
            h_opt.clamp(0.08, 2.5)
        } else {
            h_opt.min(0.65 / l_curv.sqrt()).clamp(0.06, 0.55)
        };
        let h = (h_base * self.h_scale).clamp(0.04, 2.5);
        let half = 0.5 * h;

        let eye_plus = [[1.0 + half * reg_h[0][0], half * reg_h[0][1]], [half * reg_h[1][0], 1.0 + half * reg_h[1][1]]];
        let eye_minus = [[1.0 - half * reg_h[0][0], -half * reg_h[0][1]], [-half * reg_h[1][0], 1.0 - half * reg_h[1][1]]];
        let precond_inv = mat::inv(eye_plus).unwrap_or([[1.0, 0.0], [0.0, 1.0]]);
        let j_mode = mat_mul(precond_inv, eye_minus);
        let rho_mode = ((1.0 - half * m_curv) / (1.0 + half * m_curv))
            .abs()
            .max(((1.0 - half * l_curv) / (1.0 + half * l_curv)).abs());
        let rho_rem = if is_near_gauss { rho_mode } else { rho_mode.max(0.75).min(0.96) };
        let nonlin = if is_near_gauss {
            0.0
        } else {
            (0.08 * (1.0 - rho_rem)).min(half * lip / (1.0 + half * m_curv))
        };

        self.mode = mode_u;
        self.evecs = evecs;
        self.precond_inv = precond_inv;
        self.j_mode = j_mode;
        self.rho_rem = rho_rem;
        self.nonlin_factor = nonlin;
        self.step_size = h;
        self.r_init = 3.4;

        // Predict initial horizon where linearized zonotope drops below eps_coal.
        let mut g = scale_mat(evecs, self.r_init);
        let mut rem = 0.0;
        let mut pred = 4usize;
        for step in 1..=MAX_HORIZON {
            let r_prev = zonotope_radius(g, rem);
            g = mat_mul(j_mode, g);
            rem = rho_rem * rem + nonlin * r_prev;
            pred = step;
            if zonotope_radius(g, rem) <= self.eps_coal {
                break;
            }
        }
        self.base_horizon = pred.clamp(4, MAX_HORIZON);
        self.stage = Stage::Sweep;
    }

    /// Solve implicit midpoint Langevin `y - (h/2) g(y) = x + (h/2) g(x) + sqrt(2h) xi`.
    fn implicit_midpoint(&self, o: &Oracle, x: [f64; 2], xi: [f64; 2]) -> [f64; 2] {
        let h: f64 = self.step_size;
        let half = 0.5 * h;
        let s2h = (2.0 * h).sqrt();
        let gx = self.grad_u(o, x);
        let rhs = [x[0] + half * gx[0] + s2h * xi[0], x[1] + half * gx[1] + s2h * xi[1]];

        let mut y = x;
        let mut r = [y[0] - rhs[0] - half * gx[0], y[1] - rhs[1] - half * gx[1]];
        let mut damp = 1.0;

        for _ in 0..SOLVE_ITERS {
            let rn = r[0].hypot(r[1]);
            if rn < 1e-7 {
                break;
            }
            let mut dir = [
                self.precond_inv[0][0] * r[0] + self.precond_inv[0][1] * r[1],
                self.precond_inv[1][0] * r[0] + self.precond_inv[1][1] * r[1],
            ];
            let dn = dir[0].hypot(dir[1]);
            if dn > 3.5 {
                dir[0] *= 3.5 / dn;
                dir[1] *= 3.5 / dn;
            }
            let yn = [y[0] - damp * dir[0], y[1] - damp * dir[1]];
            let gn = self.grad_u(o, yn);
            let r_next = [yn[0] - rhs[0] - half * gn[0], yn[1] - rhs[1] - half * gn[1]];
            let rnn = r_next[0].hypot(r_next[1]);
            if rnn.is_finite() && rnn <= rn + 1e-10 {
                y = yn;
                r = r_next;
                damp = (1.25 * damp).min(1.0);
            } else {
                damp *= 0.4;
                if damp < 1e-3 {
                    break;
                }
            }
        }
        if y[0].is_finite() && y[1].is_finite() { y } else { x }
    }

    fn reset_zonotope_at_horizon(&mut self, rng: &mut Rng, fresh_tape: bool) {
        if fresh_tape {
            self.horizon = self.base_horizon;
            self.noise_tape.clear();
            for _ in 0..self.horizon {
                self.noise_tape.push([rng.normal(), rng.normal()]);
            }
            self.doubled_last = false;
        } else {
            let new_t = (2 * self.horizon).min(MAX_HORIZON);
            while self.noise_tape.len() < new_t {
                self.noise_tape.push([rng.normal(), rng.normal()]);
            }
            self.horizon = new_t;
            self.doubled_last = true;
        }
        self.step_idx = 0;
        self.center = self.mode;
        self.gmat = scale_mat(self.evecs, self.r_init);
        self.rem = 0.0;
        let signs = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        for (k, [s0, s1]) in signs.into_iter().enumerate() {
            self.corners[k] = [
                self.mode[0] + self.gmat[0][0] * s0 + self.gmat[0][1] * s1,
                self.mode[1] + self.gmat[1][0] * s0 + self.gmat[1][1] * s1,
            ];
        }
        self.corner_prev = self.corners;
        self.ghost_polys.clear();
    }

    fn current_polygon_world(&self) -> Vec<f64> {
        // Combine the 4 coupled extremal corners with the zonotope remainder halo into a smooth polygon.
        let mut pts = Vec::with_capacity(8);
        for &c in &self.corners {
            let d = [c[0] - self.center[0], c[1] - self.center[1]];
            let dn = d[0].hypot(d[1]);
            let pad = if dn > 1e-9 { self.rem / dn } else { 0.0 };
            let p = [c[0] + pad * d[0], c[1] + pad * d[1]];
            pts.extend_from_slice(&self.frame.to_x(p));
        }
        pts
    }

    fn empirical_radius(&self) -> f64 {
        self.corners
            .iter()
            .map(|c| (c[0] - self.center[0]).hypot(c[1] - self.center[1]))
            .fold(0.0, f64::max)
    }

    fn step_sweep(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.noise_tape.is_empty() {
            self.reset_zonotope_at_horizon(rng, true);
        }
        // Snapshot current polygon as a fading ghost footprint before contracting.
        if self.ghost_polys.len() >= MAX_GHOSTS {
            self.ghost_polys.remove(0);
        }
        self.ghost_polys.push(self.current_polygon_world());

        // Replay backward noise tape from index (horizon - 1) down to 0.
        let tape_idx = self.horizon - 1 - self.step_idx;
        let xi = self.noise_tape[tape_idx];

        self.corner_prev = self.corners;
        self.center = self.implicit_midpoint(o, self.center, xi);
        for k in 0..4 {
            self.corners[k] = self.implicit_midpoint(o, self.corners[k], xi);
        }
        let r_prev = zonotope_radius(self.gmat, self.rem);
        self.gmat = mat_mul(self.j_mode, self.gmat);
        self.rem = self.rho_rem * self.rem + self.nonlin_factor * r_prev;
        self.step_idx += 1;

        let r_lin = zonotope_radius(self.gmat, self.rem);
        let r_emp = self.empirical_radius();
        self.last_radius = r_lin.max(r_emp);

        if self.step_idx < self.horizon {
            return false;
        }
        // Reached t = 0: check coalescence criterion or horizon cap.
        if self.last_radius <= self.eps_coal || self.horizon >= MAX_HORIZON {
            self.last_coalesced = self.last_radius <= self.eps_coal;
            if self.last_coalesced {
                self.coalesced_count += 1;
            }
            self.total_draws += 1;
            self.last_horizon = self.horizon;
            self.draws.push(self.frame.to_x(self.center), 1.0);
            self.noise_tape.clear();
            true
        } else {
            // Double backward horizon -T -> -2T reusing stored noise_tape[0..T].
            self.reset_zonotope_at_horizon(rng, false);
            false
        }
    }
}

fn mat_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

fn scale_mat(a: [[f64; 2]; 2], s: f64) -> [[f64; 2]; 2] {
    [[a[0][0] * s, a[0][1] * s], [a[1][0] * s, a[1][1] * s]]
}

fn recon_sym(evals: [f64; 2], evecs: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut a = [[0.0; 2]; 2];
    for k in 0..2 {
        let vk = [evecs[0][k], evecs[1][k]];
        for i in 0..2 {
            for j in 0..2 {
                a[i][j] += evals[k] * vk[i] * vk[j];
            }
        }
    }
    a
}

fn zonotope_radius(gmat: [[f64; 2]; 2], rem: f64) -> f64 {
    let r0 = gmat[0][0].abs() + gmat[0][1].abs();
    let r1 = gmat[1][0].abs() + gmat[1][1].abs();
    r0.hypot(r1) + rem
}

impl Sampler for ZonotopeCftp {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Calibrate => {
                self.calibrate(o);
                false
            }
            Stage::Sweep => self.step_sweep(o, rng),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, usize::from(self.stage == Stage::Sweep))
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Calibrate => Phase::new("Calibrating curvature", Tone::Active),
            Stage::Sweep => {
                if self.noise_tape.is_empty() && self.total_draws > 0 {
                    if self.last_coalesced {
                        Phase::new(format!("Coalesced (T = {}, r = {:.3})", self.last_horizon, self.last_radius), Tone::Good)
                    } else {
                        Phase::new(format!("Horizon cap (uncoalesced, r = {:.2})", self.last_radius), Tone::Warning)
                    }
                } else {
                    let t_now = self.horizon as isize - self.step_idx as isize;
                    Phase::new(format!("CFTP t = −{t_now} → 0 (r = {:.2})", self.last_radius), Tone::Active)
                }
            }
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Calibrate => Narration::new(
                "Ready to calibrate local curvature",
                "Newton ascent locates a mode and finite-difference Hessian to choose the implicit-midpoint contraction step h.",
                "Implicit midpoint Langevin is contractive on strongly log-concave basins and exact for Gaussians at any h > 0.",
            ),
            Stage::Sweep => {
                let t_now = self.horizon as isize - self.step_idx as isize;
                let what = if self.noise_tape.is_empty() && self.total_draws > 0 {
                    if self.last_coalesced {
                        format!(
                            "Linearized zonotope reached t = 0 from −{} with radius {:.3} ≤ ε = {:.2}; emitted {}.",
                            self.last_horizon, self.last_radius, self.eps_coal, at(self.frame.to_x(self.center))
                        )
                    } else {
                        format!(
                            "Hit horizon cap T = {} without coalescing (radius {:.2} > ε = {:.2}); emitted uncoalesced center {}.",
                            self.last_horizon, self.last_radius, self.eps_coal, at(self.frame.to_x(self.center))
                        )
                    }
                } else if self.doubled_last && self.step_idx == 0 {
                    format!("Radius exceeded ε = {:.2} at t = 0; doubled backward horizon to −{} while reusing the stored past noise tape.", self.eps_coal, self.horizon)
                } else {
                    format!("Stepped local zonotope and 4 coupled vertices to t = −{t_now} (enclosing radius {:.3}).", self.last_radius)
                };
                Narration::new(
                    "Local linearized-zonotope backward coupling",
                    what,
                    "Pushing a local bounding zonotope forward from −T to 0 with shared noise contracts strongly log-concave basins rapidly; non-log-concave targets may hit the horizon cap.",
                )
                .fact("Horizon T", format!("{}", self.horizon))
                .fact("Radius r", format!("{:.3}", self.last_radius))
                .fact("Step h", format!("{:.2}", self.step_size))
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Horizon T", format!("{}", self.last_horizon)));
        out.push(Metric::new("Radius r", format!("{:.3}", self.last_radius)));
        let coal_pct = if self.total_draws > 0 {
            100.0 * self.coalesced_count as f64 / self.total_draws as f64
        } else {
            0.0
        };
        out.push(Metric::new("Coalesced", format!("{coal_pct:.0}%")));
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Calibrate {
            // Show initial enclosing bounding box before calibration completes.
            let mut box_xy = Vec::with_capacity(8);
            for [sx, sy] in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
                let p = self.frame.to_x([self.mode[0] + self.r_init * sx, self.mode[1] + self.r_init * sy]);
                box_xy.extend_from_slice(&p);
            }
            s.path_flags(Ink::Frame, &box_xy, 1.5, 0.7, flag::CLOSED | flag::DASHED);
            s.marker(Ink::Primary, self.frame.to_x(self.mode), 4.5);
            return;
        }

        // Fading ghost zonotope footprints from previous time steps.
        for (i, poly) in self.ghost_polys.iter().enumerate() {
            let a = 0.14 + 0.11 * i as f64;
            s.path_flags(Ink::Ghost, poly, 1.1, a, flag::CLOSED | flag::DASHED);
        }

        // Coupled boundary vertex contraction chords (batched SEGS).
        let mut chords = Vec::with_capacity(16);
        for k in 0..4 {
            let a = self.frame.to_x(self.corner_prev[k]);
            let b = self.frame.to_x(self.corners[k]);
            chords.extend_from_slice(&[a[0], a[1], b[0], b[1]]);
        }
        s.segments(Ink::Secondary, &chords, 1.3, 0.65);

        // Current bounding zonotope polygon (closed hull).
        let poly = self.current_polygon_world();
        let coalesced = self.last_radius <= self.eps_coal;
        let poly_ink = if coalesced { Ink::Accept } else { Ink::Primary };
        s.path_flags(poly_ink, &poly, 2.2, 0.92, flag::CLOSED);

        // Linearized enclosing ellipse/circle for the remainder bound.
        if self.last_radius > 0.02 {
            let mut ring_xy = Vec::with_capacity(48);
            for k in 0..24 {
                let (sn, cs) = (TAU * k as f64 / 24.0).sin_cos();
                let u = [
                    self.center[0] + self.last_radius * cs,
                    self.center[1] + self.last_radius * sn,
                ];
                ring_xy.extend_from_slice(&self.frame.to_x(u));
            }
            s.path_flags(Ink::Focus, &ring_xy, 1.2, 0.55, flag::CLOSED | flag::DASHED);
        }

        let ctr = self.frame.to_x(self.center);
        s.dots(Ink::Focus, &poly, 3.0, 0.9);
        if coalesced {
            s.ring(Ink::Accept, ctr, 9.0, 0.95);
        }
        s.marker(Ink::Primary, ctr, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn zonotope_cftp_coalesces_exponentially_on_strongly_log_concave_target() {
        let o = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut rng = Rng::new(11);
        let mut s = ZonotopeCftp::new(&o, [0.10, 1.0]);
        while s.draws().len() < 12 {
            s.step(&o, &mut rng);
        }
        assert_eq!(s.draws().kind, DrawKind::Markov);
        assert_eq!(s.coalesced_count, 12, "must coalesce on strongly log-concave Gaussian");
        assert!(s.last_coalesced);
        assert!(s.last_radius <= 0.10, "last_radius = {}", s.last_radius);
        assert!(s.phase().label.starts_with("Coalesced"), "phase: {}", s.phase().label);

        // Verify uncoalesced horizon-capped draw is never mislabeled as Coalesced.
        s.last_coalesced = false;
        s.last_radius = 1.5;
        assert!(s.phase().label.starts_with("Horizon cap (uncoalesced"), "phase: {}", s.phase().label);

        let o2 = Oracle::new(Target::new(TargetId::Logistic, 1));
        let mut rng2 = Rng::new(13);
        let mut s2 = ZonotopeCftp::new(&o2, [0.10, 1.0]);
        while s2.draws().len() < 12 {
            s2.step(&o2, &mut rng2);
        }
        assert!(s2.coalesced_count >= 10, "expected rapid coalescence on Logistic, got {}/12", s2.coalesced_count);
    }
}
