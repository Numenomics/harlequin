//! Lorentz–Magnetic Symplectic HMC, after harlequin project 169
//! (`projects/169_lorentz_magnetic_hmc`).
//!
//! Adds an antisymmetric Lorentz magnetic field `G = -G^T` to Hamiltonian dynamics:
//!   `dq/dt = p`, `dp/dt = ∇log π(q) + σ G p`, where `σ ∈ {-1, +1}` is drawn uniformly
//! before each trajectory. Because `p^T G p = 0`, the Lorentz force does zero work, so
//! the canonical Hamiltonian `H(q, p) = -log π(q) + ½‖p‖²` and phase-space volume
//! (`tr(G) = 0`) are preserved identically.
//!
//! Discretization uses the exact 2nd-order volume-preserving symmetric Givens splitting:
//!   `Ψ_ε^{(σG)} = Φ_K(ε/2) ∘ Φ_D(ε/2) ∘ Φ_M(ε; σG) ∘ Φ_D(ε/2) ∘ Φ_K(ε/2)`
//! which satisfies exact generalized reversibility under `F(q, p, σ) = (q, -p, -σ)`.

use crate::core::{at, chance, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{slider, Frame};
use crate::scene::{flag, Ink, Scene};

const N_STEPS: usize = 14;
const MAX_GHOSTS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ready,
    Integrating,
    Accepted,
    Rejected,
    OutsideSupport,
}

pub struct LorentzMagneticHmc {
    frame: Frame,
    omega: f64,
    eps: f64,
    q: [f64; 2],
    lp: f64,
    g: [f64; 2],
    initialized: bool,
    draws: Draws,
    stage: Stage,
    q0: [f64; 2],
    h0: f64,
    sigma: f64,
    cur_q: [f64; 2],
    cur_p: [f64; 2],
    cur_lp: f64,
    cur_g: [f64; 2],
    done_steps: usize,
    energy: Vec<f64>,
    traj: Vec<f64>,
    ghosts: Vec<Vec<f64>>,
    last_dh: f64,
    accepted: u64,
    proposed: u64,
}

impl LorentzMagneticHmc {
    /// `params[0]`: magnetic field strength ω; `params[1]`: step size ε (in frame units).
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let q = frame.to_u(o.target.init_point());
        Self {
            frame,
            omega: slider(params[0], 1.2, 0.0, 3.0),
            eps: slider(params[1], 0.14, 0.03, 0.4),
            q,
            lp: 0.0,
            g: [0.0; 2],
            initialized: false,
            draws: Draws::new(DrawKind::Markov),
            stage: Stage::Ready,
            q0: q,
            h0: 0.0,
            sigma: 1.0,
            cur_q: q,
            cur_p: [0.0; 2],
            cur_lp: 0.0,
            cur_g: [0.0; 2],
            done_steps: 0,
            energy: Vec::new(),
            traj: Vec::new(),
            ghosts: Vec::new(),
            last_dh: 0.0,
            accepted: 0,
            proposed: 0,
        }
    }

    fn eval_u(&self, o: &Oracle, u: [f64; 2]) -> (f64, [f64; 2]) {
        let x = self.frame.to_x(u);
        let (lp, gx) = o.lp_grad(x);
        // Scale gradient by frame Jacobian dx/du (constant diagonal).
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        let sx = x1[0] - x[0];
        let sy = x1[1] - x[1];
        (lp, [gx[0] * sx, gx[1] * sy])
    }

    /// Exact 2x2 Givens rotation `exp(dt * sigma * G) p` where `G = [[0, -ω], [ω, 0]]`.
    fn rotate_p(p: [f64; 2], dt: f64, sigma: f64, omega: f64) -> [f64; 2] {
        let theta = dt * sigma * omega;
        let (s, c) = theta.sin_cos();
        [c * p[0] - s * p[1], s * p[0] + c * p[1]]
    }

    /// Lorentz force `sigma * G p` (always orthogonal to `p`).
    fn lorentz_force(p: [f64; 2], sigma: f64, omega: f64) -> [f64; 2] {
        let sw = sigma * omega;
        [-sw * p[1], sw * p[0]]
    }

    fn begin(&mut self, o: &Oracle, rng: &mut Rng) {
        if !self.initialized {
            let (lp, g) = self.eval_u(o, self.q);
            self.lp = lp;
            self.g = g;
            self.initialized = true;
        }
        let p = [rng.normal(), rng.normal()];
        self.sigma = if rng.uniform() < 0.5 { 1.0 } else { -1.0 };
        self.q0 = self.q;
        let k0 = 0.5 * (p[0] * p[0] + p[1] * p[1]);
        self.h0 = -self.lp + k0;
        self.cur_q = self.q;
        self.cur_p = p;
        self.cur_lp = self.lp;
        self.cur_g = self.g;
        self.done_steps = 0;
        self.energy = vec![-self.lp, k0];
        self.traj.clear();
        self.traj.extend_from_slice(&self.frame.to_x(self.q));
        self.stage = Stage::Integrating;
    }

    fn finish(&mut self, rng: &mut Rng, valid: bool) {
        let k1 = 0.5 * (self.cur_p[0] * self.cur_p[0] + self.cur_p[1] * self.cur_p[1]);
        let dh = if valid && self.cur_lp.is_finite() && k1.is_finite() {
            -self.cur_lp + k1 - self.h0
        } else {
            f64::INFINITY
        };
        self.last_dh = dh;
        self.proposed += 1;
        if dh.is_finite() && (dh <= 0.0 || rng.uniform().ln() < -dh) {
            self.q = self.cur_q;
            self.lp = self.cur_lp;
            self.g = self.cur_g;
            self.accepted += 1;
            self.stage = Stage::Accepted;
        } else {
            if self.ghosts.len() == MAX_GHOSTS {
                self.ghosts.remove(0);
            }
            self.ghosts.push(self.traj.clone());
            self.stage = if valid { Stage::Rejected } else { Stage::OutsideSupport };
        }
        self.draws.push(self.frame.to_x(self.q), 1.0);
    }

    /// Single symmetric magnetic leapfrog step: `K(ε/2) ∘ D(ε/2) ∘ M(ε; σG) ∘ D(ε/2) ∘ K(ε/2)`.
    fn magnetic_step(&self, o: &Oracle, q: [f64; 2], p: [f64; 2], g: [f64; 2], eps: f64, sigma: f64) -> Option<([f64; 2], [f64; 2], f64, [f64; 2])> {
        if !(g[0].is_finite() && g[1].is_finite()) {
            return None;
        }
        let half = 0.5 * eps;
        let p_half = [p[0] + half * g[0], p[1] + half * g[1]];
        let q_mid = [q[0] + half * p_half[0], q[1] + half * p_half[1]];
        let p_rot = Self::rotate_p(p_half, eps, sigma, self.omega);
        let q_next = [q_mid[0] + half * p_rot[0], q_mid[1] + half * p_rot[1]];
        if !(q_next[0].is_finite() && q_next[1].is_finite() && p_rot[0].is_finite() && p_rot[1].is_finite()) {
            return None;
        }
        let (lp_next, g_next) = self.eval_u(o, q_next);
        if !(lp_next.is_finite() && g_next[0].is_finite() && g_next[1].is_finite()) {
            return None;
        }
        let p_next = [p_rot[0] + half * g_next[0], p_rot[1] + half * g_next[1]];
        if !(p_next[0].is_finite() && p_next[1].is_finite()) {
            return None;
        }
        Some((q_next, p_next, lp_next, g_next))
    }
}

impl Sampler for LorentzMagneticHmc {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.stage != Stage::Integrating {
            self.begin(o, rng);
            return false;
        }
        self.done_steps += 1;
        match self.magnetic_step(o, self.cur_q, self.cur_p, self.cur_g, self.eps, self.sigma) {
            Some((qn, pn, lpn, gn)) => {
                self.cur_q = qn;
                self.cur_p = pn;
                self.cur_lp = lpn;
                self.cur_g = gn;
                self.traj.extend_from_slice(&self.frame.to_x(qn));
                self.energy.extend_from_slice(&[-lpn, 0.5 * (pn[0] * pn[0] + pn[1] * pn[1])]);
                if self.done_steps >= N_STEPS {
                    self.finish(rng, true);
                    return true;
                }
                false
            }
            None => {
                self.finish(rng, false);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        let dir = if self.sigma > 0.0 { "CCW" } else { "CW" };
        match self.stage {
            Stage::Ready => Phase::new("Ready", Tone::Idle),
            Stage::Integrating => Phase::new(format!("Gyro {}/{} ({dir})", self.done_steps, N_STEPS), Tone::Active),
            Stage::Accepted => Phase::new(format!("Accepted, ΔH = {:+.2}", self.last_dh), Tone::Good),
            Stage::Rejected => Phase::new(
                format!("Rejected, α = {:.0}%", 100.0 * (-self.last_dh).min(0.0).exp()),
                Tone::Bad,
            ),
            Stage::OutsideSupport => Phase::new("Outside support (rejected)", Tone::Warning),
        }
    }

    fn narrate(&self) -> Narration {
        let k = 0.5 * (self.cur_p[0] * self.cur_p[0] + self.cur_p[1] * self.cur_p[1]);
        let u = -self.cur_lp;
        let polarity = if self.sigma > 0.0 { "+1 (counterclockwise)" } else { "−1 (clockwise)" };
        let said = match self.stage {
            Stage::Ready => {
                return Narration::new(
                    "Ready to start a magnetic orbit",
                    format!("The chain sits at {}.", at(self.frame.to_x(self.q))),
                    "Each transition draws Gaussian momentum p and a random magnetic polarity σ ∈ {−1, +1}, then integrates magnetic Hamiltonian flow with zero-work Lorentz force σ G p.",
                );
            }
            Stage::Integrating if self.done_steps == 0 => Narration::new(
                "Sampled momentum and magnetic polarity",
                format!("Drew momentum p = {} with field polarity σ = {polarity}.", at(self.cur_p)),
                "Flipping σ uniformly preserves generalized reversibility (q, p, σ) ↦ (q, −p, −σ), while pᵀGp = 0 keeps total energy H = U + ½‖p‖² conserved.",
            ),
            Stage::Integrating => Narration::new(
                format!("Magnetic leapfrog step {} of {}", self.done_steps, N_STEPS),
                format!(
                    "Rotated momentum through {:.1}° under σ = {polarity} while curving across the potential.",
                    (self.eps * self.omega).to_degrees()
                ),
                "Each symmetric step sandwiches an exact 2×2 Givens rotation between half drifts and half gradient kicks, conserving phase-space volume exactly (det J = 1).",
            ),
            Stage::Accepted | Stage::Rejected => {
                let ok = self.stage == Stage::Accepted;
                Narration::new(
                    if ok { "Accepted gyro-orbit endpoint" } else { "Rejected gyro-orbit endpoint" },
                    format!(
                        "Energy drifted by ΔH = {}, giving acceptance probability {}. {}",
                        signed(self.last_dh),
                        chance(-self.last_dh),
                        if ok { "The endpoint becomes the new state." } else { "The chain stays at its starting point." }
                    ),
                    "Metropolis correction on H(q, p) eliminates discretization bias and guarantees exact stationary invariance.",
                )
            }
            Stage::OutsideSupport => {
                return Narration::new(
                    "Step left numerical support",
                    "The magnetic orbit reached a non-finite density or gradient and was rejected cleanly; the starting state is recorded again.",
                    "Reducing step size ε keeps the splitting stable along steep walls.",
                );
            }
        };
        said.fact("Polarity σ", if self.sigma > 0.0 { "+1 (CCW)" } else { "−1 (CW)" })
            .fact("Field ω", format!("{:.2}", self.omega))
            .fact("Energy drift ΔH", signed(u + k - self.h0))
            .chart(Chart::Energy { start: self.h0, steps: self.energy.clone() })
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let rate = if self.proposed > 0 { self.accepted as f64 / self.proposed as f64 } else { 0.0 };
        out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * rate)));
        out.push(Metric::new("Field ω", format!("{:.2}", self.omega)));
        out.push(Metric::new("Step ε × L", format!("{:.2} × {}", self.eps, N_STEPS)));
    }

    fn scene(&self, s: &mut Scene) {
        for (i, g) in self.ghosts.iter().enumerate() {
            s.dashed(Ink::Ghost, g, 1.1, 0.16 + 0.1 * i as f64);
        }
        if self.stage == Stage::Integrating && self.h0.is_finite() {
            s.level(Ink::Focus, -self.h0, 1.3, 0.6, flag::DASHED);
        }
        let eddy_ink = if self.sigma > 0.0 { Ink::Primary } else { Ink::Secondary };
        match self.stage {
            Stage::Integrating => {
                let tip_u = self.cur_q;
                let tip = self.frame.to_x(tip_u);
                let p_tip = self.frame.to_x([tip_u[0] + 0.32 * self.cur_p[0], tip_u[1] + 0.32 * self.cur_p[1]]);
                let f = Self::lorentz_force(self.cur_p, self.sigma, self.omega);
                let f_scale = 0.28 / (1.0 + 0.4 * self.omega);
                let f_tip = self.frame.to_x([tip_u[0] + f_scale * f[0], tip_u[1] + f_scale * f[1]]);
                s.rolling(|s| {
                    s.path(eddy_ink, &self.traj, 2.1, 0.95);
                    s.dots(eddy_ink, &self.traj, 1.7, 0.75);
                    s.arrow(Ink::Focus, tip, p_tip, 1.6, 0.9);
                    if self.omega > 1e-6 {
                        s.arrow(Ink::Secondary, tip, f_tip, 1.5, 0.85);
                    }
                });
                s.ring(Ink::Frame, self.frame.to_x(self.q0), 6.0, 0.7);
            }
            Stage::Accepted => {
                s.rolling(|s| s.path(Ink::Accept, &self.traj, 2.0, 0.75));
                s.ring(Ink::Accept, self.frame.to_x(self.q), 9.0, 0.9);
            }
            Stage::Rejected | Stage::OutsideSupport => {
                s.dashed(Ink::Reject, &self.traj, 1.5, 0.75);
                if self.traj.len() >= 2 {
                    let n = self.traj.len();
                    s.ring(Ink::Reject, [self.traj[n - 2], self.traj[n - 1]], 6.0, 0.85);
                }
            }
            Stage::Ready => {}
        }
        match (self.stage, self.traj.last_chunk::<4>()) {
            (Stage::Integrating | Stage::Accepted, Some(step)) => s.head(eddy_ink, step, 5.0),
            _ => s.marker(eddy_ink, self.frame.to_x(self.q), 5.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn magnetic_leapfrog_is_generalized_reversible_and_volume_preserving() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let s = LorentzMagneticHmc::new(&o, [1.5, 0.14]);
        let q0 = [0.4, -0.3];
        let p0 = [0.7, -1.1];
        let (_, g0) = s.eval_u(&o, q0);

        // Forward L steps with sigma = +1
        let (mut q, mut p, mut g) = (q0, p0, g0);
        for _ in 0..8 {
            let (qn, pn, _, gn) = s.magnetic_step(&o, q, p, g, s.eps, 1.0).unwrap();
            (q, p, g) = (qn, pn, gn);
        }
        // Apply generalized involution F(q, p, sigma) = (q, -p, -sigma) and run L steps
        p = [-p[0], -p[1]];
        for _ in 0..8 {
            let (qn, pn, _, gn) = s.magnetic_step(&o, q, p, g, s.eps, -1.0).unwrap();
            (q, p, g) = (qn, pn, gn);
        }
        p = [-p[0], -p[1]];
        assert!((q[0] - q0[0]).abs() < 1e-11 && (q[1] - q0[1]).abs() < 1e-11, "q rev err: {q:?} vs {q0:?}");
        assert!((p[0] - p0[0]).abs() < 1e-11 && (p[1] - p0[1]).abs() < 1e-11, "p rev err: {p:?} vs {p0:?}");

        // Check zero-work Lorentz force p^T G p == 0 and norm preservation of rotate_p
        let f = LorentzMagneticHmc::lorentz_force(p0, 1.0, s.omega);
        assert!((p0[0] * f[0] + p0[1] * f[1]).abs() < 1e-14);
        let pr = LorentzMagneticHmc::rotate_p(p0, 0.37, 1.0, s.omega);
        assert!(((pr[0] * pr[0] + pr[1] * pr[1]) - (p0[0] * p0[0] + p0[1] * p0[1])).abs() < 1e-14);

        // Finite-difference phase-space Jacobian determinant must equal 1
        let h = 1e-6;
        let step_map = |z: [f64; 4]| -> [f64; 4] {
            let (_, gz) = s.eval_u(&o, [z[0], z[1]]);
            let (qn, pn, _, _) = s.magnetic_step(&o, [z[0], z[1]], [z[2], z[3]], gz, s.eps, 1.0).unwrap();
            [qn[0], qn[1], pn[0], pn[1]]
        };
        let z0 = [q0[0], q0[1], p0[0], p0[1]];
        let mut jac = [[0.0; 4]; 4];
        for j in 0..4 {
            let (mut zp, mut zm) = (z0, z0);
            zp[j] += h;
            zm[j] -= h;
            let (fp, fm) = (step_map(zp), step_map(zm));
            for i in 0..4 {
                jac[i][j] = (fp[i] - fm[i]) / (2.0 * h);
            }
        }
        let det = det4(jac);
        assert!((det - 1.0).abs() < 1e-7, "det J = {det}");
    }

    fn det4(m: [[f64; 4]; 4]) -> f64 {
        let mut a = m;
        let mut det = 1.0;
        for i in 0..4 {
            let mut piv = i;
            for r in i + 1..4 {
                if a[r][i].abs() > a[piv][i].abs() {
                    piv = r;
                }
            }
            if piv != i {
                a.swap(i, piv);
                det = -det;
            }
            det *= a[i][i];
            for r in i + 1..4 {
                let f = a[r][i] / a[i][i];
                for c in i..4 {
                    a[r][c] -= f * a[i][c];
                }
            }
        }
        det
    }
}
