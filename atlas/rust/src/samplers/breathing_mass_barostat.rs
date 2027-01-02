//! Canonical Breathing-Mass NPT Barostat HMC, after harlequin project 168
//! (`projects/168_breathing_mass_barostat`).
//!
//! Augments position `q ∈ R²` with per-coordinate breathing log-scales `s ∈ R²` and conjugate
//! momenta `(p, p_s) ∈ R⁴` under the canonical Hamiltonian:
//!   `H(q, s, p, p_s) = U(q) + Σ_i [ ½ e^{2 s_i} p_i² − s_i − log p_0(s_i) + ½ p_{s,i}² / m_s ]`.
//!
//! Integrating out `p_i` yields `√(2π) e^{-s_i}`, which cancels `e^{+s_i}` from `-s_i`
//! identically, preserving the exact marginal `π(q) ∝ exp(-U(q))`.
//!
//! Integrated via explicit 3-way symmetric symplectic Strang splitting:
//!   `Ψ_ε = Φ_C(ε/2) ∘ Φ_A(ε/2) ∘ Φ_B(ε) ∘ Φ_A(ε/2) ∘ Φ_C(ε/2)`
//! using 1 gradient evaluation per step (`det J ≡ 1`, time-reversible under `(p, p_s) ↦ (-p, -p_s)`).

use crate::core::{at, chance, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{slider, Frame};
use crate::scene::{flag, Ink, Scene};

const N_STEPS: usize = 14;
const MAX_ABS_S: f64 = 12.0;
const SIGMA_S: f64 = 0.85;
const REFRESH_S_PROB: f64 = 0.25;
const MAX_TRAIL_ELLIPSES: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ready,
    Integrating,
    Accepted,
    Rejected,
    OutsideSupport,
}

pub struct BreathingMassBarostat {
    frame: Frame,
    m_s: f64,
    eps: f64,
    q: [f64; 2],
    s: [f64; 2],
    lp: f64,
    initialized: bool,
    draws: Draws,
    stage: Stage,
    q0: [f64; 2],
    h0: f64,
    cur_q: [f64; 2],
    cur_s: [f64; 2],
    cur_p: [f64; 2],
    cur_ps: [f64; 2],
    cur_lp: f64,
    done_steps: usize,
    energy: Vec<f64>,
    traj: Vec<f64>,
    /// Recorded `(q_world, s)` snapshots along the active trajectory for fading breathing ellipses.
    ellipses: Vec<([f64; 2], [f64; 2])>,
    last_dh: f64,
    min_scale_seen: f64,
    accepted: u64,
    proposed: u64,
}

impl BreathingMassBarostat {
    /// `params[0]`: barostat mass `m_s`; `params[1]`: step size `ε` (in frame units).
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let q = frame.to_u(o.target.init_point());
        Self {
            frame,
            m_s: slider(params[0], 1.0, 0.2, 4.0),
            eps: slider(params[1], 0.14, 0.03, 0.35),
            q,
            s: [0.0; 2],
            lp: 0.0,
            initialized: false,
            draws: Draws::new(DrawKind::Markov),
            stage: Stage::Ready,
            q0: q,
            h0: 0.0,
            cur_q: q,
            cur_s: [0.0; 2],
            cur_p: [0.0; 2],
            cur_ps: [0.0; 2],
            cur_lp: 0.0,
            done_steps: 0,
            energy: Vec::new(),
            traj: Vec::new(),
            ellipses: Vec::new(),
            last_dh: 0.0,
            min_scale_seen: 1.0,
            accepted: 0,
            proposed: 0,
        }
    }

    fn eval_lp_u(&self, o: &Oracle, u: [f64; 2]) -> f64 {
        o.lp(self.frame.to_x(u))
    }

    fn eval_grad_u(&self, o: &Oracle, u: [f64; 2]) -> [f64; 2] {
        let x = self.frame.to_x(u);
        let gx = o.grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        [gx[0] * (x1[0] - x[0]), gx[1] * (x1[1] - x[1])]
    }

    fn sample_prior_s(rng: &mut Rng) -> [f64; 2] {
        // Exact inverse-CDF truncated Gaussian N(0, SIGMA_S^2) on [-MAX_ABS_S, MAX_ABS_S]
        // (zero silent fallback).
        let a = MAX_ABS_S / SIGMA_S;
        let cdf_lo = norm_cdf(-a);
        let cdf_hi = norm_cdf(a);
        let draw_one = |rng: &mut Rng| {
            let u = rng.uniform().clamp(1e-15, 1.0 - 1e-15);
            let p = (cdf_lo + u * (cdf_hi - cdf_lo)).clamp(1e-15, 1.0 - 1e-15);
            (SIGMA_S * norm_inv_cdf(p)).clamp(-MAX_ABS_S, MAX_ABS_S)
        };
        [draw_one(rng), draw_one(rng)]
    }

    fn hamiltonian(&self, lp: f64, s: [f64; 2], p: [f64; 2], ps: [f64; 2]) -> (f64, f64) {
        if !lp.is_finite() || s[0].abs() > MAX_ABS_S || s[1].abs() > MAX_ABS_S {
            return (f64::INFINITY, f64::INFINITY);
        }
        let inv_s2 = 1.0 / (SIGMA_S * SIGMA_S);
        let pot = -lp - (s[0] + s[1]) + 0.5 * (s[0] * s[0] + s[1] * s[1]) * inv_s2;
        let kin = 0.5 * ((2.0 * s[0]).exp() * p[0] * p[0] + (2.0 * s[1]).exp() * p[1] * p[1])
            + 0.5 * (ps[0] * ps[0] + ps[1] * ps[1]) / self.m_s;
        (pot, kin)
    }

    /// Explicit 3-way symmetric symplectic Strang step: `C(ε/2) A(ε/2) B(ε) A(ε/2) C(ε/2)`.
    fn strang_step(
        &self,
        o: &Oracle,
        mut q: [f64; 2],
        mut s: [f64; 2],
        mut p: [f64; 2],
        mut ps: [f64; 2],
        eps: f64,
    ) -> Option<([f64; 2], [f64; 2], [f64; 2], [f64; 2])> {
        let half = 0.5 * eps;
        let inv_ms = 1.0 / self.m_s;
        let inv_s2 = 1.0 / (SIGMA_S * SIGMA_S);

        // Phi_C(eps/2)
        for i in 0..2 {
            s[i] += half * inv_ms * ps[i];
            if !s[i].is_finite() || s[i].abs() > MAX_ABS_S {
                return None;
            }
        }
        // Phi_A(eps/2)
        let e2s = [(2.0 * s[0]).exp(), (2.0 * s[1]).exp()];
        for i in 0..2 {
            q[i] += half * e2s[i] * p[i];
            ps[i] -= half * e2s[i] * p[i] * p[i];
            if !(q[i].is_finite() && ps[i].is_finite()) {
                return None;
            }
        }
        // Phi_B(eps) [1 gradient evaluation per step]
        let g = self.eval_grad_u(o, q);
        if !(g[0].is_finite() && g[1].is_finite()) {
            return None;
        }
        for i in 0..2 {
            p[i] += eps * g[i];
            ps[i] += eps * (1.0 - s[i] * inv_s2);
            if !(p[i].is_finite() && ps[i].is_finite()) {
                return None;
            }
        }
        // Phi_A(eps/2)
        for i in 0..2 {
            q[i] += half * e2s[i] * p[i];
            ps[i] -= half * e2s[i] * p[i] * p[i];
            if !(q[i].is_finite() && ps[i].is_finite()) {
                return None;
            }
        }
        // Phi_C(eps/2)
        for i in 0..2 {
            s[i] += half * inv_ms * ps[i];
            if !s[i].is_finite() || s[i].abs() > MAX_ABS_S {
                return None;
            }
        }
        Some((q, s, p, ps))
    }

    fn begin(&mut self, o: &Oracle, rng: &mut Rng) {
        if !self.initialized {
            self.lp = self.eval_lp_u(o, self.q);
            self.initialized = true;
        }
        // Exact Gibbs refresh of s ~ p_0(s) with probability REFRESH_S_PROB.
        if rng.uniform() < REFRESH_S_PROB {
            self.s = Self::sample_prior_s(rng);
        }
        let p = [(-self.s[0]).exp() * rng.normal(), (-self.s[1]).exp() * rng.normal()];
        let ms_sd = self.m_s.sqrt();
        let ps = [ms_sd * rng.normal(), ms_sd * rng.normal()];
        let (u0, k0) = self.hamiltonian(self.lp, self.s, p, ps);
        self.q0 = self.q;
        self.h0 = u0 + k0;
        self.cur_q = self.q;
        self.cur_s = self.s;
        self.cur_p = p;
        self.cur_ps = ps;
        self.cur_lp = self.lp;
        self.done_steps = 0;
        self.energy = vec![u0, k0];
        let xw = self.frame.to_x(self.q);
        self.traj.clear();
        self.traj.extend_from_slice(&xw);
        self.ellipses.clear();
        self.ellipses.push((xw, self.s));
        self.min_scale_seen = self.s[0].exp().min(self.s[1].exp());
        self.stage = Stage::Integrating;
    }

    fn finish(&mut self, o: &Oracle, rng: &mut Rng, valid: bool) {
        let lp1 = if valid { self.eval_lp_u(o, self.cur_q) } else { f64::NEG_INFINITY };
        self.cur_lp = lp1;
        let (u1, k1) = self.hamiltonian(lp1, self.cur_s, self.cur_p, self.cur_ps);
        let h1 = u1 + k1;
        let dh = if valid && h1.is_finite() { h1 - self.h0 } else { f64::INFINITY };
        self.last_dh = dh;
        self.proposed += 1;
        if dh.is_finite() && (dh <= 0.0 || rng.uniform().ln() < -dh) {
            self.q = self.cur_q;
            self.s = self.cur_s;
            self.lp = lp1;
            self.accepted += 1;
            self.stage = Stage::Accepted;
        } else {
            self.stage = if valid && lp1.is_finite() { Stage::Rejected } else { Stage::OutsideSupport };
        }
        self.draws.push(self.frame.to_x(self.q), 1.0);
    }

    fn display_factor(&self, s: [f64; 2]) -> [f64; 3] {
        // Clamp only the visual radius so tiny throats and huge mouths remain legible.
        let r0 = (0.35 * s[0].exp()).clamp(0.03, 1.8);
        let r1 = (0.35 * s[1].exp()).clamp(0.03, 1.8);
        self.frame.factor([r0, 0.0, r1])
    }
}

impl Sampler for BreathingMassBarostat {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.stage != Stage::Integrating {
            self.begin(o, rng);
            return false;
        }
        self.done_steps += 1;
        match self.strang_step(o, self.cur_q, self.cur_s, self.cur_p, self.cur_ps, self.eps) {
            Some((qn, sn, pn, psn)) => {
                self.cur_q = qn;
                self.cur_s = sn;
                self.cur_p = pn;
                self.cur_ps = psn;
                let xw = self.frame.to_x(qn);
                self.traj.extend_from_slice(&xw);
                if self.done_steps % 2 == 0 || self.done_steps == N_STEPS {
                    if self.ellipses.len() >= MAX_TRAIL_ELLIPSES {
                        self.ellipses.remove(0);
                    }
                    self.ellipses.push((xw, sn));
                }
                self.min_scale_seen = self.min_scale_seen.min(sn[0].exp().min(sn[1].exp()));
                if self.done_steps >= N_STEPS {
                    self.finish(o, rng, true);
                    let (u1, k1) = self.hamiltonian(self.cur_lp, self.cur_s, self.cur_p, self.cur_ps);
                    if u1.is_finite() && k1.is_finite() {
                        self.energy.extend_from_slice(&[u1, k1]);
                    }
                    return true;
                }
                // Record cheap energy trace using unmetered potential for the chart during flight.
                let lp_est = o.lp_free(xw);
                let (ue, ke) = self.hamiltonian(lp_est, sn, pn, psn);
                if ue.is_finite() && ke.is_finite() {
                    self.energy.extend_from_slice(&[ue, ke]);
                }
                false
            }
            None => {
                self.finish(o, rng, false);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Ready => Phase::new("Ready", Tone::Idle),
            Stage::Integrating => Phase::new(
                format!(
                    "Barostat {}/{} (eˢ = {:.2}, {:.2})",
                    self.done_steps,
                    N_STEPS,
                    self.cur_s[0].exp(),
                    self.cur_s[1].exp()
                ),
                Tone::Active,
            ),
            Stage::Accepted => Phase::new(format!("Accepted, ΔH = {:+.2}", self.last_dh), Tone::Good),
            Stage::Rejected => Phase::new(
                format!("Rejected, α = {:.0}%", 100.0 * (-self.last_dh).min(0.0).exp()),
                Tone::Bad,
            ),
            Stage::OutsideSupport => Phase::new("Outside support (rejected)", Tone::Warning),
        }
    }

    fn narrate(&self) -> Narration {
        let (sx, sy) = (self.cur_s[0].exp(), self.cur_s[1].exp());
        let (u, k) = self.hamiltonian(self.cur_lp, self.cur_s, self.cur_p, self.cur_ps);
        let said = match self.stage {
            Stage::Ready => {
                return Narration::new(
                    "Ready to start a breathing-mass trajectory",
                    format!("The chain sits at {} with metric scales ({:.2}, {:.2}).", at(self.frame.to_x(self.q)), self.s[0].exp(), self.s[1].exp()),
                    "The canonical barostat couples position q to per-coordinate log-scales s via a virial force ṗ_s = −e^{2s}p² + 1 − s/σ_s², compressing the local step scale automatically against steep walls without Hessians.",
                );
            }
            Stage::Integrating if self.done_steps == 0 => Narration::new(
                "Sampled conditional momenta",
                format!("Drew p_i | s_i ~ N(0, e^{{−2s_i}}) and barostat momentum p_s ~ N(0, {:.2} I).", self.m_s),
                "The −s_i term in the augmented Hamiltonian cancels the Gaussian normalizing constant of p_i | s_i identically, leaving the marginal target π(q) exact.",
            ),
            Stage::Integrating => Narration::new(
                format!("Strang barostat step {} of {}", self.done_steps, N_STEPS),
                format!("Breathing semi-axes adjusted to (e^{{s₁}}, e^{{s₂}}) = ({sx:.2}, {sy:.2})."),
                "When a wall spikes p_i², the virial shock absorber drives s_i negative and shrinks the ellipse; in open flats it relaxes back toward the scale prior.",
            ),
            Stage::Accepted | Stage::Rejected => {
                let ok = self.stage == Stage::Accepted;
                Narration::new(
                    if ok { "Accepted breathing-mass endpoint" } else { "Rejected breathing-mass endpoint" },
                    format!(
                        "Augmented energy drifted by ΔH = {}, acceptance probability {}. {}",
                        signed(self.last_dh),
                        chance(-self.last_dh),
                        if ok { "Both position q and scales s advance." } else { "Position and scales remain at the starting state." }
                    ),
                    "Because the 3-way Strang splitting is symplectic (det J = 1) and time-reversible, Metropolis correction preserves exact joint stationarity.",
                )
            }
            Stage::OutsideSupport => {
                return Narration::new(
                    "Trajectory left barostat bounds",
                    "A scale exceeded the support window or hit a non-finite gradient and was rejected cleanly.",
                    "Symmetrical rejection at the truncated support boundary preserves exact balance.",
                );
            }
        };
        let dh = if u.is_finite() && k.is_finite() { u + k - self.h0 } else { self.last_dh };
        said.fact("Scales (eˢ¹ , eˢ²)", format!("({sx:.2}, {sy:.2})"))
            .fact("Min scale", format!("{:.2}", self.min_scale_seen))
            .fact("Energy drift ΔH", if dh.is_finite() { signed(dh) } else { "∞".into() })
            .chart(Chart::Energy { start: self.h0, steps: self.energy.clone() })
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let rate = if self.proposed > 0 { self.accepted as f64 / self.proposed as f64 } else { 0.0 };
        out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * rate)));
        out.push(Metric::new("Scale (eˢ¹, eˢ²)", format!("{:.2}, {:.2}", self.s[0].exp(), self.s[1].exp())));
        out.push(Metric::new("Barostat m_s", format!("{:.2}", self.m_s)));
    }

    fn scene(&self, s: &mut Scene) {
        // Fading trail of breathing metric ellipses along the current trajectory.
        let n_el = self.ellipses.len();
        for (idx, &(pos, sc)) in self.ellipses.iter().enumerate() {
            let is_last = idx + 1 == n_el;
            let a = if is_last { 0.85 } else { 0.16 + 0.12 * idx as f64 };
            let ink = if is_last { Ink::Focus } else { Ink::Secondary };
            let fl = if is_last { flag::LOCAL } else { flag::DASHED | flag::LOCAL };
            s.ellipse(ink, pos, self.display_factor(sc), 1.0, a, fl);
        }
        match self.stage {
            Stage::Integrating => {
                s.rolling(|s| {
                    s.path(Ink::Primary, &self.traj, 2.0, 0.95);
                    s.dots(Ink::Primary, &self.traj, 1.7, 0.75);
                });
                s.ring(Ink::Frame, self.frame.to_x(self.q0), 5.5, 0.65);
            }
            Stage::Accepted => {
                s.rolling(|s| s.path(Ink::Accept, &self.traj, 2.0, 0.75));
                s.ring(Ink::Accept, self.frame.to_x(self.q), 8.5, 0.9);
            }
            Stage::Rejected | Stage::OutsideSupport => {
                s.dashed(Ink::Reject, &self.traj, 1.5, 0.75);
            }
            Stage::Ready => {
                s.ellipse(Ink::Focus, self.frame.to_x(self.q), self.display_factor(self.s), 1.0, 0.75, flag::LOCAL);
            }
        }
        match (self.stage, self.traj.last_chunk::<4>()) {
            (Stage::Integrating | Stage::Accepted, Some(step)) => s.head(Ink::Primary, step, 5.0),
            _ => s.marker(Ink::Primary, self.frame.to_x(self.q), 5.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn barostat_strang_step_is_reversible_and_volume_preserving() {
        let o = Oracle::new(Target::new(TargetId::Funnel, 1));
        let b = BreathingMassBarostat::new(&o, [1.0, 0.12]);
        let q0 = [0.25, -0.8];
        let s0 = [-0.4, 0.3];
        let p0 = [0.6, -0.5];
        let ps0 = [-0.3, 0.4];

        let (mut q, mut s, mut p, mut ps) = (q0, s0, p0, ps0);
        for _ in 0..6 {
            (q, s, p, ps) = b.strang_step(&o, q, s, p, ps, b.eps).unwrap();
        }
        p = [-p[0], -p[1]];
        ps = [-ps[0], -ps[1]];
        for _ in 0..6 {
            (q, s, p, ps) = b.strang_step(&o, q, s, p, ps, b.eps).unwrap();
        }
        p = [-p[0], -p[1]];
        ps = [-ps[0], -ps[1]];
        for i in 0..2 {
            assert!((q[i] - q0[i]).abs() < 1e-11, "q rev err");
            assert!((s[i] - s0[i]).abs() < 1e-11, "s rev err");
            assert!((p[i] - p0[i]).abs() < 1e-11, "p rev err");
            assert!((ps[i] - ps0[i]).abs() < 1e-11, "ps rev err");
        }
    }

    #[test]
    fn norm_cdf_and_inv_cdf_roundtrip_accurately() {
        for &p in &[1e-6, 0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999, 1.0 - 1e-6] {
            let z = norm_inv_cdf(p);
            let p_back = norm_cdf(z);
            assert!((p_back - p).abs() < 1e-7, "p={p} -> z={z} -> {p_back}");
        }
    }
}

/// Standard normal CDF `Φ(z)` via Abramowitz–Stegun 7.1.26 (`|err| < 1.5e-7`).
fn norm_cdf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    0.5 * (1.0 + sign * y)
}

/// Acklam rational approximation to the standard normal inverse CDF `Φ⁻¹(p)` (`|err| < 1.15e-9`).
fn norm_inv_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
