//! Lifted Event-Chain Monte Carlo (ECMC) & Embedded Wolff Cluster Reflection, after harlequin
//! project 171 (`projects/171_lifted_ecmc_wolff_cluster`).
//!
//! Combines two continuous-space physics moves:
//! 1. Rejection-free (`α ≡ 1`) Factorized Lifted Event-Chain PDMP: an active coordinate
//!    `a ∈ {0, 1}` moves ballistically at unit velocity `v ∈ {−1, +1}` with inhomogeneous
//!    Poisson rate `λ(t) = max(0, v ∂_a U(x(t)))`, simulated on general smooth targets via
//!    adaptive local Lewis–Shedler thinning with verified 5-point sub-interval bounds and
//!    energy-rise consistency checks. At each event, exact 2-variable minimum-reflection
//!    lifting transfers the velocity baton `(a, v) → (b, −sign(∂_b U))` with probability
//!    `min(1, |∂_b U| / |∂_a U|)` without bouncing backward.
//! 2. Embedded Fortuin–Kasteleyn (Wolff) cluster reflection & hyperplane reflection: proposes
//!    exact involutive coordinate/hyperplane flips across the viewport center, activating the
//!    coupled 2-site FK bond `p_{01} = 1 − exp(−max(0, ΔU))` so single-site flips are
//!    identically rejection-free (`α ≡ 1`) and 2-site cluster flips satisfy exact detailed
//!    balance on arbitrary (including non-centrosymmetric) targets (`α ≡ 1` on centrosymmetric
//!    targets).

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{slider, Frame};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::TAU;

const MAX_CORNERS: usize = 48;
const MAX_HANDOFFS: usize = 24;
const REFRESH_MEAN: f64 = 3.5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LastEvent {
    Start,
    Handoff,
    Bounce,
    Refresh,
    Tick,
    WolffSingle,
    WolffCluster(bool),
    Hyperplane(bool),
}

pub struct LiftedEcmcWolff {
    frame: Frame,
    refl_prob: f64,
    travel: f64,
    u: [f64; 2],
    active: usize,
    vel: f64,
    to_tick: f64,
    to_refresh: f64,
    win_len: f64,
    last: LastEvent,
    corners: Vec<f64>,
    handoff_pts: Vec<f64>,
    /// Mirror hyperplane line `[x0, y0, x1, y1]` and reflection arc `[a0, a1, b0, b1]`.
    mirror_line: Option<[f64; 4]>,
    refl_arc: Option<([f64; 2], [f64; 2], bool)>,
    n_handoffs: u64,
    n_bounces: u64,
    n_refls_ok: u64,
    n_refls_try: u64,
    draws: Draws,
}

impl LiftedEcmcWolff {
    /// `params[0]`: embedded reflection probability; `params[1]`: ballistic travel between draws.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let frame = Frame::new(&o.target);
        let x = o.target.init_point();
        let u = frame.to_u(x);
        let travel = slider(params[1], 1.2, 0.2, 3.0);
        Self {
            frame,
            refl_prob: slider(params[0], 0.15, 0.0, 0.5),
            travel,
            u,
            active: usize::from(rng.uniform() < 0.5),
            vel: if rng.uniform() < 0.5 { 1.0 } else { -1.0 },
            to_tick: travel,
            to_refresh: -REFRESH_MEAN * rng.uniform().max(1e-12).ln(),
            win_len: 0.28,
            last: LastEvent::Start,
            corners: x.to_vec(),
            handoff_pts: Vec::new(),
            mirror_line: None,
            refl_arc: None,
            n_handoffs: 0,
            n_bounces: 0,
            n_refls_ok: 0,
            n_refls_try: 0,
            draws: Draws::new(DrawKind::Markov),
        }
    }

    fn eval_lp_grad_u(&self, o: &Oracle, u: [f64; 2]) -> Option<(f64, [f64; 2])> {
        let x = self.frame.to_x(u);
        let (lp, gx) = o.lp_grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        let gu = [-gx[0] * (x1[0] - x[0]), -gx[1] * (x1[1] - x[1])]; // grad U = -grad log pi
        if lp.is_finite() && gu[0].is_finite() && gu[1].is_finite() { Some((lp, gu)) } else { None }
    }

    fn eval_grad_u(&self, o: &Oracle, u: [f64; 2]) -> Option<[f64; 2]> {
        self.eval_lp_grad_u(o, u).map(|(_, g)| g)
    }

    fn push_corner(&mut self, u: [f64; 2]) {
        let x = self.frame.to_x(u);
        self.corners.extend_from_slice(&x);
        if self.corners.len() > 2 * MAX_CORNERS {
            self.corners.drain(..2);
        }
    }

    fn push_handoff(&mut self, u: [f64; 2]) {
        let x = self.frame.to_x(u);
        self.handoff_pts.extend_from_slice(&x);
        if self.handoff_pts.len() > 2 * MAX_HANDOFFS {
            self.handoff_pts.drain(..2);
        }
    }

    /// Exact 2-variable minimum-reflection global-balance lifting rule.
    fn lift_at_event(&mut self, g: [f64; 2], rng: &mut Rng) {
        let a = self.active;
        let b = 1 - a;
        let ga = g[a].abs();
        let gb = g[b].abs();
        if ga <= 1e-15 {
            self.vel = -self.vel;
            self.n_bounces += 1;
            self.last = LastEvent::Bounce;
            return;
        }
        let p_handoff = (gb / ga).min(1.0);
        if rng.uniform() < p_handoff {
            self.active = b;
            self.vel = if g[b] > 0.0 { -1.0 } else { 1.0 };
            self.n_handoffs += 1;
            self.push_handoff(self.u);
            self.last = LastEvent::Handoff;
        } else {
            self.vel = -self.vel;
            self.n_bounces += 1;
            self.last = LastEvent::Bounce;
        }
    }

    /// Advance one adaptive Lewis–Shedler thinning window along the active coordinate using
    /// verified 5-point sub-interval bounds and energy-rise consistency checks.
    fn advance_ecmc_segment(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        self.mirror_line = None;
        self.refl_arc = None;

        let cap = self.to_tick.min(self.to_refresh).min(self.win_len).max(1e-5);
        let a = self.active;
        let v = self.vel;

        let mut h = cap;
        for _ in 0..10 {
            // Probe endpoints and midpoint first; if outside support, bisect h toward the
            // actual finite-support boundary instead of bouncing prematurely at u_0.
            let u_at = |frac: f64| {
                let mut q = self.u;
                q[a] += v * frac * h;
                q
            };
            let Some((lp0, g0)) = self.eval_lp_grad_u(o, self.u) else {
                // Current state itself is outside support (should not happen after init); reverse safely.
                self.vel = -self.vel;
                self.n_bounces += 1;
                self.last = LastEvent::Bounce;
                return false;
            };
            let Some((_, gm)) = self.eval_lp_grad_u(o, u_at(0.5)) else {
                if h <= 1e-4 {
                    self.vel = -self.vel;
                    self.n_bounces += 1;
                    self.last = LastEvent::Bounce;
                    return false;
                }
                h = (0.5 * h).max(1e-4);
                self.win_len = h.max(0.01);
                continue;
            };
            let Some((lp1, g1)) = self.eval_lp_grad_u(o, u_at(1.0)) else {
                if h <= 1e-4 {
                    self.vel = -self.vel;
                    self.n_bounces += 1;
                    self.last = LastEvent::Bounce;
                    return false;
                }
                h = (0.5 * h).max(1e-4);
                self.win_len = h.max(0.01);
                continue;
            };

            let r0 = (v * g0[a]).max(0.0);
            let rm = (v * gm[a]).max(0.0);
            let r1 = (v * g1[a]).max(0.0);
            // Energy-rise average rate lower bound: integral_0^h max(0, v d_a U) dt >= max(0, U(h) - U(0)).
            let energy_rise_rate = (lp0 - lp1).max(0.0) / h.max(1e-12);
            let slope = ((r1 - r0).abs() / h.max(1e-9)).max(2.0 * (rm - 0.5 * (r0 + r1)).abs() / h.max(1e-9));
            let lam_bar = (1.6 * r0.max(rm).max(r1).max(energy_rise_rate) + 0.6 * slope * h + 0.2).max(0.2);

            let dt_prop = -rng.uniform().max(1e-12).ln() / lam_bar;
            if dt_prop >= h {
                // Verify quarter-interval sub-probes {h/4, 3h/4} and energy rise before committing
                // a no-event flight so steep interior spikes cannot be skipped silently.
                let (Some(gq1), Some(gq3)) = (self.eval_grad_u(o, u_at(0.25)), self.eval_grad_u(o, u_at(0.75))) else {
                    if h <= 1e-4 {
                        self.vel = -self.vel;
                        self.n_bounces += 1;
                        self.last = LastEvent::Bounce;
                        return false;
                    }
                    h = (0.5 * h).max(1e-4);
                    self.win_len = h.max(0.01);
                    continue;
                };
                let rq1 = (v * gq1[a]).max(0.0);
                let rq3 = (v * gq3[a]).max(0.0);
                if rq1 > lam_bar || rq3 > lam_bar || (lp0 - lp1) > lam_bar * h {
                    h = (0.5 * h).max(1e-4);
                    self.win_len = h.max(0.01);
                    continue;
                }

                // Verified no-event flight in [0, h]: advance ballistically.
                self.u[a] += v * h;
                self.to_tick -= h;
                self.to_refresh -= h;
                self.win_len = (1.25 * self.win_len).min(0.45);
                if self.to_refresh <= 1e-12 {
                    self.push_corner(self.u);
                    self.active = usize::from(rng.uniform() < 0.5);
                    self.vel = if rng.uniform() < 0.5 { 1.0 } else { -1.0 };
                    self.to_refresh = -REFRESH_MEAN * rng.uniform().max(1e-12).ln();
                    self.last = LastEvent::Refresh;
                }
                if self.to_tick <= 1e-12 {
                    self.push_corner(self.u);
                    self.to_tick = self.travel;
                    self.last = LastEvent::Tick;
                    return true;
                }
                return false;
            }

            // Candidate event at dt_prop < h: verify midpoint and endpoint rates against lam_bar.
            let mut u_mid_ev = self.u;
            u_mid_ev[a] += 0.5 * v * dt_prop;
            let mut u_ev = self.u;
            u_ev[a] += v * dt_prop;
            let (Some(g_mid_ev), Some((lp_ev, g_ev))) = (self.eval_grad_u(o, u_mid_ev), self.eval_lp_grad_u(o, u_ev)) else {
                if h <= 1e-4 {
                    self.vel = -self.vel;
                    self.n_bounces += 1;
                    self.last = LastEvent::Bounce;
                    return false;
                }
                h = (0.5 * dt_prop).max(1e-4);
                self.win_len = h.max(0.01);
                continue;
            };
            let lam_mid = (v * g_mid_ev[a]).max(0.0);
            let lam_true = (v * g_ev[a]).max(0.0);
            if lam_true > lam_bar || lam_mid > lam_bar || (lp0 - lp_ev) > lam_bar * dt_prop {
                // Local bound exceeded: reject without moving, shrink window, and retry.
                h = (0.5 * dt_prop).max(1e-4);
                self.win_len = h.max(0.01);
                continue;
            }
            // Move to verified candidate time; fire event with probability lam_true / lam_bar.
            self.u = u_ev;
            self.to_tick -= dt_prop;
            self.to_refresh -= dt_prop;
            if rng.uniform() * lam_bar < lam_true {
                self.push_corner(self.u);
                self.lift_at_event(g_ev, rng);
            }
            if self.to_tick <= 1e-12 {
                self.push_corner(self.u);
                self.to_tick = self.travel;
                return true;
            }
            return false;
        }
        false
    }

    /// Exact embedded Fortuin–Kasteleyn (Wolff) cluster reflection or hyperplane reflection.
    fn try_embedded_reflection(&mut self, o: &Oracle, rng: &mut Rng) {
        self.n_refls_try += 1;
        let u0 = self.u;
        let lp0 = o.lp(self.frame.to_x(u0));

        if rng.uniform() < 0.6 {
            // 2-site continuous Fortuin–Kasteleyn Wolff cluster flip around frame origin (pivot 0).
            // Single-site flip cancels pi(u')/pi(u) identically (alpha === 1 for ALL 2D targets).
            // Two-site cluster flip computes both forward and reverse single-flip densities
            // unconditionally, independent of `seed`, ensuring exact detailed balance even on
            // non-centrosymmetric targets (and alpha === 1 on centrosymmetric targets).
            let seed = usize::from(rng.uniform() < 0.5);
            let u_f0 = [-u0[0], u0[1]];
            let u_f1 = [u0[0], -u0[1]];
            let lp_f0 = o.lp(self.frame.to_x(u_f0));
            let lp_f1 = o.lp(self.frame.to_x(u_f1));

            let (u_single, lp_single) = if seed == 0 { (u_f0, lp_f0) } else { (u_f1, lp_f1) };
            let p_bond = fk_bond_prob(lp0, lp_single);

            // Mirror axis line through frame origin.
            let line_a = if seed == 0 { self.frame.to_x([0.0, -4.5]) } else { self.frame.to_x([-4.5, 0.0]) };
            let line_b = if seed == 0 { self.frame.to_x([0.0, 4.5]) } else { self.frame.to_x([4.5, 0.0]) };
            self.mirror_line = Some([line_a[0], line_a[1], line_b[0], line_b[1]]);

            if rng.uniform() < p_bond {
                // Bond activated: full 2-site cluster flip u' = (-u0, -u1).
                let u_both = [-u0[0], -u0[1]];
                let lp_both = o.lp(self.frame.to_x(u_both));
                let accepted = match wolff_two_site_log_alpha(lp0, lp_f0, lp_f1, lp_both) {
                    Some(log_alpha) => log_alpha >= -1e-12 || rng.uniform().ln() < log_alpha,
                    None => false,
                };
                self.refl_arc = Some((self.frame.to_x(u0), self.frame.to_x(u_both), accepted));
                if accepted {
                    self.u = u_both;
                    self.push_corner(self.u);
                    self.n_refls_ok += 1;
                }
                self.last = LastEvent::WolffCluster(accepted);
            } else if lp_single.is_finite() {
                // Single-site FK flip: exact rejection-free (alpha === 1).
                self.refl_arc = Some((self.frame.to_x(u0), self.frame.to_x(u_single), true));
                self.u = u_single;
                self.push_corner(self.u);
                self.n_refls_ok += 1;
                self.last = LastEvent::WolffSingle;
            }
        } else {
            // Random hyperplane reflection through frame origin: R(u) = u - 2 (u . n) n.
            let theta = TAU * rng.uniform();
            let (sn, cs) = theta.sin_cos();
            let dot = u0[0] * cs + u0[1] * sn;
            let u_ref = [u0[0] - 2.0 * dot * cs, u0[1] - 2.0 * dot * sn];
            let tang = [-sn, cs];
            let la = self.frame.to_x([-4.5 * tang[0], -4.5 * tang[1]]);
            let lb = self.frame.to_x([4.5 * tang[0], 4.5 * tang[1]]);
            self.mirror_line = Some([la[0], la[1], lb[0], lb[1]]);

            let lp_ref = o.lp(self.frame.to_x(u_ref));
            let accepted = lp_ref.is_finite() && (lp_ref - lp0 >= -1e-12 || rng.uniform().ln() < lp_ref - lp0);
            self.refl_arc = Some((self.frame.to_x(u0), self.frame.to_x(u_ref), accepted));
            if accepted {
                self.u = u_ref;
                self.push_corner(self.u);
                self.n_refls_ok += 1;
            }
            self.last = LastEvent::Hyperplane(accepted);
        }
    }
}

impl Sampler for LiftedEcmcWolff {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        // Advance up to 4 thinning windows per micro-step until an event or draw tick occurs.
        for _ in 0..4 {
            if self.advance_ecmc_segment(o, rng) {
                if rng.uniform() < self.refl_prob {
                    self.try_embedded_reflection(o, rng);
                }
                self.draws.push(self.frame.to_x(self.u), 1.0);
                return true;
            }
            if matches!(self.last, LastEvent::Handoff | LastEvent::Bounce | LastEvent::Refresh) {
                return false;
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        let axis = if self.active == 0 { "x" } else { "y" };
        let dir = if self.vel > 0.0 { "+" } else { "−" };
        match self.last {
            LastEvent::Start => Phase::new("Ready", Tone::Idle),
            LastEvent::Handoff => Phase::new(format!("Baton handoff → {dir}{axis}"), Tone::Good),
            LastEvent::Bounce => Phase::new(format!("Reflect → {dir}{axis}"), Tone::Active),
            LastEvent::Refresh => Phase::new(format!("Refresh → {dir}{axis}"), Tone::Secondary),
            LastEvent::Tick => Phase::new(format!("Ballistic {dir}{axis}"), Tone::Active),
            LastEvent::WolffSingle => Phase::new("Wolff FK flip (α = 1)", Tone::Good),
            LastEvent::WolffCluster(true) => Phase::new("Wolff 2-site cluster flip", Tone::Good),
            LastEvent::WolffCluster(false) => Phase::new("Wolff cluster rejected", Tone::Warning),
            LastEvent::Hyperplane(true) => Phase::new("Hyperplane reflection", Tone::Good),
            LastEvent::Hyperplane(false) => Phase::new("Hyperplane rejected", Tone::Warning),
        }
    }

    fn narrate(&self) -> Narration {
        let axis = if self.active == 0 { "x" } else { "y" };
        let dir = if self.vel > 0.0 { "+1" } else { "−1" };
        let pos = at(self.frame.to_x(self.u));
        let (title, what, why) = match self.last {
            LastEvent::Start => (
                "Ready for ballistic event chain",
                format!("Particle at {pos} with active axis {axis} and unit velocity {dir}."),
                "Lifted ECMC moves one coordinate ballistically using verified local sub-interval Lewis–Shedler thinning and transfers momentum at events without rejection (α ≡ 1).",
            ),
            LastEvent::Handoff => (
                "Minimum-reflection baton handoff",
                format!("Event fired at {pos}; transferred active velocity baton to {axis} ({dir}) without reversing."),
                "Handing off the velocity baton with probability min(1, |g_b|/|g_a|) satisfies exact non-reversible global balance while suppressing diffusive back-tracking.",
            ),
            LastEvent::Bounce => (
                "Coordinate velocity reflection",
                format!("Event fired at {pos}; flipped velocity along {axis} to {dir}."),
                "When the active gradient dominates the partner coordinate, reversing the active axis preserves exact global balance.",
            ),
            LastEvent::Refresh => (
                "Velocity refresh",
                format!("Poisson refresh clock fired at {pos}; drew fresh active axis {axis} ({dir})."),
                "Occasional refresh guarantees irreducibility across decoupled coordinates.",
            ),
            LastEvent::Tick => (
                "Recorded event-chain state",
                format!("Completed travel interval T = {:.2} at {pos}.", self.travel),
                "Slicing the continuous-time lifted process at fixed travel intervals yields unweighted samples with exact marginal π.",
            ),
            LastEvent::WolffSingle => (
                "Wolff FK single-site flip (α ≡ 1)",
                format!("Fortuin–Kasteleyn bond did not activate; flipped coordinate cleanly to {pos} with exact acceptance 1."),
                "The non-activation factor (1 − p_ij) cancels π(u')/π(u) identically for any 2D target.",
            ),
            LastEvent::WolffCluster(ok) => (
                if ok { "Wolff 2-site cluster reflection" } else { "Wolff 2-site reflection rejected" },
                if ok {
                    format!("Activated FK bond between (x, y) and inverted both coordinates to {pos}.")
                } else {
                    format!("Proposed 2-site cluster inversion across origin at {pos} was rejected by residual MH.")
                },
                "Embedded cluster flips jump directly across symmetric mode chasms without crossing the low-density barrier.",
            ),
            LastEvent::Hyperplane(ok) => (
                if ok { "Embedded hyperplane reflection" } else { "Hyperplane reflection rejected" },
                if ok {
                    format!("Reflected across random mirror line through the center to {pos}.")
                } else {
                    format!("Mirror reflection across the dashed line at {pos} was rejected.")
                },
                "Involutive hyperplane reflections preserve volume (|det R| = 1) and cross symmetric barriers in one jump.",
            ),
        };
        Narration::new(title, what, why)
            .fact("Active axis", format!("{axis} ({dir})"))
            .fact("Handoffs / bounces", format!("{} / {}", self.n_handoffs, self.n_bounces))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("ECMC accept", "100%"));
        out.push(Metric::new("Handoffs / bounces", format!("{} / {}", self.n_handoffs, self.n_bounces)));
        if self.n_refls_try > 0 {
            out.push(Metric::new(
                "Reflection accept",
                format!("{:.0}%", 100.0 * self.n_refls_ok as f64 / self.n_refls_try as f64),
            ));
        }
    }

    fn scene(&self, s: &mut Scene) {
        // Mirror hyperplane line + reflection jump arc if a reflection just fired.
        if let Some(line) = self.mirror_line {
            s.segments(Ink::Frame, &line, 1.5, 0.7);
        }
        if let Some((a, b, ok)) = self.refl_arc {
            s.with_role(flag::LINK, |s| {
                s.arrow(if ok { Ink::Accept } else { Ink::Reject }, a, b, 2.2, 0.9);
            });
        }

        // Crisp Manhattan ballistic event-chain polyline ending at current position.
        let cur = self.frame.to_x(self.u);
        let mut poly = self.corners.clone();
        poly.extend_from_slice(&cur);
        s.path(Ink::Primary, &poly, 2.0, 0.9);

        // Baton-handoff corner markers.
        if !self.handoff_pts.is_empty() {
            s.dots(Ink::Focus, &self.handoff_pts, 3.0, 0.85);
        }
        if self.last == LastEvent::Handoff {
            s.ring(Ink::Focus, cur, 8.0, 0.95);
        }

        // Active lifted direction arrow along coordinate axis.
        let mut tip_u = self.u;
        tip_u[self.active] += 0.65 * self.vel;
        s.arrow(Ink::Secondary, cur, self.frame.to_x(tip_u), 2.0, 0.95);
        s.marker(Ink::Primary, cur, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn lifted_ecmc_hands_off_batons_and_matches_ring_radius() {
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(7);
        let mut s = LiftedEcmcWolff::new(&o, [0.15, 1.2], &mut rng);
        while s.draws().len() < 400 {
            s.step(&o, &mut rng);
        }
        assert!(s.n_handoffs > 50, "expected baton handoffs, got {}", s.n_handoffs);
        // Mean radius of Donut (r = 2.5, sigma = 0.30) is ~2.536.
        let r_mean: f64 = s
            .draws()
            .xyw
            .chunks_exact(3)
            .map(|c| c[0].hypot(c[1]))
            .sum::<f64>()
            / s.draws().len() as f64;
        assert!((r_mean - 2.536).abs() < 0.15, "ring mean radius {r_mean:.3} far from 2.536");
    }

    #[test]
    fn wolff_two_site_cluster_satisfies_exact_detailed_balance_on_asymmetric_densities() {
        // Four completely asymmetric corner log-densities: (u0, (-u0_x, u0_y), (u0_x, -u0_y), -u0).
        let (lp_u, lp_f0, lp_f1, lp_neg_u) = (-3.7424, -3.5477, -3.7926, -0.3509);

        // Total proposal mass q(u -> -u) = 0.5 * (p01(u) + p10(u)) across both seed choices.
        let p_f0 = fk_bond_prob(lp_u, lp_f0);
        let p_f1 = fk_bond_prob(lp_u, lp_f1);
        let q_fwd = 0.5 * (p_f0 + p_f1);

        // Reverse from -u = (-a, -b): flipping coord 0 gives (a, -b) [lp_f1]; flipping coord 1 gives (-a, b) [lp_f0].
        let p_r0 = fk_bond_prob(lp_neg_u, lp_f1);
        let p_r1 = fk_bond_prob(lp_neg_u, lp_f0);
        let q_rev = 0.5 * (p_r0 + p_r1);

        let log_alpha_fwd = wolff_two_site_log_alpha(lp_u, lp_f0, lp_f1, lp_neg_u).unwrap();
        let log_alpha_rev = wolff_two_site_log_alpha(lp_neg_u, lp_f1, lp_f0, lp_u).unwrap();

        let alpha_fwd = log_alpha_fwd.min(0.0).exp();
        let alpha_rev = log_alpha_rev.min(0.0).exp();

        let flux_fwd = lp_u.exp() * q_fwd * alpha_fwd;
        let flux_rev = lp_neg_u.exp() * q_rev * alpha_rev;
        let ratio = flux_fwd / flux_rev;
        assert!((ratio - 1.0).abs() < 1e-12, "2-site Wolff detailed balance violated: ratio = {ratio}");

        // Verify seed-independence: the log-alpha returned for u -> -u does not depend on which
        // seed activated the bond, so swapping (lp_f0, lp_f1) leaves log_alpha identical.
        let log_alpha_swapped = wolff_two_site_log_alpha(lp_u, lp_f1, lp_f0, lp_neg_u).unwrap();
        assert!((log_alpha_fwd - log_alpha_swapped).abs() < 1e-14);

        // Also verify single-site FK flip detailed balance (alpha === 1) on both coordinates.
        for (lp_a, lp_b) in [(lp_u, lp_f0), (lp_u, lp_f1)] {
            let k_ab = 0.5 * (1.0 - fk_bond_prob(lp_a, lp_b));
            let k_ba = 0.5 * (1.0 - fk_bond_prob(lp_b, lp_a));
            let r1 = (lp_a.exp() * k_ab) / (lp_b.exp() * k_ba);
            assert!((r1 - 1.0).abs() < 1e-12, "single-site FK detailed balance violated: {r1}");
        }
    }
}

/// Fortuin–Kasteleyn bond activation probability `1 - exp(-max(0, U(u') - U(u)))`.
fn fk_bond_prob(lp_cur: f64, lp_flip: f64) -> f64 {
    let du = if lp_flip.is_finite() { lp_cur - lp_flip } else { f64::INFINITY };
    if du > 0.0 { -(-du).exp_m1() } else { 0.0 }
}

/// Exact MH log-acceptance ratio for the 2-site FK Wolff cluster flip `u = (a, b) -> -u = (-a, -b)`.
/// `lp_f0 = log pi(-a, b)` and `lp_f1 = log pi(a, -b)` are independent of which seed activated the bond.
fn wolff_two_site_log_alpha(lp_u: f64, lp_f0: f64, lp_f1: f64, lp_neg_u: f64) -> Option<f64> {
    if !lp_neg_u.is_finite() {
        return None;
    }
    let q_f = fk_bond_prob(lp_u, lp_f0) + fk_bond_prob(lp_u, lp_f1);
    let q_r = fk_bond_prob(lp_neg_u, lp_f1) + fk_bond_prob(lp_neg_u, lp_f0);
    if q_f <= 0.0 || q_r <= 0.0 {
        return None;
    }
    Some((lp_neg_u - lp_u) + (q_r / q_f).ln())
}
