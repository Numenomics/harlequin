//! Paper 02: three-tier Spatial-JIT Krylov–Magnus HMC, driven by the real engine.
//!
//! Every draw is one call to `numenomics_gpu::spatial_jit_km::spatial_jit_km_step` (CPU path,
//! bf16 forces by deterministic software emulation). The engine decides the tier, draws the
//! tier-3 anchor, integrates, runs the reverse-tier check and the f64 Metropolis test, and
//! refreshes the momentum. All its density calls go through the metered atlas oracle.
//!
//! The engine returns only the endpoint, so the page draws the path by replaying the same
//! integrator on an unmetered twin of the target ("illustration"). The anchor is the engine's
//! own: we clone its random substream before the step and redraw the same normals around the
//! engine's `midpoint_anchor_mean`. A test checks that the replayed endpoint equals the
//! engine's accepted endpoint.

use crate::core::{mat, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_core::plan::LowPrecision;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_gpu::device::round_f64_to_bf16_f64 as bf16;
use numenomics_gpu::spatial_jit_km::{
    eval_curvature_proxy, midpoint_anchor_mean, spatial_jit_km_step, SpatialJitKmConfig, SpatialTier,
};

const ARC_SUBSTEPS: usize = 6;
const S: [f64; 2] = [1.0, 1.0];

/// A replayed trajectory for display: positions, step boundaries, residual kicks.
#[derive(Clone, Default)]
struct Traj {
    pts: Vec<f64>,
    step_ends: Vec<usize>,
    kicks: Vec<f64>,
    end: Option<[f64; 2]>,
}

fn grad_u(o: &Oracle, q: [f64; 2]) -> [f64; 2] {
    let g = o.grad(q);
    [-g[0], -g[1]]
}

fn ok(q: [f64; 2]) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[0].abs() < 1e4 && q[1].abs() < 1e4
}

/// Replay of the engine's leapfrog tiers (tier 1 quantises position and force to bf16).
fn leapfrog(o: &Oracle, q0: [f64; 2], p0: [f64; 2], h: f64, n: usize, quantised: bool) -> Traj {
    let force = |q: [f64; 2]| {
        if quantised {
            let g = grad_u(o, [bf16(q[0]), bf16(q[1])]);
            [bf16(g[0]), bf16(g[1])]
        } else {
            grad_u(o, q)
        }
    };
    let (mut q, mut p) = (q0, p0);
    let mut tr = Traj::default();
    tr.pts.extend_from_slice(&q);
    let mut g = force(q);
    for _ in 0..n {
        p = [p[0] - 0.5 * h * g[0], p[1] - 0.5 * h * g[1]];
        q = [q[0] + h * p[0], q[1] + h * p[1]];
        tr.pts.extend_from_slice(&q);
        tr.step_ends.push(tr.pts.len() / 2);
        if !ok(q) {
            return tr;
        }
        g = force(q);
        p = [p[0] - 0.5 * h * g[0], p[1] - 0.5 * h * g[1]];
    }
    tr.end = Some(q);
    tr
}

/// The local oscillator the engine freezes at the anchor (its rank-2 Lanczos basis is the
/// eigenbasis in 2D; rank 1 when the gradient is already an eigenvector).
#[derive(Clone)]
struct Anchor {
    a: [f64; 2],
    w: [[f64; 2]; 2],
    omega: [f64; 2],
    active: [bool; 2],
    d: [f64; 2],
    gpar: [f64; 2],
}

impl Anchor {
    fn build(o: &Oracle, a: [f64; 2]) -> Self {
        let h = o.hessian(a);
        let hu = [[-h[0][0], -h[0][1]], [-h[1][0], -h[1][1]]];
        let g0 = grad_u(o, a);
        let g0 = if g0[0].is_finite() && g0[1].is_finite() {
            g0
        } else {
            [0.0; 2]
        };
        let gn = (g0[0] * g0[0] + g0[1] * g0[1]).sqrt();
        let v1 = if gn > 1e-12 {
            [g0[0] / gn, g0[1] / gn]
        } else {
            [1.0, 0.0]
        };
        let hv = [hu[0][0] * v1[0] + hu[0][1] * v1[1], hu[1][0] * v1[0] + hu[1][1] * v1[1]];
        let a0 = v1[0] * hv[0] + v1[1] * hv[1];
        let r = [hv[0] - a0 * v1[0], hv[1] - a0 * v1[1]];
        let (lam, w) = if (r[0] * r[0] + r[1] * r[1]).sqrt() <= 1e-10 {
            // Lanczos stops at rank 1: one mode along v1, free drift across it.
            ([a0, 0.0], [[v1[0], -v1[1]], [v1[1], v1[0]]])
        } else {
            let (l, w) = mat::eig_sym(hu);
            (l, w)
        };
        let mut omega = [0.0; 2];
        let mut active = [false; 2];
        let mut d = [0.0; 2];
        let mut gpar = [0.0; 2];
        for j in 0..2 {
            let l = if lam[j].is_finite() {
                lam[j].clamp(0.0, 1e8)
            } else {
                0.0
            };
            omega[j] = l.sqrt();
            active[j] = omega[j] > 1e-3;
            if active[j] {
                let wj = [w[0][j], w[1][j]];
                let gh = wj[0] * g0[0] + wj[1] * g0[1];
                d[j] = gh / l;
                gpar[0] += gh * wj[0];
                gpar[1] += gh * wj[1];
            }
        }
        Self {
            a,
            w,
            omega,
            active,
            d,
            gpar,
        }
    }

    fn col(&self, j: usize) -> [f64; 2] {
        [self.w[0][j], self.w[1][j]]
    }

    /// Residual gradient ∇R(q̃) = ∇U(a + q̃) − A q̃ − g∥.
    fn grad_r(&self, o: &Oracle, qt: [f64; 2]) -> [f64; 2] {
        let g = grad_u(o, [self.a[0] + qt[0], self.a[1] + qt[1]]);
        let mut r = [g[0] - self.gpar[0], g[1] - self.gpar[1]];
        for j in 0..2 {
            if self.active[j] {
                let wj = self.col(j);
                let c = (wj[0] * qt[0] + wj[1] * qt[1]) * self.omega[j] * self.omega[j];
                r[0] -= c * wj[0];
                r[1] -= c * wj[1];
            }
        }
        r
    }

    /// Exact flow of the shifted oscillator for time `t`.
    fn flow(&self, qt: [f64; 2], p: [f64; 2], t: f64) -> ([f64; 2], [f64; 2]) {
        let mut qn = [0.0; 2];
        let mut pn = [0.0; 2];
        for j in 0..2 {
            let wj = self.col(j);
            let cq = wj[0] * qt[0] + wj[1] * qt[1];
            let cp = wj[0] * p[0] + wj[1] * p[1];
            let (cq2, cp2) = if self.active[j] {
                let om = self.omega[j];
                let y = cq + self.d[j];
                let (s, c) = (om * t).sin_cos();
                (y * c + cp / om * s - self.d[j], -y * om * s + cp * c)
            } else {
                (cq + t * cp, cp)
            };
            qn[0] += cq2 * wj[0];
            qn[1] += cq2 * wj[1];
            pn[0] += cp2 * wj[0];
            pn[1] += cp2 * wj[1];
        }
        (qn, pn)
    }

    /// Replay of the engine's Strang split: half kick, exact arc, half kick.
    fn replay(&self, o: &Oracle, q0: [f64; 2], p0: [f64; 2], h: f64, n: usize) -> Traj {
        let mut qt = [q0[0] - self.a[0], q0[1] - self.a[1]];
        let mut p = p0;
        let mut tr = Traj::default();
        tr.pts.extend_from_slice(&q0);
        for _ in 0..n {
            let gr = self.grad_r(o, qt);
            p = [p[0] - 0.5 * h * gr[0], p[1] - 0.5 * h * gr[1]];
            let here = [self.a[0] + qt[0], self.a[1] + qt[1]];
            tr.kicks
                .extend_from_slice(&[here[0], here[1], -0.5 * h * gr[0], -0.5 * h * gr[1]]);
            for k in 1..=ARC_SUBSTEPS {
                let (qs, _) = self.flow(qt, p, h * k as f64 / ARC_SUBSTEPS as f64);
                tr.pts.extend_from_slice(&[self.a[0] + qs[0], self.a[1] + qs[1]]);
            }
            (qt, p) = self.flow(qt, p, h);
            let here = [self.a[0] + qt[0], self.a[1] + qt[1]];
            tr.step_ends.push(tr.pts.len() / 2);
            if !ok(here) {
                return tr;
            }
            let gr = self.grad_r(o, qt);
            p = [p[0] - 0.5 * h * gr[0], p[1] - 0.5 * h * gr[1]];
            tr.kicks
                .extend_from_slice(&[here[0], here[1], -0.5 * h * gr[0], -0.5 * h * gr[1]]);
        }
        tr.end = Some([self.a[0] + qt[0], self.a[1] + qt[1]]);
        tr
    }

    /// Centre and Cholesky factor of the oscillator's unit-energy ellipse, for display.
    fn ellipse(&self) -> Option<([f64; 2], [f64; 3])> {
        if !(self.active[0] && self.active[1]) {
            return None;
        }
        let mut c = self.a;
        let mut cov = [[0.0; 2]; 2];
        for j in 0..2 {
            let wj = self.col(j);
            c[0] -= self.d[j] * wj[0];
            c[1] -= self.d[j] * wj[1];
            let v = 1.0 / (self.omega[j] * self.omega[j]);
            for r in 0..2 {
                for s in 0..2 {
                    cov[r][s] += v * wj[r] * wj[s];
                }
            }
        }
        mat::chol(cov).map(|l| (c, l))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ready,
    Reveal,
    Done,
}

fn tier_index(t: SpatialTier) -> usize {
    match t {
        SpatialTier::Tier1FastMixed => 0,
        SpatialTier::Tier2MidFp64 => 1,
        SpatialTier::Tier3StiffKrylovMagnus => 2,
    }
}

fn tier_name(t: SpatialTier) -> &'static str {
    match t {
        SpatialTier::Tier1FastMixed => "tier 1, bf16 leapfrog",
        SpatialTier::Tier2MidFp64 => "tier 2, f64 leapfrog",
        SpatialTier::Tier3StiffKrylovMagnus => "tier 3, Krylov–Magnus",
    }
}

pub struct KrylovMagnus {
    cfg: SpatialJitKmConfig,
    /// Unmetered twin of the target, used only to replay paths for drawing.
    free: Oracle,
    q: [f64; 2],
    p: [f64; 2],
    draws: Draws,
    stage: Stage,
    // The last engine step and its replay.
    tier: SpatialTier,
    rev_tier: SpatialTier,
    log_alpha: f64,
    sigma0: f64,
    traj: Traj,
    ghosts: Vec<Traj>,
    anchor: Option<Anchor>,
    start: [f64; 2],
    p0: [f64; 2],
    revealed: usize,
    last_accepted: bool,
    error: Option<String>,
    // Bookkeeping.
    accepted: u64,
    proposed: u64,
    reverse_rejects: u64,
    tier_counts: [u64; 3],
}

impl KrylovMagnus {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let h = if params[0].is_finite() {
            params[0].clamp(0.02, 2.0)
        } else {
            0.5
        };
        let n = if params[1].is_finite() {
            params[1].clamp(1.0, 40.0) as usize
        } else {
            8
        };
        // All three tiers cover the same integration time; the curvature gates follow the
        // leapfrog stability limit for step h (σ·h² ≲ 2) as in the paper's calibration.
        let tau_1 = 2.0 / (h * h);
        let cfg = SpatialJitKmConfig {
            n_chains: 1,
            h_fast: h,
            n_fast: n,
            h_mid: 0.5 * h,
            n_mid: 2 * n,
            h_stiff: h,
            n_stiff: n,
            krylov_rank: 2,
            tau_1,
            tau_2: (8.0 * tau_1).max(10.0 / (h * h)),
            delta_h_1: 0.75,
            delta_h_2: 1.5,
            anchor_sigma: 0.75 * (n as f64 * h).max(0.75),
            ..SpatialJitKmConfig::default()
        };
        let q = o.target.init_point();
        let draws = Draws::new(DrawKind::Markov);
        Self {
            cfg,
            free: Oracle::new(o.target.clone()),
            q,
            p: [f64::NAN; 2],
            draws,
            stage: Stage::Ready,
            tier: SpatialTier::Tier1FastMixed,
            rev_tier: SpatialTier::Tier1FastMixed,
            log_alpha: 0.0,
            sigma0: 0.0,
            traj: Traj::default(),
            ghosts: Vec::new(),
            anchor: None,
            start: q,
            p0: [0.0; 2],
            revealed: 0,
            last_accepted: true,
            error: None,
            accepted: 0,
            proposed: 0,
            reverse_rejects: 0,
            tier_counts: [0; 3],
        }
    }

    /// One engine transition, then the unmetered replay used for drawing.
    fn transition(&mut self, o: &Oracle, rng: &mut Rng) {
        if !self.p[0].is_finite() {
            self.p = [rng.normal(), rng.normal()];
        }
        let mut sub = Substream::new(rng.next_u64(), PhaseDomain::Production, 0, self.proposed);
        let pre = sub.clone();
        let (q, p) = (self.q, self.p);
        let mut eval = NmxTarget::new(o).eval();
        let out = match spatial_jit_km_step(&mut eval, &q, &p, &S, &self.cfg, &mut sub) {
            Ok(out) => out,
            Err(e) => {
                self.error = Some(e.to_string());
                self.p = [f64::NAN; 2];
                self.last_accepted = false;
                self.traj = Traj::default();
                self.stage = Stage::Done;
                return;
            }
        };
        self.error = None;
        self.start = q;
        self.p0 = p;
        self.tier = out.forward_tier;
        self.rev_tier = out.reverse_tier;
        self.log_alpha = out.log_accept_ratio;
        self.last_accepted = out.accepted;
        self.proposed += 1;
        self.tier_counts[tier_index(out.forward_tier)] += 1;
        if out.accepted {
            self.accepted += 1;
            self.q = [out.q_next[0], out.q_next[1]];
        }
        if !out.reverse_tier_matched {
            self.reverse_rejects += 1;
        }
        self.p = [out.p_next[0], out.p_next[1]];
        self.replay(q, p, pre);
    }

    fn replay(&mut self, q: [f64; 2], p: [f64; 2], mut pre: Substream) {
        let free = &self.free;
        let c = &self.cfg;
        self.sigma0 =
            eval_curvature_proxy(&mut NmxTarget::new(free).eval(), &q, &S, LowPrecision::Bf16).unwrap_or(f64::INFINITY);
        self.ghosts.clear();
        self.anchor = None;
        let t1 = (self.sigma0 <= c.tau_1).then(|| leapfrog(free, q, p, c.h_fast, c.n_fast, true));
        let t2 = (self.sigma0 <= c.tau_2).then(|| leapfrog(free, q, p, c.h_mid, c.n_mid, false));
        self.traj = match self.tier {
            SpatialTier::Tier1FastMixed => t1.unwrap_or_default(),
            SpatialTier::Tier2MidFp64 => {
                self.ghosts.extend(t1);
                t2.unwrap_or_default()
            }
            SpatialTier::Tier3StiffKrylovMagnus => {
                self.ghosts.extend(t1);
                self.ghosts.extend(t2);
                let c_a = 0.5 * c.n_stiff as f64 * c.h_stiff;
                let mu = midpoint_anchor_mean(&q, &p, &S, c_a);
                let a = [
                    mu[0] + c.anchor_sigma * pre.normal_f64(),
                    mu[1] + c.anchor_sigma * pre.normal_f64(),
                ];
                let an = Anchor::build(free, a);
                let tr = an.replay(free, q, p, c.h_stiff, c.n_stiff);
                self.anchor = Some(an);
                tr
            }
        };
        self.revealed = 0;
        self.stage = Stage::Reveal;
    }

    fn proposal(&self) -> Option<[f64; 2]> {
        self.traj.end
    }
}

impl Sampler for KrylovMagnus {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Ready | Stage::Done => {
                self.transition(o, rng);
                if self.stage == Stage::Done {
                    self.draws.push(self.q, 1.0);
                    return true;
                }
                false
            }
            Stage::Reveal => {
                if self.revealed < self.traj.step_ends.len() {
                    self.revealed += 1;
                    return false;
                }
                self.draws.push(self.q, 1.0);
                self.stage = Stage::Done;
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(format!("Engine refused the step: {e}"), Tone::Warning);
        }
        match self.stage {
            Stage::Ready => Phase::new("Ready", Tone::Idle),
            Stage::Reveal if self.revealed == 0 => {
                let gate = match self.tier {
                    SpatialTier::Tier1FastMixed => format!("σ = {:.1} ≤ τ₁", self.sigma0),
                    SpatialTier::Tier2MidFp64 if self.sigma0 <= self.cfg.tau_1 => {
                        format!("σ = {:.1}, tier 1 failed its energy or curvature guard", self.sigma0)
                    }
                    SpatialTier::Tier2MidFp64 => format!("σ = {:.1} > τ₁", self.sigma0),
                    SpatialTier::Tier3StiffKrylovMagnus if self.sigma0 > self.cfg.tau_2 => {
                        format!("σ = {:.0} > τ₂", self.sigma0)
                    }
                    SpatialTier::Tier3StiffKrylovMagnus => {
                        format!("σ = {:.1}, leapfrog tiers failed their guards", self.sigma0)
                    }
                };
                Phase::new(
                    format!("Engine routed to {} ({gate})", tier_name(self.tier)),
                    Tone::Secondary,
                )
            }
            Stage::Reveal => Phase::new(
                format!(
                    "{}: step {}/{} (replayed for display)",
                    tier_name(self.tier),
                    self.revealed,
                    self.traj.step_ends.len()
                ),
                Tone::Active,
            ),
            Stage::Done if self.last_accepted => Phase::new(
                format!(
                    "Accepted ({}), α = {:.0}%",
                    tier_name(self.tier),
                    100.0 * self.log_alpha.min(0.0).exp()
                ),
                Tone::Good,
            ),
            Stage::Done if self.tier != self.rev_tier => Phase::new(
                format!(
                    "Rejected: the reversed move lands in {}, so the step bounces",
                    tier_name(self.rev_tier)
                ),
                Tone::Bad,
            ),
            Stage::Done => Phase::new(
                format!(
                    "Rejected ({}), α = {:.0}%",
                    tier_name(self.tier),
                    100.0 * self.log_alpha.min(0.0).exp()
                ),
                Tone::Bad,
            ),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let rate = if self.proposed > 0 {
            self.accepted as f64 / self.proposed as f64
        } else {
            0.0
        };
        out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * rate)));
        let tot = self.proposed.max(1) as f64;
        out.push(Metric::new(
            "Tiers 1 / 2 / 3",
            format!(
                "{:.0}% / {:.0}% / {:.0}%",
                100.0 * self.tier_counts[0] as f64 / tot,
                100.0 * self.tier_counts[1] as f64 / tot,
                100.0 * self.tier_counts[2] as f64 / tot
            ),
        ));
        out.push(Metric::new(
            "Curvature gates τ₁ / τ₂",
            format!("{:.0} / {:.0}", self.cfg.tau_1, self.cfg.tau_2),
        ));
        out.push(Metric::new(
            "Step h × n",
            format!("{:.2} × {}", self.cfg.h_stiff, self.cfg.n_stiff),
        ));
        out.push(Metric::new("Reverse-tier bounces", format!("{}", self.reverse_rejects)));
    }

    fn scene(&self, s: &mut Scene) {
        for g in &self.ghosts {
            s.dashed(Ink::Ghost, &g.pts, 1.1, 0.45);
        }
        if let Some(an) = &self.anchor {
            if let Some((c, l)) = an.ellipse() {
                s.ellipse(Ink::Frame, c, l, 1.0, 0.7, flag::DASHED);
                s.ellipse(Ink::Frame, c, l, 2.0, 0.35, flag::DASHED);
            }
            s.ring(Ink::Focus, an.a, 7.0, 0.95);
            s.label(Ink::Focus, an.a, "anchor a");
            s.dashed(Ink::Focus, &[self.start[0], self.start[1], an.a[0], an.a[1]], 1.0, 0.5);
        }
        if self.stage != Stage::Ready && !self.traj.pts.is_empty() {
            let upto = if self.stage == Stage::Done || self.traj.step_ends.is_empty() {
                self.traj.pts.len() / 2
            } else if self.revealed == 0 {
                1
            } else {
                self.traj.step_ends[self.revealed - 1]
            };
            let shown = &self.traj.pts[..2 * upto.max(1)];
            let ink = match self.stage {
                Stage::Done if self.last_accepted => Ink::Accept,
                Stage::Done => Ink::Reject,
                _ => Ink::Primary,
            };
            s.path(ink, shown, 2.0, 0.95);
            let kicks_shown = if self.stage == Stage::Done {
                self.traj.kicks.len() / 4
            } else {
                2 * self.revealed
            };
            for k in self.traj.kicks.chunks_exact(4).take(kicks_shown) {
                if (k[2] * k[2] + k[3] * k[3]).sqrt() > 1e-3 {
                    s.arrow(
                        Ink::Field,
                        [k[0], k[1]],
                        [k[0] + 0.6 * k[2], k[1] + 0.6 * k[3]],
                        1.2,
                        0.8,
                    );
                }
            }
            if self.stage == Stage::Reveal && self.revealed == 0 {
                let p = self.p0;
                s.arrow(
                    Ink::Focus,
                    self.start,
                    [self.start[0] + 0.3 * p[0], self.start[1] + 0.3 * p[1]],
                    1.6,
                    0.9,
                );
            }
            if self.stage == Stage::Done {
                let (ink, at) = if self.last_accepted {
                    (Ink::Accept, Some(self.q))
                } else {
                    (Ink::Reject, self.proposal())
                };
                if let Some(at) = at {
                    s.ring(ink, at, 7.0, 0.9);
                }
            }
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::hmc::Hmc;
    use crate::targets::{Target, TargetId};

    fn run(km: &mut KrylovMagnus, o: &Oracle, rng: &mut Rng, n: usize, mut each: impl FnMut(&KrylovMagnus)) {
        for _ in 0..n {
            while !km.step(o, rng) {
                if km.stage == Stage::Reveal && km.revealed == 0 {
                    each(km);
                }
            }
        }
    }

    #[test]
    fn replayed_path_ends_where_the_engine_moved() {
        for id in [TargetId::StiffGaussian, TargetId::Banana, TargetId::Funnel] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(5);
            let mut km = KrylovMagnus::new(&o, [f64::NAN, f64::NAN]);
            let mut checked = 0;
            run(&mut km, &o, &mut rng, 150, |k| {
                if k.last_accepted {
                    let end = k.proposal().expect("accepted step has an endpoint");
                    let d = ((end[0] - k.q[0]).powi(2) + (end[1] - k.q[1]).powi(2)).sqrt();
                    assert!(d < 1e-6, "{id:?} {:?}: replay {end:?} vs engine {:?}", k.tier, k.q);
                    checked += 1;
                }
            });
            assert!(checked > 30, "{id:?}: only {checked} accepted steps checked");
        }
    }

    #[test]
    fn km_beats_the_leapfrog_stability_limit_on_the_stiff_gaussian() {
        // σ_min = 0.1, so leapfrog needs ε < 0.2. Use ε = 0.5.
        let o = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut rng = Rng::new(11);
        let mut km = KrylovMagnus::new(&o, [0.5, 8.0]);
        run(&mut km, &o, &mut rng, 200, |_| {});
        let km_rate = km.accepted as f64 / km.proposed as f64;
        assert!(km_rate > 0.5, "KM acceptance {km_rate}");
        assert!(
            km.tier_counts[2] > 150,
            "expected tier 3 routing, got {:?}",
            km.tier_counts
        );

        let o2 = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut rng = Rng::new(11);
        let mut hmc = Hmc::new(&o2, [0.5, 8.0]);
        let mut acc = 0;
        let mut last = o2.target.init_point();
        for _ in 0..200 {
            while !hmc.step(&o2, &mut rng) {}
            let d = hmc.draws();
            let n = d.len();
            let q = [d.xyw[3 * (n - 1)], d.xyw[3 * (n - 1) + 1]];
            if q != last {
                acc += 1;
            }
            last = q;
        }
        assert!(acc < 5, "leapfrog HMC at ε = 0.5 should almost never accept, got {acc}");
    }

    #[test]
    fn mostly_fast_tiers_on_a_benign_target() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(3);
        let mut km = KrylovMagnus::new(&o, [0.25, 8.0]);
        run(&mut km, &o, &mut rng, 200, |_| {});
        assert!(km.tier_counts[0] + km.tier_counts[1] > 100, "{:?}", km.tier_counts);
    }
}
