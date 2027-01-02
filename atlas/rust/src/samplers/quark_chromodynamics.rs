//! SU(3) Quark Color-Confinement & Spin-Exchange Sampler, after harlequin project 128
//! (`projects/128_quark_chromodynamics`).
//!
//! Groups 12 chains into `B = 4` Red–Green–Blue baryon triplets `(q_R, q_G, q_B)` targeting
//! the exact product posterior `∏_{i=1}^{12} π(q_i)`. Sweeping through active color
//! `c ∈ {R, G, B}` while freezing the 8 complementary quarks `(c1, c2)`:
//! 1. Pairs frozen complementary quarks into 4 locally confined diquarks `(p_a, p_b)` whose
//!    separation `δ = p_a − p_b` defines a symmetric local preconditioner
//!    `L_b(v) = s_AF ⊙ v + γ_tube (δ̂ᵀ v) δ̂` (constant along the active leapfrog trajectory!).
//! 2. Runs 2-step volume-preserving and time-reversible HMC in that complementary-diquark metric with exact MH check.
//! 3. On alternating sweeps, proposes involutive gluon spin-flip reflections
//!    `q' = 2 μ_diquark − q` (`|det(-I)| = 1`) across intra- or inter-baryon diquark midpoints.

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{slider, Frame};
use crate::scene::{Ink, Scene};

const BARYONS: usize = 4;
const COLORS: usize = 3;
const N_LEAP: usize = 2;

pub struct QuarkChromodynamics {
    frame: Frame,
    tube_gain_scale: f64,
    eps_base: f64,
    /// `[color][baryon]` in frame coordinates.
    q: [[[f64; 2]; BARYONS]; COLORS],
    lp: [[f64; BARYONS]; COLORS],
    grad: [[[f64; 2]; BARYONS]; COLORS],
    spins: [[i8; BARYONS]; COLORS],
    initialized: bool,
    active_color: usize,
    sweep: u64,
    last_emit_baryon: usize,
    /// Last sweep visuals (in world coordinates): active flux-tube chords and quark moves.
    flux_tubes: Vec<f64>,
    moves_ok: Vec<f64>,
    moves_rej: Vec<f64>,
    reflections: Vec<f64>,
    hmc_acc: u64,
    hmc_try: u64,
    refl_acc: u64,
    refl_try: u64,
    draws: Draws,
}

impl QuarkChromodynamics {
    /// `params[0]`: Cornell flux-tube gain `γ`; `params[1]`: leapfrog step size `ε`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let u0 = frame.to_u(o.target.init_point());
        Self {
            frame,
            tube_gain_scale: slider(params[0], 0.42, 0.0, 1.2),
            eps_base: slider(params[1], 0.34, 0.1, 0.7),
            q: [[u0; BARYONS]; COLORS],
            lp: [[0.0; BARYONS]; COLORS],
            grad: [[[0.0; 2]; BARYONS]; COLORS],
            spins: [[1; BARYONS]; COLORS],
            initialized: false,
            active_color: 0,
            sweep: 0,
            last_emit_baryon: 0,
            flux_tubes: Vec::new(),
            moves_ok: Vec::new(),
            moves_rej: Vec::new(),
            reflections: Vec::new(),
            hmc_acc: 0,
            hmc_try: 0,
            refl_acc: 0,
            refl_try: 0,
            draws: Draws::new(DrawKind::Markov),
        }
    }

    fn eval_u(&self, o: &Oracle, u: [f64; 2]) -> (f64, [f64; 2]) {
        let x = self.frame.to_x(u);
        let (lp, gx) = o.lp_grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        (lp, [gx[0] * (x1[0] - x[0]), gx[1] * (x1[1] - x[1])])
    }

    fn ensure_init(&mut self, o: &Oracle, rng: &mut Rng) {
        if self.initialized {
            return;
        }
        let u0 = self.q[0][0];
        let (lp0, g0) = self.eval_u(o, u0);
        for c in 0..COLORS {
            for b in 0..BARYONS {
                let cand = [u0[0] + 1.1 * rng.normal(), u0[1] + 1.1 * rng.normal()];
                let (lp, g) = self.eval_u(o, cand);
                if lp.is_finite() && g[0].is_finite() && g[1].is_finite() {
                    self.q[c][b] = cand;
                    self.lp[c][b] = lp;
                    self.grad[c][b] = g;
                } else {
                    self.q[c][b] = u0;
                    self.lp[c][b] = lp0;
                    self.grad[c][b] = g0;
                }
                self.spins[c][b] = if rng.uniform() < 0.5 { -1 } else { 1 };
            }
        }
        self.initialized = true;
    }

    /// Symmetric rank-1 flux-tube operator `L(v) = scales ⊙ v + gain * (dir · v) dir`.
    fn apply_qcd_op(v: [f64; 2], scales: [f64; 2], dir: [f64; 2], gain: f64) -> [f64; 2] {
        let proj = dir[0] * v[0] + dir[1] * v[1];
        [
            scales[0] * v[0] + gain * proj * dir[0],
            scales[1] * v[1] + gain * proj * dir[1],
        ]
    }
}

impl Sampler for QuarkChromodynamics {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        self.ensure_init(o, rng);

        let c = self.active_color;
        let c1 = (c + 1) % COLORS;
        let c2 = (c + 2) % COLORS;

        // Collect 8 frozen complementary quarks (zero dependence on active color c).
        let mut pool = [[0.0; 2]; 2 * BARYONS];
        for b in 0..BARYONS {
            pool[b] = self.q[c1][b];
            pool[BARYONS + b] = self.q[c2][b];
        }
        let mut mean = [0.0; 2];
        for p in &pool {
            mean[0] += p[0] / (2 * BARYONS) as f64;
            mean[1] += p[1] / (2 * BARYONS) as f64;
        }
        let mut pool_var = [0.02; 2];
        for p in &pool {
            pool_var[0] += (p[0] - mean[0]).powi(2) / (2 * BARYONS) as f64;
            pool_var[1] += (p[1] - mean[1]).powi(2) / (2 * BARYONS) as f64;
        }

        // Sort frozen pool along its dominant variance axis to form 4 locally confined diquarks.
        let axis = usize::from(pool_var[1] > pool_var[0]);
        let mut order: [usize; 2 * BARYONS] = [0, 1, 2, 3, 4, 5, 6, 7];
        order.sort_by(|&a, &b| pool[a][axis].total_cmp(&pool[b][axis]));
        let mut dq_a = [[0.0; 2]; BARYONS];
        let mut dq_b = [[0.0; 2]; BARYONS];
        self.flux_tubes.clear();
        for k in 0..BARYONS {
            dq_a[k] = pool[order[2 * k]];
            dq_b[k] = pool[order[2 * k + 1]];
            let wa = self.frame.to_x(dq_a[k]);
            let wb = self.frame.to_x(dq_b[k]);
            self.flux_tubes.extend_from_slice(&[wa[0], wa[1], wb[0], wb[1]]);
        }

        self.moves_ok.clear();
        self.moves_rej.clear();
        self.reflections.clear();
        let do_reflection = (self.sweep % 2) == 0;

        for b in 0..BARYONS {
            // Assign independent random confined diquark channel.
            let ch = (rng.uniform() * BARYONS as f64) as usize % BARYONS;
            let delta = [dq_a[ch][0] - dq_b[ch][0], dq_a[ch][1] - dq_b[ch][1]];
            let scales = [
                (0.82 * 0.5 * delta[0] * delta[0] + 0.18 * pool_var[0]).sqrt().clamp(0.02, 6.5),
                (0.82 * 0.5 * delta[1] * delta[1] + 0.18 * pool_var[1]).sqrt().clamp(0.02, 6.5),
            ];
            let d_norm = delta[0].hypot(delta[1]);
            let dir = if d_norm > 1e-10 { [delta[0] / d_norm, delta[1] / d_norm] } else { [1.0, 0.0] };
            let gain = (self.tube_gain_scale * d_norm / 2.0f64.sqrt()).clamp(0.0, 2.5);
            let eps = self.eps_base * (0.55 + 0.80 * rng.uniform());

            // (1) 2-step symplectic HMC in frozen complementary-diquark metric.
            let x0 = self.q[c][b];
            let lp0 = self.lp[c][b];
            let g0 = self.grad[c][b];
            let u0 = [rng.normal(), rng.normal()];
            let f0 = Self::apply_qcd_op(g0, scales, dir, gain);
            let mut q_cur = x0;
            let mut u = [u0[0] + 0.5 * eps * f0[0], u0[1] + 0.5 * eps * f0[1]];
            let mut lp_cur = lp0;
            let mut g_cur = g0;
            let mut ok = true;

            for lf in 0..N_LEAP {
                let vel = Self::apply_qcd_op(u, scales, dir, gain);
                q_cur = [q_cur[0] + eps * vel[0], q_cur[1] + eps * vel[1]];
                if !(q_cur[0].is_finite() && q_cur[1].is_finite()) {
                    ok = false;
                    break;
                }
                let (lpq, gq) = self.eval_u(o, q_cur);
                if !(lpq.is_finite() && gq[0].is_finite() && gq[1].is_finite()) {
                    ok = false;
                    break;
                }
                lp_cur = lpq;
                g_cur = gq;
                let fq = Self::apply_qcd_op(gq, scales, dir, gain);
                let kick = if lf + 1 < N_LEAP { eps } else { 0.5 * eps };
                u = [u[0] + kick * fq[0], u[1] + kick * fq[1]];
            }

            self.hmc_try += 1;
            let dh = if ok {
                (-lp_cur + 0.5 * (u[0] * u[0] + u[1] * u[1])) - (-lp0 + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1]))
            } else {
                f64::INFINITY
            };
            let wx0 = self.frame.to_x(x0);
            let wx1 = if ok { self.frame.to_x(q_cur) } else { wx0 };
            if dh.is_finite() && (dh <= 0.0 || rng.uniform().ln() < -dh) {
                self.q[c][b] = q_cur;
                self.lp[c][b] = lp_cur;
                self.grad[c][b] = g_cur;
                self.hmc_acc += 1;
                self.moves_ok.extend_from_slice(&[wx0[0], wx0[1], wx1[0], wx1[1]]);
            } else if ok {
                self.moves_rej.extend_from_slice(&[wx0[0], wx0[1], wx1[0], wx1[1]]);
            }

            // (2) Gluon spin-flip involutive reflection across frozen diquark midpoint.
            if do_reflection {
                self.refl_try += 1;
                let partner = if rng.uniform() < 0.5 { (b + 1) % BARYONS } else { b };
                let fulcrum = [
                    0.5 * (self.q[c1][partner][0] + self.q[c2][partner][0]),
                    0.5 * (self.q[c1][partner][1] + self.q[c2][partner][1]),
                ];
                let qx = self.q[c][b];
                let q_refl = [2.0 * fulcrum[0] - qx[0], 2.0 * fulcrum[1] - qx[1]];
                if q_refl[0].is_finite() && q_refl[1].is_finite() {
                    let (lpr, gr) = self.eval_u(o, q_refl);
                    let log_alpha = lpr - self.lp[c][b];
                    if lpr.is_finite() && gr[0].is_finite() && gr[1].is_finite() && (log_alpha >= 0.0 || rng.uniform().ln() < log_alpha) {
                        let wa = self.frame.to_x(qx);
                        let wb = self.frame.to_x(q_refl);
                        self.reflections.extend_from_slice(&[wa[0], wa[1], wb[0], wb[1]]);
                        self.q[c][b] = q_refl;
                        self.lp[c][b] = lpr;
                        self.grad[c][b] = gr;
                        self.spins[c][b] = -self.spins[c][b];
                        self.refl_acc += 1;
                    }
                }
            }
        }

        // Publish one quark from the updated color sector (exact marginal π).
        let emit_b = (self.sweep as usize) % BARYONS;
        self.last_emit_baryon = emit_b;
        self.draws.push(self.frame.to_x(self.q[c][emit_b]), 1.0);
        self.active_color = (c + 1) % COLORS;
        if self.active_color == 0 {
            self.sweep += 1;
        }
        true
    }

    fn phase(&self) -> Phase {
        if !self.initialized {
            return Phase::new("Ready", Tone::Idle);
        }
        let prev = (self.active_color + COLORS - 1) % COLORS;
        let name = ["Red", "Green", "Blue"][prev];
        Phase::new(format!("{name} quark sweep"), Tone::Active)
    }

    fn narrate(&self) -> Narration {
        if !self.initialized {
            return Narration::new(
                "Ready to sweep SU(3) baryon triplets",
                "Twelve walkers form 4 Red–Green–Blue triangles; each color updates conditioned on the 8 frozen complementary quarks.",
                "Because the diquark metric and midpoint fulcrums depend only on frozen complementary colors, volume-preserving, time-reversible HMC and midpoint reflections satisfy exact product invariance.",
            );
        }
        let prev = (self.active_color + COLORS - 1) % COLORS;
        let name = ["Red", "Green", "Blue"][prev];
        let n_refl = self.reflections.len() / 4;
        let emit_b = self.last_emit_baryon;
        Narration::new(
            format!("Swept {name} color sector"),
            format!(
                "Updated 4 {name} quarks using 4 frozen diquark flux tubes and accepted {n_refl} gluon midpoint reflections; recorded {}.",
                at(self.frame.to_x(self.q[prev][emit_b]))
            ),
            "Diquark separation shrinks local step scales inside narrow throats (asymptotic freedom) and stretches proposals along the flux-tube chord in wide regions.",
        )
        .fact("Active color", name)
        .fact("Flux-tube gain γ", format!("{:.2}", self.tube_gain_scale))
        .fact("Reflections accepted", format!("{n_refl}"))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let h_r = if self.hmc_try > 0 { self.hmc_acc as f64 / self.hmc_try as f64 } else { 0.0 };
        let r_r = if self.refl_try > 0 { self.refl_acc as f64 / self.refl_try as f64 } else { 0.0 };
        out.push(Metric::new("HMC accept", format!("{:.0}%", 100.0 * h_r)));
        out.push(Metric::new("Spin-flip accept", format!("{:.0}%", 100.0 * r_r)));
        out.push(Metric::new("Walkers", "12 (4 RGB)"));
    }

    fn scene(&self, s: &mut Scene) {
        // 4 RGB baryon triangles (batched SEGS).
        let mut tri_segs = Vec::with_capacity(4 * 3 * BARYONS);
        for b in 0..BARYONS {
            let pr = self.frame.to_x(self.q[0][b]);
            let pg = self.frame.to_x(self.q[1][b]);
            let pb = self.frame.to_x(self.q[2][b]);
            tri_segs.extend_from_slice(&[pr[0], pr[1], pg[0], pg[1]]);
            tri_segs.extend_from_slice(&[pg[0], pg[1], pb[0], pb[1]]);
            tri_segs.extend_from_slice(&[pb[0], pb[1], pr[0], pr[1]]);
        }
        s.segments(Ink::Frame, &tri_segs, 1.1, 0.45);

        // Glowing frozen complementary diquark flux tubes.
        if !self.flux_tubes.is_empty() {
            s.segments(Ink::Focus, &self.flux_tubes, 2.0, 0.8);
        }
        if !self.moves_rej.is_empty() {
            s.segments(Ink::Reject, &self.moves_rej, 1.2, 0.55);
        }
        if !self.moves_ok.is_empty() {
            s.segments(Ink::Accept, &self.moves_ok, 1.8, 0.85);
        }
        if !self.reflections.is_empty() {
            s.segments(Ink::Secondary, &self.reflections, 2.1, 0.9);
        }

        // Color-coded quark dots (Red = Primary, Green = Accept, Blue = Secondary).
        let mut red = Vec::with_capacity(2 * BARYONS);
        let mut grn = Vec::with_capacity(2 * BARYONS);
        let mut blu = Vec::with_capacity(2 * BARYONS);
        for b in 0..BARYONS {
            red.extend_from_slice(&self.frame.to_x(self.q[0][b]));
            grn.extend_from_slice(&self.frame.to_x(self.q[1][b]));
            blu.extend_from_slice(&self.frame.to_x(self.q[2][b]));
        }
        s.dots(Ink::Primary, &red, 4.4, 0.95);
        s.dots(Ink::Accept, &grn, 4.4, 0.95);
        s.dots(Ink::Secondary, &blu, 4.4, 0.95);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qcd_flux_tube_operator_is_symmetric_and_spd() {
        let scales = [0.3, 1.4];
        let dir = [0.6, 0.8];
        let gain = 0.7;
        let u = [1.2, -0.5];
        let v = [-0.4, 0.9];
        let lu = QuarkChromodynamics::apply_qcd_op(u, scales, dir, gain);
        let lv = QuarkChromodynamics::apply_qcd_op(v, scales, dir, gain);
        let lhs = lu[0] * v[0] + lu[1] * v[1];
        let rhs = u[0] * lv[0] + u[1] * lv[1];
        assert!((lhs - rhs).abs() < 1e-14, "operator not symmetric: {lhs} vs {rhs}");
        assert!(lu[0] * u[0] + lu[1] * u[1] > 0.0, "operator not positive definite");
    }
}
