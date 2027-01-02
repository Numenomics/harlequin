//! Quantum-Tunneling Ring-Polymer HMC, after harlequin project 40
//! (`projects/40_ring_polymer`).
//!
//! Lifts the state to `P` beads `Q = (q_0, ..., q_{P-1})` targeting the exact tempered product:
//!   `Π(Q) ∝ ∏_{k=0}^{P-1} π(q_k)^{β_k}`,   `β_0 = 1 > β_1 > ... > β_{P-1} = β_min`,
//! whose cold physical bead `q_0` has exact marginal `π`.
//!
//! Alternates two exact detailed-balance moves:
//! 1. Normal-mode Ring-Polymer HMC: evolves `(Q, P)` under periodic harmonic springs of stiffness
//!    `κ` via exact orthogonal normal-mode rotations sandwiched between half potential kicks,
//!    then checks Metropolis–Hastings against the exact uncoupled target Hamiltonian `H_target`.
//! 2. Adjacent bead-exchange sweeps: swaps `(k, k+1)` with acceptance
//!    `min(1, exp((β_k − β_{k+1})(log π(q_{k+1}) − log π(q_k))))` at zero oracle cost,
//!    transferring barrier crossings from hot beads down to `q_0`.

use crate::core::{at, chance, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{slider, Frame};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::{PI, TAU};

const BETA_MIN: f64 = 0.08;
const N_LEAPFROG: usize = 2;
const SWAP_SWEEPS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubStage {
    Ready,
    SpringHalf,
    SpringAccepted,
    SpringRejected,
    Exchanged,
}

pub struct RingPolymer {
    frame: Frame,
    n_beads: usize,
    kappa: f64,
    step_size: f64,
    betas: Vec<f64>,
    /// Eigenfrequencies `ω_m = sqrt(4 κ sin²(π m / P))` of the periodic ring Laplacian.
    omegas: Vec<f64>,
    /// Real orthonormal normal-mode basis `C` (row-major `P × P`, column `m` is mode `m`).
    c_mat: Vec<f64>,
    q: Vec<[f64; 2]>,
    lps: Vec<f64>,
    grads: Vec<[f64; 2]>,
    initialized: bool,
    stage: SubStage,
    // Active HMC trajectory state
    prop_q: Vec<[f64; 2]>,
    prop_p: Vec<[f64; 2]>,
    prop_lps: Vec<f64>,
    prop_grads: Vec<[f64; 2]>,
    h0: f64,
    eps_cur: f64,
    leap_done: usize,
    last_dh: f64,
    /// Pairs `(world_a, world_b)` that swapped on the last bead-exchange sweep.
    swapped_edges: Vec<f64>,
    last_swaps: usize,
    hmc_accepted: u64,
    hmc_proposed: u64,
    total_swaps: u64,
    total_swap_tries: u64,
    draws: Draws,
}

impl RingPolymer {
    /// `params[0]`: number of beads `P`; `params[1]`: spring stiffness `κ`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let frame = Frame::new(&o.target);
        let n_beads = slider(params[0], 8.0, 4.0, 12.0).round() as usize;
        let kappa = slider(params[1], 0.08, 0.0, 0.5);
        let betas: Vec<f64> = (0..n_beads)
            .map(|k| BETA_MIN.powf(k as f64 / (n_beads - 1).max(1) as f64))
            .collect();
        let (omegas, c_mat) = ring_normal_modes(n_beads, kappa);
        let u0 = frame.to_u(o.target.init_point());
        Self {
            frame,
            n_beads,
            kappa,
            step_size: 0.42,
            betas,
            omegas,
            c_mat,
            q: vec![u0; n_beads],
            lps: vec![0.0; n_beads],
            grads: vec![[0.0; 2]; n_beads],
            initialized: false,
            stage: SubStage::Ready,
            prop_q: vec![u0; n_beads],
            prop_p: vec![[0.0; 2]; n_beads],
            prop_lps: vec![0.0; n_beads],
            prop_grads: vec![[0.0; 2]; n_beads],
            h0: 0.0,
            eps_cur: 0.42,
            leap_done: 0,
            last_dh: 0.0,
            swapped_edges: Vec::new(),
            last_swaps: 0,
            hmc_accepted: 0,
            hmc_proposed: 0,
            total_swaps: 0,
            total_swap_tries: 0,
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
        let u0 = self.q[0];
        for k in 0..self.n_beads {
            let spread = if k == 0 { 0.0 } else { 0.45 / self.betas[k].sqrt() };
            let cand = [u0[0] + spread * rng.normal(), u0[1] + spread * rng.normal()];
            let (lp, g) = self.eval_u(o, cand);
            if lp.is_finite() && g[0].is_finite() && g[1].is_finite() {
                self.q[k] = cand;
                self.lps[k] = lp;
                self.grads[k] = g;
            } else {
                let (lp0, g0) = self.eval_u(o, u0);
                self.q[k] = u0;
                self.lps[k] = lp0;
                self.grads[k] = g0;
            }
        }
        self.initialized = true;
    }

    /// Exact symplectic evolution of the periodic ring-polymer harmonic springs in normal modes.
    fn spring_step(omegas: &[f64], c_mat: &[f64], q: &mut [[f64; 2]], p: &mut [[f64; 2]], dt: f64) {
        let n = omegas.len();
        let mut qm = vec![[0.0; 2]; n];
        let mut pm = vec![[0.0; 2]; n];
        for m in 0..n {
            for k in 0..n {
                let c = c_mat[k * n + m];
                qm[m][0] += c * q[k][0];
                qm[m][1] += c * q[k][1];
                pm[m][0] += c * p[k][0];
                pm[m][1] += c * p[k][1];
            }
        }
        for m in 0..n {
            let w = omegas[m];
            if w < 1e-12 {
                qm[m][0] += dt * pm[m][0];
                qm[m][1] += dt * pm[m][1];
            } else {
                let (sw, cw) = (w * dt).sin_cos();
                for d in 0..2 {
                    let q0 = qm[m][d];
                    let p0 = pm[m][d];
                    qm[m][d] = cw * q0 + (sw / w) * p0;
                    pm[m][d] = cw * p0 - (w * sw) * q0;
                }
            }
        }
        for k in 0..n {
            let (mut q0, mut q1, mut p0, mut p1) = (0.0, 0.0, 0.0, 0.0);
            for m in 0..n {
                let c = c_mat[k * n + m];
                q0 += c * qm[m][0];
                q1 += c * qm[m][1];
                p0 += c * pm[m][0];
                p1 += c * pm[m][1];
            }
            q[k] = [q0, q1];
            p[k] = [p0, p1];
        }
    }

    fn start_hmc(&mut self, rng: &mut Rng) {
        self.eps_cur = self.step_size * (0.85 + 0.30 * rng.uniform());
        let mut ke0 = 0.0;
        let mut pe0 = 0.0;
        for k in 0..self.n_beads {
            let pk = [rng.normal(), rng.normal()];
            ke0 += 0.5 * (pk[0] * pk[0] + pk[1] * pk[1]);
            pe0 -= self.betas[k] * self.lps[k];
            self.prop_q[k] = self.q[k];
            self.prop_p[k] = [
                pk[0] + 0.5 * self.eps_cur * self.betas[k] * self.grads[k][0],
                pk[1] + 0.5 * self.eps_cur * self.betas[k] * self.grads[k][1],
            ];
            self.prop_lps[k] = self.lps[k];
            self.prop_grads[k] = self.grads[k];
        }
        self.h0 = pe0 + ke0;
        self.leap_done = 0;
        self.swapped_edges.clear();
        self.last_swaps = 0;
    }

    fn advance_hmc(&mut self, o: &Oracle, rng: &mut Rng) {
        let eps = self.eps_cur;
        Self::spring_step(&self.omegas, &self.c_mat, &mut self.prop_q, &mut self.prop_p, eps);
        let mut ok = true;
        for k in 0..self.n_beads {
            let qk = self.prop_q[k];
            if !(qk[0].is_finite() && qk[1].is_finite()) {
                ok = false;
                break;
            }
            let (lp, g) = self.eval_u(o, qk);
            if !(lp.is_finite() && g[0].is_finite() && g[1].is_finite()) {
                ok = false;
                break;
            }
            self.prop_lps[k] = lp;
            self.prop_grads[k] = g;
        }
        self.leap_done += 1;
        if !ok {
            self.hmc_proposed += 1;
            self.last_dh = f64::INFINITY;
            self.stage = SubStage::SpringRejected;
            return;
        }
        if self.leap_done < N_LEAPFROG {
            for k in 0..self.n_beads {
                self.prop_p[k][0] += eps * self.betas[k] * self.prop_grads[k][0];
                self.prop_p[k][1] += eps * self.betas[k] * self.prop_grads[k][1];
            }
            self.stage = SubStage::SpringHalf;
            return;
        }
        // Final half-kick and exact MH check against uncoupled H_target(Q, P).
        let mut h1 = 0.0;
        for k in 0..self.n_beads {
            self.prop_p[k][0] += 0.5 * eps * self.betas[k] * self.prop_grads[k][0];
            self.prop_p[k][1] += 0.5 * eps * self.betas[k] * self.prop_grads[k][1];
            let pk = self.prop_p[k];
            h1 += -self.betas[k] * self.prop_lps[k] + 0.5 * (pk[0] * pk[0] + pk[1] * pk[1]);
        }
        let dh = h1 - self.h0;
        self.last_dh = dh;
        self.hmc_proposed += 1;
        if dh.is_finite() && (dh <= 0.0 || rng.uniform().ln() < -dh) {
            self.q.copy_from_slice(&self.prop_q);
            self.lps.copy_from_slice(&self.prop_lps);
            self.grads.copy_from_slice(&self.prop_grads);
            self.hmc_accepted += 1;
            self.stage = SubStage::SpringAccepted;
        } else {
            self.stage = SubStage::SpringRejected;
        }
    }

    fn exchange_sweeps(&mut self, rng: &mut Rng) {
        self.swapped_edges.clear();
        let mut swaps = 0usize;
        for _ in 0..SWAP_SWEEPS {
            for parity in 0..2 {
                let mut k = parity;
                while k + 1 < self.n_beads {
                    self.total_swap_tries += 1;
                    let log_alpha = (self.betas[k] - self.betas[k + 1]) * (self.lps[k + 1] - self.lps[k]);
                    if log_alpha >= 0.0 || rng.uniform().ln() < log_alpha {
                        let a = self.frame.to_x(self.q[k]);
                        let b = self.frame.to_x(self.q[k + 1]);
                        self.swapped_edges.extend_from_slice(&[a[0], a[1], b[0], b[1]]);
                        self.q.swap(k, k + 1);
                        self.lps.swap(k, k + 1);
                        self.grads.swap(k, k + 1);
                        swaps += 1;
                        self.total_swaps += 1;
                    }
                    k += 2;
                }
            }
        }
        self.last_swaps = swaps;
        self.stage = SubStage::Exchanged;
        self.draws.push(self.frame.to_x(self.q[0]), 1.0);
    }

    fn centroid(&self, beads: &[[f64; 2]]) -> [f64; 2] {
        let mut c = [0.0; 2];
        let inv = 1.0 / beads.len() as f64;
        for b in beads {
            c[0] += b[0] * inv;
            c[1] += b[1] * inv;
        }
        c
    }
}

/// Real orthonormal eigendecomposition of the periodic P-bead ring Laplacian with stiffness κ.
fn ring_normal_modes(p: usize, kappa: f64) -> (Vec<f64>, Vec<f64>) {
    let mut omegas = vec![0.0; p];
    let mut c = vec![0.0; p * p];
    let inv_sqrt_p = 1.0 / (p as f64).sqrt();
    let sqrt_2_over_p = (2.0 / p as f64).sqrt();

    // Mode 0: centroid (eigenvalue 0)
    for k in 0..p {
        c[k * p] = inv_sqrt_p;
    }
    let mut col = 1usize;
    let half = (p - 1) / 2;
    for m in 1..=half {
        let w = (4.0 * kappa).sqrt() * (PI * m as f64 / p as f64).sin().abs();
        omegas[col] = w;
        omegas[col + 1] = w;
        for k in 0..p {
            let ang = TAU * (m * k) as f64 / p as f64;
            c[k * p + col] = sqrt_2_over_p * ang.cos();
            c[k * p + col + 1] = sqrt_2_over_p * ang.sin();
        }
        col += 2;
    }
    if p % 2 == 0 {
        omegas[col] = (4.0 * kappa).sqrt();
        for k in 0..p {
            c[k * p + col] = if k % 2 == 0 { inv_sqrt_p } else { -inv_sqrt_p };
        }
    }
    (omegas, c)
}

impl Sampler for RingPolymer {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        self.ensure_init(o, rng);
        match self.stage {
            SubStage::Ready | SubStage::Exchanged => {
                self.start_hmc(rng);
                self.advance_hmc(o, rng);
                false
            }
            SubStage::SpringHalf => {
                self.advance_hmc(o, rng);
                false
            }
            SubStage::SpringAccepted | SubStage::SpringRejected => {
                self.exchange_sweeps(rng);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            SubStage::Ready => Phase::new("Ready", Tone::Idle),
            SubStage::SpringHalf => Phase::new(format!("Ring spring {}/{}", self.leap_done, N_LEAPFROG), Tone::Active),
            SubStage::SpringAccepted => Phase::new(format!("Ring accepted, ΔH = {:+.2}", self.last_dh), Tone::Good),
            SubStage::SpringRejected => Phase::new("Ring rejected", Tone::Bad),
            SubStage::Exchanged => Phase::new(format!("Bead swap ({} accepted)", self.last_swaps), Tone::Secondary),
        }
    }

    fn narrate(&self) -> Narration {
        let q0 = self.frame.to_x(self.q[0]);
        let ctr = self.frame.to_x(self.centroid(&self.q));
        let said = match self.stage {
            SubStage::Ready => Narration::new(
                "Ready to evolve ring polymer",
                format!("{} beads span β = 1.00 down to {:.2} around {}.", self.n_beads, BETA_MIN, at(q0)),
                "Harmonic springs couple the beads in normal-mode coordinates while bead swaps transfer barrier crossings from hot beads to the cold physical bead q₀.",
            ),
            SubStage::SpringHalf => Narration::new(
                "Normal-mode spring rotation",
                format!("Rotated {} beads in the periodic Laplacian eigenbasis (κ = {:.2}).", self.n_beads, self.kappa),
                "Normal-mode splitting integrates the harmonic necklace analytically so all beads drift and vibrate symplectically.",
            ),
            SubStage::SpringAccepted | SubStage::SpringRejected => {
                let ok = self.stage == SubStage::SpringAccepted;
                Narration::new(
                    if ok { "Accepted ring-polymer trajectory" } else { "Rejected ring-polymer trajectory" },
                    format!(
                        "Tempered target Hamiltonian shifted by ΔH = {} (α = {}).",
                        if self.last_dh.is_finite() { signed(self.last_dh) } else { "∞".into() },
                        chance(-self.last_dh)
                    ),
                    "Checking the symplectic proposal against the uncoupled product Π_k π(q_k)^{β_k} guarantees exact marginal π on bead 0 for any spring stiffness κ.",
                )
            }
            SubStage::Exchanged => Narration::new(
                "Adjacent bead-exchange sweep",
                format!("{} adjacent temperature swaps accepted at zero oracle cost; recorded cold bead q₀ = {}.", self.last_swaps, at(q0)),
                "Swapping cached densities between adjacent temperatures lets hot beads pull the physical bead across low-density chasms.",
            ),
        };
        said.fact("Physical bead q₀", at(q0))
            .fact("Centroid", at(ctr))
            .fact("Beads / κ", format!("{} / {:.2}", self.n_beads, self.kappa))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let hmc_r = if self.hmc_proposed > 0 { self.hmc_accepted as f64 / self.hmc_proposed as f64 } else { 0.0 };
        let sw_r = if self.total_swap_tries > 0 { self.total_swaps as f64 / self.total_swap_tries as f64 } else { 0.0 };
        out.push(Metric::new("HMC accept", format!("{:.0}%", 100.0 * hmc_r)));
        out.push(Metric::new("Swap rate", format!("{:.0}%", 100.0 * sw_r)));
        out.push(Metric::new("Beads / κ", format!("{} / {:.2}", self.n_beads, self.kappa)));
    }

    fn scene(&self, s: &mut Scene) {
        let active_beads = if self.stage == SubStage::SpringHalf { &self.prop_q } else { &self.q };
        let world: Vec<[f64; 2]> = active_beads.iter().map(|&u| self.frame.to_x(u)).collect();
        let ctr = self.frame.to_x(self.centroid(active_beads));

        // Spokes from centroid to each bead (batched SEGS).
        let mut spokes = Vec::with_capacity(4 * world.len());
        for p in &world {
            spokes.extend_from_slice(&[ctr[0], ctr[1], p[0], p[1]]);
        }
        s.segments(Ink::Frame, &spokes, 1.0, 0.35);

        // Closed ring-polymer necklace polygon.
        let mut ring_xy = Vec::with_capacity(2 * world.len());
        for p in &world {
            ring_xy.extend_from_slice(p);
        }
        let ring_ink = match self.stage {
            SubStage::SpringAccepted => Ink::Accept,
            SubStage::SpringRejected => Ink::Reject,
            _ => Ink::Secondary,
        };
        s.path_flags(ring_ink, &ring_xy, 1.8, 0.85, flag::CLOSED);

        // Flash accepted swap chords during bead exchange.
        if self.stage == SubStage::Exchanged && !self.swapped_edges.is_empty() {
            s.segments(Ink::Accept, &self.swapped_edges, 2.4, 0.9);
        }

        // Hot beads vs intermediate beads as batched dots.
        let mid = world.len() / 2;
        let warm: Vec<f64> = world[1..mid.max(1)].iter().flat_map(|p| *p).collect();
        let hot: Vec<f64> = world[mid.max(1)..].iter().flat_map(|p| *p).collect();
        if !warm.is_empty() {
            s.dots(Ink::Focus, &warm, 3.3, 0.85);
        }
        if !hot.is_empty() {
            s.dots(Ink::Secondary, &hot, 2.8, 0.8);
        }
        s.ring(Ink::Frame, ctr, 5.0, 0.75);
        s.marker(Ink::Primary, world[0], 5.5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn ring_normal_modes_are_orthonormal_and_spring_step_conserves_energy() {
        for p in [4, 7, 8, 12] {
            let kappa = 0.15;
            let (omegas, c) = ring_normal_modes(p, kappa);
            // Orthonormality C^T C = I
            for i in 0..p {
                for j in 0..p {
                    let dot: f64 = (0..p).map(|k| c[k * p + i] * c[k * p + j]).sum();
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-12, "p={p} ({i},{j}) dot={dot}");
                }
            }
            assert!(omegas[0].abs() < 1e-14);
        }

        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let rp = RingPolymer::new(&o, [8.0, 0.25]);
        let mut rng = Rng::new(7);
        let mut q: Vec<[f64; 2]> = (0..8).map(|_| [rng.normal(), rng.normal()]).collect();
        let mut p: Vec<[f64; 2]> = (0..8).map(|_| [rng.normal(), rng.normal()]).collect();
        let spring_energy = |q: &[[f64; 2]], p: &[[f64; 2]]| -> f64 {
            let mut e = 0.0;
            for k in 0..q.len() {
                let kn = (k + 1) % q.len();
                let dx = q[kn][0] - q[k][0];
                let dy = q[kn][1] - q[k][1];
                e += 0.5 * rp.kappa * (dx * dx + dy * dy) + 0.5 * (p[k][0] * p[k][0] + p[k][1] * p[k][1]);
            }
            e
        };
        let e0 = spring_energy(&q, &p);
        RingPolymer::spring_step(&rp.omegas, &rp.c_mat, &mut q, &mut p, 0.5);
        let e1 = spring_energy(&q, &p);
        assert!((e1 - e0).abs() < 1e-12, "free spring energy drift: {e0} -> {e1}");
    }
}
