//! Enzymatic induced-fit and allosteric transition-state catalysis MCMC, after harlequin
//! project 144 (`projects/144_enzyme_allosteric_catalysis`).
//!
//! Hand-rolled 2D `[f64; 2]` teaching version written for Atlas. Before sampling begins, damped
//! Newton climbs and short pocket probes freeze each discovered well's conformational Cholesky
//! factor `(μ_k, L_k)` alongside a saddle-bridged Holo density `q_enz`. During sampling, an Apo
//! walker (targeting the unmodified posterior `log p`) alternates three reversible kernels:
//! conformation-preconditioned symplectic HMC, zero-extra-call Apo ↔ Holo replica exchange with
//! a catalyzed `(1 − λ) log p + λ log q_enz` walker, and Jacobian-corrected induced-fit
//! conformational jumps `y = μ_j + L_j H_α L_i⁻¹(x − μ_i)` that rotate and rescale shapes across
//! orthogonal cigars and curved pockets. Only Apo states are published as draws.

use crate::core::{mat, modes, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

const MAX_WELLS: usize = 8;
const LEAPFROGS_APO: usize = 5;
const LEAPFROGS_HOLO: usize = 3;
const RECENT: usize = 28;

#[derive(Clone, Debug)]
struct Well {
    mu: [f64; 2],
    cov: [[f64; 2]; 2],
    l: [f64; 3],
    log_det: f64,
    weight: f64,
}

#[derive(Clone, Debug)]
struct GaussianLobe {
    mu: [f64; 2],
    l: [f64; 3],
    log_det: f64,
    log_w: f64,
}

enum MoveVisual {
    None,
    IsoJump {
        from: [f64; 2],
        to: [f64; 2],
        pair: (usize, usize),
        accepted: bool,
    },
    AllostericSwap {
        apo_prev: [f64; 2],
        holo_prev: [f64; 2],
        accepted: bool,
    },
    Hmc {
        path: Vec<f64>,
        accepted: bool,
    },
}

pub struct EnzymeCatalysis {
    search: Option<modes::Search>,
    lam_holo: f64,
    iso_share: f64,
    wells: Vec<Well>,
    enz_lobes: Vec<GaussianLobe>,
    bridges: Vec<([f64; 2], [f64; 2])>,
    metric_bank: Vec<[f64; 3]>,
    q_apo: [f64; 2],
    lp_apo: f64,
    g_apo: [f64; 2],
    q_holo: [f64; 2],
    lp_holo_raw: f64,
    g_holo_raw: [f64; 2],
    draws: Draws,
    recent: Vec<f64>,
    last: MoveVisual,
    iso_stats: (u64, u64),
    swap_stats: (u64, u64),
    hmc_stats: (u64, u64),
    switches: u64,
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// transpose(L) * g for lower-triangular `L = [l00, l10, l11]`.
fn ltmul(l: [f64; 3], g: [f64; 2]) -> [f64; 2] {
    [l[0] * g[0] + l[1] * g[1], l[2] * g[1]]
}

/// Solve `L^T v = u` for lower-triangular `L = [l00, l10, l11]`.
fn ltsolve(l: [f64; 3], u: [f64; 2]) -> [f64; 2] {
    let v1 = u[1] / l[2];
    [(u[0] - l[1] * v1) / l[0], v1]
}

fn lobe_lp_grad(x: [f64; 2], lobe: &GaussianLobe) -> (f64, [f64; 2]) {
    let d = [x[0] - lobe.mu[0], x[1] - lobe.mu[1]];
    let z = mat::lsolve(lobe.l, d);
    let quad = z[0] * z[0] + z[1] * z[1];
    let lp = lobe.log_w - std::f64::consts::TAU.ln() - lobe.log_det - 0.5 * quad;
    let inv_d = ltsolve(lobe.l, z);
    (lp, [-inv_d[0], -inv_d[1]])
}

impl EnzymeCatalysis {
    /// `params[0]`: Holo transition-state catalysis weight λ ∈ [0.15, 0.85] (default 0.68);
    /// `params[1]`: share of steps attempting induced-fit isomerization ∈ [0.0, 0.85] (default 0.35).
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let lam_holo = if params[0].is_finite() {
            params[0].clamp(0.15, 0.85)
        } else {
            0.68
        };
        let iso_share = if params[1].is_finite() {
            params[1].clamp(0.0, 0.85)
        } else {
            0.35
        };

        let q = o.target.init_point();
        Self {
            search: Some(modes::Search::new(modes::grid_starts(o.target.bounds(), 5), 1.8)),
            lam_holo,
            iso_share,
            wells: vec![],
            enz_lobes: vec![],
            bridges: vec![],
            metric_bank: vec![],
            q_apo: q,
            lp_apo: 0.0,
            g_apo: [0.0; 2],
            q_holo: q,
            lp_holo_raw: 0.0,
            g_holo_raw: [0.0; 2],
            draws: Draws::new(DrawKind::Markov),
            recent: q.to_vec(),
            last: MoveVisual::None,
            iso_stats: (0, 0),
            swap_stats: (0, 0),
            hmc_stats: (0, 0),
            switches: 0,
        }
    }

    fn fit(&mut self, o: &Oracle, rng: &mut Rng, found: Vec<([f64; 2], f64)>) {
        let best = found.first().map_or(0.0, |m| m.1);

        let mut wells = Vec::new();
        for &(m_peak, lp_peak) in found.iter().filter(|m| best - m.1 < 13.5).take(MAX_WELLS) {
            let h = o.hessian(m_peak);
            let hess_cov = mat::cov_from_neg_hessian(h, 4e-3);
            let l_init = mat::chol(hess_cov).unwrap_or([0.4, 0.0, 0.4]);

            // Short 14-step local HMC pocket probe captures curved banana spread as well as cigars.
            let mut xw = m_peak;
            let (mut lpw, mut gw) = o.lp_grad(xw);
            let mut pts = vec![m_peak];
            for _ in 0..14 {
                let u0 = [rng.normal(), rng.normal()];
                let eps = 0.42;
                let mut u = [
                    u0[0] + 0.5 * eps * ltmul(l_init, gw)[0],
                    u0[1] + 0.5 * eps * ltmul(l_init, gw)[1],
                ];
                let mut q = xw;
                let mut lpq = lpw;
                let mut gq = gw;
                let mut fine = true;
                for lf in 0..2 {
                    let dq = mat::lmul(l_init, u);
                    q = [q[0] + eps * dq[0], q[1] + eps * dq[1]];
                    let (l_new, g_new) = o.lp_grad(q);
                    if !(l_new.is_finite() && g_new[0].is_finite() && g_new[1].is_finite()) {
                        fine = false;
                        break;
                    }
                    lpq = l_new;
                    gq = g_new;
                    let kick = ltmul(l_init, gq);
                    let c = if lf == 0 { eps } else { 0.5 * eps };
                    u = [u[0] + c * kick[0], u[1] + c * kick[1]];
                }
                let h0 = -lpw + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1]);
                let h1 = -lpq + 0.5 * (u[0] * u[0] + u[1] * u[1]);
                if fine && rng.uniform().ln() < h0 - h1 {
                    xw = q;
                    lpw = lpq;
                    gw = gq;
                }
                pts.push(xw);
            }

            let n_p = pts.len() as f64;
            let mu = [
                pts.iter().map(|p| p[0]).sum::<f64>() / n_p,
                pts.iter().map(|p| p[1]).sum::<f64>() / n_p,
            ];
            let mut emp = [[0.0; 2]; 2];
            for p in &pts {
                let dx = [p[0] - mu[0], p[1] - mu[1]];
                emp[0][0] += dx[0] * dx[0];
                emp[0][1] += dx[0] * dx[1];
                emp[1][1] += dx[1] * dx[1];
            }
            let denom = (n_p - 1.0).max(1.0);
            emp[0][0] /= denom;
            emp[0][1] /= denom;
            emp[1][0] = emp[0][1];
            emp[1][1] /= denom;

            let cov = [
                [
                    0.60 * emp[0][0] + 0.40 * hess_cov[0][0] + 0.015,
                    0.60 * emp[0][1] + 0.40 * hess_cov[0][1],
                ],
                [
                    0.60 * emp[1][0] + 0.40 * hess_cov[1][0],
                    0.60 * emp[1][1] + 0.40 * hess_cov[1][1] + 0.015,
                ],
            ];
            let l = mat::chol(cov).unwrap_or(l_init);
            let log_det = mat::log_det_l(l);
            wells.push(Well {
                mu,
                cov,
                l,
                log_det,
                weight: lp_peak + log_det,
            });
        }

        if wells.is_empty() {
            let mu = o.target.init_point();
            let cov = [[0.64, 0.0], [0.0, 0.64]];
            let l = [0.8, 0.0, 0.8];
            wells.push(Well {
                mu,
                cov,
                l,
                log_det: mat::log_det_l(l),
                weight: 0.0,
            });
        }

        // Normalize Laplace-volume free-energy weights across frozen wells.
        let mut max_lw = f64::NEG_INFINITY;
        for w in &wells {
            max_lw = max_lw.max(w.weight);
        }
        let mut sum_w = 0.0;
        for w in &mut wells {
            w.weight = (w.weight - max_lw).exp().max(0.03);
            sum_w += w.weight;
        }
        for w in &mut wells {
            w.weight /= sum_w;
        }

        // Assemble Holo active-site + transition-state saddle-bridge density q_enz.
        let mut enz_lobes = Vec::new();
        let mut bridges = Vec::new();
        let n_w = wells.len();
        let well_mass = if n_w >= 2 { 0.78 } else { 1.0 };
        for w in &wells {
            let l_broad = [1.20 * w.l[0], 1.20 * w.l[1], 1.20 * w.l[2]];
            enz_lobes.push(GaussianLobe {
                mu: w.mu,
                l: l_broad,
                log_det: mat::log_det_l(l_broad),
                log_w: (well_mass * w.weight).ln(),
            });
        }
        if n_w >= 2 {
            let n_pairs = (n_w * (n_w - 1)) / 2;
            let bw = (1.0 - well_mass) / n_pairs as f64;
            for i in 0..n_w {
                for j in (i + 1)..n_w {
                    let mid = [
                        0.5 * (wells[i].mu[0] + wells[j].mu[0]),
                        0.5 * (wells[i].mu[1] + wells[j].mu[1]),
                    ];
                    let d = [wells[j].mu[0] - wells[i].mu[0], wells[j].mu[1] - wells[i].mu[1]];
                    let cov_b = [
                        [
                            0.5 * (wells[i].cov[0][0] + wells[j].cov[0][0]) + 0.28 * d[0] * d[0] + 0.04,
                            0.5 * (wells[i].cov[0][1] + wells[j].cov[0][1]) + 0.28 * d[0] * d[1],
                        ],
                        [
                            0.5 * (wells[i].cov[1][0] + wells[j].cov[1][0]) + 0.28 * d[1] * d[0],
                            0.5 * (wells[i].cov[1][1] + wells[j].cov[1][1]) + 0.28 * d[1] * d[1] + 0.04,
                        ],
                    ];
                    if let Some(lb) = mat::chol(cov_b) {
                        enz_lobes.push(GaussianLobe {
                            mu: mid,
                            l: lb,
                            log_det: mat::log_det_l(lb),
                            log_w: bw.ln(),
                        });
                        bridges.push((wells[i].mu, wells[j].mu));
                    }
                }
            }
        }

        // State-independent preconditioner bank: scaled pocket Cholesky factors + fine isotropic metric.
        let mut metric_bank: Vec<[f64; 3]> = wells
            .iter()
            .map(|w| [0.55 * w.l[0], 0.55 * w.l[1], 0.55 * w.l[2]])
            .collect();
        metric_bank.push([0.22, 0.0, 0.22]);

        let q_apo = o.target.init_point();
        let (lp_apo, g_apo) = o.lp_grad(q_apo);
        let q_holo = wells[0].mu;
        let (lp_holo_raw, g_holo_raw) = o.lp_grad(q_holo);

        self.wells = wells;
        self.enz_lobes = enz_lobes;
        self.bridges = bridges;
        self.metric_bank = metric_bank;
        self.lp_apo = lp_apo;
        self.g_apo = g_apo;
        self.q_holo = q_holo;
        self.lp_holo_raw = lp_holo_raw;
        self.g_holo_raw = g_holo_raw;
    }

    fn nearest_well(&self, x: [f64; 2]) -> usize {
        let dist2 = |c: &[f64; 2]| (c[0] - x[0]).powi(2) + (c[1] - x[1]).powi(2);
        (0..self.wells.len())
            .min_by(|&a, &b| dist2(&self.wells[a].mu).total_cmp(&dist2(&self.wells[b].mu)))
            .unwrap_or(0)
    }

    fn enz_lp_grad(&self, x: [f64; 2]) -> (f64, [f64; 2]) {
        let mut lps = Vec::with_capacity(self.enz_lobes.len());
        let mut grads = Vec::with_capacity(self.enz_lobes.len());
        let mut total = f64::NEG_INFINITY;
        for lobe in &self.enz_lobes {
            let (lp, g) = lobe_lp_grad(x, lobe);
            total = log_add_exp(total, lp);
            lps.push(lp);
            grads.push(g);
        }
        let mut gx = 0.0;
        let mut gy = 0.0;
        for (lp, g) in lps.into_iter().zip(grads) {
            let r = (lp - total).exp();
            gx += r * g[0];
            gy += r * g[1];
        }
        (total, [gx, gy])
    }

    fn holo_lp_grad(&self, x: [f64; 2], lp_raw: f64, g_raw: [f64; 2]) -> (f64, [f64; 2]) {
        let (lq, gq) = self.enz_lp_grad(x);
        let a = 1.0 - self.lam_holo;
        let b = self.lam_holo;
        (
            a * lp_raw + b * lq,
            [a * g_raw[0] + b * gq[0], a * g_raw[1] + b * gq[1]],
        )
    }

    fn assignment_probs(&self, x: [f64; 2]) -> Vec<f64> {
        let k = self.wells.len();
        let mut lps = Vec::with_capacity(k);
        let mut max_lp = f64::NEG_INFINITY;
        for w in &self.wells {
            let lb = [1.30 * w.l[0], 1.30 * w.l[1], 1.30 * w.l[2]];
            let z = mat::lsolve(lb, [x[0] - w.mu[0], x[1] - w.mu[1]]);
            let lp = w.weight.ln() - mat::log_det_l(lb) - 0.5 * (z[0] * z[0] + z[1] * z[1]);
            max_lp = max_lp.max(lp);
            lps.push(lp);
        }
        let sum_e: f64 = lps.iter().map(|v| (v - max_lp).exp()).sum();
        let mut probs: Vec<f64> = lps
            .into_iter()
            .map(|v| 0.99 * (v - max_lp).exp() / sum_e.max(1e-300) + 0.01 / k as f64)
            .collect();
        let tot: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= tot;
        }
        probs
    }

    fn induced_fit_jump(&mut self, o: &Oracle, rng: &mut Rng) {
        let k = self.wells.len();
        let r_curr = self.assignment_probs(self.q_apo);

        let mut u_pick = rng.uniform();
        let mut src = k - 1;
        for (idx, &pr) in r_curr.iter().enumerate() {
            if u_pick <= pr {
                src = idx;
                break;
            }
            u_pick -= pr;
        }

        let rem_w = (1.0 - self.wells[src].weight).max(1e-12);
        let mut u_dst = rng.uniform() * rem_w;
        let mut dst = (src + 1) % k;
        for (idx, w) in self.wells.iter().enumerate() {
            if idx == src {
                continue;
            }
            if u_dst <= w.weight {
                dst = idx;
                break;
            }
            u_dst -= w.weight;
        }

        // 2D Householder reflection involution H_α = [[cos 2α, sin 2α], [sin 2α, -cos 2α]] (H_α⁻¹ = H_α, |det| = 1).
        let two_alpha = std::f64::consts::TAU * rng.uniform();
        let (s2, c2) = two_alpha.sin_cos();

        let dx = [
            self.q_apo[0] - self.wells[src].mu[0],
            self.q_apo[1] - self.wells[src].mu[1],
        ];
        let z = mat::lsolve(self.wells[src].l, dx);
        let z_ref = [c2 * z[0] + s2 * z[1], s2 * z[0] - c2 * z[1]];
        let dy = mat::lmul(self.wells[dst].l, z_ref);
        let prop = [self.wells[dst].mu[0] + dy[0], self.wells[dst].mu[1] + dy[1]];

        let (lp_prop, g_prop) = o.lp_grad(prop);
        let r_prop = self.assignment_probs(prop);
        let p_fwd = r_curr[src] * (self.wells[dst].weight / rem_w);
        let p_rev = r_prop[dst] * (self.wells[src].weight / (1.0 - self.wells[dst].weight).max(1e-12));
        let log_jac = self.wells[dst].log_det - self.wells[src].log_det;
        let log_alpha = (lp_prop - self.lp_apo) + (p_rev.ln() - p_fwd.ln()) + log_jac;

        let ok =
            lp_prop.is_finite() && g_prop[0].is_finite() && g_prop[1].is_finite() && rng.uniform().ln() < log_alpha;
        self.iso_stats.0 += 1;
        let prev = self.q_apo;
        if ok {
            self.iso_stats.1 += 1;
            if self.nearest_well(prop) != self.nearest_well(prev) {
                self.switches += 1;
            }
            self.q_apo = prop;
            self.lp_apo = lp_prop;
            self.g_apo = g_prop;
        }
        self.last = MoveVisual::IsoJump {
            from: prev,
            to: prop,
            pair: (src, dst),
            accepted: ok,
        };
    }

    fn hmc_and_allosteric_cycle(&mut self, o: &Oracle, rng: &mut Rng) {
        // 1. State-independent conformation-preconditioned symplectic HMC on Apo.
        let m_idx = (rng.uniform() * self.metric_bank.len() as f64) as usize % self.metric_bank.len();
        let l_mat = self.metric_bank[m_idx];
        let eps = 0.55 + 0.25 * rng.uniform();

        let u0 = [rng.normal(), rng.normal()];
        let h0 = -self.lp_apo + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1]);
        let mut q = self.q_apo;
        let mut path = q.to_vec();
        let kick0 = ltmul(l_mat, self.g_apo);
        let mut u = [u0[0] + 0.5 * eps * kick0[0], u0[1] + 0.5 * eps * kick0[1]];
        let mut lp_q = self.lp_apo;
        let mut g_q = self.g_apo;
        let mut fine = true;

        for lf in 0..LEAPFROGS_APO {
            let dq = mat::lmul(l_mat, u);
            q = [q[0] + eps * dq[0], q[1] + eps * dq[1]];
            let (ln, gn) = o.lp_grad(q);
            if !(ln.is_finite() && gn[0].is_finite() && gn[1].is_finite()) {
                fine = false;
                break;
            }
            lp_q = ln;
            g_q = gn;
            let kick = ltmul(l_mat, g_q);
            let c = if lf + 1 < LEAPFROGS_APO { eps } else { 0.5 * eps };
            u = [u[0] + c * kick[0], u[1] + c * kick[1]];
            path.extend_from_slice(&q);
        }

        let h1 = -lp_q + 0.5 * (u[0] * u[0] + u[1] * u[1]);
        let ok_hmc = fine && rng.uniform().ln() < h0 - h1;
        self.hmc_stats.0 += 1;
        if ok_hmc {
            self.hmc_stats.1 += 1;
            if self.wells.len() > 1 && self.nearest_well(q) != self.nearest_well(self.q_apo) {
                self.switches += 1;
            }
            self.q_apo = q;
            self.lp_apo = lp_q;
            self.g_apo = g_q;
        }
        self.last = MoveVisual::Hmc { path, accepted: ok_hmc };

        // 2. When multiple pockets exist, step the catalyzed Holo bridge walker and attempt a
        //    zero-extra-call Apo <-> Holo allosteric binding/unbinding replica swap.
        if self.wells.len() >= 2 {
            let m_h = (rng.uniform() * self.metric_bank.len() as f64) as usize % self.metric_bank.len();
            let l_h = self.metric_bank[m_h];
            let eps_h = 0.65;
            let uh0 = [rng.normal(), rng.normal()];
            let (pi0, g_pi0) = self.holo_lp_grad(self.q_holo, self.lp_holo_raw, self.g_holo_raw);
            let hh0 = -pi0 + 0.5 * (uh0[0] * uh0[0] + uh0[1] * uh0[1]);
            let mut qh = self.q_holo;
            let kh0 = ltmul(l_h, g_pi0);
            let mut uh = [uh0[0] + 0.5 * eps_h * kh0[0], uh0[1] + 0.5 * eps_h * kh0[1]];
            let mut lph_raw = self.lp_holo_raw;
            let mut gh_raw = self.g_holo_raw;
            let mut pih = pi0;
            let mut fine_h = true;

            for lf in 0..LEAPFROGS_HOLO {
                let dq = mat::lmul(l_h, uh);
                qh = [qh[0] + eps_h * dq[0], qh[1] + eps_h * dq[1]];
                let (ln, gn) = o.lp_grad(qh);
                if !(ln.is_finite() && gn[0].is_finite() && gn[1].is_finite()) {
                    fine_h = false;
                    break;
                }
                lph_raw = ln;
                gh_raw = gn;
                let (pi_n, g_pi_n) = self.holo_lp_grad(qh, lph_raw, gh_raw);
                pih = pi_n;
                let kick = ltmul(l_h, g_pi_n);
                let c = if lf + 1 < LEAPFROGS_HOLO { eps_h } else { 0.5 * eps_h };
                uh = [uh[0] + c * kick[0], uh[1] + c * kick[1]];
            }
            let hh1 = -pih + 0.5 * (uh[0] * uh[0] + uh[1] * uh[1]);
            if fine_h && rng.uniform().ln() < hh0 - hh1 {
                self.q_holo = qh;
                self.lp_holo_raw = lph_raw;
                self.g_holo_raw = gh_raw;
            }

            // Reversible replica swap between Apo (λ = 0) and Holo (λ = lam_holo).
            let (lq_apo, _) = self.enz_lp_grad(self.q_apo);
            let (lq_holo, _) = self.enz_lp_grad(self.q_holo);
            let log_swap = self.lam_holo * ((self.lp_holo_raw - lq_holo) - (self.lp_apo - lq_apo));
            self.swap_stats.0 += 1;
            let ok_swap = log_swap.is_finite() && rng.uniform().ln() < log_swap;
            if ok_swap {
                self.swap_stats.1 += 1;
                let apo_prev = self.q_apo;
                let holo_prev = self.q_holo;
                if self.nearest_well(holo_prev) != self.nearest_well(apo_prev) {
                    self.switches += 1;
                    self.last = MoveVisual::AllostericSwap {
                        apo_prev,
                        holo_prev,
                        accepted: true,
                    };
                }
                std::mem::swap(&mut self.q_apo, &mut self.q_holo);
                std::mem::swap(&mut self.lp_apo, &mut self.lp_holo_raw);
                std::mem::swap(&mut self.g_apo, &mut self.g_holo_raw);
            }
        }
    }
}

impl Sampler for EnzymeCatalysis {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if let Some(search) = &mut self.search {
            let Some(found) = search.step(o) else {
                return false;
            };
            self.search = None;
            self.fit(o, rng, found);
            return false;
        }
        if self.wells.len() >= 2 && rng.uniform() < self.iso_share {
            self.induced_fit_jump(o, rng);
        } else {
            self.hmc_and_allosteric_cycle(o, rng);
        }
        self.draws.push(self.q_apo, 1.0);
        self.recent.extend_from_slice(&self.q_apo);
        if self.recent.len() > 2 * RECENT {
            self.recent.drain(..2);
        }
        true
    }

    fn phase(&self) -> Phase {
        if self.search.is_some() {
            return Phase::new("Locating pockets", Tone::Secondary);
        }
        match &self.last {
            MoveVisual::None => Phase::new(
                format!("{} active-site conformations frozen", self.wells.len()),
                Tone::Secondary,
            ),
            MoveVisual::IsoJump {
                pair: (i, j),
                accepted: true,
                ..
            } => Phase::new(
                format!("Induced-fit jump: reshaped pocket {} → pocket {}", i + 1, j + 1),
                Tone::Good,
            ),
            MoveVisual::IsoJump {
                pair: (i, j),
                accepted: false,
                ..
            } => Phase::new(format!("Induced-fit jump {} → {} rejected", i + 1, j + 1), Tone::Bad),
            MoveVisual::AllostericSwap { .. } => Phase::new(
                "Allosteric Holo ↔ Apo release across transition-state bridge",
                Tone::Good,
            ),
            MoveVisual::Hmc { accepted: true, .. } => {
                Phase::new("Conformation-preconditioned Apo HMC step", Tone::Active)
            }
            MoveVisual::Hmc { accepted: false, .. } => Phase::new("Apo HMC trajectory rejected", Tone::Bad),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let pct = |(n, k): (u64, u64)| {
            if n > 0 {
                format!("{:.0}%", 100.0 * k as f64 / n as f64)
            } else {
                "–".to_string()
            }
        };
        out.push(Metric::new("Pockets frozen", self.wells.len().to_string()));
        out.push(Metric::new("Induced-fit jumps", pct(self.iso_stats)));
        out.push(Metric::new("Holo ↔ Apo swaps", pct(self.swap_stats)));
        out.push(Metric::new("Apo HMC accepted", pct(self.hmc_stats)));
        out.push(Metric::new("Pocket switches", self.switches.to_string()));
    }

    fn scene(&self, s: &mut Scene) {
        if let Some(search) = &self.search {
            return search.scene(s);
        }
        // Transition-state saddle bridges
        for &(a, b) in &self.bridges {
            s.with_role(flag::LINK, |s| s.dashed(Ink::Ghost, &[a[0], a[1], b[0], b[1]], 1.1, 0.45));
        }
        // Frozen pocket conformational ellipses
        for (idx, w) in self.wells.iter().enumerate() {
            s.ellipse(Ink::Frame, w.mu, w.l, 1.5, 0.72, 0);
            s.label(Ink::Frame, w.mu, format!("P{}", idx + 1));
        }
        s.with_role(flag::LINK, |s| s.path(Ink::Ghost, &self.recent, 1.0, 0.32));

        if self.wells.len() >= 2 {
            s.ring(Ink::Secondary, self.q_holo, 5.5, 0.85);
        }

        match &self.last {
            MoveVisual::IsoJump {
                from,
                to,
                pair: (i, j),
                accepted,
            } => {
                let (a, b) = (self.wells[*i].mu, self.wells[*j].mu);
                s.with_role(flag::LINK, |s| s.dashed(Ink::Focus, &[a[0], a[1], b[0], b[1]], 1.1, 0.65));
                s.with_role(flag::LINK, |s| {
                    s.arrow(if *accepted { Ink::Accept } else { Ink::Reject }, *from, *to, 1.8, 0.95);
                });
                if !accepted {
                    s.ring(Ink::Reject, *to, 5.0, 0.9);
                }
            }
            MoveVisual::AllostericSwap {
                apo_prev,
                holo_prev,
                accepted,
            } => {
                s.with_role(flag::LINK, |s| {
                    s.arrow(
                        if *accepted { Ink::Focus } else { Ink::Reject },
                        *holo_prev,
                        *apo_prev,
                        1.7,
                        0.9,
                    );
                });
            }
            MoveVisual::Hmc { path, accepted } => {
                if *accepted {
                    s.path(Ink::Primary, path, 1.8, 0.9);
                } else {
                    s.path_flags(Ink::Reject, path, 1.4, 0.8, flag::DASHED);
                }
            }
            MoveVisual::None => {}
        }
        s.marker(Ink::Primary, self.q_apo, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn switches_readily_across_orthogonal_induced_fit_pockets() {
        let o = Oracle::new(Target::new(TargetId::InducedFit, 1));
        let mut rng = Rng::new(144);
        let mut s = EnzymeCatalysis::new(&o, [f64::NAN, f64::NAN], &mut rng);
        while s.search.is_some() {
            s.step(&o, &mut rng);
        }
        assert!(
            s.wells.len() >= 3,
            "expected >= 3 pockets on InducedFit, got {}",
            s.wells.len()
        );
        for _ in 0..200 {
            assert!(s.step(&o, &mut rng));
        }
        assert!(
            s.switches >= 20,
            "expected rapid pocket switching on InducedFit, got {}",
            s.switches
        );
    }
}
