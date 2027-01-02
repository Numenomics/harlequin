//! Physarum Slime-Mold Vascular Network Transport, after harlequin project 131
//! (`projects/131_physarum_slime_mold`).
//!
//! Approximates curved, branched, and multimodal posteriors as an adaptive protoplasmic network:
//! 1. Chemotactic spore settlement: 64 spores run 6 clipped gradient-ascent steps onto high-density
//!    ridges while secant differences estimate per-axis transverse scales.
//! 2. Protoplasmic k-NN mesh & midpoint void sensing: connects settled junctions and probes edge
//!    midpoints to assign hydraulic resistance `R_ij = (L_ij + 0.08) exp(1.35 Δ_void)`.
//! 3. Kirchhoff–Poiseuille shuttle streaming: solves `L(D/R) p = b` across source–sink nutrient
//!    pairs and updates conductivities `D_e ← (1 − γ) D_e + γ Q̄_e^μ / (κ^μ + Q̄_e^μ)`, thickening
//!    arteries along true filaments while pruning cross-void shortcuts.
//! 4. Vascular cylinder proposal: wraps top surviving tubes in tangent-aligned Gaussian cylinders
//!    calibrated by importance-weighted EM plus a defensive Student-t halo for exact IS draws.

use crate::core::{at, mat, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{categorical, dist2, itinerary, moments, slider, Frame, Lobe, Tail, Weighted};
use crate::samplers::weights::{log_sum_exp, CachedParetoK};
use crate::scene::{flag, Ink, Scene};

const STAGES: [&str; 3] = ["Chemotaxis", "Shuttle streaming", "Sample"];
const N_SPORES: usize = 64;
const CHEMO_STEPS: usize = 6;
const SHUTTLE_CYCLES: usize = 28;
const TAIL_SHARE: f64 = 0.08;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Chemotaxis,
    Shuttle,
    Sample,
}

pub struct PhysarumSlimeMold {
    frame: Frame,
    mu_exp: f64,
    n_tubes_target: usize,
    stage: Stage,
    chemo_step: usize,
    shuttle_step: usize,
    // Spores during chemotaxis, then deduplicated junctions.
    spores: Vec<[f64; 2]>,
    spore_lp: Vec<f64>,
    spore_grad: Vec<[f64; 2]>,
    secant_curvs: [Vec<f64>; 2],
    coord_stds: [f64; 2],
    // Vascular network graph.
    edges: Vec<(usize, usize)>,
    edge_len: Vec<f64>,
    edge_mid: Vec<[f64; 2]>,
    edge_mid_lp: Vec<f64>,
    edge_mid_grad: Vec<[f64; 2]>,
    edge_void: Vec<f64>,
    resistances: Vec<f64>,
    cond: Vec<f64>,
    // Frozen vascular-cylinder mixture proposal.
    lobes: Vec<Lobe>,
    tail: Tail,
    last_lobe: Option<usize>,
    out: Weighted,
    log_w: Vec<f64>,
    k_hat: CachedParetoK,
}

impl PhysarumSlimeMold {
    /// `params[0]`: Poiseuille feedback exponent `μ`; `params[1]`: surviving vascular tubes `K`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            frame: Frame::new(&o.target),
            mu_exp: slider(params[0], 1.35, 1.0, 2.0),
            n_tubes_target: slider(params[1], 24.0, 8.0, 36.0).round() as usize,
            stage: Stage::Chemotaxis,
            chemo_step: 0,
            shuttle_step: 0,
            spores: Vec::new(),
            spore_lp: Vec::new(),
            spore_grad: Vec::new(),
            secant_curvs: [Vec::new(), Vec::new()],
            coord_stds: [0.4, 0.4],
            edges: Vec::new(),
            edge_len: Vec::new(),
            edge_mid: Vec::new(),
            edge_mid_lp: Vec::new(),
            edge_mid_grad: Vec::new(),
            edge_void: Vec::new(),
            resistances: Vec::new(),
            cond: Vec::new(),
            lobes: Vec::new(),
            tail: Tail { mean: [0.0, 0.0], l: [2.5, 0.0, 2.5] },
            last_lobe: None,
            out: Weighted::new(),
            log_w: Vec::new(),
            k_hat: CachedParetoK::default(),
        }
    }

    fn eval_u(&self, o: &Oracle, u: [f64; 2]) -> (f64, [f64; 2]) {
        let x = self.frame.to_x(u);
        let (lp, gx) = o.lp_grad(x);
        let x1 = self.frame.to_x([u[0] + 1.0, u[1] + 1.0]);
        let g = [gx[0] * (x1[0] - x[0]), gx[1] * (x1[1] - x[1])];
        (
            if lp.is_finite() { lp } else { f64::NEG_INFINITY },
            [if g[0].is_finite() { g[0] } else { 0.0 }, if g[1].is_finite() { g[1] } else { 0.0 }],
        )
    }

    fn step_chemotaxis(&mut self, o: &Oracle, rng: &mut Rng) {
        if self.spores.is_empty() {
            // Stratified + Gaussian spore inoculation over the viewport.
            let side = 8usize;
            for j in 0..side {
                for i in 0..side {
                    let u = [
                        -4.4 + 8.8 * (i as f64 + 0.15 + 0.7 * rng.uniform()) / side as f64,
                        -4.4 + 8.8 * (j as f64 + 0.15 + 0.7 * rng.uniform()) / side as f64,
                    ];
                    let (lp, g) = self.eval_u(o, u);
                    self.spores.push(u);
                    self.spore_lp.push(lp);
                    self.spore_grad.push(g);
                }
            }
            self.chemo_step = 1;
            return;
        }
        const LRS: [f64; CHEMO_STEPS] = [0.26, 0.22, 0.18, 0.14, 0.11, 0.08];
        const CAPS: [f64; CHEMO_STEPS] = [0.55, 0.45, 0.35, 0.28, 0.20, 0.15];
        let s_idx = (self.chemo_step - 1).min(CHEMO_STEPS - 1);
        let lr = LRS[s_idx];
        let cap = CAPS[s_idx];

        for i in 0..self.spores.len() {
            let u = self.spores[i];
            let g = self.spore_grad[i];
            let u_next = [
                u[0] + (lr * g[0]).clamp(-cap, cap),
                u[1] + (lr * g[1]).clamp(-cap, cap),
            ];
            let (lp_n, g_n) = self.eval_u(o, u_next);
            for d in 0..2 {
                let dx = u_next[d] - u[d];
                if dx.abs() > 1e-4 && self.chemo_step >= 4 {
                    let curv = (-(g_n[d] - g[d]) / dx).max(0.2);
                    if curv.is_finite() {
                        self.secant_curvs[d].push(curv);
                    }
                }
            }
            if lp_n >= self.spore_lp[i] - 0.25 {
                self.spores[i] = u_next;
                self.spore_lp[i] = lp_n;
                self.spore_grad[i] = g_n;
            } else if lp_n.is_finite() {
                self.spores[i] = [0.5 * (u[0] + u_next[0]), 0.5 * (u[1] + u_next[1])];
                let (lpm, gm) = self.eval_u(o, self.spores[i]);
                self.spore_lp[i] = lpm;
                self.spore_grad[i] = gm;
            }
        }
        self.chemo_step += 1;
        if self.chemo_step > CHEMO_STEPS {
            self.build_mesh(o);
            self.stage = Stage::Shuttle;
        }
    }

    fn build_mesh(&mut self, o: &Oracle) {
        // Estimate transverse scale from median chemotaxis secant curvature.
        for d in 0..2 {
            let v = &mut self.secant_curvs[d];
            if v.is_empty() {
                self.coord_stds[d] = 0.45;
            } else {
                v.sort_by(f64::total_cmp);
                let med = v[v.len() / 2].clamp(0.4, 60.0);
                self.coord_stds[d] = (1.0 / med.sqrt()).clamp(0.14, 0.95);
            }
        }

        // Deduplicate settled spores within radius 0.22 (keeping highest log_prob first).
        let mut order: Vec<usize> = (0..self.spores.len()).collect();
        order.sort_by(|&a, &b| self.spore_lp[b].total_cmp(&self.spore_lp[a]));
        let top_lp = self.spore_lp[order[0]];
        let mut keep = Vec::new();
        for &idx in &order {
            if !self.spore_lp[idx].is_finite() || self.spore_lp[idx] < top_lp - 14.0 {
                continue;
            }
            if keep.iter().all(|&j: &usize| dist2(self.spores[j], self.spores[idx]) >= 0.22 * 0.22) {
                keep.push(idx);
            }
            if keep.len() >= 48 {
                break;
            }
        }
        if keep.len() < 12 {
            // Preserve all deduplicated modes already found, then top up with remaining high-density spores.
            for &idx in &order {
                if !self.spore_lp[idx].is_finite() {
                    continue;
                }
                if !keep.contains(&idx) {
                    keep.push(idx);
                    if keep.len() >= 16 {
                        break;
                    }
                }
            }
        }
        if keep.len() < 2 {
            keep = vec![0, 1.min(self.spores.len() - 1)];
        }
        let new_spores: Vec<[f64; 2]> = keep.iter().map(|&i| self.spores[i]).collect();
        let new_lps: Vec<f64> = keep.iter().map(|&i| self.spore_lp[i]).collect();
        let new_grads: Vec<[f64; 2]> = keep.iter().map(|&i| self.spore_grad[i]).collect();
        self.spores = new_spores;
        self.spore_lp = new_lps;
        self.spore_grad = new_grads;

        // Build undirected 5-NN candidate tube mesh plus sparse cross-void exploratory chords
        // so Poiseuille streaming visibly prunes long cross-void shortcuts on rings and loops.
        let nv = self.spores.len();
        let k_nbr = 5.min(nv - 1);
        let mut raw_edges: Vec<(usize, usize)> = Vec::new();
        for i in 0..nv {
            let mut dists: Vec<(f64, usize)> = (0..nv)
                .filter(|&j| j != i)
                .map(|j| (dist2(self.spores[i], self.spores[j]), j))
                .collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(_, j) in dists.iter().take(k_nbr) {
                let e = if i < j { (i, j) } else { (j, i) };
                raw_edges.push(e);
            }
            // Add a cross-span exploratory chord from every 4th junction.
            if i % 4 == 0 && dists.len() > k_nbr + 4 {
                let far_idx = (nv / 2).min(dists.len() - 1);
                let j = dists[far_idx].1;
                let e = if i < j { (i, j) } else { (j, i) };
                raw_edges.push(e);
            }
        }
        raw_edges.sort_unstable();
        raw_edges.dedup();
        if raw_edges.len() > 160 {
            raw_edges.sort_by(|&a, &b| {
                let la = dist2(self.spores[a.0], self.spores[a.1]);
                let lb = dist2(self.spores[b.0], self.spores[b.1]);
                la.total_cmp(&lb).then(a.cmp(&b))
            });
            raw_edges.truncate(160);
        }

        self.edges = raw_edges;
        self.edge_len.clear();
        self.edge_mid.clear();
        self.edge_mid_lp.clear();
        self.edge_mid_grad.clear();
        self.edge_void.clear();
        self.resistances.clear();
        for &(a, b) in &self.edges {
            let len = dist2(self.spores[a], self.spores[b]).sqrt();
            let mid = [0.5 * (self.spores[a][0] + self.spores[b][0]), 0.5 * (self.spores[a][1] + self.spores[b][1])];
            let (lpm, gm) = self.eval_u(o, mid);
            let ep_avg = 0.5 * (self.spore_lp[a] + self.spore_lp[b]);
            let vd = if lpm.is_finite() { (ep_avg - lpm).max(0.0) } else { 10.0 };
            let r_ij = (len + 0.08) * (1.35 * vd).min(14.0).exp();
            self.edge_len.push(len);
            self.edge_mid.push(mid);
            self.edge_mid_lp.push(lpm);
            self.edge_mid_grad.push(gm);
            self.edge_void.push(vd);
            self.resistances.push(r_ij);
        }
        self.cond = vec![1.0; self.edges.len()];
    }

    fn step_shuttle(&mut self, o: &Oracle, rng: &mut Rng) {
        let nv = self.spores.len();
        let ne = self.edges.len();
        if nv < 2 || ne == 0 {
            self.finalize_tubes(o, rng);
            self.stage = Stage::Sample;
            return;
        }
        // Build SPD graph Laplacian L(D/R) + 1e-7 I and Cholesky factor once per cycle.
        let mut lap = vec![0.0; nv * nv];
        for i in 0..nv {
            lap[i * nv + i] = 1e-7;
        }
        let mut g_eff = vec![0.0; ne];
        for (e, &(u, v)) in self.edges.iter().enumerate() {
            let g = self.cond[e] / self.resistances[e].max(1e-4);
            g_eff[e] = g;
            lap[u * nv + u] += g;
            lap[v * nv + v] += g;
            lap[u * nv + v] -= g;
            lap[v * nv + u] -= g;
        }
        let chol = cholesky_lower(&lap, nv);

        // Nutrient node weights proportional to exp(0.5 * (lp - max_lp)).
        let max_lp = self.spore_lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut nut_w: Vec<f64> = self
            .spore_lp
            .iter()
            .map(|&lp| if lp.is_finite() { (0.5 * (lp - max_lp)).exp() } else { 0.0 })
            .collect();
        let nsum: f64 = nut_w.iter().sum::<f64>().max(1e-300);
        for w in &mut nut_w {
            *w /= nsum;
        }

        // Solve Kirchhoff pressure for 8 source–sink nutrient imbalances favoring distant hubs.
        const N_PAIRS: usize = 8;
        let mut flux_acc = vec![0.0; ne];
        let mut rhs = vec![0.0; nv];
        for _ in 0..N_PAIRS {
            let src = categorical(nut_w.iter().copied(), rng);
            let mut sink_w = vec![0.0; nv];
            for j in 0..nv {
                if j != src {
                    sink_w[j] = nut_w[j] * (dist2(self.spores[src], self.spores[j]).sqrt() + 0.1);
                }
            }
            let sw_sum: f64 = sink_w.iter().sum();
            let sink = if sw_sum > 0.0 {
                categorical(sink_w.iter().copied(), rng)
            } else {
                (src + 1) % nv
            };
            rhs.fill(0.0);
            rhs[src] = 1.0;
            rhs[sink] = -1.0;
            let p = cholesky_solve(&chol, &rhs, nv);
            for (e, &(u, v)) in self.edges.iter().enumerate() {
                flux_acc[e] += (p[u] - p[v]).abs() / N_PAIRS as f64;
            }
        }

        // Tero et al. nonlinear Hagen-Poiseuille feedback law.
        let gamma = 0.24;
        let kappa_pow = 0.14f64.powf(self.mu_exp);
        for e in 0..ne {
            let q = g_eff[e] * flux_acc[e];
            let qp = q.powf(self.mu_exp);
            let fb = qp / (kappa_pow + qp);
            self.cond[e] = ((1.0 - gamma) * self.cond[e] + gamma * fb).clamp(1e-5, 5.0);
        }
        self.shuttle_step += 1;
        if self.shuttle_step >= SHUTTLE_CYCLES {
            self.finalize_tubes(o, rng);
            self.stage = Stage::Sample;
        }
    }

    fn finalize_tubes(&mut self, o: &Oracle, rng: &mut Rng) {
        let ne = self.edges.len();
        let max_mid_lp = self.edge_mid_lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| {
            let sa = (self.cond[a] + 1e-8).ln() + 0.45 * (self.edge_mid_lp[a] - max_mid_lp) - 0.35 * self.edge_void[a];
            let sb = (self.cond[b] + 1e-8).ln() + 0.45 * (self.edge_mid_lp[b] - max_mid_lp) - 0.35 * self.edge_void[b];
            sb.total_cmp(&sa)
        });
        let n_tubes = self.n_tubes_target.min(ne);
        let top_e = &order[..n_tubes];

        let sig_perp_min = self.coord_stds[0].min(self.coord_stds[1]).clamp(0.15, 0.85);
        let base = [self.coord_stds[0].powi(2), self.coord_stds[1].powi(2)];
        let mut init_lobes = Vec::with_capacity(n_tubes);
        let mut prior_centers = Vec::with_capacity(n_tubes);
        let mut prior_covs = Vec::with_capacity(n_tubes);

        for &e in top_e {
            let (ua, ub) = self.edges[e];
            let pa = self.spores[ua];
            let pb = self.spores[ub];
            let seg = [pb[0] - pa[0], pb[1] - pa[1]];
            let seg_len = seg[0].hypot(seg[1]);
            let tang = if seg_len > 1e-12 { [seg[0] / seg_len, seg[1] / seg_len] } else { [1.0, 0.0] };
            // Nudge tube midpoint onto filament spine via 1 damped score step.
            let g = self.edge_mid_grad[e];
            let gn = g[0].hypot(g[1]) + 1e-12;
            let step = (0.08 / gn).min(0.04);
            let ctr = [self.edge_mid[e][0] + step * g[0], self.edge_mid[e][1] + step * g[1]];
            let sig_par = (0.62 * seg_len).max(1.3 * sig_perp_min);
            let add = (sig_par * sig_par - sig_perp_min * sig_perp_min).max(0.0);
            let cov = [
                [base[0] + add * tang[0] * tang[0] + 1e-4, add * tang[0] * tang[1]],
                [add * tang[0] * tang[1], base[1] + add * tang[1] * tang[1] + 1e-4],
            ];
            let l = mat::chol(cov).unwrap_or([0.35, 0.0, 0.35]);
            init_lobes.push(Lobe { weight: 1.0, mean: ctr, l });
            prior_centers.push(ctr);
            prior_covs.push(cov);
        }

        // Cover disconnected high-density islands (e.g. isolated modes whose cross-void edges
        // were pruned) by adding compact node lobes at uncovered top junctions.
        let top_node_lp = self.spore_lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut node_order: Vec<usize> = (0..self.spores.len()).collect();
        node_order.sort_by(|&a, &b| self.spore_lp[b].total_cmp(&self.spore_lp[a]));
        for &ni in &node_order {
            if !self.spore_lp[ni].is_finite() || self.spore_lp[ni] < top_node_lp - 6.0 {
                break;
            }
            let p = self.spores[ni];
            if prior_centers.iter().all(|&c| dist2(p, c) > 0.55 * 0.55) {
                let cov = [[base[0].max(0.08), 0.0], [0.0, base[1].max(0.08)]];
                let l = mat::chol(cov).unwrap_or([0.35, 0.0, 0.35]);
                init_lobes.push(Lobe { weight: 1.0, mean: p, l });
                prior_centers.push(p);
                prior_covs.push(cov);
                if init_lobes.len() >= n_tubes + 8 {
                    break;
                }
            }
        }
        let n_tubes = init_lobes.len();
        if n_tubes == 0 {
            self.lobes.clear();
            return;
        }
        for l in &mut init_lobes {
            l.weight = 1.0 / n_tubes as f64;
        }

        // Calibrate vascular cylinders with 160 pilot draws + 8 steps of empirical-Bayes EM.
        let n_cal = 160usize;
        let mut cal_pts = Vec::with_capacity(n_cal);
        let mut cal_lw = Vec::with_capacity(n_cal);
        let log_w_init = -(n_tubes as f64).ln();
        for _ in 0..n_cal {
            let k = (rng.uniform() * n_tubes as f64) as usize % n_tubes;
            let u = init_lobes[k].sample(rng);
            let lp = o.lp(self.frame.to_x(u));
            let lq = log_sum_exp(&init_lobes.iter().map(|l| log_w_init + l.log_pdf(u)).collect::<Vec<_>>());
            cal_pts.push(u);
            cal_lw.push(if lp.is_finite() { lp - lq } else { f64::NEG_INFINITY });
        }
        let lse = log_sum_exp(&cal_lw);
        let w_cal: Vec<f64> = if lse.is_finite() {
            cal_lw.iter().map(|&v| if v.is_finite() { (v - lse).exp() } else { 0.0 }).collect()
        } else {
            vec![1.0 / n_cal as f64; n_cal]
        };

        let mut lobes = init_lobes;
        for _ in 0..8 {
            let mut resp = vec![0.0; n_cal * n_tubes];
            for (i, &u) in cal_pts.iter().enumerate() {
                let terms: Vec<f64> = lobes.iter().map(|l| l.weight.max(1e-12).ln() + l.log_pdf(u)).collect();
                let s = log_sum_exp(&terms);
                if s.is_finite() {
                    for k in 0..n_tubes {
                        resp[i * n_tubes + k] = w_cal[i] * (terms[k] - s).exp();
                    }
                }
            }
            let mut nk = vec![1e-6; n_tubes];
            for i in 0..n_cal {
                for k in 0..n_tubes {
                    nk[k] += resp[i * n_tubes + k];
                }
            }
            let n_sum: f64 = nk.iter().sum();
            for k in 0..n_tubes {
                lobes[k].weight = (nk[k] / n_sum).max(1e-6);
                let mut m_raw = [0.0; 2];
                for i in 0..n_cal {
                    let r = resp[i * n_tubes + k];
                    m_raw[0] += r * cal_pts[i][0] / nk[k];
                    m_raw[1] += r * cal_pts[i][1] / nk[k];
                }
                let shrink_m = nk[k] / (nk[k] + 0.015);
                lobes[k].mean = [
                    shrink_m * m_raw[0] + (1.0 - shrink_m) * prior_centers[k][0],
                    shrink_m * m_raw[1] + (1.0 - shrink_m) * prior_centers[k][1],
                ];
                let mut emp = [[0.0; 2]; 2];
                for i in 0..n_cal {
                    let r = resp[i * n_tubes + k] / nk[k];
                    let d = [cal_pts[i][0] - lobes[k].mean[0], cal_pts[i][1] - lobes[k].mean[1]];
                    emp[0][0] += r * d[0] * d[0];
                    emp[0][1] += r * d[0] * d[1];
                    emp[1][1] += r * d[1] * d[1];
                }
                emp[1][0] = emp[0][1];
                let s_cov = nk[k] / (nk[k] + 0.035);
                let cov = [
                    [s_cov * emp[0][0] + (1.0 - s_cov) * prior_covs[k][0][0] + 0.004, s_cov * emp[0][1] + (1.0 - s_cov) * prior_covs[k][0][1]],
                    [s_cov * emp[1][0] + (1.0 - s_cov) * prior_covs[k][1][0], s_cov * emp[1][1] + (1.0 - s_cov) * prior_covs[k][1][1] + 0.004],
                ];
                if let Some(l) = mat::chol(cov) {
                    lobes[k].l = l;
                }
            }
            let wsum: f64 = lobes.iter().map(|l| l.weight).sum();
            for l in &mut lobes {
                l.weight /= wsum;
            }
        }

        let (g_mean, mut g_cov) = moments(&cal_pts, &w_cal);
        g_cov[0][0] = 1.8 * g_cov[0][0] + 0.6;
        g_cov[1][1] = 1.8 * g_cov[1][1] + 0.6;
        g_cov[0][1] *= 1.8;
        g_cov[1][0] = g_cov[0][1];
        self.tail = Tail { mean: g_mean, l: mat::chol(g_cov).unwrap_or([2.4, 0.0, 2.4]) };
        self.lobes = lobes;
    }

    fn log_q(&self, u: [f64; 2]) -> f64 {
        let log_tail = self.tail.pdf(u).max(1e-300).ln();
        if self.lobes.is_empty() {
            return log_tail;
        }
        let terms: Vec<f64> = self
            .lobes
            .iter()
            .map(|l| ((1.0 - TAIL_SHARE) * l.weight).max(1e-300).ln() + l.log_pdf(u))
            .chain(std::iter::once(TAIL_SHARE.ln() + log_tail))
            .collect();
        log_sum_exp(&terms)
    }

    fn sample_one(&mut self, o: &Oracle, rng: &mut Rng) {
        let u = if rng.uniform() < TAIL_SHARE || self.lobes.is_empty() {
            self.last_lobe = None;
            self.tail.sample(rng)
        } else {
            let k = categorical(self.lobes.iter().map(|l| l.weight), rng);
            self.last_lobe = Some(k);
            self.lobes[k].sample(rng)
        };
        let lq = self.log_q(u);
        let before = self.out.draws.len();
        self.out.score(o, &self.frame, u, lq);
        let _ = before;
        let x = self.frame.to_x(u);
        let lw = o.lp_free(x) - lq + self.frame.log_area();
        self.log_w.push(lw);
        self.k_hat.update(&self.log_w);
    }

    fn active_arteries(&self) -> usize {
        self.cond.iter().filter(|&&c| c > 0.12).count()
    }
}

fn cholesky_lower(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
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

impl Sampler for PhysarumSlimeMold {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Chemotaxis => {
                self.step_chemotaxis(o, rng);
                false
            }
            Stage::Shuttle => {
                self.step_shuttle(o, rng);
                false
            }
            Stage::Sample => {
                self.sample_one(o, rng);
                true
            }
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let idx = match self.stage {
            Stage::Chemotaxis => 0,
            Stage::Shuttle => 1,
            Stage::Sample => 2,
        };
        itinerary(&STAGES, idx)
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Chemotaxis => Phase::new(format!("Chemotaxis {}/{CHEMO_STEPS}", self.chemo_step), Tone::Active),
            Stage::Shuttle => Phase::new(format!("Poiseuille flow {}/{SHUTTLE_CYCLES}", self.shuttle_step), Tone::Secondary),
            Stage::Sample => Phase::new(format!("Sampling ({} tubes)", self.lobes.len()), Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Chemotaxis => Narration::new(
                format!("Chemotactic spore settlement ({}/{CHEMO_STEPS})", self.chemo_step),
                format!("Moved {N_SPORES} spores up clipped density gradients while recording secant transverse widths."),
                "Short per-coordinate gradient steps land spores onto thin ridges and modes before forming the vascular candidate graph.",
            )
            .fact("Spores", format!("{}", self.spores.len()))
            .fact("Est. scales", format!("({:.2}, {:.2})", self.coord_stds[0], self.coord_stds[1])),
            Stage::Shuttle => Narration::new(
                format!("Kirchhoff–Poiseuille streaming ({}/{SHUTTLE_CYCLES})", self.shuttle_step),
                format!("Solved Kirchhoff node pressures across 8 nutrient pairs; {} of {} tubes remain active.", self.active_arteries(), self.edges.len()),
                "Cross-void chords carry high midpoint resistance and starve, while corridors along true posterior ridges thicken under Tero's feedback law.",
            )
            .fact("Active veins", format!("{}/{}", self.active_arteries(), self.edges.len()))
            .fact("Exponent μ", format!("{:.2}", self.mu_exp)),
            Stage::Sample => {
                let last_txt = self
                    .out
                    .last()
                    .map(|(x, w)| format!("Drew {} with relative importance weight {:.2}.", at(x), w))
                    .unwrap_or_else(|| format!("Wrapped {} surviving arteries in tangent-aligned Gaussian cylinders.", self.lobes.len()));
                let mut n = Narration::new(
                    "Importance draw from vascular tubes",
                    last_txt,
                    "Every draw is weighted by π(x) / q(x) against the frozen cylinder mixture plus a defensive heavy-tailed halo, guaranteeing exact consistency.",
                )
                .fact("Vascular tubes", format!("{}", self.lobes.len()));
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
        out.push(Metric::new("Active veins", format!("{}/{}", self.active_arteries(), self.edges.len().max(1))));
        out.push(Metric::new("Tubes", format!("{}", self.lobes.len())));
        if let Some(k) = self.k_hat.get() {
            out.push(Metric::new("Pareto k̂", format!("{k:.2}")));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        // Draw network edges in 4 conductance-tiered batched SEGS calls (<0.3 ms/frame).
        if !self.edges.is_empty() {
            let max_c = self.cond.iter().copied().fold(1e-6, f64::max);
            let mut tiers: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for (e, &(a, b)) in self.edges.iter().enumerate() {
                let ratio = self.cond[e] / max_c;
                let tier = if ratio < 0.08 {
                    0
                } else if ratio < 0.30 {
                    1
                } else if ratio < 0.65 {
                    2
                } else {
                    3
                };
                let wa = self.frame.to_x(self.spores[a]);
                let wb = self.frame.to_x(self.spores[b]);
                tiers[tier].extend_from_slice(&[wa[0], wa[1], wb[0], wb[1]]);
            }
            if !tiers[0].is_empty() && self.stage == Stage::Shuttle {
                s.segments(Ink::Ghost, &tiers[0], 0.8, 0.2);
            }
            if !tiers[1].is_empty() {
                s.segments(Ink::Frame, &tiers[1], 1.2, 0.45);
            }
            if !tiers[2].is_empty() {
                s.segments(Ink::Secondary, &tiers[2], 2.1, 0.72);
            }
            if !tiers[3].is_empty() {
                s.segments(Ink::Primary, &tiers[3], 3.2, 0.92);
            }
        }

        // Draw fitted vascular cylinder ellipses softly in Sample stage.
        if self.stage == Stage::Sample {
            for (k, lobe) in self.lobes.iter().enumerate() {
                let active = self.last_lobe == Some(k);
                let ink = if active { Ink::Focus } else { Ink::Frame };
                let alpha = if active { 0.85 } else { 0.24 };
                s.ellipse(ink, self.frame.to_x(lobe.mean), self.frame.factor(lobe.l), 1.3, alpha, flag::LOCAL);
            }
        }

        if !self.spores.is_empty() {
            let pts = self.frame.flat(&self.spores);
            s.dots(if self.stage == Stage::Chemotaxis { Ink::Primary } else { Ink::Focus }, &pts, 2.5, 0.85);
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
    fn physarum_prunes_void_chords_and_produces_finite_weights() {
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(11);
        let mut s = PhysarumSlimeMold::new(&o, [f64::NAN, f64::NAN]);
        while s.draws().len() < 40 {
            s.step(&o, &mut rng);
        }
        assert!(!s.lobes.is_empty());
        assert!(s.active_arteries() < s.edges.len(), "expected Poiseuille streaming to prune cross-void chords");
        assert!(s.out.log_evidence().is_finite());
    }
}
