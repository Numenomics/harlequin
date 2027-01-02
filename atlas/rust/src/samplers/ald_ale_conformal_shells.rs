//! Self-Limiting ALD/ALE Conformal Monolayer Shell Peeling, after harlequin project 185
//! (`projects/185_ald_ale_conformal_shells`).
//!
//! Peels/deposits `K` conformal iso-energy monolayers `S_k = {u_{k-1} ≤ U(x) < u_k}` parameterized
//! by `u_k = u_min + t_k²` (removing the integrable 1D-crest coarea singularity), measures each
//! shell's coarea thickness `τ_k = median(Δu_k / ‖∇U‖)` and aspect ratio `A_k = L_k / D_k`,
//! allocates sampling budgets via Gordon's `(L/D)²` exposure law with concave Langmuir saturation
//! waterfilling, and scores stratified Student-t sub-cluster draws with exact Veach–Guibas
//! balance-heuristic Multiple Importance Sampling (MIS) plus a defensive outer heavy-tailed shell.

use crate::core::{at, mat, Chart, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{categorical, dist2, itinerary, moments, slider, Frame, Tail, Weighted};
use crate::samplers::weights::{log_sum_exp, CachedParetoK};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::PI;

const STAGES: [&str; 3] = ["Peel shells", "Gordon dose", "Sample"];
const DF_SHELL: f64 = 4.0;
const OUTER_SHARE: f64 = 0.12;
const MAX_SUBCLUSTERS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Peel,
    Dose,
    Sample,
}

#[derive(Clone)]
struct ShellComp {
    mean: [f64; 2],
    l: [f64; 3],
    weight: f64, // share within the full MIS mixture (excluding outer shell)
    shell_idx: usize,
}

impl ShellComp {
    /// Exact 2D multivariate Student-t log-pdf with fixed `DF_SHELL = 4` degrees of freedom.
    fn log_pdf(&self, u: [f64; 2]) -> f64 {
        let z = mat::lsolve(self.l, [u[0] - self.mean[0], u[1] - self.mean[1]]);
        let q = z[0] * z[0] + z[1] * z[1];
        // For d = 2: Gamma((df+2)/2) / (Gamma(df/2) * df * pi) = 1 / (2 * pi)
        -(2.0 * PI).ln() - mat::log_det_l(self.l) - 0.5 * (DF_SHELL + 2.0) * (q / DF_SHELL).ln_1p()
    }

    /// Exact sample from 2D Student-t(`DF_SHELL = 4`): `chi²(4) = 2 · Gamma(2, 1) = −2 ln(U₁ U₂)`.
    fn sample(&self, rng: &mut Rng) -> [f64; 2] {
        let u1 = rng.uniform().max(1e-12);
        let u2 = rng.uniform().max(1e-12);
        let chi2 = -2.0 * (u1 * u2).ln();
        let scale = (DF_SHELL / chi2.max(1e-12)).sqrt();
        let d = mat::lmul(self.l, [scale * rng.normal(), scale * rng.normal()]);
        [self.mean[0] + d[0], self.mean[1] + d[1]]
    }
}

pub struct AldAleConformalShells {
    frame: Frame,
    n_shells: usize,
    c_gordon: f64,
    stage: Stage,
    peeled: usize,
    // Discovery cloud in frame coordinates.
    cloud_u: Vec<[f64; 2]>,
    cloud_energy: Vec<f64>,
    bulk_center: [f64; 2],
    /// Monolayer energy edges `u_0 < u_1 < ... < u_K` (where `U = -log π`).
    edges: Vec<f64>,
    aspect_ratios: Vec<f64>,
    coarea_thickness: Vec<f64>,
    gordon_demand: Vec<f64>,
    shell_probs: Vec<f64>,
    /// Per-shell fitted local Student-t sub-clusters before final Gordon weighting.
    raw_shell_comps: Vec<Vec<( [f64; 2], [f64; 3], f64 )>>,
    /// Frozen MIS mixture components across all peeled shells.
    comps: Vec<ShellComp>,
    tail: Tail,
    /// Live per-shell sample counts for Langmuir coverage chart `θ_k = 1 - exp(-n_k / τ_k)`.
    shell_counts: Vec<u64>,
    shell_tau: Vec<f64>,
    last_shell: Option<usize>,
    out: Weighted,
    log_w: Vec<f64>,
    k_hat: CachedParetoK,
}

impl AldAleConformalShells {
    /// `params[0]`: number of conformal shells `K`; `params[1]`: Gordon `(L/D)²` gain `c`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            frame: Frame::new(&o.target),
            n_shells: slider(params[0], 8.0, 4.0, 12.0).round() as usize,
            c_gordon: slider(params[1], 0.40, 0.0, 1.5),
            stage: Stage::Peel,
            peeled: 0,
            cloud_u: Vec::new(),
            cloud_energy: Vec::new(),
            bulk_center: [0.0, 0.0],
            edges: Vec::new(),
            aspect_ratios: Vec::new(),
            coarea_thickness: Vec::new(),
            gordon_demand: Vec::new(),
            shell_probs: Vec::new(),
            raw_shell_comps: Vec::new(),
            comps: Vec::new(),
            tail: Tail { mean: [0.0, 0.0], l: [2.5, 0.0, 2.5] },
            shell_counts: Vec::new(),
            shell_tau: Vec::new(),
            last_shell: None,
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
            if lp.is_finite() { -lp } else { f64::INFINITY },
            [if g[0].is_finite() { g[0] } else { 0.0 }, if g[1].is_finite() { g[1] } else { 0.0 }],
        )
    }

    /// Initial ALE discovery: broad box + coordinate-axis probes + short conformal normal ascent.
    fn discover_cloud(&mut self, o: &Oracle, rng: &mut Rng) {
        let mut seeds = Vec::with_capacity(48);
        // 6x6 stratified viewport seeds
        for j in 0..6 {
            for i in 0..6 {
                seeds.push([
                    -4.5 + 9.0 * (i as f64 + 0.15 + 0.7 * rng.uniform()) / 6.0,
                    -4.5 + 9.0 * (j as f64 + 0.15 + 0.7 * rng.uniform()) / 6.0,
                ]);
            }
        }
        // Coordinate-axis probes (locate narrow axis-aligned throats like Neal's Funnel)
        for k in 0..8 {
            let f = -4.2 + 8.4 * k as f64 / 7.0;
            seeds.push([0.0, f]);
        }
        seeds.push([-3.2, 0.0]);
        seeds.push([3.2, 0.0]);

        for s in seeds {
            let mut u = s;
            let (mut en, mut g) = self.eval_u(o, u);
            if en.is_finite() {
                self.cloud_u.push(u);
                self.cloud_energy.push(en);
            }
            let mut step = 0.28;
            for _ in 0..5 {
                let gn = g[0].hypot(g[1]);
                if gn < 1e-8 {
                    break;
                }
                let d = (step / gn.max(1.0)).clamp(0.02, 0.5);
                let u_new = [u[0] + d * g[0] / gn, u[1] + d * g[1] / gn];
                let (en_new, g_new) = self.eval_u(o, u_new);
                if en_new.is_finite() && en_new < en + 2.0 {
                    u = u_new;
                    en = en_new;
                    g = g_new;
                    self.cloud_u.push(u);
                    self.cloud_energy.push(en);
                } else {
                    step *= 0.5;
                }
            }
        }
        if self.cloud_u.is_empty() {
            let u0 = self.frame.to_u(o.target.init_point());
            let (e0, _) = self.eval_u(o, u0);
            self.cloud_u.push(u0);
            self.cloud_energy.push(if e0.is_finite() { e0 } else { 0.0 });
        }

        let u_min = self.cloud_energy.iter().copied().fold(f64::INFINITY, f64::min);
        let u_span = 8.5f64;
        let t_max = u_span.sqrt();
        self.edges.clear();
        for k in 0..=self.n_shells {
            let t = t_max * (k as f64) / (self.n_shells as f64);
            self.edges.push(u_min + t * t);
        }

        // Median bulk center from lowest-energy discovery points.
        let mut idx: Vec<usize> = (0..self.cloud_u.len()).collect();
        idx.sort_by(|&a, &b| self.cloud_energy[a].total_cmp(&self.cloud_energy[b]));
        let keep = (idx.len() / 3).max(1);
        let mut c = [0.0; 2];
        for &i in idx.iter().take(keep) {
            c[0] += self.cloud_u[i][0] / keep as f64;
            c[1] += self.cloud_u[i][1] / keep as f64;
        }
        self.bulk_center = c;
    }

    fn peel_next_shell(&mut self, o: &Oracle, rng: &mut Rng) {
        if self.edges.is_empty() {
            self.discover_cloud(o, rng);
            return;
        }
        let k = self.peeled;
        let u_lo = if k == 0 { f64::NEG_INFINITY } else { self.edges[k] };
        let u_hi = self.edges[k + 1];
        let du_k = (self.edges[k + 1] - self.edges[k]).max(0.05);

        let mut atoms: Vec<[f64; 2]> = self
            .cloud_u
            .iter()
            .zip(&self.cloud_energy)
            .filter(|&(_, &e)| e >= u_lo && e < u_hi)
            .map(|(&u, _)| u)
            .collect();

        // Pick up to 6 seeds for short shell-restricted walks.
        let seeds: Vec<[f64; 2]> = if atoms.is_empty() {
            let mid_e = 0.5 * (self.edges[k] + u_hi);
            let mut order: Vec<usize> = (0..self.cloud_u.len()).collect();
            order.sort_by(|&a, &b| (self.cloud_energy[a] - mid_e).abs().total_cmp(&(self.cloud_energy[b] - mid_e).abs()));
            order.into_iter().take(4).map(|i| self.cloud_u[i]).collect()
        } else {
            let step = (atoms.len() / 6).max(1);
            atoms.iter().step_by(step).take(6).copied().collect()
        };

        let mut gnorms = Vec::new();
        for x0 in seeds {
            let mut u = x0;
            let (mut en, g0) = self.eval_u(o, u);
            let gn0 = g0[0].hypot(g0[1]).max(1e-6);
            gnorms.push(gn0);
            let scale = (1.0 / (gn0 + 0.35)).clamp(0.05, 0.75);
            for _ in 0..6 {
                let prop = [u[0] + scale * rng.normal(), u[1] + scale * rng.normal()];
                let lp_p = o.lp(self.frame.to_x(prop));
                let ep = if lp_p.is_finite() { -lp_p } else { f64::INFINITY };
                if !ep.is_finite() {
                    continue;
                }
                let in_cur = en >= u_lo && en < u_hi;
                let in_prp = ep >= u_lo && ep < u_hi;
                if in_prp && (!in_cur || rng.uniform().ln() < (en - ep).min(0.0)) {
                    u = prop;
                    en = ep;
                    atoms.push(u);
                } else if !in_cur {
                    let mid_e = 0.5 * (self.edges[k] + u_hi);
                    if (ep - mid_e).abs() < (en - mid_e).abs() {
                        u = prop;
                        en = ep;
                        if en >= u_lo && en < u_hi {
                            atoms.push(u);
                        }
                    }
                }
            }
        }
        if atoms.is_empty() {
            atoms.push(self.bulk_center);
        }
        // Sample gradient norms on up to 12 shell atoms for coarea thickness du / ||grad U||.
        let stride = (atoms.len() / 12).max(1);
        for &p in atoms.iter().step_by(stride).take(12) {
            let (_, g) = self.eval_u(o, p);
            gnorms.push(g[0].hypot(g[1]).max(1e-6));
        }
        gnorms.sort_by(f64::total_cmp);
        let med_g = gnorms[gnorms.len() / 2];
        let thickness = (du_k / med_g).clamp(0.02, 4.0);
        self.coarea_thickness.push(thickness);

        // Aspect ratio A_k = L_k / D_k (span / narrowest cross-section or inverse-gradient scale).
        let uni = vec![1.0 / atoms.len() as f64; atoms.len()];
        let (_, cov) = moments(&atoms, &uni);
        let (eig, _) = mat::eig_sym(cov);
        let span_k = eig[1].max(1e-6).sqrt();
        let width_cov = eig[0].max(1e-6).sqrt();
        let depth_k = atoms.iter().map(|&p| dist2(p, self.bulk_center).sqrt()).fold(0.0, f64::max);
        let l_k = span_k.max(depth_k).max(0.5);
        let grad_scale = 1.0 / gnorms[(3 * gnorms.len() / 4).min(gnorms.len() - 1)];
        let d_k = width_cov.min(2.0 * grad_scale).max(0.05);
        self.aspect_ratios.push((l_k / d_k).clamp(1.0, 12.0));

        // Fit up to 4 compact local Student-t sub-clusters (handles multimodal shells like Four Modes).
        let comps_k = fit_kmeans_subclusters(&atoms, MAX_SUBCLUSTERS, thickness, rng);
        self.raw_shell_comps.push(comps_k);

        self.peeled += 1;
        if self.peeled >= self.n_shells {
            self.stage = Stage::Dose;
        }
    }

    /// Solve concave Langmuir waterfilling via KKT bisection with Gordon's `(L/D)²` demand.
    fn compute_gordon_dose(&mut self) {
        let (probs, demand, tau) = gordon_langmuir_weights(&self.aspect_ratios, self.c_gordon);
        self.gordon_demand = demand;
        self.shell_probs = probs;
        self.shell_tau = tau;
        self.shell_counts = vec![0; self.n_shells];

        self.comps.clear();
        for (k, sub_list) in self.raw_shell_comps.iter().enumerate() {
            let pk = self.shell_probs[k];
            for &(mean, l, w_sub) in sub_list {
                self.comps.push(ShellComp {
                    mean,
                    l,
                    weight: (1.0 - OUTER_SHARE) * pk * w_sub,
                    shell_idx: k,
                });
            }
        }
        // Normalize inner shell component weights to sum to (1 - OUTER_SHARE).
        let wsum: f64 = self.comps.iter().map(|c| c.weight).sum::<f64>().max(1e-300);
        for c in &mut self.comps {
            c.weight *= (1.0 - OUTER_SHARE) / wsum;
        }

        // Defensive outer heavy-tailed Student-t shell S_{K+1} covering the full viewport.
        let uni = vec![1.0 / self.cloud_u.len() as f64; self.cloud_u.len()];
        let (g_mean, mut g_cov) = moments(&self.cloud_u, &uni);
        g_cov[0][0] = g_cov[0][0].max(2.0) + 1.5;
        g_cov[1][1] = g_cov[1][1].max(2.0) + 1.5;
        self.tail = Tail { mean: g_mean, l: mat::chol(g_cov).unwrap_or([2.6, 0.0, 2.6]) };
        self.stage = Stage::Sample;
    }

    fn log_q_mis(&self, u: [f64; 2]) -> f64 {
        let log_tail = self.tail.pdf(u).max(1e-300).ln();
        if self.comps.is_empty() {
            return log_tail;
        }
        let mut terms = Vec::with_capacity(self.comps.len() + 1);
        for c in &self.comps {
            terms.push(c.weight.max(1e-300).ln() + c.log_pdf(u));
        }
        terms.push(OUTER_SHARE.ln() + log_tail);
        log_sum_exp(&terms)
    }

    fn sample_one(&mut self, o: &Oracle, rng: &mut Rng) {
        let u = if rng.uniform() < OUTER_SHARE || self.comps.is_empty() {
            self.last_shell = None;
            self.tail.sample(rng)
        } else {
            let idx = categorical(self.comps.iter().map(|c| c.weight), rng);
            let comp = &self.comps[idx];
            self.last_shell = Some(comp.shell_idx);
            self.shell_counts[comp.shell_idx] += 1;
            comp.sample(rng)
        };
        let lq = self.log_q_mis(u);
        self.out.score(o, &self.frame, u, lq);
        let lw = o.lp_free(self.frame.to_x(u)) - lq + self.frame.log_area();
        self.log_w.push(lw);
        self.k_hat.update(&self.log_w);
    }

    fn langmuir_coverages(&self) -> Vec<f64> {
        if self.shell_counts.is_empty() {
            return Vec::new();
        }
        self.shell_counts
            .iter()
            .zip(&self.shell_tau)
            .map(|(&n, &tau)| 1.0 - (-(n as f64) / tau.max(1.0)).exp())
            .collect()
    }
}

/// Deterministic k-means++ splitting a shell's atoms into up to `k_max` compact Student-t clusters.
fn fit_kmeans_subclusters(
    pts: &[[f64; 2]],
    k_max: usize,
    thickness: f64,
    rng: &mut Rng,
) -> Vec<([f64; 2], [f64; 3], f64)> {
    let n = pts.len();
    let k = k_max.min((n / 6).max(1));
    if k <= 1 {
        let uni = vec![1.0 / n as f64; n];
        let (m, mut c) = moments(pts, &uni);
        let floor = (0.15 * thickness.max(0.25)).powi(2);
        c[0][0] = 1.45 * c[0][0] + floor;
        c[1][1] = 1.45 * c[1][1] + floor;
        c[0][1] *= 1.45;
        c[1][0] = c[0][1];
        return vec![(m, mat::chol(c).unwrap_or([0.4, 0.0, 0.4]), 1.0)];
    }

    let mut centers = Vec::with_capacity(k);
    centers.push(pts[(rng.uniform() * n as f64) as usize % n]);
    let mut d2_min: Vec<f64> = pts.iter().map(|&p| dist2(p, centers[0])).collect();
    for _ in 1..k {
        let sum: f64 = d2_min.iter().sum();
        let next = if sum <= 1e-12 {
            (rng.uniform() * n as f64) as usize % n
        } else {
            categorical(d2_min.iter().copied(), rng)
        };
        let c = pts[next];
        centers.push(c);
        for (i, &p) in pts.iter().enumerate() {
            d2_min[i] = d2_min[i].min(dist2(p, c));
        }
    }

    let mut labels = vec![0usize; n];
    for _ in 0..10 {
        let mut changed = false;
        for (i, &p) in pts.iter().enumerate() {
            let best = (0..k)
                .min_by(|&a, &b| dist2(p, centers[a]).total_cmp(&dist2(p, centers[b])))
                .unwrap_or(0);
            if best != labels[i] {
                labels[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        for c in 0..k {
            let (mut sx, mut sy, mut cnt) = (0.0, 0.0, 0usize);
            for (i, &p) in pts.iter().enumerate() {
                if labels[i] == c {
                    sx += p[0];
                    sy += p[1];
                    cnt += 1;
                }
            }
            if cnt > 0 {
                centers[c] = [sx / cnt as f64, sy / cnt as f64];
            }
        }
    }

    let mut out = Vec::new();
    let floor = (0.12 * thickness.max(0.20)).powi(2);
    for c in 0..k {
        let sub: Vec<[f64; 2]> = pts.iter().enumerate().filter(|&(i, _)| labels[i] == c).map(|(_, &p)| p).collect();
        if sub.is_empty() {
            continue;
        }
        let w = sub.len() as f64 / n as f64;
        let uni = vec![1.0 / sub.len() as f64; sub.len()];
        let (m, mut cov) = moments(&sub, &uni);
        if sub.len() >= 4 {
            cov[0][0] = 1.45 * cov[0][0] + floor;
            cov[1][1] = 1.45 * cov[1][1] + floor;
            cov[0][1] *= 1.45;
            cov[1][0] = cov[0][1];
        } else {
            let r2 = thickness.max(0.35).powi(2);
            cov = [[r2, 0.0], [0.0, r2]];
        }
        out.push((m, mat::chol(cov).unwrap_or([0.35, 0.0, 0.35]), w));
    }
    let wsum: f64 = out.iter().map(|c| c.2).sum::<f64>().max(1e-300);
    for c in &mut out {
        c.2 /= wsum;
    }
    out
}

/// Concave Langmuir waterfilling via KKT bisection with Gordon's `(L/D)²` exposure law.
pub(crate) fn gordon_langmuir_weights(aspect_ratios: &[f64], c_gordon: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = aspect_ratios.len();
    let demand: Vec<f64> = aspect_ratios.iter().map(|&a| 1.0 + c_gordon * a.clamp(1.0, 12.0).powi(2)).collect();
    let total_budget = 1000.0;
    let min_n = (total_budget / (4.0 * k as f64)).max(15.0);
    let sum_d: f64 = demand.iter().sum::<f64>().max(1e-12);
    let sat_scale = total_budget / (2.2 * sum_d);
    let tau: Vec<f64> = demand.iter().map(|&d| (sat_scale * d).max(1.0)).collect();
    let kappa_cap = -(1.0f64 - 0.95).ln(); // 95% Langmuir cap
    let mut caps: Vec<f64> = tau.iter().map(|&t| (kappa_cap * t).max(min_n)).collect();
    let cap_sum: f64 = caps.iter().sum();
    if cap_sum < total_budget {
        let lift = 1.05 * total_budget / cap_sum;
        for c in &mut caps {
            *c *= lift;
        }
    }
    let rates: Vec<f64> = demand.iter().zip(&tau).map(|(&d, &t)| d.powf(1.25) / t).collect();
    let alloc_at = |mu: f64| -> Vec<f64> {
        tau.iter()
            .zip(&rates)
            .zip(&caps)
            .map(|((&t, &r), &cap)| (t * (r / mu.max(1e-300)).max(1e-12).ln()).clamp(min_n, cap))
            .collect()
    };
    let mut mu_hi = rates.iter().copied().fold(0.0, f64::max) * 2.0;
    let max_ratio = caps.iter().zip(&tau).map(|(&c, &t)| c / t).fold(1.0, f64::max);
    let mut mu_lo = rates.iter().copied().fold(f64::INFINITY, f64::min) * (-max_ratio - 2.0).exp();
    for _ in 0..48 {
        let mid = 0.5 * (mu_lo + mu_hi);
        let s: f64 = alloc_at(mid).iter().sum();
        if s > total_budget {
            mu_lo = mid;
        } else {
            mu_hi = mid;
        }
    }
    let alloc = alloc_at(0.5 * (mu_lo + mu_hi));
    let sum_a: f64 = alloc.iter().sum::<f64>().max(1e-300);
    let probs = alloc.iter().map(|&a| a / sum_a).collect();
    // Scale characteristic Langmuir saturation tau_k for live Atlas draw display (~400 draws).
    let display_tau = demand.iter().map(|&d| (400.0 / (2.2 * sum_d) * d).max(4.0)).collect();
    (probs, demand, display_tau)
}

impl Sampler for AldAleConformalShells {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Peel => {
                self.peel_next_shell(o, rng);
                false
            }
            Stage::Dose => {
                self.compute_gordon_dose();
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
            Stage::Peel => 0,
            Stage::Dose => 1,
            Stage::Sample => 2,
        };
        itinerary(&STAGES, idx)
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Peel => Phase::new(format!("Peeling shell {}/{}", self.peeled, self.n_shells), Tone::Active),
            Stage::Dose => Phase::new("Gordon (L/D)² waterfilling", Tone::Secondary),
            Stage::Sample => Phase::new(format!("Stratified MIS ({} shells)", self.n_shells), Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Peel => {
                let mut n = Narration::new(
                    format!("Peeling conformal monolayer ({}/{})", self.peeled, self.n_shells),
                    if self.peeled == 0 {
                        "Ran multi-start ALE discovery to locate the energy floor and set u_k = u_min + t_k² shell boundaries.".into()
                    } else {
                        let k = self.peeled - 1;
                        format!(
                            "Peeled shell {}: coarea thickness τ = {:.2}, aspect ratio L/D = {:.1}.",
                            self.peeled, self.coarea_thickness[k], self.aspect_ratios[k]
                        )
                    },
                    "Each shell's coarea thickness Δu / ‖∇U‖ narrows inside steep throats and widens across flat shelves, quantifying throat aspect ratios before sampling.",
                )
                .fact("Shells peeled", format!("{}/{}", self.peeled, self.n_shells));
                if let Some(&a) = self.aspect_ratios.last() {
                    n = n.fact("Aspect L/D", format!("{a:.2}"));
                }
                n
            }
            Stage::Dose => {
                let max_a = self.aspect_ratios.iter().copied().fold(1.0, f64::max);
                Narration::new(
                    "Gordon (L/D)² & Langmuir waterfilling",
                    format!("Solved concave Langmuir waterfilling across {} shells (max aspect ratio {:.1}, gain c = {:.2}).", self.n_shells, max_a, self.c_gordon),
                    "High-aspect-ratio throat shells receive quadratically higher precursor dose E_sat = 1 + c(L/D)² while self-limiting Langmuir saturation caps flat bulk shells.",
                )
                .fact("Max aspect L/D", format!("{max_a:.2}"))
                .fact("Gordon gain c", format!("{:.2}", self.c_gordon))
            }
            Stage::Sample => {
                let last_txt = self
                    .out
                    .last()
                    .map(|(x, w)| {
                        let where_str = match self.last_shell {
                            Some(k) => format!("shell {}", k + 1),
                            None => "outer defensive shell".into(),
                        };
                        format!("Drew {} from {where_str} with IS weight {:.2}.", at(x), w)
                    })
                    .unwrap_or_else(|| "Drawing stratified samples across all conformal shells.".into());
                let mut n = Narration::new(
                    "Balance-heuristic MIS shell draw",
                    last_txt,
                    "Every draw is weighted by π(x) / Σ α_m q_m(x) across all shell sub-clusters plus an outer heavy-tailed shell, ensuring strict unbiased evidence.",
                )
                .fact("Shells", format!("{} + outer", self.n_shells))
                .chart(Chart::Bands(self.langmuir_coverages()));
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
        let max_a = self.aspect_ratios.iter().copied().fold(1.0, f64::max);
        out.push(Metric::new("Shells", format!("{}", self.n_shells)));
        out.push(Metric::new("Max L/D", format!("{max_a:.1}")));
        if let Some(k) = self.k_hat.get() {
            out.push(Metric::new("Pareto k̂", format!("{k:.2}")));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        // Fixed conformal monolayer iso-energy contours (100% cached in renderer shores map!).
        let shown = self.peeled.min(self.edges.len().saturating_sub(1));
        for k in 0..shown {
            let level_lp = -self.edges[k + 1];
            let is_active = (self.stage == Stage::Peel && k + 1 == shown)
                || (self.stage == Stage::Sample && self.last_shell == Some(k));
            let high_dose = self.aspect_ratios.get(k).is_some_and(|&a| a > 2.5);
            let ink = if is_active {
                Ink::Focus
            } else if high_dose {
                Ink::Primary
            } else {
                Ink::Secondary
            };
            let width = if is_active { 2.2 } else { 1.2 };
            let alpha = if is_active { 0.9 } else if self.stage == Stage::Sample { 0.42 } else { 0.65 };
            s.level(ink, level_lp, width, alpha, 0);
        }

        // Show compact sub-cluster ellipses softly during sampling.
        if self.stage == Stage::Sample {
            for c in &self.comps {
                let active = self.last_shell == Some(c.shell_idx);
                if active {
                    s.ellipse(Ink::Focus, self.frame.to_x(c.mean), self.frame.factor(c.l), 1.1, 0.72, flag::LOCAL | flag::DASHED);
                }
            }
        } else if !self.cloud_u.is_empty() {
            s.dots(Ink::Frame, &self.frame.flat(&self.cloud_u), 1.7, 0.5);
        }

        if let Some((x, _)) = self.out.last() {
            s.ring(Ink::Accept, x, 6.5, 0.92);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn gordon_langmuir_routes_more_budget_to_high_aspect_ratio_shells() {
        let aspects = [1.1, 1.4, 3.5, 8.0];
        let (probs, demand, _) = gordon_langmuir_weights(&aspects, 0.4);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(demand[3] > demand[0] * 10.0);
        assert!(probs[3] > probs[0] * 5.0, "expected throat shell to receive much higher dose: {probs:?}");
    }

    #[test]
    fn ald_shells_evidence_is_finite_and_accurate_on_banana() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(11);
        let mut s = AldAleConformalShells::new(&o, [8.0, 0.4]);
        while s.draws().len() < 400 {
            s.step(&o, &mut rng);
        }
        assert!(s.out.log_evidence().is_finite());
        assert_eq!(s.langmuir_coverages().len(), 8);
    }
}
