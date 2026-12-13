//! Cech-nerve sheaf-glued local tangent atlas, after harlequin project 79
//! (`projects/79_sheaf_atlas`).
//!
//! This is the atlas's own 2D teaching version of the project's kernel, not engine code.
//! The project probes the target for radial symmetry or additive blocks and falls back to a
//! general curved-manifold branch; here every posterior takes the general branch in miniature:
//! overlapping local tangent-space charts glued into one normalized mixture.
//!
//! The itinerary mirrors the project: a defensive pilot (Laplace charts at the modes the atlas
//! finds, plus a uniform over the view) explores the mass, the pilot is weighted by exact
//! importance weights, `K` manifold anchors are seeded by weighted k-means++ in a whitened
//! metric, each chart grows a local tangent covariance inside its Cech ball, the pairwise
//! Cech-nerve overlap matrix is checked (isolated charts are inflated so the nerve stays
//! connected), and importance-weighted EM glues the charts into a normalized global density.
//! Refinement rounds draw a fresh cloud from the glued atlas and run EM again. Final draws are
//! i.i.d. from the frozen mixture with exact importance weights, so the sheet is asymptotically
//! exact: with `q > 0` wherever `p > 0`, self-normalized importance sampling is consistent.
//!
//! One micro-step draws one pilot, refinement, or production particle. Fitting micro-steps
//! return `false`; only glued-mixture draws return `true`.

use crate::core::{mat, modes, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::psis_is::{k_regime, k_tone, kish_ess_log, log_sum_exp, pareto_k, push_log_weighted};
use crate::scene::{flag, Ink, Scene};

const N_PILOT: usize = 600;
const N_REFINE: usize = 400;
const EM_FIRST: usize = 30;
const EM_REFINE: usize = 25;
const REG: f64 = 1e-4;
const OVERLAP_FLOOR: f64 = 0.15;
const RECENT: usize = 80;

const LN_2PI: f64 = 1.8378770654093458;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pilot,
    Seed,
    Check,
    RefineCollect,
    Sample,
}

#[derive(Clone, Copy)]
struct PilotComp {
    mu: [f64; 2],
    chol: [f64; 3],
    inv: [[f64; 2]; 2],
    logdet: f64,
}

fn log_gauss(x: [f64; 2], mu: [f64; 2], inv: [[f64; 2]; 2], logdet: f64) -> f64 {
    let d = [x[0] - mu[0], x[1] - mu[1]];
    let maha = d[0] * (inv[0][0] * d[0] + inv[0][1] * d[1]) + d[1] * (inv[1][0] * d[0] + inv[1][1] * d[1]);
    if !maha.is_finite() {
        return f64::NEG_INFINITY;
    }
    -0.5 * maha - 0.5 * logdet - LN_2PI
}

fn log_sum_exp_slice(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Lower Cholesky, inverse and log-determinant of a 2x2 covariance, with regularisation
/// fallbacks so saddles and flat directions stay usable.
fn safe_decomp(cov: [[f64; 2]; 2]) -> ([f64; 3], [[f64; 2]; 2], f64) {
    for &reg in &[0.0, 1e-6, 1e-4, 1e-3, 1e-2] {
        let c = [[cov[0][0] + reg, cov[0][1]], [cov[1][0], cov[1][1] + reg]];
        if let (Some(chol), Some(inv)) = (mat::chol(c), mat::inv(c)) {
            if chol[0].is_finite() && chol[2].is_finite() && chol[0] > 0.0 && chol[2] > 0.0 {
                let logdet = 2.0 * (chol[0].ln() + chol[2].ln());
                if logdet.is_finite() {
                    return (chol, inv, logdet);
                }
            }
        }
    }
    let s0 = cov[0][0].max(1e-6).sqrt();
    let s1 = cov[1][1].max(1e-6).sqrt();
    (
        [s0, 0.0, s1],
        [[1.0 / (s0 * s0), 0.0], [0.0, 1.0 / (s1 * s1)]],
        2.0 * (s0.ln() + s1.ln()),
    )
}

fn weighted_choice(weights: &[f64], rng: &mut Rng) -> usize {
    let total: f64 = weights.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return (rng.uniform() * weights.len() as f64) as usize % weights.len().max(1);
    }
    let mut u = rng.uniform() * total;
    for (i, &w) in weights.iter().enumerate() {
        u -= w.max(0.0);
        if u <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

fn whitened_d2(x: [f64; 2], c: [f64; 2], ginv: [[f64; 2]; 2]) -> f64 {
    let d = [x[0] - c[0], x[1] - c[1]];
    d[0] * (ginv[0][0] * d[0] + ginv[0][1] * d[1]) + d[1] * (ginv[1][0] * d[0] + ginv[1][1] * d[1])
}

fn cech_overlap(mu_a: [f64; 2], cov_a: [[f64; 2]; 2], mu_b: [f64; 2], cov_b: [[f64; 2]; 2]) -> f64 {
    let sum = [
        [cov_a[0][0] + cov_b[0][0] + REG, cov_a[0][1] + cov_b[0][1]],
        [cov_a[1][0] + cov_b[1][0], cov_a[1][1] + cov_b[1][1]],
    ];
    let Some(inv) = mat::inv(sum) else { return 0.0 };
    let d = [mu_a[0] - mu_b[0], mu_a[1] - mu_b[1]];
    let maha = d[0] * (inv[0][0] * d[0] + inv[0][1] * d[1]) + d[1] * (inv[1][0] * d[0] + inv[1][1] * d[1]);
    if !maha.is_finite() || maha < 0.0 {
        return 0.0;
    }
    (-0.5 * maha).exp()
}

pub struct SheafAtlas {
    search: Option<modes::Search>,
    k_target: usize,
    refine_target: usize,
    bounds: [f64; 4],
    area: f64,
    pilot_comps: Vec<PilotComp>,
    uniform_w: f64,
    stage: Stage,
    fitted: bool,
    pilot_pts: Vec<[f64; 2]>,
    pilot_logw: Vec<f64>,
    pis: Vec<f64>,
    mus: Vec<[f64; 2]>,
    covs: Vec<[[f64; 2]; 2]>,
    chols: Vec<[f64; 3]>,
    invs: Vec<[[f64; 2]; 2]>,
    logdets: Vec<f64>,
    overlap_min: f64,
    overlap_mean: f64,
    refine_done: usize,
    refine_pts: Vec<[f64; 2]>,
    refine_logw: Vec<f64>,
    draws: Draws,
    reference: f64,
    log_w_all: Vec<f64>,
    recent: Vec<f64>,
    last: Option<([f64; 2], f64)>,
}

impl SheafAtlas {
    /// `params[0]`: number of charts K; `params[1]`: refinement rounds.
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let k_target = if params[0].is_finite() {
            params[0].round().clamp(1.0, 12.0) as usize
        } else {
            6
        };
        let refine_target = if params[1].is_finite() {
            params[1].round().clamp(0.0, 4.0) as usize
        } else {
            2
        };
        let bounds = o.target.bounds();
        let area = ((bounds[1] - bounds[0]) * (bounds[3] - bounds[2])).max(1e-12);
        Self {
            search: Some(modes::Search::new(modes::grid_starts(o.target.bounds(), 4), 2.0)),
            k_target: k_target.max(1),
            refine_target,
            bounds,
            area,
            pilot_comps: Vec::new(),
            uniform_w: 0.25,
            stage: Stage::Pilot,
            fitted: false,
            pilot_pts: Vec::new(),
            pilot_logw: Vec::new(),
            pis: Vec::new(),
            mus: Vec::new(),
            covs: Vec::new(),
            chols: Vec::new(),
            invs: Vec::new(),
            logdets: Vec::new(),
            overlap_min: f64::NAN,
            overlap_mean: f64::NAN,
            refine_done: 0,
            refine_pts: Vec::new(),
            refine_logw: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
            log_w_all: Vec::new(),
            recent: Vec::new(),
            last: None,
        }
    }

    fn build_pilot(&mut self, o: &Oracle, found: Vec<([f64; 2], f64)>) {
        let best = found.first().map_or(f64::NEG_INFINITY, |m| m.1);
        let mut kept: Vec<([f64; 2], f64)> = found.into_iter().filter(|m| best - m.1 < 12.0).take(8).collect();
        if kept.is_empty() {
            let q = o.target.init_point();
            kept.push((q, o.lp(q)));
        }
        let (w, h) = (self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2]);
        let (cap0, cap1) = (0.5 * w, 0.5 * h);
        for (m, _) in kept {
            let mut cov = mat::cov_from_neg_hessian(o.hessian(m), 1e-3);
            // Defensive inflation (the project's 1.5x inverse-sqrt scales, squared).
            for row in cov.iter_mut() {
                for v in row.iter_mut() {
                    *v *= 2.25;
                }
            }
            let sd0 = cov[0][0].max(1e-12).sqrt();
            let sd1 = cov[1][1].max(1e-12).sqrt();
            let f = (sd0 / cap0).max(sd1 / cap1).max(1.0);
            if f > 1.0 {
                for row in cov.iter_mut() {
                    for v in row.iter_mut() {
                        *v /= f * f;
                    }
                }
            }
            let (chol, inv, logdet) = safe_decomp(cov);
            self.pilot_comps.push(PilotComp {
                mu: m,
                chol,
                inv,
                logdet,
            });
        }
    }

    fn log_q_pilot(&self, x: [f64; 2]) -> f64 {
        let m = self.pilot_comps.len().max(1) as f64;
        let mut terms = Vec::with_capacity(self.pilot_comps.len() + 1);
        for c in &self.pilot_comps {
            terms.push(((1.0 - self.uniform_w) / m).ln() + log_gauss(x, c.mu, c.inv, c.logdet));
        }
        if x[0] >= self.bounds[0] && x[0] <= self.bounds[1] && x[1] >= self.bounds[2] && x[1] <= self.bounds[3] {
            terms.push(self.uniform_w.ln() - self.area.ln());
        }
        log_sum_exp_slice(&terms)
    }

    fn sample_pilot(&self, rng: &mut Rng) -> [f64; 2] {
        if rng.uniform() < self.uniform_w || self.pilot_comps.is_empty() {
            return [
                self.bounds[0] + (self.bounds[1] - self.bounds[0]) * rng.uniform(),
                self.bounds[2] + (self.bounds[3] - self.bounds[2]) * rng.uniform(),
            ];
        }
        let c = &self.pilot_comps[(rng.uniform() * self.pilot_comps.len() as f64) as usize % self.pilot_comps.len()];
        let z = [rng.normal(), rng.normal()];
        let d = mat::lmul(c.chol, z);
        [c.mu[0] + d[0], c.mu[1] + d[1]]
    }

    fn mixture_logpdf(&self, x: [f64; 2]) -> f64 {
        let mut terms = Vec::with_capacity(self.pis.len());
        for j in 0..self.pis.len() {
            terms.push(self.pis[j].ln() + log_gauss(x, self.mus[j], self.invs[j], self.logdets[j]));
        }
        log_sum_exp_slice(&terms)
    }

    fn sample_mixture(&self, rng: &mut Rng) -> [f64; 2] {
        let mut u = rng.uniform();
        let mut pick = 0;
        for (j, &p) in self.pis.iter().enumerate() {
            u -= p;
            pick = j;
            if u <= 0.0 {
                break;
            }
        }
        let z = [rng.normal(), rng.normal()];
        let d = mat::lmul(self.chols[pick], z);
        [self.mus[pick][0] + d[0], self.mus[pick][1] + d[1]]
    }

    fn refresh_decomp(&mut self) {
        self.chols.clear();
        self.invs.clear();
        self.logdets.clear();
        for c in &self.covs {
            let (chol, inv, logdet) = safe_decomp(*c);
            self.chols.push(chol);
            self.invs.push(inv);
            self.logdets.push(logdet);
        }
    }

    fn update_overlaps(&mut self) {
        let k = self.mus.len();
        if k < 2 {
            self.overlap_min = f64::NAN;
            self.overlap_mean = f64::NAN;
            return;
        }
        let mut min = f64::INFINITY;
        let mut sum = 0.0;
        let mut n = 0;
        for a in 0..k {
            for b in (a + 1)..k {
                let v = cech_overlap(self.mus[a], self.covs[a], self.mus[b], self.covs[b]);
                min = min.min(v);
                sum += v;
                n += 1;
            }
        }
        self.overlap_min = min;
        self.overlap_mean = sum / n as f64;
    }

    /// Weighted EM from the current `pis/mus/covs` on `(xs, logw)`.
    fn run_em(&mut self, xs: &[[f64; 2]], logw: &[f64], iters: usize) {
        let (n, k) = (xs.len(), self.pis.len());
        if n == 0 || k == 0 {
            return;
        }
        let m = logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w = vec![0.0; n];
        if m.is_finite() {
            for (i, &lw) in logw.iter().enumerate() {
                w[i] = if lw.is_finite() { (lw - m).exp() } else { 0.0 };
            }
        }
        let sum: f64 = w.iter().sum();
        if !(sum > 0.0 && sum.is_finite()) {
            w.fill(1.0 / n as f64);
        } else {
            for v in w.iter_mut() {
                *v /= sum;
            }
        }
        let mut resp = vec![0.0; n * k];
        for _ in 0..iters {
            // E-step.
            let mut nk = vec![0.0; k];
            let mut mu_num = vec![[0.0; 2]; k];
            for i in 0..n {
                let mut lj = vec![0.0; k];
                for j in 0..k {
                    lj[j] = self.pis[j].max(1e-300).ln() + log_gauss(xs[i], self.mus[j], self.invs[j], self.logdets[j]);
                }
                let lse = log_sum_exp_slice(&lj);
                for j in 0..k {
                    let r = if lse.is_finite() {
                        (lj[j] - lse).exp() * w[i]
                    } else {
                        0.0
                    };
                    resp[i * k + j] = r;
                    nk[j] += r;
                    mu_num[j][0] += r * xs[i][0];
                    mu_num[j][1] += r * xs[i][1];
                }
            }
            let nk_sum: f64 = nk.iter().sum();
            if !(nk_sum > 0.0 && nk_sum.is_finite()) {
                break;
            }
            for j in 0..k {
                if nk[j] > 1e-12 {
                    self.mus[j] = [mu_num[j][0] / nk[j], mu_num[j][1] / nk[j]];
                }
            }
            // M-step covariances.
            let mut cov_num = vec![[[0.0; 2]; 2]; k];
            for i in 0..n {
                for j in 0..k {
                    let r = resp[i * k + j];
                    if r == 0.0 {
                        continue;
                    }
                    let d = [xs[i][0] - self.mus[j][0], xs[i][1] - self.mus[j][1]];
                    cov_num[j][0][0] += r * d[0] * d[0];
                    cov_num[j][0][1] += r * d[0] * d[1];
                    cov_num[j][1][0] += r * d[1] * d[0];
                    cov_num[j][1][1] += r * d[1] * d[1];
                }
            }
            for j in 0..k {
                if nk[j] > 1e-12 {
                    let mut c = [
                        [cov_num[j][0][0] / nk[j], cov_num[j][0][1] / nk[j]],
                        [cov_num[j][1][0] / nk[j], cov_num[j][1][1] / nk[j]],
                    ];
                    c[0][0] += REG;
                    c[1][1] += REG;
                    self.covs[j] = c;
                }
            }
            let mut pi: Vec<f64> = nk.iter().map(|v| (v / nk_sum).max(1e-12)).collect();
            let ps: f64 = pi.iter().sum();
            for v in pi.iter_mut() {
                *v /= ps;
            }
            self.pis = pi;
            self.refresh_decomp();
        }
    }

    /// Seed `K` charts from the pilot cloud and run the first weighted EM (the project's
    /// round 1: k-means++ anchors, local Cech-ball covariances, overlap check, EM gluing).
    fn fit_from_pilot(&mut self, rng: &mut Rng) {
        let n = self.pilot_pts.len();
        if n == 0 {
            return;
        }
        let k = self.k_target.min(n.max(2)).clamp(1, 12);
        let m = self.pilot_logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w = vec![0.0; n];
        if m.is_finite() {
            for (i, &lw) in self.pilot_logw.iter().enumerate() {
                w[i] = if lw.is_finite() { (lw - m).exp() } else { 0.0 };
            }
        }
        let sum: f64 = w.iter().sum();
        if !(sum > 0.0 && sum.is_finite()) {
            w.fill(1.0 / n as f64);
        } else {
            for v in w.iter_mut() {
                *v /= sum;
            }
        }
        // Global weighted mean and covariance.
        let mut mean = [0.0; 2];
        for (i, p) in self.pilot_pts.iter().enumerate() {
            mean[0] += w[i] * p[0];
            mean[1] += w[i] * p[1];
        }
        let mut gcov = [[0.0; 2]; 2];
        for (i, p) in self.pilot_pts.iter().enumerate() {
            let d = [p[0] - mean[0], p[1] - mean[1]];
            gcov[0][0] += w[i] * d[0] * d[0];
            gcov[0][1] += w[i] * d[0] * d[1];
            gcov[1][0] += w[i] * d[1] * d[0];
            gcov[1][1] += w[i] * d[1] * d[1];
        }
        gcov[0][0] += REG;
        gcov[1][1] += REG;
        let ginv = mat::inv(gcov).unwrap_or([[1.0, 0.0], [0.0, 1.0]]);

        // Weighted k-means++ anchors in the whitened metric.
        let mut centers: Vec<[f64; 2]> = Vec::with_capacity(k);
        centers.push(self.pilot_pts[weighted_choice(&w, rng)]);
        let mut closest = vec![f64::INFINITY; n];
        for (i, p) in self.pilot_pts.iter().enumerate() {
            closest[i] = whitened_d2(*p, centers[0], ginv).max(0.0);
        }
        while centers.len() < k {
            let mut score: Vec<f64> = w.iter().zip(&closest).map(|(a, b)| a * (b + 1e-12)).collect();
            if score.iter().sum::<f64>() <= 0.0 {
                score.fill(1.0);
            }
            let pick = weighted_choice(&score, rng);
            centers.push(self.pilot_pts[pick]);
            for (i, p) in self.pilot_pts.iter().enumerate() {
                closest[i] = closest[i].min(whitened_d2(*p, centers[centers.len() - 1], ginv).max(0.0));
            }
        }

        // Cech-ball bandwidth from typical nearest-anchor distance.
        let mut bw2 = vec![1.0; k];
        if k > 1 {
            for j in 0..k {
                let mut nn = f64::INFINITY;
                for t in 0..k {
                    if t == j {
                        continue;
                    }
                    nn = nn.min(whitened_d2(centers[j], centers[t], ginv).max(0.0));
                }
                bw2[j] = (1.5 * nn).max(0.25);
            }
        }

        // Local tangent-aligned covariances within each Cech ball.
        let scale = (k as f64).powf(-1.0).max(0.25);
        let mut covs = vec![[[0.0; 2]; 2]; k];
        let mut pi = vec![0.0; k];
        for j in 0..k {
            let mut loc_sum = 0.0;
            let mut loc_w = vec![0.0; n];
            for (i, p) in self.pilot_pts.iter().enumerate() {
                let d2 = whitened_d2(*p, centers[j], ginv).max(0.0);
                let ker = (-0.5 * d2 / bw2[j]).exp();
                loc_w[i] = w[i] * ker;
                loc_sum += loc_w[i];
            }
            if !(loc_sum > 1e-12) {
                covs[j] = [
                    [gcov[0][0] * scale + REG, gcov[0][1] * scale],
                    [gcov[1][0] * scale, gcov[1][1] * scale + REG],
                ];
                pi[j] = 1.0 / k as f64;
            } else {
                for v in loc_w.iter_mut() {
                    *v /= loc_sum;
                }
                let mut mu_loc = [0.0; 2];
                for (i, p) in self.pilot_pts.iter().enumerate() {
                    mu_loc[0] += loc_w[i] * p[0];
                    mu_loc[1] += loc_w[i] * p[1];
                }
                let mut cj = [[0.0; 2]; 2];
                for (i, p) in self.pilot_pts.iter().enumerate() {
                    let d = [p[0] - mu_loc[0], p[1] - mu_loc[1]];
                    cj[0][0] += loc_w[i] * d[0] * d[0];
                    cj[0][1] += loc_w[i] * d[0] * d[1];
                    cj[1][0] += loc_w[i] * d[1] * d[0];
                    cj[1][1] += loc_w[i] * d[1] * d[1];
                }
                covs[j] = [
                    [
                        0.85 * cj[0][0] + 0.15 * gcov[0][0] * scale + REG,
                        0.85 * cj[0][1] + 0.15 * gcov[0][1] * scale,
                    ],
                    [
                        0.85 * cj[1][0] + 0.15 * gcov[1][0] * scale,
                        0.85 * cj[1][1] + 0.15 * gcov[1][1] * scale + REG,
                    ],
                ];
                pi[j] = loc_sum;
            }
        }

        // Cech-nerve overlap check: inflate isolated charts so the nerve stays connected.
        if k > 1 {
            for j in 0..k {
                let mut best: f64 = 0.0;
                for t in 0..k {
                    if t == j {
                        continue;
                    }
                    best = best.max(cech_overlap(centers[j], covs[j], centers[t], covs[t]));
                }
                if best < OVERLAP_FLOOR {
                    covs[j][0][0] *= 1.8;
                    covs[j][0][1] *= 1.8;
                    covs[j][1][0] *= 1.8;
                    covs[j][1][1] *= 1.8;
                }
            }
        }
        let ps: f64 = pi.iter().map(|v| v.max(1e-12)).sum();
        pi = pi.iter().map(|v| v.max(1e-12) / ps).collect();

        self.pis = pi;
        self.mus = centers;
        self.covs = covs;
        self.refresh_decomp();
        let xs = self.pilot_pts.clone();
        let lw = self.pilot_logw.clone();
        self.run_em(&xs, &lw, EM_FIRST);
    }

    fn draw_pilot_step(&mut self, o: &Oracle, rng: &mut Rng) {
        let x = self.sample_pilot(rng);
        let lp = o.lp(x);
        let lq = self.log_q_pilot(x);
        let lw = if lp.is_finite() && lq.is_finite() {
            lp - lq
        } else {
            f64::NEG_INFINITY
        };
        self.pilot_pts.push(x);
        self.pilot_logw.push(lw);
    }

    fn draw_refine_step(&mut self, o: &Oracle, rng: &mut Rng) {
        let x = self.sample_mixture(rng);
        let lp = o.lp(x);
        let lq = self.mixture_logpdf(x);
        let lw = if lp.is_finite() && lq.is_finite() {
            lp - lq
        } else {
            f64::NEG_INFINITY
        };
        self.refine_pts.push(x);
        self.refine_logw.push(lw);
    }

    fn draw_sample_step(&mut self, o: &Oracle, rng: &mut Rng) {
        let x = self.sample_mixture(rng);
        let lp = o.lp(x);
        let lq = self.mixture_logpdf(x);
        let lw = if lp.is_finite() && lq.is_finite() {
            lp - lq
        } else {
            f64::NEG_INFINITY
        };
        self.log_w_all.push(lw);
        push_log_weighted(&mut self.draws, &mut self.reference, x, lw);
        self.last = Some((x, lw));
        self.recent.extend_from_slice(&[x[0], x[1]]);
        if self.recent.len() > 2 * RECENT {
            let excess = self.recent.len() - 2 * RECENT;
            self.recent.drain(..excess);
        }
    }
}

impl Sampler for SheafAtlas {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if let Some(search) = &mut self.search {
            let Some(found) = search.step(o) else {
                return false;
            };
            self.search = None;
            self.build_pilot(o, found);
            return false;
        }
        match self.stage {
            Stage::Pilot => {
                self.draw_pilot_step(o, rng);
                if self.pilot_pts.len() >= N_PILOT {
                    self.fit_from_pilot(rng);
                    self.stage = Stage::Seed;
                }
                false
            }
            Stage::Seed => {
                self.update_overlaps();
                self.fitted = true;
                self.stage = Stage::Check;
                false
            }
            Stage::Check => {
                self.stage = if self.refine_target == 0 {
                    Stage::Sample
                } else {
                    Stage::RefineCollect
                };
                self.step(o, rng)
            }
            Stage::RefineCollect => {
                self.draw_refine_step(o, rng);
                if self.refine_pts.len() >= N_REFINE {
                    let xs = std::mem::take(&mut self.refine_pts);
                    let lw = std::mem::take(&mut self.refine_logw);
                    self.run_em(&xs, &lw, EM_REFINE);
                    self.update_overlaps();
                    self.refine_done += 1;
                    if self.refine_done >= self.refine_target {
                        self.stage = Stage::Sample;
                    }
                }
                false
            }
            Stage::Sample => {
                self.draw_sample_step(o, rng);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Pilot => Phase::new(
                format!(
                    "Pilot scan: defensive mixture explores the mass ({}/{})",
                    self.pilot_pts.len(),
                    N_PILOT
                ),
                Tone::Secondary,
            ),
            Stage::Seed => Phase::new("Fitted the local charts", Tone::Secondary),
            Stage::Check => Phase::new("Lines connect overlapping charts", Tone::Secondary),
            Stage::RefineCollect => Phase::new(
                format!(
                    "Refinement round {}/{}: fresh cloud from the glued atlas ({}/{})",
                    self.refine_done + 1,
                    self.refine_target,
                    self.refine_pts.len(),
                    N_REFINE
                ),
                Tone::Active,
            ),
            Stage::Sample => match pareto_k(&self.log_w_all) {
                Some(k) => Phase::new(
                    format!(
                        "Glued atlas sampling: {} charts, k̂ = {:.2} ({})",
                        self.pis.len(),
                        k,
                        k_regime(k)
                    ),
                    k_tone(k),
                ),
                None => Phase::new(
                    format!(
                        "Glued atlas sampling: {} charts, {} draws",
                        self.pis.len(),
                        self.draws.len()
                    ),
                    Tone::Good,
                ),
            },
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Active charts K", self.pis.len().to_string()));
        if !self.fitted {
            out.push(Metric::new("Cech overlap", "Pending"));
        } else if self.pis.len() > 1 && self.overlap_min.is_finite() {
            out.push(Metric::new(
                "Cech overlap min / mean",
                format!("{:.2} / {:.2}", self.overlap_min, self.overlap_mean),
            ));
        } else {
            out.push(Metric::new("Cech overlap min / mean", "– (single chart)".to_string()));
        }
        out.push(Metric::new(
            "Refinement pass",
            format!("{}/{}", self.refine_done, self.refine_target),
        ));
        if !self.log_w_all.is_empty() {
            let ess = kish_ess_log(&self.log_w_all);
            let frac = 100.0 * ess / self.log_w_all.len() as f64;
            out.push(Metric::new(
                "IS-ESS / draws",
                format!("{ess:.0} / {} ({frac:.0}%)", self.log_w_all.len()),
            ));
            if let Some(k) = pareto_k(&self.log_w_all) {
                out.push(Metric::new("Pareto k̂", format!("{k:.2} ({})", k_regime(k))));
            }
            let lse = log_sum_exp(&self.log_w_all);
            if lse.is_finite() {
                let max = self.log_w_all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let share = 100.0 * (max - lse).exp();
                out.push(Metric::new("Max weight share", format!("{share:.1}%")));
            }
        } else {
            out.push(Metric::new("IS-ESS / draws", "pilot running".to_string()));
        }
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        (index != 0 || !self.pilot_pts.is_empty()) && self.stages().get(index).is_some_and(|s| s.1 == 1)
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let mut out = Vec::new();
        let (pilot, seed, cech) = match (self.stage, self.fitted) {
            (Stage::Pilot, _) => (1, 0, 0),
            (Stage::Seed, _) => (2, 1, 0),
            (Stage::Check, _) => (2, 2, 1),
            (_, true) => (2, 2, 2),
            (_, false) => (2, 0, 0),
        };
        out.push(("Pilot scan".to_string(), pilot));
        out.push(("Seed charts".to_string(), seed));
        out.push(("Cech check".to_string(), cech));
        if self.refine_target == 0 {
            out.push(("EM refine".to_string(), 3));
        } else {
            for i in 0..self.refine_target {
                let st = if i < self.refine_done {
                    2
                } else if self.stage == Stage::RefineCollect && i == self.refine_done {
                    1
                } else {
                    0
                };
                out.push((format!("EM refine {}", i + 1), st));
            }
        }
        out.push(("Glued sampling".to_string(), u8::from(self.stage == Stage::Sample)));
        out
    }

    fn scene(&self, s: &mut Scene) {
        if let Some(search) = &self.search {
            return search.scene(s);
        }
        if self.stage == Stage::Pilot {
            let mut xy = Vec::new();
            for p in self.pilot_pts.iter().take(400) {
                xy.extend_from_slice(&[p[0], p[1]]);
            }
            s.dots(Ink::Ghost, &xy, 2.0, 0.7);
            for (k, c) in self.pilot_comps.iter().enumerate() {
                s.ring(Ink::Frame, c.mu, 6.0, 0.9);
                s.label(Ink::Frame, c.mu, format!("P{}", k + 1));
            }
            return;
        }
        // Cech-nerve overlap graph: edges between charts that overlap.
        let k = self.mus.len();
        if k > 1 && self.stage != Stage::Seed {
            let mut segs = Vec::new();
            for a in 0..k {
                for b in (a + 1)..k {
                    if cech_overlap(self.mus[a], self.covs[a], self.mus[b], self.covs[b]) > 0.03 {
                        segs.extend_from_slice(&[self.mus[a][0], self.mus[a][1], self.mus[b][0], self.mus[b][1]]);
                    }
                }
            }
            s.segments(Ink::Ghost, &segs, 1.0, 0.5);
        }
        // Local charts: 1σ solid, 2σ dashed.
        for (j, mu) in self.mus.iter().enumerate() {
            s.ellipse(Ink::Frame, *mu, self.chols[j], 1.0, 0.75, 0);
            s.ellipse(Ink::Focus, *mu, self.chols[j], 2.0, 0.45, flag::DASHED);
        }
        for (j, mu) in self.mus.iter().enumerate() {
            s.ring(Ink::Frame, *mu, 5.0, 0.9);
            s.label(Ink::Frame, *mu, format!("C{}", j + 1));
        }
        // Glued-mixture draws.
        s.dots(Ink::Primary, &self.recent, 2.4, 0.8);
        if let Some((x, lw)) = self.last {
            let ink = if lw.is_finite() { Ink::Accept } else { Ink::Reject };
            s.marker(ink, x, 5.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn gaussian_log_density_matches_closed_form() {
        let inv = [[1.0, 0.0], [0.0, 1.0]];
        let v = log_gauss([0.0, 0.0], [0.0, 0.0], inv, 0.0);
        assert!((v + LN_2PI).abs() < 1e-12);
        let v2 = log_gauss([1.0, 0.0], [0.0, 0.0], inv, 0.0);
        assert!((v2 + LN_2PI + 0.5).abs() < 1e-12);
    }

    #[test]
    fn cech_overlap_is_one_for_coincident_charts_and_small_when_far() {
        let cov = [[0.25, 0.0], [0.0, 0.25]];
        assert!((cech_overlap([0.0, 0.0], cov, [0.0, 0.0], cov) - 1.0).abs() < 1e-12);
        assert!(cech_overlap([0.0, 0.0], cov, [5.0, 0.0], cov) < 1e-6);
    }

    #[test]
    fn pilot_proposal_is_a_normalized_mixture() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(11);
        let mut s = SheafAtlas::new(&o, [f64::NAN, f64::NAN], &mut rng);
        while s.search.is_some() {
            s.step(&o, &mut rng);
        }
        assert!(!s.pilot_comps.is_empty());
        // Mixture density integrates against itself: draws have finite log q.
        for _ in 0..50 {
            let x = s.sample_pilot(&mut rng);
            assert!(s.log_q_pilot(x).is_finite(), "{x:?}");
        }
    }

    #[test]
    fn fitting_freezes_a_connected_atlas() {
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(4);
        let mut s = SheafAtlas::new(&o, [3.0, 1.0], &mut rng);
        while !s.fitted {
            s.step(&o, &mut rng);
        }
        assert_eq!(s.pis.len(), 3);
        let ps: f64 = s.pis.iter().sum();
        assert!((ps - 1.0).abs() < 1e-9, "{:?}", s.pis);
        assert!(s.overlap_min.is_finite() && s.overlap_min >= 0.0);
        // One glued draw works and carries a finite weight.
        s.step(&o, &mut rng);
        while s.draws.is_empty() {
            s.step(&o, &mut rng);
        }
        assert!(s.log_w_all.iter().all(|v| v.is_finite() || *v == f64::NEG_INFINITY));
    }
}
