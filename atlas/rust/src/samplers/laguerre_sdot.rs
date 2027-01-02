//! Laguerre power-diagram semi-discrete optimal transport (SDOT), after harlequin project 82
//! (`projects/82_laguerre_sdot`).
//!
//! This is the atlas's own 2D teaching version of the project's `fit_and_sample_laguerre_sdot`,
//! not engine code. The pipeline mirrors the paper's five moves:
//!
//! 1. **Discover sites.** A few dozen gradient ascents from a grid of starts climb onto the
//!    typical set; a farthest-point filter spreads up to `K` Laguerre sites `y_k` along it.
//! 2. **Balance cells.** Target-weighted quadrature particles around the sites feed a concave
//!    Kantorovich dual. One subgradient step per micro-step moves the potentials `psi`, so the
//!    power cells `L_k(psi) = {x : |x - y_k|² - psi_k <= |x - y_j|² - psi_j}` visibly slide until
//!    each one carries a `1/K` share of the target mass.
//! 3. **Fit cells.** Each cell gets its empirical mass `w_k`, barycenter `m_k` and a full
//!    anisotropic Gaussian covariance (with shrinkage toward isotropy for low-ESS cells).
//! 4. **Refine.** Fresh particles are drawn from the inflated cell mixture, the sites move to
//!    the cell barycenters, the dual is re-solved and the covariances are refit.
//! 5. **Draw.** Independent samples are drawn from the weighted mixture with the *exact*
//!    normalized log-density `log q`, and weighted by `log π - log q`. The result is a strictly
//!    normalized, asymptotically exact importance sampler.
//!
//! The picture shows the power diagram up to the edges of the domain, the sites, the fitted ellipses and the weighted
//! draws. Everything numeric on the sheet (the quadrature, the dual, the fits, the weights) is
//! computed here from the oracle rather than read from an engine result.

use crate::core::{at, mat, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::weights::{kish_ess_log, log_sum_exp, push_log_weighted, CachedParetoK};
use crate::scene::{flag, Ink, Scene};

const N_FIT1: usize = 2048;
const N_FIT2: usize = 2048;
const ASCENT_STEPS: usize = 30;
const RECENT: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Discover,
    Dual,
    Fit,
    RefineDual,
    RefineFit,
    Draw,
}

impl Stage {
    /// Which entry of the public itinerary this stage belongs to.
    fn itinerary(self) -> usize {
        match self {
            Stage::Discover => 0,
            Stage::Dual => 1,
            Stage::Fit => 2,
            Stage::RefineDual | Stage::RefineFit => 3,
            Stage::Draw => 4,
        }
    }
}

const ITINERARY: [&str; 5] = [
    "Discover sites",
    "Balance cells (dual ψ)",
    "Fit cell Gaussians",
    "Refine and rebalance",
    "Draw (weighted)",
];

#[derive(Clone, Copy, Debug)]
struct Cell {
    mean: [f64; 2],
    /// Lower Cholesky factor `[l00, l10, l11]` of the cell covariance.
    l: [f64; 3],
    /// Normalized mixture weight.
    weight: f64,
}

pub struct LaguerreSdot {
    /// Number of Laguerre sites / cells.
    k: usize,
    /// Number of dual subgradient iterations in the first solve.
    dual_iters: usize,
    bounds: [f64; 4],
    /// Where the diagram ends. The cells themselves tile the plane.
    domain: [f64; 4],
    span: f64,
    stage: Stage,
    // Site discovery.
    starts: Vec<[f64; 2]>,
    paths: Vec<Vec<f64>>,
    cand: Vec<([f64; 2], f64)>,
    start_idx: usize,
    /// Median nearest-neighbour spacing of the sites, used as the defensive proposal scale.
    nn_scale: f64,
    // Quadrature and the dual.
    sites: Vec<[f64; 2]>,
    psi: Vec<f64>,
    particles: Vec<[f64; 2]>,
    mu_w: Vec<f64>,
    /// `cost[n, k]` row-major squared distances from particle `n` to site `k`.
    cost: Vec<f64>,
    assign: Vec<usize>,
    dual_iter: usize,
    dual_total: usize,
    step_scale: f64,
    max_cell_err: f64,
    // Fitted proposal.
    cells: Vec<Cell>,
    /// Cached Laguerre cell edges `[x0, y0, x1, y1]*`, rebuilt only when `sites` or `psi` change.
    cached_edges: Vec<f64>,
    // Draws and readouts.
    draws: Draws,
    w_ref: f64,
    log_w: Vec<f64>,
    pareto_k: CachedParetoK,
    recent: Vec<f64>,
    label: String,
    tone: Tone,
}

impl LaguerreSdot {
    /// `params[0]`: number of sites `K`; `params[1]`: dual iterations.
    pub fn new(_o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let k = if params[0].is_finite() {
            params[0].round().clamp(4.0, 24.0) as usize
        } else {
            12
        };
        let dual_iters = if params[1].is_finite() {
            params[1].round().clamp(10.0, 120.0) as usize
        } else {
            60
        };
        let b = _o.target.bounds();
        let span = (b[1] - b[0]).hypot(b[3] - b[2]);
        let n_grid = ((4 * k).max(36) as f64).sqrt().ceil() as usize;
        let mut starts = Vec::with_capacity(n_grid * n_grid);
        for i in 0..n_grid {
            for j in 0..n_grid {
                starts.push([
                    b[0] + (b[1] - b[0]) * (i as f64 + 0.5) / n_grid as f64,
                    b[2] + (b[3] - b[2]) * (j as f64 + 0.5) / n_grid as f64,
                ]);
            }
        }
        Self {
            k,
            dual_iters,
            bounds: b,
            domain: _o.target.domain(),
            span,
            stage: Stage::Discover,
            starts,
            paths: Vec::new(),
            cand: Vec::new(),
            start_idx: 0,
            nn_scale: 0.1 * span,
            sites: Vec::new(),
            psi: Vec::new(),
            particles: Vec::new(),
            mu_w: Vec::new(),
            cost: Vec::new(),
            assign: Vec::new(),
            dual_iter: 0,
            dual_total: dual_iters,
            step_scale: 1.0,
            max_cell_err: 0.0,
            cells: Vec::new(),
            cached_edges: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            w_ref: f64::NEG_INFINITY,
            log_w: Vec::new(),
            pareto_k: CachedParetoK::default(),
            recent: Vec::new(),
            label: "Discovering support sites by multi-start gradient ascent".into(),
            tone: Tone::Secondary,
        }
    }

    // -- Stage 1: site discovery -------------------------------------------------------------

    /// One Adam-ascent trail from a grid start, recorded for the picture.
    fn discover_step(&mut self, o: &Oracle) {
        let s = self.starts[self.start_idx];
        let mut x = s;
        let mut m = [0.0; 2];
        let mut v = [0.0; 2];
        let mut path = vec![x[0], x[1]];
        let pad = 0.05 * self.span;
        for it in 0..ASCENT_STEPS {
            let g = o.grad(x);
            if !g[0].is_finite() || !g[1].is_finite() {
                break;
            }
            for d in 0..2 {
                m[d] = 0.9 * m[d] + 0.1 * g[d];
                v[d] = 0.999 * v[d] + 0.001 * g[d] * g[d];
            }
            let bias = (it + 1) as f64;
            let mh = [m[0] / (1.0 - 0.9f64.powf(bias)), m[1] / (1.0 - 0.9f64.powf(bias))];
            let vh = [v[0] / (1.0 - 0.999f64.powf(bias)), v[1] / (1.0 - 0.999f64.powf(bias))];
            let lr = 0.18 * (1.0 - 0.5 * it as f64 / ASCENT_STEPS as f64);
            let mut st = [lr * mh[0] / (vh[0].sqrt() + 1e-8), lr * mh[1] / (vh[1].sqrt() + 1e-8)];
            let sm = st[0].hypot(st[1]);
            let cap = 0.25 * self.span;
            if sm > cap {
                let f = cap / sm;
                st[0] *= f;
                st[1] *= f;
            }
            x = [
                (x[0] + st[0]).clamp(self.bounds[0] - pad, self.bounds[1] + pad),
                (x[1] + st[1]).clamp(self.bounds[2] - pad, self.bounds[3] + pad),
            ];
            path.extend_from_slice(&x);
        }
        let lp = o.lp(x);
        if lp.is_finite() {
            self.cand.push((x, lp));
        }
        self.paths.push(path);
        self.start_idx += 1;
        if self.start_idx == self.starts.len() {
            self.finalize_sites();
        }
    }

    /// Farthest-point filtering of the climb endpoints into exactly `k` sites.
    fn finalize_sites(&mut self) {
        let mut cand = self.cand.clone();
        if cand.is_empty() {
            let mid = [0.5 * (self.bounds[0] + self.bounds[1]), 0.5 * (self.bounds[2] + self.bounds[3])];
            cand.push((mid, 0.0));
        }
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        let best = cand[0].1;
        let keep: Vec<([f64; 2], f64)> = cand.iter().copied().filter(|p| p.1 > best - 15.0).collect();
        if !keep.is_empty() {
            cand = keep;
        }
        let mut sites = vec![cand[0].0];
        while sites.len() < self.k {
            let mut bi = 0;
            let mut bd = -1.0;
            for (i, (p, _)) in cand.iter().enumerate() {
                let d = sites
                    .iter()
                    .map(|s| (p[0] - s[0]).powi(2) + (p[1] - s[1]).powi(2))
                    .fold(f64::INFINITY, f64::min);
                if d > bd {
                    bd = d;
                    bi = i;
                }
            }
            if bd <= 0.0 {
                break;
            }
            sites.push(cand[bi].0);
        }
        // Rare fallback: not enough distinct endpoints. Jitter deterministic copies.
        while sites.len() < self.k {
            let j = sites.len();
            let base = cand[j % cand.len()].0;
            let jx = 0.01 * self.span * ((j * 7919) % 101) as f64 / 101.0;
            let jy = 0.01 * self.span * ((j * 104729) % 103) as f64 / 103.0;
            sites.push([base[0] + jx, base[1] + jy]);
        }
        // Median nearest-neighbour spacing sets the defensive proposal scale.
        let mut ds = Vec::with_capacity(sites.len());
        for i in 0..sites.len() {
            let mut d = f64::INFINITY;
            for j in 0..sites.len() {
                if i != j {
                    d = d.min((sites[i][0] - sites[j][0]).hypot(sites[i][1] - sites[j][1]));
                }
            }
            if d.is_finite() {
                ds.push(d);
            }
        }
        ds.sort_by(f64::total_cmp);
        self.nn_scale = if ds.is_empty() { 0.1 * self.span } else { ds[ds.len() / 2].max(1e-3) };
        self.sites = sites;
        self.psi = vec![0.0; self.k];
        self.rebuild_edges();
    }

    // -- Stage 2: the concave Kantorovich dual ----------------------------------------------

    /// One subgradient step of `Phi(psi) = Σ mu_n min_k (c_nk − psi_k) + Σ psi_k / K`.
    fn dual_step(&mut self) {
        let k = self.k;
        let n = self.mu_w.len();
        let mut mass = vec![0.0; k];
        for idx in 0..n {
            let base = idx * k;
            let mut best = 0;
            let mut bv = f64::INFINITY;
            for j in 0..k {
                let v = self.cost[base + j] - self.psi[j];
                if v < bv {
                    bv = v;
                    best = j;
                }
            }
            self.assign[idx] = best;
            mass[best] += self.mu_w[idx];
        }
        let nu = 1.0 / k as f64;
        let step = self.step_scale / (1.0 + 0.04 * self.dual_iter as f64);
        let mut mean = 0.0;
        for j in 0..k {
            self.psi[j] += step * (nu - mass[j]);
            mean += self.psi[j];
        }
        mean /= k as f64;
        for j in 0..k {
            self.psi[j] -= mean;
        }
        self.max_cell_err = mass.iter().map(|&m| (m - nu).abs()).fold(0.0, f64::max);
        self.dual_iter += 1;
        self.rebuild_edges();
    }

    /// Recompute the assignment at the final potentials before fitting (as the project does).
    fn finalize_assign(&mut self) {
        let k = self.k;
        let n = self.mu_w.len();
        let mut mass = vec![0.0; k];
        for idx in 0..n {
            let base = idx * k;
            let mut best = 0;
            let mut bv = f64::INFINITY;
            for j in 0..k {
                let v = self.cost[base + j] - self.psi[j];
                if v < bv {
                    bv = v;
                    best = j;
                }
            }
            self.assign[idx] = best;
            mass[best] += self.mu_w[idx];
        }
        let nu = 1.0 / k as f64;
        self.max_cell_err = mass.iter().map(|&m| (m - nu).abs()).fold(0.0, f64::max);
    }

    // -- Quadrature --------------------------------------------------------------------------

    /// Exact log-density of the two-scale isotropic defensive mixture around the sites.
    fn defensive_log_q(&self, x: [f64; 2]) -> f64 {
        let scales = [0.7 * self.nn_scale, 1.7 * self.nn_scale];
        let mut outer = Vec::with_capacity(2);
        for &s in &scales {
            let mut inner = Vec::with_capacity(self.k);
            for site in &self.sites {
                let d2 = (x[0] - site[0]).powi(2) + (x[1] - site[1]).powi(2);
                inner.push(-0.5 * d2 / (s * s) - (s * s).ln() - std::f64::consts::PI.ln());
            }
            outer.push(log_sum_exp(&inner));
        }
        log_sum_exp(&outer) - (self.k as f64).ln() - 2.0f64.ln()
    }

    /// Exact log-density of the fitted cell mixture, optionally inflated for tail coverage.
    fn mixture_log_q(&self, x: [f64; 2], inflate: f64) -> f64 {
        let mut terms = Vec::with_capacity(self.cells.len());
        for c in &self.cells {
            let l = [c.l[0] * inflate, c.l[1] * inflate, c.l[2] * inflate];
            let d = [x[0] - c.mean[0], x[1] - c.mean[1]];
            let u = mat::lsolve(l, d);
            let quad = u[0] * u[0] + u[1] * u[1];
            let lp = -std::f64::consts::PI.ln() - mat::log_det_l(l) - 0.5 * quad;
            terms.push(lp + c.weight.ln());
        }
        log_sum_exp(&terms)
    }

    /// Target-weighted quadrature particles from the defensive mixture.
    fn defensive_particles(&mut self, o: &Oracle, rng: &mut Rng) {
        let n = N_FIT1;
        let k = self.k;
        let scales = [0.7 * self.nn_scale, 1.7 * self.nn_scale];
        let mut particles = Vec::with_capacity(n);
        let mut lw = Vec::with_capacity(n);
        let mut cost = vec![0.0; n * k];
        for idx in 0..n {
            let ci = (rng.uniform() * k as f64) as usize % k;
            let si = (rng.uniform() * 2.0) as usize % 2;
            let s = scales[si];
            let p = [self.sites[ci][0] + s * rng.normal(), self.sites[ci][1] + s * rng.normal()];
            particles.push(p);
            let lq = self.defensive_log_q(p);
            let lp = o.lp(p);
            lw.push(if lp.is_finite() && lq.is_finite() { lp - lq } else { f64::NEG_INFINITY });
            for j in 0..k {
                cost[idx * k + j] = (p[0] - self.sites[j][0]).powi(2) + (p[1] - self.sites[j][1]).powi(2);
            }
        }
        let lse = log_sum_exp(&lw);
        let mu_w = if lse.is_finite() {
            lw.iter().map(|v| (v - lse).exp()).collect()
        } else {
            vec![1.0 / n as f64; n]
        };
        self.particles = particles;
        self.mu_w = mu_w;
        self.cost = cost;
        self.assign = vec![0; n];
        self.dual_iter = 0;
        self.dual_total = self.dual_iters;
        self.step_scale = median(&self.cost) * 0.8 + 1e-6;
    }

    /// Fresh particles from the inflated cell mixture; move sites to the barycenters first.
    fn refinement_particles(&mut self, o: &Oracle, rng: &mut Rng) {
        let n = N_FIT2;
        let k = self.k;
        let inflate = 1.08;
        let mut particles = Vec::with_capacity(n);
        let mut lw = Vec::with_capacity(n);
        for _ in 0..n {
            let ci = categorical(&self.cells, rng.uniform());
            let c = self.cells[ci];
            let l = [c.l[0] * inflate, c.l[1] * inflate, c.l[2] * inflate];
            let d = mat::lmul(l, [rng.normal(), rng.normal()]);
            let p = [c.mean[0] + d[0], c.mean[1] + d[1]];
            particles.push(p);
            let lq = self.mixture_log_q(p, inflate);
            let lp = o.lp(p);
            lw.push(if lp.is_finite() && lq.is_finite() { lp - lq } else { f64::NEG_INFINITY });
        }
        let lse = log_sum_exp(&lw);
        let mu_w = if lse.is_finite() {
            lw.iter().map(|v| (v - lse).exp()).collect()
        } else {
            vec![1.0 / n as f64; n]
        };
        self.sites = self.cells.iter().map(|c| c.mean).collect();
        let mut cost = vec![0.0; n * k];
        for idx in 0..n {
            for j in 0..k {
                cost[idx * k + j] =
                    (particles[idx][0] - self.sites[j][0]).powi(2) + (particles[idx][1] - self.sites[j][1]).powi(2);
            }
        }
        self.particles = particles;
        self.mu_w = mu_w;
        self.cost = cost;
        self.assign = vec![0; n];
        self.psi = vec![0.0; k];
        self.dual_iter = 0;
        self.dual_total = (self.dual_iters / 2).max(10);
        self.step_scale = median(&self.cost) * 0.8 + 1e-6;
        self.rebuild_edges();
    }

    // -- Stage 3: anisotropic per-cell Gaussian fit ------------------------------------------

    fn fit_cells(&mut self, shrink_cap: f64) {
        let k = self.k;
        let n = self.particles.len();
        let (mut gx, mut gy, mut tot) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let w = self.mu_w[i];
            gx += w * self.particles[i][0];
            gy += w * self.particles[i][1];
            tot += w;
        }
        let global = if tot > 0.0 { [gx / tot, gy / tot] } else { [0.0, 0.0] };
        let mut gv = 0.0;
        for i in 0..n {
            let w = self.mu_w[i];
            let d0 = self.particles[i][0] - global[0];
            let d1 = self.particles[i][1] - global[1];
            gv += w * (d0 * d0 + d1 * d1);
        }
        let gv = (0.5 * gv).max(0.05);
        let mut sums = vec![(0.0, 0.0, 0.0, 0usize); k];
        for i in 0..n {
            let a = self.assign[i];
            if a >= k {
                continue;
            }
            let w = self.mu_w[i];
            sums[a].0 += w;
            sums[a].1 += w * self.particles[i][0];
            sums[a].2 += w * self.particles[i][1];
            sums[a].3 += 1;
        }
        let mut cells = Vec::with_capacity(k);
        for j in 0..k {
            let (sw, sx, sy, cnt) = sums[j];
            if cnt > 3 && sw > 1e-9 {
                let mean = [sx / sw, sy / sw];
                let mut c = [[0.0; 2]; 2];
                let mut sw2 = 0.0;
                for i in 0..n {
                    if self.assign[i] != j {
                        continue;
                    }
                    let w = self.mu_w[i] / sw;
                    let d0 = self.particles[i][0] - mean[0];
                    let d1 = self.particles[i][1] - mean[1];
                    c[0][0] += w * d0 * d0;
                    c[0][1] += w * d0 * d1;
                    c[1][1] += w * d1 * d1;
                    sw2 += w * w;
                }
                let ess = 1.0 / sw2.max(1e-12);
                let shrink = shrink_cap.min(1.0 / ess.max(1.0));
                let iso = 0.5 * (c[0][0] + c[1][1]) + 1e-3;
                c[0][0] = (1.0 - shrink) * c[0][0] + shrink * iso + 1e-4;
                c[1][1] = (1.0 - shrink) * c[1][1] + shrink * iso + 1e-4;
                c[0][1] *= 1.0 - shrink;
                c[1][0] = c[0][1];
                let l = mat::chol(c).unwrap_or([gv.sqrt(), 0.0, gv.sqrt()]);
                cells.push(Cell { mean, l, weight: sw });
            } else {
                let s = gv.sqrt();
                cells.push(Cell { mean: self.sites[j], l: [s, 0.0, s], weight: sw.max(1e-6) });
            }
        }
        let sum: f64 = cells.iter().map(|c| c.weight).sum();
        if sum > 0.0 {
            for c in &mut cells {
                c.weight /= sum;
            }
        }
        self.cells = cells;
    }

    // -- Stage 5: exact importance-weighted draws -------------------------------------------

    fn draw_one(&mut self, o: &Oracle, rng: &mut Rng) {
        let ci = categorical(&self.cells, rng.uniform());
        let c = self.cells[ci];
        let d = mat::lmul(c.l, [rng.normal(), rng.normal()]);
        let x = [c.mean[0] + d[0], c.mean[1] + d[1]];
        let lq = self.mixture_log_q(x, 1.0);
        let lp = o.lp(x);
        let lw = if lp.is_finite() && lq.is_finite() { lp - lq } else { f64::NEG_INFINITY };
        push_log_weighted(&mut self.draws, &mut self.w_ref, x, lw);
        if lw.is_finite() {
            self.log_w.push(lw);
            self.pareto_k.update(&self.log_w);
        }
        let w = self.draws.xyw[self.draws.xyw.len() - 1];
        self.recent.extend_from_slice(&[x[0], x[1], w]);
        if self.recent.len() > 3 * RECENT {
            self.recent.drain(..3);
        }
        self.label = format!("Weighted draw {} from {} Laguerre cells", self.draws.len(), self.k);
    }

    // -- The power diagram picture -----------------------------------------------------------

    /// The shared edge of power cells `i` and `j` inside the domain. On the bisector every other
    /// cell and every side of the box is a half-line, so the edge is one exact interval.
    fn edge(&self, i: usize, j: usize) -> Option<[f64; 4]> {
        let psi = |k: usize| self.psi.get(k).copied().unwrap_or(0.0);
        // |x − y_k|² − ψ_k = |x|² − 2 x·y_k + h_k, so site i beats k where 2 x·(y_k − y_i) ≤ h_k − h_i.
        let h = |k: usize| self.sites[k][0].powi(2) + self.sites[k][1].powi(2) - psi(k);
        let (a, c) = (self.sites[i], self.sites[j]);
        let n = [c[0] - a[0], c[1] - a[1]];
        let n2 = n[0] * n[0] + n[1] * n[1];
        if n2 < 1e-18 {
            return None;
        }
        let s = 0.5 * (h(j) - h(i)) / n2;
        let p = [n[0] * s, n[1] * s];
        let d = [-n[1] / n2.sqrt(), n[0] / n2.sqrt()];
        let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
        // Keep the part with q·(p + t d) ≤ r.
        let mut keep = |q: [f64; 2], r: f64| {
            let (slope, room) = (q[0] * d[0] + q[1] * d[1], r - q[0] * p[0] - q[1] * p[1]);
            if slope > 1e-12 {
                t1 = t1.min(room / slope);
            } else if slope < -1e-12 {
                t0 = t0.max(room / slope);
            } else if room < 0.0 {
                t1 = f64::NEG_INFINITY;
            }
        };
        let b = self.domain;
        keep([-1.0, 0.0], -b[0]);
        keep([1.0, 0.0], b[1]);
        keep([0.0, -1.0], -b[2]);
        keep([0.0, 1.0], b[3]);
        for k in (0..self.sites.len()).filter(|&k| k != i && k != j) {
            let y = self.sites[k];
            keep([2.0 * (y[0] - a[0]), 2.0 * (y[1] - a[1])], h(k) - h(i));
        }
        (t0 < t1).then(|| [p[0] + t0 * d[0], p[1] + t0 * d[1], p[0] + t1 * d[0], p[1] + t1 * d[1]])
    }

    fn rebuild_edges(&mut self) {
        let k = self.sites.len();
        let mut segs = Vec::new();
        for i in 0..k {
            for j in i + 1..k {
                if let Some(e) = self.edge(i, j) {
                    segs.extend_from_slice(&e);
                }
            }
        }
        self.cached_edges = segs;
    }

    fn draw_edges(&self, s: &mut Scene) {
        s.segments(Ink::Frame, &self.cached_edges, 1.2, 0.65);
    }
}

// -- Small helpers ---------------------------------------------------------------------------

fn median(v: &[f64]) -> f64 {
    let mut c: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if c.is_empty() {
        return 1.0;
    }
    c.sort_by(f64::total_cmp);
    c[c.len() / 2]
}

fn categorical(cells: &[Cell], u: f64) -> usize {
    let mut acc = 0.0;
    for (i, c) in cells.iter().enumerate() {
        acc += c.weight;
        if u <= acc {
            return i;
        }
    }
    cells.len().saturating_sub(1)
}

impl Sampler for LaguerreSdot {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Discover => {
                self.discover_step(o);
                if self.start_idx == self.starts.len() {
                    self.defensive_particles(o, rng);
                    self.stage = Stage::Dual;
                    self.label = format!("Balancing {} Laguerre cells by subgradient ascent on ψ", self.k);
                    self.tone = Tone::Active;
                } else {
                    self.label = format!("Discovering sites, start {}/{}", self.start_idx + 1, self.starts.len());
                }
                false
            }
            Stage::Dual => {
                self.dual_step();
                if self.dual_iter >= self.dual_total {
                    self.finalize_assign();
                    self.fit_cells(0.35);
                    self.stage = Stage::Fit;
                    self.tone = Tone::Secondary;
                    self.label = format!("Fitted {} anisotropic cell Gaussians", self.k);
                } else {
                    self.label = format!(
                        "Dual iteration {}/{} · max cell mass error {:.3}",
                        self.dual_iter, self.dual_total, self.max_cell_err
                    );
                }
                false
            }
            Stage::Fit => {
                self.refinement_particles(o, rng);
                self.stage = Stage::RefineDual;
                self.tone = Tone::Active;
                self.label = "Inflated redraw: sites moved to cell barycenters, re-solving the dual".into();
                false
            }
            Stage::RefineDual => {
                self.dual_step();
                if self.dual_iter >= self.dual_total {
                    self.finalize_assign();
                    self.fit_cells(0.20);
                    self.stage = Stage::RefineFit;
                    self.label = "Refit cell covariances on the balanced cells".into();
                } else {
                    self.label = format!("Refinement dual iteration {}/{}", self.dual_iter, self.dual_total);
                }
                false
            }
            Stage::RefineFit => {
                // A small final inflation keeps the tails covered; log q uses the same mixture.
                for c in &mut self.cells {
                    c.l[0] *= 1.05;
                    c.l[2] *= 1.05;
                }
                self.stage = Stage::Draw;
                self.tone = Tone::Good;
                self.label = format!("Drawing importance-weighted samples from {} Laguerre cells", self.k);
                false
            }
            Stage::Draw => {
                self.draw_one(o, rng);
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        Phase::new(self.label.clone(), self.tone)
    }

    fn narrate(&self) -> Narration {
        let err = format!("{:.3}", self.max_cell_err);
        match self.stage {
            Stage::Discover => Narration::new(
                if self.start_idx == 0 { "Ready to discover support sites" } else { "Optimized a starting point" },
                format!("Completed {} of {} gradient ascents to find high-density support points.", self.start_idx, self.starts.len()),
                "Farthest-point filtering spreads the discovered endpoints across the typical set to seed the Laguerre cells.",
            ),
            Stage::Dual | Stage::RefineDual if self.dual_iter == 0 => Narration::new(
                "Initialized Laguerre sites",
                format!("Placed {} cell centers across the support, though cell masses are not balanced yet.", self.k),
                "Balancing cell masses to 1/K ensures every local Gaussian carries an equal share of the posterior.",
            ),
            Stage::Dual | Stage::RefineDual => Narration::new(
                "Adjusted cell boundaries",
                format!("Shifted dual potentials ψ to shrink overweight cells and grow underweight ones (max mass error {err})."),
                "In semi-discrete optimal transport, lowering a cell's potential shrinks its Laguerre boundary until all cells hold equal posterior mass.",
            )
            .fact("Dual step", format!("{} of {}", self.dual_iter, self.dual_total)),
            Stage::Fit | Stage::RefineFit => Narration::new(
                "Fitted anisotropic cell Gaussians",
                format!("Estimated a local mean and covariance inside each of the {} balanced cells.", self.cells.len()),
                "A mixture of local anisotropic Gaussians can trace curved ridges and separated modes that a single Gaussian misses.",
            )
            .fact("Max cell mass error", err),
            Stage::Draw => match self.draws.xyw.chunks_exact(3).last() {
                None => Narration::new(
                    "Froze mixture proposal",
                    "Locked the cell Gaussians with a small tail inflation factor for importance sampling.",
                    "A fixed, normalized mixture density yields exact importance weights π(x) / q(x).",
                ),
                Some(d) => Narration::new(
                    "Sampled and weighted a draw",
                    format!("Selected a cell by its weight and proposed {}.", at([d[0], d[1]])),
                    "Evaluating the full mixture density q(x) across all cells gives unbiased importance weights.",
                )
                .fact("Weight ESS", format!("{:.0} of {}", kish_ess_log(&self.log_w), self.log_w.len())),
            },
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Laguerre cells", self.k.to_string()));
        out.push(Metric::new(
            "Dual iteration",
            format!("{} / {}", self.dual_iter.min(self.dual_total), self.dual_total),
        ));
        out.push(Metric::new("Max cell mass error", format!("{:.3}", self.max_cell_err)));
        if !self.log_w.is_empty() {
            out.push(Metric::new(
                "IS-ESS/M",
                format!("{:.2}", kish_ess_log(&self.log_w) / self.log_w.len() as f64),
            ));
        }
        if let Some(k) = self.pareto_k.get() {
            out.push(Metric::new("Pareto k̂", format!("{:.2}", k)));
        }
        out.push(Metric::new("Draws", self.draws.len().to_string()));
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        (index != 0 || self.start_idx > 0) && self.stages().get(index).is_some_and(|s| s.1 == 1)
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let now = self.stage.itinerary();
        ITINERARY
            .iter()
            .enumerate()
            .map(|(i, label)| ((*label).to_string(), if i < now { 2 } else if i == now { 1 } else { 0 }))
            .collect()
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Discover {
            for p in &self.paths {
                s.path(Ink::Ghost, p, 1.0, 0.35);
            }
        }
        if !self.sites.is_empty() {
            self.draw_edges(s);
        }
        for (i, site) in self.sites.iter().enumerate() {
            s.ring(Ink::Accept, *site, 7.0, 0.9);
            if self.stage != Stage::Discover && i < 12 {
                s.label(Ink::Frame, *site, format!("L{}", i + 1));
            }
        }
        for (i, c) in self.cells.iter().enumerate() {
            s.ellipse(Ink::Focus, c.mean, c.l, 1.0, 0.8, 0);
            s.ellipse(Ink::Secondary, c.mean, c.l, 2.0, 0.35, flag::DASHED);
            if i < 12 {
                s.label(Ink::Secondary, c.mean, format!("{:.0}%", 100.0 * c.weight));
            }
        }
        if !self.recent.is_empty() {
            s.weighted_dots(Ink::Primary, &self.recent, 2.6, 0.9);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn dual_balances_all_cells_on_four_modes() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(5);
        let mut s = LaguerreSdot::new(&o, [6.0, 80.0], &mut rng);
        // Run the whole setup, then a few draws.
        for _ in 0..300 {
            if s.stage == Stage::Draw {
                break;
            }
            s.step(&o, &mut rng);
        }
        assert_eq!(s.stage, Stage::Draw);
        assert_eq!(s.sites.len(), 6);
        assert_eq!(s.cells.len(), 6);
        assert!(s.max_cell_err < 0.15, "mass error {:.3}", s.max_cell_err);
        let sum: f64 = s.cells.iter().map(|c| c.weight).sum();
        assert!((sum - 1.0).abs() < 1e-10, "weights sum to {sum}");
        assert!(s.cells.iter().all(|c| c.l[0] > 0.0 && c.l[2] > 0.0 && c.l.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn draws_approach_the_banana() {
        let o = Oracle::new(Target::new(TargetId::Banana, 3));
        let mut rng = Rng::new(11);
        let mut s = LaguerreSdot::new(&o, [f64::NAN, f64::NAN], &mut rng);
        while s.draws.len() < 1500 {
            s.step(&o, &mut rng);
        }
        // Normalized log q means the weights approximate the target directly.
        let ess = s.draws.ess();
        assert!(ess > 150.0, "IS ESS {ess:.0} of 1500 draws");
        assert!(s.log_w.iter().all(|v| v.is_finite()));
    }

    /// Along every drawn edge its two cells tie and no other cell is closer, and each end is
    /// either on the edge of the domain or at a corner where a third cell joins.
    #[test]
    fn edges_are_the_exact_power_diagram() {
        for id in [TargetId::Funnel, TargetId::FourModes, TargetId::StudentT] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(5);
            let mut s = LaguerreSdot::new(&o, [f64::NAN, f64::NAN], &mut rng);
            while s.stage != Stage::Draw {
                s.step(&o, &mut rng);
            }
            let power = |k: usize, x: [f64; 2]| {
                (x[0] - s.sites[k][0]).powi(2) + (x[1] - s.sites[k][1]).powi(2) - s.psi[k]
            };
            let d = o.target.domain();
            let tol = 1e-6 * (1.0 + (d[1] - d[0]).powi(2) + (d[3] - d[2]).powi(2));
            let mut edges = 0;
            for i in 0..s.k {
                for j in i + 1..s.k {
                    let Some([ax, ay, cx, cy]) = s.edge(i, j) else { continue };
                    edges += 1;
                    for (t, end) in [(0.0, true), (0.3, false), (0.7, false), (1.0, true)] {
                        let x = [ax + (cx - ax) * t, ay + (cy - ay) * t];
                        let tie = power(i, x);
                        assert!((power(j, x) - tie).abs() < tol);
                        let others: Vec<f64> =
                            (0..s.k).filter(|&k| k != i && k != j).map(|k| power(k, x) - tie).collect();
                        assert!(others.iter().all(|&v| v > -tol), "{id:?}: another cell owns an edge");
                        let border = (0..4).any(|side| (x[side / 2] - d[side]).abs() < 1e-6);
                        assert!(!end || border || others.iter().any(|&v| v.abs() < tol), "{id:?}: edge ends in mid-air");
                    }
                }
            }
            assert!(edges >= s.k - 1, "{id:?}: {edges} edges");
        }
    }
}
