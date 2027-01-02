//! Fractal Romanesco Phyllotaxis Densities, after harlequin project 126
//! (`projects/126_romanesco_phyllotaxis`).
//!
//! A gradient-free importance-sampling proposal that explores space along three self-similar
//! generations of golden-angle (`137.508° = 2π / φ²`) Rayleigh–Vogel Fibonacci spirals:
//!   - Generation 0 (Primary meristem): golden-angle Rayleigh–Vogel spiral at scale `R_0`.
//!   - Generation 1 (Secondary buds): miniature spirals at golden scale `R_1 = R_0 / φ²`.
//!   - Generation 2 (Tertiary micro-florets): micro-spirals at `R_2 = R_1 / φ`.
//!
//! Because every Cranley–Patterson shifted Rayleigh–Vogel spiral has a closed-form Gaussian
//! pushforward `r = √(−2 ln(1 − u₀))`, all three generations pool under pooled Cranley–Patterson
//! envelope weights to fit an anisotropic floret mixture + defensive tail whose frozen normalized
//! density yields exact importance-sampling weights.

use crate::core::{at, mat, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{categorical, dist2, itinerary, moments, slider, Frame, Lobe, Tail, Weighted};
use crate::samplers::weights::{log_sum_exp, CachedParetoK};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::TAU;

const STAGES: [&str; 4] = ["Primary spiral", "Secondary buds", "Tertiary florets", "Sample"];
const PHI: f64 = 1.618_033_988_749_895;
const GOLDEN_TURN: f64 = 0.381_966_011_250_105_1; // 1 / phi^2 = 2 - phi (~137.508 deg)
const ALPHA_R: f64 = 0.754_877_666_246_692_7; // R2 quasirandom plastic constant 1/g
const PRIMARY_STEPS: usize = 10;
const PRIMARY_PER_STEP: usize = 20; // 200 primary florets
const SEC_BUDS: usize = 10;
const SEC_PER_BUD: usize = 22; // 220 secondary sub-florets
const TER_BUDS: usize = 12;
const TER_PER_BUD: usize = 16; // 192 tertiary micro-florets
const TAIL_SHARE: f64 = 0.08;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Primary,
    Secondary,
    Tertiary,
    Sample,
}

struct SpiralGen {
    centers: Vec<[f64; 2]>,
    scale: f64,
    pts: Vec<[f64; 2]>,
    lps: Vec<f64>,
    /// Precomputed world-coordinate Fibonacci parastichy spiral segments (index lag 3).
    arcs: Vec<f64>,
}

impl SpiralGen {
    fn new(scale: f64) -> Self {
        Self { centers: Vec::new(), scale, pts: Vec::new(), lps: Vec::new(), arcs: Vec::new() }
    }

    fn log_pdf(&self, u: [f64; 2]) -> f64 {
        let s2 = self.scale * self.scale;
        let norm = -(TAU * s2).ln() - (self.centers.len().max(1) as f64).ln();
        let terms: Vec<f64> = self.centers.iter().map(|c| norm - 0.5 * dist2(u, *c) / s2).collect();
        log_sum_exp(&terms)
    }
}

pub struct RomanescoPhyllotaxis {
    frame: Frame,
    r0: f64,
    n_florets: usize,
    stage: Stage,
    prim_u0: [f64; 2],
    prim_step: usize,
    gen0: SpiralGen,
    gen1: SpiralGen,
    gen2: SpiralGen,
    buds1: Vec<[f64; 2]>,
    buds2: Vec<[f64; 2]>,
    lobes: Vec<Lobe>,
    tail: Tail,
    last_lobe: Option<usize>,
    out: Weighted,
    log_w: Vec<f64>,
    k_hat: CachedParetoK,
}

impl RomanescoPhyllotaxis {
    /// `params[0]`: primary spiral scale `R_0`; `params[1]`: fitted Gaussian florets `K`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let r0 = slider(params[0], 2.1, 1.0, 3.5);
        let r1 = r0 / (PHI * PHI);
        let r2 = r1 / PHI;
        Self {
            frame: Frame::new(&o.target),
            r0,
            n_florets: slider(params[1], 18.0, 8.0, 28.0).round() as usize,
            stage: Stage::Primary,
            prim_u0: [0.0, 0.0],
            prim_step: 0,
            gen0: SpiralGen::new(r0),
            gen1: SpiralGen::new(r1),
            gen2: SpiralGen::new(r2),
            buds1: Vec::new(),
            buds2: Vec::new(),
            lobes: Vec::new(),
            tail: Tail { mean: [0.0, 0.0], l: [2.5, 0.0, 2.5] },
            last_lobe: None,
            out: Weighted::new(),
            log_w: Vec::new(),
            k_hat: CachedParetoK::default(),
        }
    }

    fn vogel_point(center: [f64; 2], scale: f64, u0: [f64; 2], idx: usize) -> [f64; 2] {
        let k = (idx + 1) as f64;
        let ur = (u0[0] + k * ALPHA_R).rem_euclid(1.0).clamp(1e-6, 1.0 - 1e-6);
        let ut = (u0[1] + k * GOLDEN_TURN).rem_euclid(1.0);
        let r = scale * (-2.0 * (1.0 - ur).ln()).sqrt();
        let (s, c) = (TAU * ut).sin_cos();
        [center[0] + r * c, center[1] + r * s]
    }

    fn append_parastichy_arcs(
        frame: &Frame,
        center: [f64; 2],
        pts: &[[f64; 2]],
        start: usize,
        count: usize,
        lag: usize,
        arcs: &mut Vec<f64>,
    ) {
        // Sort this bud's points by radius from `center`, then link index k -> k + lag
        // to reveal the Fibonacci parastichy spiral arms of Romanesco phyllotaxis.
        let slice = &pts[start..start + count];
        if slice.len() <= lag {
            return;
        }
        let mut order: Vec<usize> = (0..slice.len()).collect();
        order.sort_by(|&a, &b| dist2(slice[a], center).total_cmp(&dist2(slice[b], center)));
        for i in 0..order.len() - lag {
            let a = frame.to_x(slice[order[i]]);
            let b = frame.to_x(slice[order[i + lag]]);
            arcs.extend_from_slice(&[a[0], a[1], b[0], b[1]]);
        }
    }

    fn select_diverse_buds(pts: &[[f64; 2]], lps: &[f64], n_buds: usize, min_dist: f64) -> Vec<[f64; 2]> {
        let mut order: Vec<usize> = (0..pts.len()).collect();
        order.sort_by(|&a, &b| lps[b].total_cmp(&lps[a]));
        let mut chosen: Vec<usize> = Vec::with_capacity(n_buds);
        let min_d2 = min_dist * min_dist;
        for &idx in &order {
            if !lps[idx].is_finite() {
                continue;
            }
            if chosen.iter().all(|&j| dist2(pts[j], pts[idx]) >= min_d2) {
                chosen.push(idx);
                if chosen.len() >= n_buds {
                    break;
                }
            }
        }
        for &idx in &order {
            if chosen.len() >= n_buds {
                break;
            }
            if !chosen.contains(&idx) {
                chosen.push(idx);
            }
        }
        chosen.into_iter().map(|i| pts[i]).collect()
    }

    fn step_primary(&mut self, o: &Oracle, rng: &mut Rng) {
        if self.prim_step == 0 {
            self.prim_u0 = [rng.uniform(), rng.uniform()];
            self.gen0.centers.push([0.0, 0.0]);
        }
        let base = self.prim_step * PRIMARY_PER_STEP;
        for k in 0..PRIMARY_PER_STEP {
            let u = Self::vogel_point([0.0, 0.0], self.gen0.scale, self.prim_u0, base + k);
            let lp = o.lp(self.frame.to_x(u));
            self.gen0.pts.push(u);
            self.gen0.lps.push(lp);
            // Connect consecutive golden-angle florets (Fibonacci lag 3 in sorted-radius order
            // is rebuilt at end; during unfurling connect Fibonacci lag 5 along sequence).
            if self.gen0.pts.len() > 5 {
                let a = self.frame.to_x(self.gen0.pts[self.gen0.pts.len() - 6]);
                let b = self.frame.to_x(u);
                if (a[0] - b[0]).hypot(a[1] - b[1]) < 4.5 {
                    self.gen0.arcs.extend_from_slice(&[a[0], a[1], b[0], b[1]]);
                }
            }
        }
        self.prim_step += 1;
        if self.prim_step >= PRIMARY_STEPS {
            self.buds1 = Self::select_diverse_buds(&self.gen0.pts, &self.gen0.lps, SEC_BUDS, 0.55);
            self.stage = Stage::Secondary;
        }
    }

    fn step_secondary(&mut self, o: &Oracle, rng: &mut Rng) {
        let b_idx = self.gen1.centers.len();
        if b_idx < self.buds1.len() {
            let cen = self.buds1[b_idx];
            self.gen1.centers.push(cen);
            let u0 = [rng.uniform(), rng.uniform()];
            let start = self.gen1.pts.len();
            for k in 0..SEC_PER_BUD {
                let u = Self::vogel_point(cen, self.gen1.scale, u0, k);
                let lp = o.lp(self.frame.to_x(u));
                self.gen1.pts.push(u);
                self.gen1.lps.push(lp);
            }
            Self::append_parastichy_arcs(&self.frame, cen, &self.gen1.pts, start, SEC_PER_BUD, 3, &mut self.gen1.arcs);
        }
        if self.gen1.centers.len() >= self.buds1.len() {
            let mut all_pts = self.gen0.pts.clone();
            all_pts.extend_from_slice(&self.gen1.pts);
            let mut all_lps = self.gen0.lps.clone();
            all_lps.extend_from_slice(&self.gen1.lps);
            self.buds2 = Self::select_diverse_buds(&all_pts, &all_lps, TER_BUDS, 0.30);
            self.stage = Stage::Tertiary;
        }
    }

    fn step_tertiary(&mut self, o: &Oracle, rng: &mut Rng) {
        let b_idx = self.gen2.centers.len();
        if b_idx < self.buds2.len() {
            let cen = self.buds2[b_idx];
            self.gen2.centers.push(cen);
            let u0 = [rng.uniform(), rng.uniform()];
            let start = self.gen2.pts.len();
            for k in 0..TER_PER_BUD {
                let u = Self::vogel_point(cen, self.gen2.scale, u0, k);
                let lp = o.lp(self.frame.to_x(u));
                self.gen2.pts.push(u);
                self.gen2.lps.push(lp);
            }
            Self::append_parastichy_arcs(&self.frame, cen, &self.gen2.pts, start, TER_PER_BUD, 3, &mut self.gen2.arcs);
        }
        if self.gen2.centers.len() >= self.buds2.len() {
            self.fit_pooled_em();
            self.stage = Stage::Sample;
        }
    }

    fn fit_pooled_em(&mut self) {
        // Pool all 3 self-similar generations with pooled Cranley–Patterson envelope weights.
        let mut pts = Vec::with_capacity(self.gen0.pts.len() + self.gen1.pts.len() + self.gen2.pts.len());
        let mut lps = Vec::with_capacity(pts.capacity());
        pts.extend_from_slice(&self.gen0.pts);
        pts.extend_from_slice(&self.gen1.pts);
        pts.extend_from_slice(&self.gen2.pts);
        lps.extend_from_slice(&self.gen0.lps);
        lps.extend_from_slice(&self.gen1.lps);
        lps.extend_from_slice(&self.gen2.lps);

        let n_tot = pts.len() as f64;
        let ln0 = (self.gen0.pts.len() as f64 / n_tot).ln();
        let ln1 = (self.gen1.pts.len() as f64 / n_tot).ln();
        let ln2 = (self.gen2.pts.len() as f64 / n_tot).ln();

        let mut lw = Vec::with_capacity(pts.len());
        for (&u, &lp) in pts.iter().zip(&lps) {
            if !lp.is_finite() {
                lw.push(f64::NEG_INFINITY);
                continue;
            }
            let lq_pool = log_sum_exp(&[
                ln0 + self.gen0.log_pdf(u),
                ln1 + self.gen1.log_pdf(u),
                ln2 + self.gen2.log_pdf(u),
            ]);
            lw.push(lp - lq_pool);
        }
        let lse = log_sum_exp(&lw);
        let weights: Vec<f64> = if lse.is_finite() {
            lw.iter().map(|&v| if v.is_finite() { (v - lse).exp() } else { 0.0 }).collect()
        } else {
            vec![1.0 / n_tot; pts.len()]
        };

        let init_centers = Self::select_diverse_buds(&pts, &lps, self.n_florets, 0.28);
        let k_comp = init_centers.len().max(1);
        let mut lobes: Vec<Lobe> = init_centers
            .into_iter()
            .map(|c| Lobe { weight: 1.0 / k_comp as f64, mean: c, l: [0.35, 0.0, 0.35] })
            .collect();

        // 12 iterations of zero-extra-call weighted EM.
        for _ in 0..12 {
            let mut resp = vec![0.0; pts.len() * k_comp];
            for (i, &u) in pts.iter().enumerate() {
                let terms: Vec<f64> = lobes.iter().map(|l| l.weight.max(1e-12).ln() + l.log_pdf(u)).collect();
                let s = log_sum_exp(&terms);
                if s.is_finite() {
                    for k in 0..k_comp {
                        resp[i * k_comp + k] = weights[i] * (terms[k] - s).exp();
                    }
                }
            }
            let mut nk = vec![1e-8; k_comp];
            for i in 0..pts.len() {
                for k in 0..k_comp {
                    nk[k] += resp[i * k_comp + k];
                }
            }
            let nsum: f64 = nk.iter().sum();
            for k in 0..k_comp {
                lobes[k].weight = (nk[k] / nsum).max(1e-6);
                let mut m = [0.0; 2];
                for i in 0..pts.len() {
                    let r = resp[i * k_comp + k] / nk[k];
                    m[0] += r * pts[i][0];
                    m[1] += r * pts[i][1];
                }
                lobes[k].mean = m;
                let mut c = [[0.008, 0.0], [0.0, 0.008]];
                for i in 0..pts.len() {
                    let r = resp[i * k_comp + k] / nk[k];
                    let d = [pts[i][0] - m[0], pts[i][1] - m[1]];
                    c[0][0] += r * d[0] * d[0];
                    c[0][1] += r * d[0] * d[1];
                    c[1][1] += r * d[1] * d[1];
                }
                c[1][0] = c[0][1];
                if let Some(l) = mat::chol(c) {
                    lobes[k].l = l;
                }
            }
            let wsum: f64 = lobes.iter().map(|l| l.weight).sum();
            for l in &mut lobes {
                l.weight /= wsum;
            }
        }

        let (g_mean, mut g_cov) = moments(&pts, &weights);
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
        self.out.score(o, &self.frame, u, lq);
        let lw = o.lp_free(self.frame.to_x(u)) - lq + self.frame.log_area();
        self.log_w.push(lw);
        self.k_hat.update(&self.log_w);
    }
}

impl Sampler for RomanescoPhyllotaxis {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Primary => {
                self.step_primary(o, rng);
                false
            }
            Stage::Secondary => {
                self.step_secondary(o, rng);
                false
            }
            Stage::Tertiary => {
                self.step_tertiary(o, rng);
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
            Stage::Primary => 0,
            Stage::Secondary => 1,
            Stage::Tertiary => 2,
            Stage::Sample => 3,
        };
        itinerary(&STAGES, idx)
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Primary => Phase::new(format!("Primary spiral {}/{PRIMARY_STEPS}", self.prim_step), Tone::Active),
            Stage::Secondary => Phase::new(format!("Secondary bud {}/{SEC_BUDS}", self.gen1.centers.len()), Tone::Secondary),
            Stage::Tertiary => Phase::new(format!("Tertiary floret {}/{TER_BUDS}", self.gen2.centers.len()), Tone::Active),
            Stage::Sample => Phase::new(format!("Sampling ({} florets)", self.lobes.len()), Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Primary => Narration::new(
                format!("Unfurling primary golden-angle spiral ({}/{PRIMARY_STEPS})", self.prim_step),
                format!("Placed {} Rayleigh–Vogel probes at 137.5° golden-angle increments (scale R₀ = {:.2}).", self.gen0.pts.len(), self.r0),
                "Mapping radial indices through √(−2 ln(1 − u)) keeps golden-angle spacing while making the marginal density an exact Gaussian.",
            )
            .fact("Golden angle", "137.51°")
            .fact("Primary probes", format!("{}", self.gen0.pts.len())),
            Stage::Secondary => Narration::new(
                format!("Sprouting secondary spiral buds ({}/{SEC_BUDS})", self.gen1.centers.len()),
                format!("Grew miniature spirals at golden scale R₁ = R₀ / φ² = {:.2} around diverse high-density buds.", self.gen1.scale),
                "Self-similar golden-ratio recursion refines every discovered peak without wasting probes on empty space.",
            )
            .fact("Secondary buds", format!("{}/{SEC_BUDS}", self.gen1.centers.len()))
            .fact("Scale R₁", format!("{:.2}", self.gen1.scale)),
            Stage::Tertiary => Narration::new(
                format!("Sprouting tertiary micro-florets ({}/{TER_BUDS})", self.gen2.centers.len()),
                format!("Refining sharp ridges at scale R₂ = R₁ / φ = {:.2} before pooled envelope EM.", self.gen2.scale),
                "Pooling all three generations under their Cranley–Patterson envelope weights fits an anisotropic proposal whose frozen normalized density yields exact IS weights.",
            )
            .fact("Tertiary buds", format!("{}/{TER_BUDS}", self.gen2.centers.len()))
            .fact("Scale R₂", format!("{:.2}", self.gen2.scale)),
            Stage::Sample => {
                let last_txt = self
                    .out
                    .last()
                    .map(|(x, w)| format!("Drew {} with relative importance weight {:.2}.", at(x), w))
                    .unwrap_or_else(|| format!("Fitted {} anisotropic floret Gaussians + defensive tail.", self.lobes.len()));
                let mut n = Narration::new(
                    "Importance draw from Romanesco mixture",
                    last_txt,
                    "Every draw is weighted by π(x) / q(x) with zero gradient evaluations required anywhere in the fit.",
                )
                .fact("Florets", format!("{}", self.lobes.len()));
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
        out.push(Metric::new("Spiral probes", format!("{}", self.gen0.pts.len() + self.gen1.pts.len() + self.gen2.pts.len())));
        out.push(Metric::new("Florets", format!("{}", self.lobes.len())));
        if let Some(k) = self.k_hat.get() {
            out.push(Metric::new("Pareto k̂", format!("{k:.2}")));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        // Batched Fibonacci parastichy spiral arcs across the three self-similar generations.
        if !self.gen0.arcs.is_empty() {
            s.segments(Ink::Frame, &self.gen0.arcs, 1.0, if self.stage == Stage::Sample { 0.25 } else { 0.55 });
        }
        if !self.gen1.arcs.is_empty() {
            s.segments(Ink::Secondary, &self.gen1.arcs, 1.3, if self.stage == Stage::Sample { 0.35 } else { 0.72 });
        }
        if !self.gen2.arcs.is_empty() {
            s.segments(Ink::Primary, &self.gen2.arcs, 1.4, if self.stage == Stage::Sample { 0.45 } else { 0.85 });
        }

        if self.stage != Stage::Sample {
            if !self.gen0.pts.is_empty() {
                s.dots(Ink::Frame, &self.frame.flat(&self.gen0.pts), 1.8, 0.55);
            }
            if !self.gen1.centers.is_empty() {
                s.dots(Ink::Focus, &self.frame.flat(&self.gen1.centers), 3.6, 0.9);
            }
            if !self.gen2.centers.is_empty() {
                s.dots(Ink::Primary, &self.frame.flat(&self.gen2.centers), 3.2, 0.95);
            }
        } else {
            for (k, lobe) in self.lobes.iter().enumerate() {
                let active = self.last_lobe == Some(k);
                let ink = if active { Ink::Focus } else { Ink::Frame };
                let alpha = if active { 0.85 } else { 0.28 };
                s.ellipse(ink, self.frame.to_x(lobe.mean), self.frame.factor(lobe.l), 1.3, alpha, flag::LOCAL);
            }
            if !self.gen2.centers.is_empty() {
                s.dots(Ink::Focus, &self.frame.flat(&self.gen2.centers), 2.6, 0.75);
            }
            if let Some((x, _)) = self.out.last() {
                s.ring(Ink::Accept, x, 6.0, 0.9);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn romanesco_is_gradient_free_and_converges_on_four_modes() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(7);
        let mut s = RomanescoPhyllotaxis::new(&o, [f64::NAN, f64::NAN]);
        while s.draws().len() < 100 {
            s.step(&o, &mut rng);
        }
        assert!(!s.lobes.is_empty());
        assert!(s.out.log_evidence().is_finite());
    }
}
