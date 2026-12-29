//! Cascade v0.4. Fit a frozen transport shell to a live NUTS pilot.
//! A ShellPlan contains proposals and random uniforms, never evaluated draws.
//! Apply the independence correction one oracle call at a time, refilling
//! proposal batches from the same frozen pilot cloud so the chain runs continuously.
//!
//! The historical `cascade-next` crate was retired in Numenomics v0.8.0; the
//! `shell_plan` transport kernel is retained self-contained here using
//! `numenomics_core::{rng, simd}`.
use super::nuts::Nuts;
use crate::core::{at, chance, mat, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;

const WIDTH: f64 = 0.75;
const DISCARD: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShellFit {
    Affine,
    Conditional,
    Cloud,
}

#[derive(Debug, PartialEq, Eq)]
enum ShellFailure {
    InvalidSize,
    Numerical,
}

#[derive(Debug)]
struct ShellPlan {
    mean: Vec<f64>,
    covariance: Vec<f64>,
    curvature: f64,
    proposals: Vec<Vec<f64>>,
    scores: Vec<f64>,
    log_uniforms: Vec<f64>,
}

fn transform(lower: &[f64], z: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; z.len()];
    simd::lower_tri_matvec(lower, z.len(), z, &mut out);
    out
}

fn reflect(x: &mut [f64], normal: &[f64]) {
    let c = -2.0 * simd::dot(x, normal);
    simd::axpy(x, c, normal);
}

struct Warp {
    normal: Vec<f64>,
    shift: Vec<f64>,
    slope: f64,
}

impl Warp {
    fn fit(rows_flat: &mut [f64], d: usize, conditional: bool) -> Self {
        let n_usize = rows_flat.len() / d;
        let n = n_usize as f64;
        let mut axis = vec![0.0; d];
        for row in rows_flat.chunks_exact(d) {
            let contrast = simd::norm_sq(row) - (d as f64) - 2.0;
            simd::axpy(&mut axis, contrast, row);
        }
        let length = simd::norm_sq(&axis).sqrt();
        if length == 0.0 {
            axis[0] = 1.0;
        }
        axis[0] += length.copysign(axis[0]);
        let inv_length = 1.0 / simd::norm_sq(&axis).sqrt();
        for x in &mut axis {
            *x *= inv_length;
        }
        let mut shift = vec![0.0; d];
        if !conditional || d == 1 {
            return Self {
                normal: axis,
                shift,
                slope: 0.0,
            };
        }
        let mut denom = n / 4.0;
        let mut mean = 0.0;
        for row in rows_flat.chunks_exact_mut(d) {
            reflect(row, &axis);
            let f = row[0] * row[0] - 1.0;
            mean += row[0] / n;
            denom += f * f;
            simd::axpy(&mut shift[1..], f, &row[1..]);
        }
        let divisor = denom.max(simd::norm_sq(&shift).sqrt() / 0.75);
        for c in &mut shift {
            *c /= divisor;
        }
        let mut xy = 0.0;
        let mut xx = n / 4.0;
        for row in rows_flat.chunks_exact(d) {
            let a = row[0];
            let f = a * a - 1.0;
            let ss: f64 = row[1..]
                .iter()
                .zip(&shift[1..])
                .map(|(x, c)| (x - f * c).powi(2))
                .sum();
            xy += (a - mean) * 0.5 * (ss / ((d - 1) as f64)).max(1e-12).ln();
            xx += (a - mean).powi(2);
        }
        Self {
            normal: axis,
            shift,
            slope: (xy / xx).clamp(-0.65, 0.65),
        }
    }

    fn forward(&self, z: &mut [f64]) -> f64 {
        let log_scale = self.slope * (z[0] - self.slope);
        let f = z[0] * z[0] - 1.0;
        let scale = log_scale.exp();
        for (u, c) in z[1..].iter_mut().zip(&self.shift[1..]) {
            *u = f * c + scale * *u;
        }
        reflect(z, &self.normal);
        ((z.len() - 1) as f64) * log_scale
    }
}

fn choose(rng: &mut Substream, size: u32) -> usize {
    let threshold = size.wrapping_neg() % size;
    loop {
        let x = rng.next_u32();
        if x >= threshold {
            return (x % size) as usize;
        }
    }
}

fn cloud_scores_batch(z_flat: &[f64], m: usize, c_flat: &[f64], n: usize, d: usize) -> Vec<f64> {
    let inv_2w2 = -0.5 / (WIDTH * WIDTH);
    let cutoff = -(45.0 + ((n as f64) / 4096.0).max(1.0).ln());
    let mut scores = Vec::with_capacity(m);
    let mut terms = vec![0.0; n];
    for z in z_flat.chunks_exact(d) {
        let mut peak = f64::NEG_INFINITY;
        for (slot, c) in terms.iter_mut().zip(c_flat.chunks_exact(d)) {
            let mut d2 = 0.0;
            for (&zi, &ci) in z.iter().zip(c) {
                let diff = zi - ci;
                d2 += diff * diff;
            }
            let term = inv_2w2 * d2;
            *slot = term;
            if term > peak {
                peak = term;
            }
        }
        let mut sum = 0.0;
        for &term in &terms {
            let diff = term - peak;
            if diff > cutoff || diff.is_nan() {
                sum += diff.exp();
            }
        }
        scores.push(peak + sum.ln());
    }
    scores
}

struct Frame {
    mean: Vec<f64>,
    lower: Vec<f64>,
    covariance: Vec<f64>,
    rows_flat: Vec<f64>,
}

impl Frame {
    fn fit(pilot: &[Vec<f64>], cloud: bool) -> Result<Self, ShellFailure> {
        let n_usize = pilot.len();
        let n = n_usize as f64;
        let d = pilot[0].len();
        let mut mean = vec![0.0; d];
        for x in pilot {
            for (m, v) in mean.iter_mut().zip(x) {
                *m += v / n;
            }
        }
        let mut rows_flat = vec![0.0; n_usize * d];
        for (dst_row, x) in rows_flat.chunks_exact_mut(d).zip(pilot) {
            for ((dst, &v), &m) in dst_row.iter_mut().zip(x).zip(&mean) {
                *dst = v - m;
            }
        }
        let mut covariance = vec![0.0; d * d];
        let inv_nm1 = 1.0 / (n - 1.0);
        for row in rows_flat.chunks_exact(d) {
            for i in 0..d {
                let ri = row[i] * inv_nm1;
                for j in 0..d {
                    covariance[i * d + j] += ri * row[j];
                }
            }
        }
        let ridge = 1e-8 + 0.001 * (0..d).map(|i| covariance[i * d + i]).sum::<f64>() / (d as f64);
        let mut lower = covariance.clone();
        for i in 0..d {
            lower[i * d + i] += ridge;
        }
        if cloud {
            for (v, base) in covariance.iter_mut().zip(&lower) {
                *v = WIDTH * WIDTH * base + (1.0 - WIDTH * WIDTH) * (n - 1.0) / n * *v;
            }
        } else {
            covariance.clone_from(&lower);
        }
        simd::cholesky_in_place(&mut lower, d).map_err(|_| ShellFailure::Numerical)?;
        let cloud_scale = (1.0 - WIDTH * WIDTH).sqrt();
        for row in rows_flat.chunks_exact_mut(d) {
            simd::solve_lower_in_place(&lower, d, row);
            if cloud {
                for x in row {
                    *x *= cloud_scale;
                }
            }
        }
        Ok(Self {
            mean,
            lower,
            covariance,
            rows_flat,
        })
    }
}

fn shell_plan(pilot: &[Vec<f64>], seed: u64, fit: ShellFit) -> Result<ShellPlan, ShellFailure> {
    let d = pilot.first().map_or(0, Vec::len);
    let n = pilot.len();
    if !(1..=128).contains(&d)
        || !(2..=4096).contains(&n)
        || pilot.iter().any(|x| x.len() != d || !simd::all_finite(x))
    {
        return Err(ShellFailure::InvalidSize);
    }
    let cloud = fit == ShellFit::Cloud;
    let Frame {
        mean,
        lower,
        mut covariance,
        mut rows_flat,
    } = Frame::fit(pilot, cloud)?;
    let warp = if cloud {
        None
    } else {
        Some(Warp::fit(&mut rows_flat, d, fit == ShellFit::Conditional))
    };
    let curvature = if let Some(w) = &warp {
        let mut c = w.shift.clone();
        reflect(&mut c, &w.normal);
        let delta = transform(&lower, &c);
        for i in 0..d {
            for j in 0..d {
                covariance[i * d + j] += 2.0 * delta[i] * delta[j];
            }
        }
        simd::norm_sq(&w.shift).sqrt()
    } else {
        0.0
    };
    let mut noise = Substream::new(seed, PhaseDomain::Production, 17, 0);
    let mut select = Substream::new(seed, PhaseDomain::Production, 17, 1);
    let mut accept = Substream::new(seed, PhaseDomain::Production, 17, 2);
    let total = n + DISCARD + 1;
    let mut proposals = Vec::with_capacity(total);
    let mut log_uniforms = Vec::with_capacity(total);

    let scores = if let Some(w) = &warp {
        let mut scores = Vec::with_capacity(total);
        let mut z = vec![0.0; d];
        for _ in 0..total {
            for v in &mut z {
                *v = noise.normal_f64();
            }
            let score = -0.5 * simd::norm_sq(&z) - w.forward(&mut z);
            let mut x = transform(&lower, &z);
            for (v, m) in x.iter_mut().zip(&mean) {
                *v += m;
            }
            if !score.is_finite() || !simd::all_finite(&x) {
                return Err(ShellFailure::Numerical);
            }
            proposals.push(x);
            scores.push(score);
            log_uniforms.push(accept.uniform_f64().ln());
        }
        scores
    } else {
        let n_u32 = u32::try_from(n).map_err(|_| ShellFailure::InvalidSize)?;
        let mut z_flat = vec![0.0; total * d];
        for row in z_flat.chunks_exact_mut(d) {
            for v in row.iter_mut() {
                *v = noise.normal_f64();
            }
            let idx = choose(&mut select, n_u32);
            let center = &rows_flat[idx * d..(idx + 1) * d];
            for (v, &c) in row.iter_mut().zip(center) {
                *v = c + WIDTH * *v;
            }
            log_uniforms.push(accept.uniform_f64().ln());
        }
        let scores = cloud_scores_batch(&z_flat, total, &rows_flat, n, d);
        for (z_row, &score) in z_flat.chunks_exact(d).zip(&scores) {
            let mut x = transform(&lower, z_row);
            for (v, m) in x.iter_mut().zip(&mean) {
                *v += m;
            }
            if !score.is_finite() || !simd::all_finite(&x) {
                return Err(ShellFailure::Numerical);
            }
            proposals.push(x);
        }
        scores
    };
    if !simd::all_finite(&covariance) {
        return Err(ShellFailure::Numerical);
    }
    Ok(ShellPlan {
        mean,
        covariance,
        curvature,
        proposals,
        scores,
        log_uniforms,
    })
}

pub struct CascadeV04 {
    pilot_len: usize,
    fit: ShellFit,
    pilot: Nuts,
    cloud: Vec<Vec<f64>>,
    plan: Option<ShellPlan>,
    next: usize,
    burned: usize,
    current: [f64; 2],
    last_proposal: Option<([f64; 2], bool)>,
    ratio: f64,
    /// Log acceptance ratio of the last proposal.
    log_accept: f64,
    accepted: usize,
    draws: Draws,
    error: Option<String>,
}

impl CascadeV04 {
    /// `params[0]`: NUTS pilot draws, 50..=1000 (default 500).
    /// `params[1]`: frozen shell family (0 Conditional shell, 1 Cloud mixture, 2 Affine Gaussian).
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let pilot_len = if params[0].is_finite() {
            params[0].round().clamp(50., 1000.) as usize
        } else {
            500
        };
        let fit = match params[1].is_finite().then(|| params[1].round() as i64) {
            Some(1) => ShellFit::Cloud,
            Some(2) => ShellFit::Affine,
            _ => ShellFit::Conditional,
        };
        Self {
            pilot_len,
            fit,
            pilot: Nuts::new(o, [0.15, 5.]),
            cloud: Vec::new(),
            plan: None,
            next: 0,
            burned: 0,
            current: [0.0; 2],
            last_proposal: None,
            ratio: f64::NEG_INFINITY,
            log_accept: 0.0,
            accepted: 0,
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn stage(&self) -> usize {
        if self.plan.is_none() {
            0
        } else if self.draws.is_empty() {
            1
        } else {
            2
        }
    }
}
impl Sampler for CascadeV04 {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.error.is_some() {
            return false;
        }
        if self.plan.is_none() {
            if self.pilot.draws().len() < self.pilot_len {
                // Keep each pilot step small even when a tree reaches its depth limit.
                for _ in 0..16 {
                    if self.pilot.step(o, rng) {
                        break;
                    }
                }
            } else {
                self.cloud = self
                    .pilot
                    .draws()
                    .xyw
                    .chunks_exact(3)
                    .map(|p| p[..2].to_vec())
                    .collect();
                match shell_plan(&self.cloud, rng.next_u64(), self.fit) {
                    Ok(plan) => self.plan = Some(plan),
                    Err(e) => self.error = Some(format!("Could not fit a shell ({e:?})")),
                }
            }
            return false;
        }
        if self.next >= self.plan.as_ref().unwrap().proposals.len() {
            match shell_plan(&self.cloud, rng.next_u64(), self.fit) {
                Ok(fresh) => {
                    self.plan = Some(fresh);
                    self.next = 0;
                }
                Err(e) => {
                    self.error = Some(format!("Could not extend shell ({e:?})"));
                    return false;
                }
            }
        }
        let plan = self.plan.as_ref().unwrap();
        let i = self.next;
        let prop = [plan.proposals[i][0], plan.proposals[i][1]];
        let ratio = o.lp(prop) - plan.scores[i];
        let in_burnin = self.burned <= DISCARD;
        self.log_accept = if self.ratio.is_finite() { ratio - self.ratio } else { f64::INFINITY };
        let accept = ratio.is_finite() && (!self.ratio.is_finite() || plan.log_uniforms[i] < ratio - self.ratio);
        if accept {
            self.current = prop;
            self.ratio = ratio;
            if !in_burnin {
                self.accepted += 1;
            }
        }
        self.last_proposal = Some((prop, accept));
        self.next += 1;
        if in_burnin {
            self.burned += 1;
            return false;
        }
        if !self.ratio.is_finite() {
            self.error = Some("No proposal reached the support.".into());
            return false;
        }
        self.draws.push(self.current, 1.0);
        true
    }
    fn checkpoint(&mut self, index: usize) -> bool {
        index == self.stage()
            && match index {
                0 => self.pilot.draws().len() >= self.pilot_len,
                1 => true,
                _ => !self.draws.is_empty(),
            }
    }
    fn stages(&self) -> Vec<(String, u8)> {
        ["NUTS pilot", "Freeze transport", "Metropolis correction"]
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                (
                    s.into(),
                    if i < self.stage() {
                        2
                    } else if i == self.stage() {
                        1
                    } else {
                        0
                    },
                )
            })
            .collect()
    }
    fn halted(&self) -> bool {
        self.error.is_some()
    }
    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        match self.stage() {
            0 => Phase::new(
                format!("Pilot point {} of {}", self.pilot.draws().len(), self.pilot_len),
                Tone::Secondary,
            ),
            1 => Phase::new("Checking the frozen proposal", Tone::Secondary),
            _ => Phase::new(format!("Independence MH · draw {}", self.draws.len()), Tone::Active),
        }
    }
    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "The transport shell could not be fitted or never landed in the support.");
        }
        if self.plan.is_none() && self.pilot.draws().is_empty() {
            return Narration::new(
                "Ready for NUTS pilot",
                format!("Will first collect {} NUTS pilot points to learn the posterior shape.", self.pilot_len),
                "Pilot draws train the transport shell and are discarded before production sampling starts.",
            );
        }
        if self.plan.is_none() {
            return Narration::new(
                "Collecting NUTS pilot points",
                format!("Collected {} of {} pilot draws so far.", self.pilot.draws().len(), self.pilot_len),
                "Once the pilot completes, Cascade fits a frozen transport proposal to these points.",
            );
        }
        let Some((y, ok)) = self.last_proposal else {
            return Narration::new(
                "Froze the transport proposal",
                "Fitted a fixed transport shell to the pilot cloud.",
                "Because every proposal is drawn independently from this frozen map, accepted moves jump directly across the posterior with minimal autocorrelation.",
            );
        };
        let tail = if self.draws.is_empty() { " (burn-in)" } else { "" };
        Narration::new(
            if ok { "Accepted independent proposal" } else { "Rejected independent proposal" },
            format!("The frozen transport map proposed {} with acceptance probability {}{tail}.", at(y), chance(self.log_accept)),
            "Independence Metropolis compares π / q at the proposed and current states, holding the chain longer where the map under-proposes.",
        )
        .fact("Change in log(π / q)", if self.log_accept.is_finite() { signed(self.log_accept) } else { "initial state".into() })
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }
    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new(
            "Geometry",
            match (self.plan.is_some(), self.fit) {
                (false, _) => "Pilot tree",
                (true, ShellFit::Conditional) => "Conditional shell",
                (true, ShellFit::Cloud) => "Cloud mixture",
                (true, ShellFit::Affine) => "Affine Gaussian",
            },
        ));
        if let Some(p) = &self.plan {
            out.push(Metric::new("Curvature", format!("{:.3}", p.curvature)));
            out.push(Metric::new(
                "Accepted",
                format!("{} / {}", self.accepted, self.draws.len()),
            ));
        }
    }
    fn scene(&self, s: &mut Scene) {
        let Some(p) = &self.plan else {
            let xy: Vec<_> = self
                .pilot
                .draws()
                .xyw
                .chunks_exact(3)
                .flat_map(|x| [x[0], x[1]])
                .collect();
            s.dots(Ink::Frame, &xy, 1.8, 0.5);
            self.pilot.scene(s);
            return;
        };
        let v = &p.covariance;
        if let Some(l) = mat::chol([[v[0], v[1]], [v[2], v[3]]]) {
            let mean = [p.mean[0], p.mean[1]];
            s.ellipse(Ink::Frame, mean, l, 1., 0.9, 0);
            s.ellipse(Ink::Frame, mean, l, 2., 0.7, flag::DASHED);
        }
        if let Some((y, accepted)) = self.last_proposal {
            if self.ratio.is_finite() {
                let x = self.current;
                s.with_role(flag::LINK, |s| s.dashed(Ink::Primary, &[x[0], x[1], y[0], y[1]], 1.4, 0.9));
                s.marker(Ink::Primary, x, 4.);
            }
            s.ring(if accepted { Ink::Accept } else { Ink::Reject }, y, 6., 1.);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn production_scores_each_new_proposal_and_refills_past_pilot_size() {
        let mut engine = crate::Engine::new("banana", 1, "cascade_v04", 42, 100., 0.);
        assert!(engine.advance_to_stage(1));
        assert_eq!(engine.sample_count(), 0);
        assert_eq!(engine.step_draws(1), 1);
        let before = engine.evals();
        assert_eq!(engine.step_draws(1250), 1250);
        assert_eq!(engine.evals(), before + 1250.);
        assert!(!engine.halted());
    }
}
