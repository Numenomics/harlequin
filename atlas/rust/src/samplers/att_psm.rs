//! Attenuated phase-shift mask, after harlequin project 178 (`projects/178_att_psm_interference`).
//!
//! The proposal is the intensity of a wave, not a sum of bumps. Lobe `k` adds the amplitude
//! `cₖ e^{iφₖ} √gₖ(x)` with a Gaussian `gₖ`. Lobes in phase add up. Lobes in opposite phase cancel
//! and carve a dark trough between them, which no mixture with positive weights can do. The squared
//! modulus is never negative, and its integral is a finite sum over Gaussian overlaps:
//! `Z = Σ cⱼ cₖ cos(φⱼ − φₖ) Gⱼₖ`, `Gⱼₖ = ∫ √(gⱼ gₖ)`.
//!
//! Two phases are enough. With `P` and `N` the summed amplitudes of the two groups, the intensity
//! is `P² + N² + 2 P N cos φ`. The lobes and amplitudes are fitted to a frozen pilot at `φ = π`;
//! the slider then sets the phase that the mask is exposed at.
//!
//! Draws come from `q = (1 − ε) |A|² / Z + ε t` by rejection under the Cauchy–Schwarz bound
//! `|A|² ≤ (Σ c)(Σ cₖ gₖ)`. A refused candidate costs no evaluation of the posterior.

use crate::core::{at, mat, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{
    categorical, dist2, em_step, itinerary, slider, spread_lobes, Frame, Lobe, Pilot, Tail, Weighted, PILOT_STEPS,
};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::PI;

const BRIGHT: usize = 7;
const ASSIST: usize = 4;
/// Blur of the lens, in tenths of the view. It makes neighbouring lobes overlap and interfere.
const BLUR: f64 = 0.5;
const EM_ROUNDS: usize = 8;
const FIT_ROUNDS: usize = 12;
/// Gradient steps per micro-step of the amplitude fit.
const FIT_STRIDE: usize = 15;
const REFUSED: usize = 70;
/// Cells per side of the intensity picture.
const SCREEN: usize = 44;
const STAGES: [&str; 4] = ["Pilot", "Fit lobes", "Fit phases", "Expose and weight"];

/// `∫ √(a b)` for two Gaussians.
fn overlap(a: &Lobe, b: &Lobe) -> f64 {
    let (ca, cb) = (a.cov(), b.cov());
    let mid = [0, 1].map(|i| [0, 1].map(|j| 0.5 * (ca[i][j] + cb[i][j])));
    let l = mat::chol(mid).expect("the mean of two covariances is positive definite");
    let z = mat::lsolve(l, [a.mean[0] - b.mean[0], a.mean[1] - b.mean[1]]);
    let log = 0.5 * (mat::log_det_l(a.l) + mat::log_det_l(b.l)) - mat::log_det_l(l);
    (log - 0.125 * (z[0] * z[0] + z[1] * z[1])).exp()
}

/// Lobes with signed amplitudes: a negative one belongs to the shifted group.
struct Wave {
    lobes: Vec<Lobe>,
    a: Vec<f64>,
    gram: Vec<Vec<f64>>,
}

impl Wave {
    fn new(lobes: Vec<Lobe>, a: Vec<f64>) -> Self {
        let gram = lobes.iter().map(|x| lobes.iter().map(|y| overlap(x, y)).collect()).collect();
        Self { lobes, a, gram }
    }

    /// Amplitude of the unshifted and of the shifted group at a point.
    fn groups(&self, u: [f64; 2]) -> [f64; 2] {
        let mut sum = [0.0; 2];
        for (l, a) in self.lobes.iter().zip(&self.a) {
            sum[usize::from(*a < 0.0)] += a.abs() * (0.5 * l.log_pdf(u)).exp();
        }
        sum
    }

    fn intensity(&self, u: [f64; 2], cos: f64) -> f64 {
        let [p, n] = self.groups(u);
        // The same as p² + n² + 2 p n cos φ, in a form that rounding cannot make negative.
        (p - n).powi(2) + 2.0 * p * n * (1.0 + cos)
    }

    /// `Z`, the integral of the intensity.
    fn power(&self, cos: f64) -> f64 {
        let mut z = 0.0;
        for (j, a) in self.a.iter().enumerate() {
            for (k, b) in self.a.iter().enumerate() {
                let phase = if (*a < 0.0) == (*b < 0.0) { 1.0 } else { cos };
                z += (a * b).abs() * phase * self.gram[j][k];
            }
        }
        z
    }

    fn envelope(&self, u: [f64; 2]) -> f64 {
        let total: f64 = self.a.iter().map(|a| a.abs()).sum();
        total * self.lobes.iter().zip(&self.a).map(|(l, a)| a.abs() * l.log_pdf(u).exp()).sum::<f64>()
    }
}

/// Adam on the weighted cross-entropy of `q` at `φ = π`, where the amplitude is a signed sum.
struct Fit {
    root: Vec<Vec<f64>>,
    tail: Vec<f64>,
    w: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
    t: i32,
    best: (f64, Vec<f64>),
}

impl Fit {
    fn new(wave: &Wave, tail: &Tail, points: &[[f64; 2]], w: &[f64]) -> Self {
        Self {
            root: points.iter().map(|u| wave.lobes.iter().map(|l| (0.5 * l.log_pdf(*u)).exp()).collect()).collect(),
            tail: points.iter().map(|u| tail.pdf(*u)).collect(),
            w: w.to_vec(),
            m: vec![0.0; wave.a.len()],
            v: vec![0.0; wave.a.len()],
            t: 0,
            best: (f64::INFINITY, wave.a.clone()),
        }
    }

    fn step(&mut self, wave: &mut Wave, eps: f64) {
        let k = wave.a.len();
        let ga: Vec<f64> = wave.gram.iter().map(|r| r.iter().zip(&wave.a).map(|(g, a)| g * a).sum()).collect();
        let z: f64 = wave.a.iter().zip(&ga).map(|(a, g)| a * g).sum::<f64>().max(1e-12);
        let (mut loss, mut grad) = (0.0, vec![0.0; k]);
        for ((r, t), w) in self.root.iter().zip(&self.tail).zip(&self.w) {
            let amp: f64 = r.iter().zip(&wave.a).map(|(r, a)| r * a).sum();
            let q = (1.0 - eps) * amp * amp / z + eps * t;
            loss -= w * q.ln();
            let f = 2.0 * w * (1.0 - eps) * amp / (z * q);
            for j in 0..k {
                grad[j] -= f * (r[j] - amp * ga[j] / z);
            }
        }
        // Keep the acceptance rate Z / (Σ|a|)² from collapsing.
        let total: f64 = wave.a.iter().map(|a| a.abs()).sum();
        let strength = 0.01;
        loss += strength * total * total / z;
        for j in 0..k {
            grad[j] += 2.0 * strength * total / z * (wave.a[j].signum() - total * ga[j] / z);
        }
        if loss < self.best.0 {
            self.best = (loss, wave.a.clone());
        }
        self.t += 1;
        for j in 0..k {
            self.m[j] = 0.9 * self.m[j] + 0.1 * grad[j];
            self.v[j] = 0.99 * self.v[j] + 0.01 * grad[j] * grad[j];
            let (m, v) = (self.m[j] / (1.0 - 0.9f64.powi(self.t)), self.v[j] / (1.0 - 0.99f64.powi(self.t)));
            wave.a[j] -= 0.02 * m / (v.sqrt() + 1e-8);
        }
    }
}

/// Starting signs. Lobes that share a ridge stay in phase, and separate groups take the signs
/// that cancel the most overlap between them.
fn colour(cores: &[Lobe], lobes: &[Lobe]) -> Vec<f64> {
    let n = cores.len();
    let mut group: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in 0..i {
            if overlap(&cores[i], &cores[j]) > 0.2 {
                let (a, b) = (group[i], group[j]);
                group.iter_mut().filter(|g| **g == a).for_each(|g| *g = b);
            }
        }
    }
    let score = |signs: usize| {
        let sign = |i: usize| if signs >> group[i] & 1 == 1 { -1.0 } else { 1.0 };
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..i {
                let weight = (lobes[i].weight * lobes[j].weight).sqrt();
                sum += sign(i) * sign(j) * weight * overlap(&lobes[i], &lobes[j]);
            }
        }
        sum
    };
    let best = (0..1usize << n).min_by(|a, b| score(*a).total_cmp(&score(*b))).unwrap();
    // The common sign is free. Keep the heavier side unshifted.
    let signs: Vec<f64> = (0..n).map(|i| if best >> group[i] & 1 == 1 { -1.0 } else { 1.0 }).collect();
    let flip = signs.iter().zip(lobes).map(|(s, l)| s * l.weight).sum::<f64>() < 0.0;
    signs.iter().map(|s| if flip { -s } else { *s }).collect()
}

pub struct AttPsm {
    phase: f64,
    eps: f64,
    pilot: Pilot,
    /// RNG snapshot right after pilot completes (stages 1-2 do not consume RNG) for exact replay after refit.
    post_pilot_rng: Option<Rng>,
    cloud: (Vec<[f64; 2]>, Vec<f64>),
    tail: Option<Tail>,
    cores: Vec<Lobe>,
    em: usize,
    wave: Option<Wave>,
    fit: Option<Fit>,
    fitted: usize,
    power: f64,
    ground: [f64; 4],
    screen: Vec<f64>,
    nodes: Vec<f64>,
    refused: Vec<f64>,
    /// Whether the last candidate was printed, and where it fell.
    last: Option<(bool, [f64; 2])>,
    tally: (u64, u64),
    out: Weighted,
}

impl AttPsm {
    /// `params[0]`: phase shift; `params[1]`: share of the broad background.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            phase: slider(params[0], PI, 0.0, PI),
            eps: slider(params[1], 0.08, 0.01, 0.25),
            pilot: Pilot::new(&o.target),
            post_pilot_rng: None,
            cloud: (Vec::new(), Vec::new()),
            tail: None,
            cores: Vec::new(),
            em: 0,
            wave: None,
            fit: None,
            fitted: 0,
            power: 1.0,
            ground: o.target.domain(),
            screen: Vec::new(),
            nodes: Vec::new(),
            refused: Vec::new(),
            last: None,
            tally: (0, 0),
            out: Weighted::new(),
        }
    }

    /// Blur the fitted cores, sign them, and add assist lobes where the print is too bright.
    fn compose(&mut self) {
        let (points, w) = &self.cloud;
        let mut lobes: Vec<Lobe> = self
            .cores
            .iter()
            .map(|c| {
                let s = c.cov();
                let k = 1.15;
                let s = [[k * s[0][0] + BLUR * BLUR, k * s[0][1]], [k * s[1][0], k * s[1][1] + BLUR * BLUR]];
                Lobe { l: mat::chol(s).unwrap_or(c.l), ..*c }
            })
            .collect();
        let mut a: Vec<f64> =
            colour(&self.cores, &lobes).iter().zip(&lobes).map(|(s, l)| s * l.weight.sqrt()).collect();
        // Excess mass that the print puts near each pilot point beyond what the posterior has there.
        let bright = Wave::new(lobes.clone(), a.clone());
        let z = bright.power(-1.0);
        let excess: Vec<f64> = (0..self.pilot.points.len())
            .map(|i| {
                bright.intensity(self.pilot.points[i], -1.0) / z * self.pilot.area(i) - self.pilot.weights[i]
            })
            .collect();
        // Precompute exact smoothed excess at every pilot point once outside the ASSIST loop
        // (`near(u)` depends only on `pilot.points` and `excess`, so hoisting is bit-identical).
        let candidates: Vec<(f64, [f64; 2])> = self
            .pilot
            .points
            .iter()
            .map(|&u| {
                let near: f64 = self
                    .pilot
                    .points
                    .iter()
                    .zip(&excess)
                    .map(|(p, e)| e * (-0.5 * dist2(*p, u) / 0.25).exp())
                    .sum();
                (near, u)
            })
            .collect();
        for _ in 0..ASSIST {
            let taken = lobes.len();
            let apart = |u: &[f64; 2]| lobes[self.cores.len()..taken].iter().all(|l| dist2(l.mean, *u) > 1.2);
            let spot = candidates
                .iter()
                .filter(|(_, u)| apart(u))
                .copied()
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let Some((gain, u)) = spot.filter(|s| s.0 > 0.004) else { break };
            let field: f64 = lobes.iter().zip(&a).map(|(l, a)| a * (0.5 * l.log_pdf(u)).exp()).sum();
            lobes.push(Lobe { weight: gain, ..Lobe::round(u, 0.65) });
            a.push(-field.signum() * 0.1);
        }
        let wave = Wave::new(lobes, a);
        let tail = Tail::fit(&self.pilot);
        self.fit = Some(Fit::new(&wave, &tail, points, w));
        self.tail = Some(tail);
        self.wave = Some(wave);
        self.expose();
    }

    /// Freeze the picture and the normalizer for the current amplitudes at the slider's phase.
    fn expose(&mut self) {
        let wave = self.wave.as_ref().unwrap();
        let (f, cos) = (&self.pilot.frame, self.phase.cos());
        self.power = wave.power(cos);
        (self.screen, self.nodes) = picture(wave, f, f.box_u(self.ground), self.phase);
    }

    fn pdf(&self, u: [f64; 2]) -> f64 {
        let wave = self.wave.as_ref().unwrap();
        (1.0 - self.eps) * wave.intensity(u, self.phase.cos()) / self.power + self.eps * self.tail.unwrap().pdf(u)
    }

    /// One candidate. Returns `true` if it became a draw.
    fn draw(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let f = self.pilot.frame;
        let wave = self.wave.as_ref().unwrap();
        // The choice between wave and background is made anew for each *draw*, so a refused
        // candidate must be followed by another wave candidate.
        let retry = self.last.is_some_and(|l| !l.0);
        let u = if !retry && rng.uniform() < self.eps {
            self.tail.unwrap().sample(rng)
        } else {
            let u = wave.lobes[categorical(wave.a.iter().map(|a| a.abs()), rng)].sample(rng);
            self.tally.0 += 1;
            if rng.uniform() * wave.envelope(u) >= wave.intensity(u, self.phase.cos()) {
                let x = f.to_x(u);
                self.refused.extend(x);
                if self.refused.len() > 2 * REFUSED {
                    self.refused.drain(..2);
                }
                self.last = Some((false, x));
                return false;
            }
            self.tally.1 += 1;
            u
        };
        self.last = Some((true, f.to_x(u)));
        let log_q = self.pdf(u).ln();
        self.out.score(o, &f, u, log_q);
        true
    }

    fn stage(&self) -> usize {
        if !self.pilot.done() {
            0
        } else if self.wave.is_none() {
            1
        } else if self.fitted < FIT_ROUNDS {
            2
        } else {
            3
        }
    }
}

/// Amplitude raster on a `SCREEN × SCREEN` grid, and the lines along which the two groups cancel.
fn picture(wave: &Wave, f: &Frame, [l, r, b, t]: [f64; 4], phase: f64) -> (Vec<f64>, Vec<f64>) {
    let n = SCREEN;
    let (dx, dy) = ((r - l) / n as f64, (t - b) / n as f64);
    let cell = |i: usize, j: usize| [l + dx * (i as f64 + 0.5), b + dy * (j as f64 + 0.5)];
    let groups: Vec<[f64; 2]> = (0..n * n).map(|k| wave.groups(cell(k % n, k / n))).collect();
    let top = groups.iter().map(|g| g[0] + g[1]).fold(0.0, f64::max);
    let cos = phase.cos();
    let mut raster = Vec::with_capacity(n * n);
    for &[p, neg] in &groups {
        let intensity = (p - neg).powi(2) + 2.0 * p * neg * (1.0 + cos);
        raster.push(intensity.max(0.0).sqrt());
    }
    let mut nodes = Vec::new();
    // Below a quarter turn from π the trough is too shallow to call a node.
    if phase > 0.75 * PI {
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                let v = corners.map(|(i, j)| groups[j * n + i]);
                if v.iter().all(|g| g[0] + g[1] < 0.03 * top) {
                    continue;
                }
                let mut cuts = Vec::new();
                for e in 0..4 {
                    let (a, c) = (e, (e + 1) % 4);
                    let (fa, fc) = (v[a][0] - v[a][1], v[c][0] - v[c][1]);
                    if (fa < 0.0) != (fc < 0.0) {
                        let h = fa / (fa - fc);
                        let (p, q) = (cell(corners[a].0, corners[a].1), cell(corners[c].0, corners[c].1));
                        cuts.push([p[0] + h * (q[0] - p[0]), p[1] + h * (q[1] - p[1])]);
                    }
                }
                for pair in cuts.chunks_exact(2) {
                    nodes.extend(f.flat(pair));
                }
            }
        }
    }
    (raster, nodes)
}

impl Sampler for AttPsm {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                if self.pilot.step(o, rng) {
                    self.post_pilot_rng = Some(rng.clone());
                    self.cloud = self.pilot.cloud();
                    self.cores = spread_lobes(&self.cloud.0, &self.cloud.1, BRIGHT, &[]);
                }
            }
            1 if self.em < EM_ROUNDS => {
                for _ in 0..5 {
                    em_step(&mut self.cores, &self.cloud.0, &self.cloud.1, 0.05);
                }
                self.em += 1;
            }
            1 => self.compose(),
            2 => {
                let (wave, fit) = (self.wave.as_mut().unwrap(), self.fit.as_mut().unwrap());
                for _ in 0..FIT_STRIDE {
                    fit.step(wave, self.eps);
                }
                self.fitted += 1;
                if self.fitted == FIT_ROUNDS {
                    wave.a = fit.best.1.clone();
                }
                self.expose();
            }
            _ => return self.draw(o, rng),
        }
        false
    }

    fn phase(&self) -> Phase {
        match (self.stage(), self.last) {
            (0, _) => Phase::new(self.pilot.progress(), Tone::Active),
            (1, _) => Phase::new("Fit lobes to the pilot cloud", Tone::Secondary),
            (2, _) => Phase::new(format!("Fit phases {}/{FIT_ROUNDS}", self.fitted), Tone::Secondary),
            (_, None) => Phase::new("Mask frozen", Tone::Secondary),
            (_, Some((true, _))) => Phase::new("Printed and weighted", Tone::Good),
            (_, Some((false, _))) => Phase::new("Cancelled by interference", Tone::Warning),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, self.stage())
    }

    fn narrate(&self) -> Narration {
        let shift = format!("{:.2}π", self.phase / PI);
        let said = match (self.stage(), self.last) {
            (0, _) => Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The lobes of the wave are fitted to this cloud and frozen before any draw.",
            ),
            (1, _) => Narration::new(
                "Fitted the lobes",
                format!("Moved {BRIGHT} Gaussian lobes toward the pilot mass."),
                "Each lobe is one opening in the mask. A lens blurs it, so its light spills into the gaps beside it.",
            ),
            (2, _) => Narration::new(
                "Fitted amplitudes and phases",
                format!("Took {FIT_STRIDE} gradient steps on how strongly each lobe shines and on which side of the phase shift it sits."),
                "Lobes in opposite phase cancel where they overlap. The fit uses that to darken the places where the posterior is low.",
            ),
            (_, None) => Narration::new(
                "Froze the mask",
                format!("Set the shifted lobes (dashed) {shift} out of phase with the others."),
                "The bright pattern is the proposal density. Its integral has a closed form, so it is normalized at every phase.",
            ),
            (_, Some((false, x))) => Narration::new(
                "Refused a candidate",
                format!("A candidate at {} fell where the lobes cancel, and was dropped.", at(x)),
                "This test reads only the wave. The posterior is not evaluated, so dark places cost nothing.",
            ),
            (_, Some((true, x))) => Narration::new(
                "Printed a draw",
                format!("Kept {} and weighted it by π(x) / q(x).", at(x)),
                "The intensity |A|² is never negative, and the broad background keeps q above zero along the dark lines.",
            )
            .fact("Relative weight (max = 1)", format!("{:.3}", self.out.last().unwrap().1)),
        };
        said.fact("Phase shift", shift)
    }

    fn draws(&self) -> &Draws {
        &self.out.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot evaluations", self.pilot.points.len().to_string()));
        if self.tally.0 > 0 {
            out.push(Metric::new("Candidates kept", format!("{:.0}%", 100.0 * self.tally.1 as f64 / self.tally.0 as f64)));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        let f = &self.pilot.frame;
        let Some(wave) = &self.wave else {
            self.pilot.scene(s);
            for c in &self.cores {
                s.ellipse(Ink::Focus, f.to_x(c.mean), f.factor(c.l), 1.0, 0.9, 0);
            }
            return;
        };
        s.raster(Ink::Focus, self.ground, SCREEN, SCREEN, &self.screen, 0.7);
        s.segments(Ink::Secondary, &self.nodes, 1.8, 0.85);
        let top = wave.a.iter().map(|a| a.abs()).fold(0.0, f64::max);
        for (l, a) in wave.lobes.iter().zip(&wave.a) {
            let (ink, style) = if *a < 0.0 { (Ink::Secondary, flag::DASHED) } else { (Ink::Primary, 0) };
            let alpha = 0.25 + 0.75 * a.abs() / top;
            s.ellipse(ink, f.to_x(l.mean), f.factor(l.l), 1.0, alpha, style);
        }
        s.dots(Ink::Ghost, &self.refused, 2.0, 0.75);
        match self.last {
            Some((true, x)) => s.marker(Ink::Accept, x, 4.5),
            Some((false, x)) => s.ring(Ink::Reject, x, 5.0, 1.0),
            None => {}
        }
    }

    fn refit_params(&mut self, params: [f64; 2], _o: &Oracle, rng: &mut Rng) -> Option<u64> {
        let saved_rng = self.post_pilot_rng.as_ref()?.clone();
        let new_phase = slider(params[0], PI, 0.0, PI);
        let new_eps = slider(params[1], 0.08, 0.01, 0.25);
        let eps_changed = (new_eps - self.eps).abs() > 1e-12;
        self.phase = new_phase;
        self.eps = new_eps;
        self.out = Weighted::new();
        self.refused.clear();
        self.last = None;
        self.tally = (0, 0);
        *rng = saved_rng;
        let base_steps = PILOT_STEPS + EM_ROUNDS as u64 + 1 + FIT_ROUNDS as u64;

        if self.wave.is_some() && self.fitted == FIT_ROUNDS && !eps_changed {
            // Fast path: dragging φ only re-exposes the frozen wave (< 0.2 ms).
            self.expose();
            return Some(base_steps);
        }
        // Finish EM if the user scrubbed mid-lobe-fit, then refit amplitudes for new ε.
        while self.em < EM_ROUNDS {
            for _ in 0..5 {
                em_step(&mut self.cores, &self.cloud.0, &self.cloud.1, 0.05);
            }
            self.em += 1;
        }
        self.compose();
        self.fitted = 0;
        let (wave, fit) = (self.wave.as_mut().unwrap(), self.fit.as_mut().unwrap());
        for _ in 0..FIT_ROUNDS * FIT_STRIDE {
            fit.step(wave, self.eps);
        }
        wave.a = fit.best.1.clone();
        self.fitted = FIT_ROUNDS;
        self.expose();
        Some(base_steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::pilot::check;
    use crate::targets::{Target, TargetId};

    fn ready(id: TargetId, params: [f64; 2]) -> (Oracle, AttPsm, Rng) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(2);
        let mut s = AttPsm::new(&o, params);
        while s.stage() < 3 {
            s.step(&o, &mut rng);
        }
        (o, s, rng)
    }

    #[test]
    fn density_is_normalized_and_below_its_envelope_at_every_phase() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes] {
            for phase in [0.0, 1.0, 2.0, PI] {
                let (_, s, mut rng) = ready(id, [phase, f64::NAN]);
                assert!((check::mass(|u| s.pdf(u)) - 1.0).abs() < 2e-3, "{id:?} at {phase}");
                let wave = s.wave.as_ref().unwrap();
                for _ in 0..4000 {
                    let u = [3.0 * rng.normal(), 3.0 * rng.normal()];
                    let i = wave.intensity(u, phase.cos());
                    assert!(i >= 0.0 && i <= wave.envelope(u) * (1.0 + 1e-12) && s.pdf(u) > 0.0);
                }
            }
        }
    }

    /// The point of the method: the shifted mask is darker between the modes and in the hole.
    #[test]
    fn opposite_phase_darkens_the_troughs_and_raises_the_ess() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes] {
            let [plain, shifted] = [0.0, PI].map(|phase| {
                let (o, mut s, mut rng) = ready(id, [phase, f64::NAN]);
                while s.out.draws.len() < 5000 {
                    s.step(&o, &mut rng);
                }
                s.out.draws.ess() / 5000.0
            });
            assert!(shifted > plain, "{id:?}: {plain} against {shifted}");
        }
    }

    #[test]
    fn weights_average_to_the_evidence() {
        for phase in [0.0, 1.5, PI] {
            check::weights_average_to_the_evidence(|o| AttPsm::new(o, [phase, f64::NAN]), |s| &s.out, 0.06);
        }
    }
}
