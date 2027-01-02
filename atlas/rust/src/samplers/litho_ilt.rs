//! Inverse lithography, after harlequin project 179 (`projects/179_litho_ilt_deconvolution`).
//!
//! A proposal that puts a kernel on every pilot point is the posterior blurred by that kernel.
//! Mask makers have the same trouble: a lens blurs whatever it prints. They draw the mask wrong on
//! purpose, so that the blurred print comes out right. Here the mask is a set of weighted points
//! `y_j`, the lens is a Gaussian of width `σ`, and each iteration applies the project's two
//! monotone updates: Richardson–Lucy on the weights, and the adjoint step on the positions.
//!
//! The mask is frozen before the first draw. The print `q = (1 − ε) Σ m_j N(y_j, σ²) + ε t` is a
//! normalized mixture whatever the mask looks like, so the weights `π / q` are exact.

use crate::core::{at, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{categorical, dist2, itinerary, slider, Pilot, Tail, Weighted, PILOT_STEPS};
use crate::scene::{Ink, Scene};
use std::f64::consts::TAU;

const PIXELS: usize = 160;
/// Share of the broad tail in the print.
const FLARE: f64 = 0.05;
const RECENT: usize = 24;
const STAGES: [&str; 4] = ["Pilot", "Lay out the mask", "Correct the mask", "Print and weight"];

struct Mask {
    /// Where the pilot put each pixel, before any correction.
    drawn: Vec<[f64; 2]>,
    at: Vec<[f64; 2]>,
    m: Vec<f64>,
    sigma: f64,
    tail: Tail,
}

impl Mask {
    fn lens(&self, u: [f64; 2], y: [f64; 2]) -> f64 {
        (-0.5 * dist2(u, y) / (self.sigma * self.sigma)).exp() / (TAU * self.sigma * self.sigma)
    }

    fn pdf(&self, u: [f64; 2]) -> f64 {
        let print: f64 = self.at.iter().zip(&self.m).map(|(y, m)| m * self.lens(u, *y)).sum();
        (1.0 - FLARE) * print + FLARE * self.tail.pdf(u)
    }

    /// One correction. Every pilot point splits its mass among the pixels that could have printed
    /// it. A pixel then takes the mass it was given and moves to the centre of that mass.
    /// Returns the cross-entropy of the print *before* the update, which can only fall.
    fn correct(&mut self, points: &[[f64; 2]], w: &[f64], tail_pdf: &[f64]) -> f64 {
        let n = self.at.len();
        let (mut mass, mut sum, mut loss) = (vec![0.0; n], vec![[0.0; 2]; n], 0.0);
        let mut share = vec![0.0; n];
        let inv_2s2 = -0.5 / (self.sigma * self.sigma);
        let norm = (1.0 - FLARE) / (TAU * self.sigma * self.sigma);
        for ((u, &w), &tp) in points.iter().zip(w).zip(tail_pdf) {
            let mut q = FLARE * tp;
            for j in 0..n {
                let d2 = dist2(*u, self.at[j]);
                let s = norm * self.m[j] * (inv_2s2 * d2).exp();
                share[j] = s;
                q += s;
            }
            loss -= w * q.ln();
            let scale = w / q;
            for j in 0..n {
                let r = scale * share[j];
                mass[j] += r;
                sum[j][0] += r * u[0];
                sum[j][1] += r * u[1];
            }
        }
        let total: f64 = mass.iter().sum();
        for j in 0..n {
            self.m[j] = mass[j] / total;
            if mass[j] > 1e-12 {
                self.at[j] = [sum[j][0] / mass[j], sum[j][1] / mass[j]];
            }
        }
        loss
    }
}

pub struct LithoIlt {
    sigma: f64,
    iterations: usize,
    pilot: Pilot,
    post_pilot_rng: Option<Rng>,
    post_setup_rng: Option<Rng>,
    cloud: (Vec<[f64; 2]>, Vec<f64>),
    /// Precomputed `tail.pdf(u)` for every cloud point.
    tail_pdf: Vec<f64>,
    /// Initial condensed mask saved so live slider refits preserve the pilot and initial layout.
    init_mask: Option<(Vec<[f64; 2]>, Vec<f64>, Tail)>,
    mask: Option<Mask>,
    done: usize,
    /// Cross-entropy of the print, one per correction.
    loss: Vec<f64>,
    frozen: bool,
    /// `[pixel, print]` segments of the last draws.
    recent: Vec<f64>,
    pixel: Option<[f64; 2]>,
    out: Weighted,
}

impl LithoIlt {
    /// `params[0]`: width of the lens blur in tenths of the view; `params[1]`: corrections.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            sigma: slider(params[0], 0.4, 0.15, 1.0),
            iterations: slider(params[1], 20.0, 0.0, 50.0).round() as usize,
            pilot: Pilot::new(&o.target),
            post_pilot_rng: None,
            post_setup_rng: None,
            cloud: (Vec::new(), Vec::new()),
            tail_pdf: Vec::new(),
            init_mask: None,
            mask: None,
            done: 0,
            loss: Vec::new(),
            frozen: false,
            recent: Vec::new(),
            pixel: None,
            out: Weighted::new(),
        }
    }

    fn print(&mut self, o: &Oracle, rng: &mut Rng) {
        let mask = self.mask.as_ref().unwrap();
        let f = &self.pilot.frame;
        let (u, pixel) = if rng.uniform() < FLARE {
            (mask.tail.sample(rng), None)
        } else {
            let y = mask.at[categorical(mask.m.iter().copied(), rng)];
            ([y[0] + mask.sigma * rng.normal(), y[1] + mask.sigma * rng.normal()], Some(f.to_x(y)))
        };
        self.out.score(o, f, u, mask.pdf(u).ln());
        self.pixel = pixel;
        if let Some(y) = pixel {
            self.recent.extend(y);
            self.recent.extend(f.to_x(u));
            if self.recent.len() > 4 * RECENT {
                self.recent.drain(..4);
            }
        }
    }

    fn stage(&self) -> usize {
        match (&self.mask, self.frozen) {
            _ if !self.pilot.done() => 0,
            (None, _) => 1,
            (_, false) => 2,
            _ => 3,
        }
    }

    /// Fall of the cross-entropy so far, in nats.
    fn gain(&self) -> f64 {
        self.loss.first().map_or(0.0, |a| a - self.loss.last().unwrap())
    }
}

impl Sampler for LithoIlt {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                if self.pilot.step(o, rng) {
                    self.post_pilot_rng = Some(rng.clone());
                    self.cloud = self.pilot.cloud();
                }
            }
            1 => {
                let (at, m) = self.pilot.condense(PIXELS, rng);
                self.post_setup_rng = Some(rng.clone());
                let tail = Tail::fit(&self.pilot);
                self.tail_pdf = self.cloud.0.iter().map(|u| tail.pdf(*u)).collect();
                self.init_mask = Some((at.clone(), m.clone(), tail));
                self.mask = Some(Mask { drawn: at.clone(), at, m, sigma: self.sigma, tail });
                self.frozen = self.iterations == 0;
            }
            2 => {
                let loss = self.mask.as_mut().unwrap().correct(&self.cloud.0, &self.cloud.1, &self.tail_pdf);
                self.loss.push(loss);
                self.done += 1;
                self.frozen = self.done == self.iterations;
            }
            _ => {
                self.print(o, rng);
                return true;
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage() {
            0 => Phase::new(self.pilot.progress(), Tone::Active),
            1 => Phase::new("Lay out the mask", Tone::Secondary),
            2 => Phase::new(format!("Correct the mask {}/{}", self.done, self.iterations), Tone::Secondary),
            _ if self.out.draws.is_empty() => Phase::new("Mask frozen", Tone::Secondary),
            _ => Phase::new("Print and weight", Tone::Good),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let mut stages = itinerary(&STAGES, self.stage());
        if self.iterations == 0 {
            stages[2].1 = 3;
        }
        stages
    }

    fn narrate(&self) -> Narration {
        let said = match self.stage() {
            0 | 1 => Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The pilot gives a rough picture of the posterior. The mask is fitted to it and frozen before any draw.",
            ),
            2 if self.done == 0 => Narration::new(
                "Laid out the uncorrected mask",
                "Placed one pixel on each resampled pilot point.",
                "Printing this mask would blur the posterior: ridges widen and gaps fill, because the lens spreads every pixel.",
            ),
            2 => Narration::new(
                "Corrected the mask",
                format!("Correction {} of {} moved pixels inward and shifted weight between them.", self.done, self.iterations),
                "The mask overshoots on purpose. It draws ridges too thin and corners too heavy, so that the blurred print matches the posterior.",
            )
            .fact("Print mismatch removed", format!("{:.3} nats", self.gain())),
            _ if self.out.draws.is_empty() => Narration::new(
                "Froze the mask",
                format!("Kept the mask after {} corrections.", self.done),
                "A frozen mask gives the print a fixed, normalized density, which exact importance weights need.",
            ),
            _ => {
                let (x, w) = self.out.last().unwrap();
                let what = match self.pixel {
                    Some(y) => format!("Exposed the pixel at {}. The lens blur moved the print to {}.", at(y), at(x)),
                    None => format!("Drew {} from the broad 5% flare instead of the mask.", at(x)),
                };
                Narration::new(
                    "Printed a draw",
                    what,
                    "The weight π(x) / q(x) uses the print density summed over all pixels. The flare keeps it bounded in the tails.",
                )
                .fact("Relative weight (max = 1)", format!("{w:.3}"))
            }
        };
        said.fact("Corrections", format!("{} of {}", self.done, self.iterations))
    }

    fn draws(&self) -> &Draws {
        &self.out.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot evaluations", self.pilot.points.len().to_string()));
        if !self.loss.is_empty() {
            out.push(Metric::new("Print mismatch removed", format!("{:.3} nats", self.gain())));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        let Some(mask) = &self.mask else {
            return self.pilot.scene(s);
        };
        let f = &self.pilot.frame;
        if self.out.draws.is_empty() {
            // How far each pixel has moved from the pilot point it started on.
            let moves: Vec<f64> = mask.drawn.iter().zip(&mask.at).flat_map(|(a, b)| f.flat([a, b])).collect();
            s.segments(Ink::Ghost, &moves, 1.0, 0.55);
            s.dots(Ink::Ghost, &f.flat(&mask.drawn), 1.8, 0.5);
        } else {
            for d in self.recent.chunks_exact(4) {
                s.dashed(Ink::Frame, d, 1.0, 0.55);
            }
        }
        s.weighted_dots(Ink::Focus, &f.flat_weighted(&mask.at, &mask.m), 7.5, 0.95);
        if let Some((x, _)) = self.out.last() {
            if let Some(y) = self.pixel {
                s.dashed(Ink::Primary, &[y[0], y[1], x[0], x[1]], 1.6, 0.95);
            }
            s.marker(Ink::Accept, x, 4.5);
        }
    }

    fn refit_params(&mut self, params: [f64; 2], _o: &Oracle, rng: &mut Rng) -> Option<u64> {
        let post_pilot = self.post_pilot_rng.as_ref()?.clone();
        let new_sigma = slider(params[0], 0.4, 0.15, 1.0);
        let new_iterations = slider(params[1], 20.0, 0.0, 50.0).round() as usize;
        let same_sigma = (new_sigma - self.sigma).abs() < 1e-12;
        self.sigma = new_sigma;
        self.iterations = new_iterations;
        self.out = Weighted::new();
        self.recent.clear();
        self.pixel = None;

        if self.init_mask.is_none() {
            let mut r = post_pilot;
            let (at, m) = self.pilot.condense(PIXELS, &mut r);
            self.post_setup_rng = Some(r);
            let tail = Tail::fit(&self.pilot);
            self.tail_pdf = self.cloud.0.iter().map(|u| tail.pdf(*u)).collect();
            self.init_mask = Some((at, m, tail));
        }
        *rng = self.post_setup_rng.as_ref().unwrap().clone();
        let base_steps = PILOT_STEPS + 1 + new_iterations as u64;

        if same_sigma && self.mask.is_some() && new_iterations >= self.done {
            // Incremental continuation when dragging iterations upward at fixed σ.
            let mask = self.mask.as_mut().unwrap();
            while self.done < new_iterations {
                let loss = mask.correct(&self.cloud.0, &self.cloud.1, &self.tail_pdf);
                self.loss.push(loss);
                self.done += 1;
            }
            self.frozen = true;
            return Some(base_steps);
        }
        let (at, m, tail) = self.init_mask.as_ref().unwrap();
        let mut mask = Mask {
            drawn: at.clone(),
            at: at.clone(),
            m: m.clone(),
            sigma: self.sigma,
            tail: *tail,
        };
        self.loss.clear();
        self.done = 0;
        while self.done < new_iterations {
            let loss = mask.correct(&self.cloud.0, &self.cloud.1, &self.tail_pdf);
            self.loss.push(loss);
            self.done += 1;
        }
        self.mask = Some(mask);
        self.frozen = true;
        Some(base_steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::pilot::check;
    use crate::targets::{Target, TargetId};

    fn ready(id: TargetId, params: [f64; 2]) -> (Oracle, LithoIlt, Rng) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(2);
        let mut s = LithoIlt::new(&o, params);
        while s.stage() < 3 {
            s.step(&o, &mut rng);
        }
        (o, s, rng)
    }

    #[test]
    fn every_correction_lowers_the_mismatch_and_the_print_stays_normalized() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes, TargetId::Funnel] {
            let (_, s, _) = ready(id, [f64::NAN, 50.0]);
            assert_eq!(s.loss.len(), 50);
            assert!(s.loss.windows(2).all(|l| l[1] <= l[0] + 1e-12), "{id:?}: {:?}", s.loss);
            let mask = s.mask.as_ref().unwrap();
            assert!(mask.m.iter().all(|m| *m >= 0.0) && (mask.m.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!((check::mass(|u| mask.pdf(u)) - 1.0).abs() < 2e-3, "{id:?}");
        }
    }

    #[test]
    fn correcting_the_mask_beats_printing_the_pilot() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes] {
            let ess = [0.0, 20.0].map(|iterations| {
                let (o, mut s, mut rng) = ready(id, [f64::NAN, iterations]);
                while s.out.draws.len() < 4000 {
                    s.step(&o, &mut rng);
                }
                s.out.draws.ess() / 4000.0
            });
            assert!(ess[1] > 1.05 * ess[0], "{id:?}: {ess:?}");
        }
    }

    #[test]
    fn weights_average_to_the_evidence() {
        check::weights_average_to_the_evidence(|o| LithoIlt::new(o, [f64::NAN; 2]), |s| &s.out, 0.04);
    }
}
