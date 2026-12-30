//! Nested sampling with a constrained random-walk kernel, after harlequin project 16
//! (`projects/16_branchless_nested`).
//!
//! This is the atlas's own 2D version, not engine code. The prior is uniform on
//! `Target::domain`, the box that the 3D surface covers, so the target is the posterior cut off
//! at the edges of that box. A wider prior would lose less of a heavy tail but would scatter the
//! live points far outside the picture. Each iteration
//! retires the live point with the lowest density `L*` as a weighted draw and replaces it by
//! walking a copy of another live point inside the contour `L > L*`. The walk is a fixed number
//! of Metropolis steps whose proposal uses the covariance of the other surviving live points,
//! frozen for the iteration, with scale `2.38 / √d` as in the project (which mixes this walk with a stretch
//! move). One micro-step is one step of the walk.
//!
//! The prior volume left after `i` iterations is taken as `X_i = exp(−i / N)`, so dead point `i`
//! weighs `L_i (X_{i−1} − X_i)`. A run ends when the live points can add less than 0.1% to the
//! evidence; they are then retired with weight `L X / N` each and a fresh run starts.
//!
//! Two approximations make this a tunable-accuracy method: the walk is finite, so the
//! replacement is still correlated with the point it copied, and the volume uses its expected
//! shrinkage, not a random one.

use crate::core::{at, mat, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

pub struct Nested {
    n_live: usize,
    walk_steps: usize,
    domain: [f64; 4],
    /// `[x, y, log L]` per live point.
    live: Vec<[f64; 3]>,
    /// Fixed log-density reference so weights stay in floating-point range across runs.
    reference: f64,
    iter: usize,
    run: usize,
    z_run: f64,
    z_runs: Vec<f64>,
    // The walk in progress.
    worst: usize,
    walker: [f64; 3],
    chol: [f64; 3],
    left: usize,
    path: Vec<f64>,
    moved: u64,
    proposed: u64,
    draws: Draws,
    label: String,
    tone: Tone,
}

impl Nested {
    /// `params[0]`: live points; `params[1]`: walk steps per replacement.
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        Self {
            n_live: if params[0].is_finite() {
                params[0].round().clamp(20.0, 600.0) as usize
            } else {
                150
            },
            walk_steps: if params[1].is_finite() {
                params[1].round().clamp(1.0, 40.0) as usize
            } else {
                12
            },
            domain: o.target.domain(),
            live: Vec::new(),
            reference: f64::NAN,
            iter: 0,
            run: 0,
            z_run: 0.0,
            z_runs: Vec::new(),
            worst: 0,
            walker: [0.0; 3],
            chol: [1.0, 0.0, 1.0],
            left: 0,
            path: Vec::new(),
            moved: 0,
            proposed: 0,
            draws: Draws::new(DrawKind::Weighted),
            label: "Drawing live points".into(),
            tone: Tone::Idle,
        }
    }

    fn area(&self) -> f64 {
        (self.domain[1] - self.domain[0]) * (self.domain[3] - self.domain[2])
    }

    fn inside(&self, p: [f64; 2]) -> bool {
        p[0] >= self.domain[0] && p[0] <= self.domain[1] && p[1] >= self.domain[2] && p[1] <= self.domain[3]
    }

    fn fresh_run(&mut self, o: &Oracle, rng: &mut Rng) {
        let b = self.domain;
        let p = [
            b[0] + (b[1] - b[0]) * rng.uniform(),
            b[2] + (b[3] - b[2]) * rng.uniform(),
        ];
        self.live.push([p[0], p[1], o.lp(p)]);
        self.label = format!("Live points {}/{}", self.live.len(), self.n_live);
        if self.live.len() < self.n_live {
            return;
        }
        if !self.reference.is_finite() {
            let m = self.live.iter().map(|l| l[2]).fold(f64::NEG_INFINITY, f64::max);
            self.reference = if m.is_finite() { m } else { 0.0 };
        }
        self.iter = 0;
        self.z_run = 0.0;
        self.run += 1;
        self.left = 0;
        self.path.clear();
        self.label = format!("Run {}: {} live points drawn from the prior", self.run, self.n_live);
        self.tone = Tone::Secondary;
    }

    /// `exp(log L − reference)`, clamped so one freak point cannot overflow.
    fn lik(&self, lp: f64) -> f64 {
        if lp.is_finite() {
            (lp - self.reference).clamp(-700.0, 700.0).exp()
        } else {
            0.0
        }
    }

    fn begin_walk(&mut self, rng: &mut Rng) {
        let n = self.live.len();
        self.worst = (0..n)
            .min_by(|&a, &b| self.live[a][2].total_cmp(&self.live[b][2]))
            .unwrap_or(0);
        let mut k = (rng.uniform() * (n - 1) as f64) as usize % (n - 1);
        if k >= self.worst {
            k += 1;
        }
        // Proposal shape: the covariance of the other survivors, frozen for this replacement.
        // The walker's own starting point is left out, so the shape does not depend on where
        // the walk starts and each step leaves the uniform law inside the contour unchanged.
        let others = || {
            self.live
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != k && i != self.worst)
                .map(|(_, l)| l)
        };
        let m = others().count().max(1) as f64;
        let (mut mx, mut my) = (0.0, 0.0);
        for l in others() {
            mx += l[0];
            my += l[1];
        }
        mx /= m;
        my /= m;
        let mut c = [[0.0; 2]; 2];
        for l in others() {
            let d = [l[0] - mx, l[1] - my];
            c[0][0] += d[0] * d[0];
            c[0][1] += d[0] * d[1];
            c[1][1] += d[1] * d[1];
        }
        let f = 2.38 * 2.38 / 2.0 / (m - 1.0).max(1.0);
        let cov = [[c[0][0] * f + 1e-12, c[0][1] * f], [c[0][1] * f, c[1][1] * f + 1e-12]];
        let chol = mat::chol(cov).unwrap_or([cov[0][0].sqrt(), 0.0, cov[1][1].sqrt()]);
        self.chol = chol;
        self.walker = self.live[k];
        self.left = self.walk_steps;
        self.path.clear();
        self.path.extend_from_slice(&self.walker[..2]);
    }

    /// Retire the worst live point with its shell of prior volume, and install the walker.
    fn replace(&mut self) {
        let n = self.n_live as f64;
        let x_prev = (-(self.iter as f64) / n).exp();
        self.iter += 1;
        let x_now = (-(self.iter as f64) / n).exp();
        let dead = self.live[self.worst];
        let w = self.lik(dead[2]) * (x_prev - x_now);
        self.z_run += w;
        self.draws.push([dead[0], dead[1]], w);
        self.live[self.worst] = self.walker;
        self.label = format!(
            "Run {}: iteration {}, prior volume left e^{:.1}",
            self.run,
            self.iter,
            -(self.iter as f64) / n
        );
        self.tone = Tone::Good;
    }

    /// The live points' largest possible contribution, against the evidence so far.
    fn finished(&self) -> bool {
        let x = (-(self.iter as f64) / self.n_live as f64).exp();
        let top = self.live.iter().map(|l| self.lik(l[2])).fold(0.0, f64::max);
        self.iter >= 4 * self.n_live && top * x < 1e-3 * self.z_run
    }

    fn flush(&mut self) {
        let x = (-(self.iter as f64) / self.n_live as f64).exp();
        for l in self.live.clone() {
            let w = self.lik(l[2]) * x / self.n_live as f64;
            self.z_run += w;
            self.draws.push([l[0], l[1]], w);
        }
        self.z_runs.push(self.z_run);
        self.label = format!("Run {} finished", self.run);
        self.tone = Tone::Good;
    }

    /// Mean evidence over finished runs (or the run in progress), as log Z of the density in the box.
    fn log_z(&self) -> Option<f64> {
        let z = if self.z_runs.is_empty() {
            self.z_run
        } else {
            self.z_runs.iter().sum::<f64>() / self.z_runs.len() as f64
        };
        (z > 0.0).then(|| z.ln() + self.reference + self.area().ln())
    }
}

impl Sampler for Nested {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.live.len() < self.n_live {
            self.fresh_run(o, rng);
            return false;
        }
        if self.left == 0 {
            if self.finished() {
                self.flush();
                self.live.clear();
                self.path.clear();
                return true;
            }
            self.begin_walk(rng);
            self.label = format!(
                "Lowest live point leaves; a copy of another walks inside its contour ({} steps)",
                self.walk_steps
            );
            self.tone = Tone::Active;
            return false;
        }
        let u = [rng.normal(), rng.normal()];
        let d = mat::lmul(self.chol, u);
        let y = [self.walker[0] + d[0], self.walker[1] + d[1]];
        self.proposed += 1;
        if self.inside(y) {
            let ly = o.lp(y);
            // Uniform prior: accept exactly when the proposal is inside the contour.
            if ly > self.live[self.worst][2] {
                self.walker = [y[0], y[1], ly];
                self.moved += 1;
                self.path.extend_from_slice(&y);
            }
        }
        self.left -= 1;
        if self.left > 0 {
            return false;
        }
        self.replace();
        true
    }

    fn phase(&self) -> Phase {
        Phase::new(self.label.clone(), self.tone)
    }

    fn narrate(&self) -> Narration {
        if self.live.is_empty() {
            return if self.z_runs.is_empty() {
                Narration::new(
                    "Ready to draw live points",
                    format!("The first steps draw {} live points uniformly across the domain.", self.n_live),
                    "Here the prior is uniform over the domain, so the entire box forms the initial prior volume.",
                )
            } else {
                Narration::new(
                    "Completed nested sampling run",
                    "Remaining live points could contribute less than 0.1% to the evidence, so all of them were retired as final weighted draws.",
                    "A deep mode missed by all live points would still be omitted. The next step starts an independent run.",
                )
                .fact("Runs finished", self.z_runs.len().to_string())
            };
        }
        if self.live.len() < self.n_live {
            return Narration::new(
                "Sampled a live point from the prior",
                format!("Placed {} of {} live points uniformly across the domain.", self.live.len(), self.n_live),
                "Nested sampling starts from the full prior volume and steadily contracts inward toward high-density regions.",
            );
        }
        let left = (-(self.iter as f64) / self.n_live as f64).exp();
        let said = if self.left == self.walk_steps {
            let w = self.live[self.worst];
            Narration::new(
                "Selected lowest-density live point",
                format!("The ringed point at {} has the lowest density among all live points. A copy of another live point begins a constrained walk to replace it.", at([w[0], w[1]])),
                "Requiring every replacement to stay above the discarded point's density shrinks the active prior volume by roughly e^(−1/N) per iteration.",
            )
        } else if self.left > 0 {
            Narration::new(
                format!("Constrained walk step {} of {}", self.walk_steps - self.left, self.walk_steps),
                "Proposed a random-walk step from the surviving live covariance and accepted it only if it stayed inside the density threshold.",
                "Running several constrained steps decorrelates the replacement from the live point it copied.",
            )
        } else if self.iter == 0 {
            Narration::new(
                "Live point set ready",
                format!("All {} live points are drawn from the uniform prior.", self.n_live),
                "Each live point represents an equal fraction of the remaining prior volume.",
            )
        } else {
            let d = &self.draws.xyw[self.draws.xyw.len() - 3..];
            Narration::new(
                "Retired dead point as weighted draw",
                format!("Recorded the removed point {} with its shell weight and inserted the walked replacement into the live set.", at([d[0], d[1]])),
                "Each dead point's weight equals its density times the thin prior volume shell it spanned; summing those weights estimates the evidence Z.",
            )
        };
        let mut said = said
            .fact("Prior volume left", format!("{:.2}%", 100.0 * left))
            .fact("Replacements", self.iter.to_string());
        if let Some(z) = self.log_z() {
            said = said.fact("log Ẑ (box)", format!("{z:.2}"));
        }
        said
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Live points", self.n_live.to_string()));
        out.push(Metric::new("Iteration", format!("{} (run {})", self.iter, self.run)));
        out.push(Metric::new(
            "log prior volume left",
            format!("{:.2}", -(self.iter as f64) / self.n_live as f64),
        ));
        if let Some(z) = self.log_z() {
            let which = if self.z_runs.is_empty() { " (so far)" } else { "" };
            out.push(Metric::new("log Ẑ (box)", format!("{z:.2}{which}")));
        }
        if self.proposed > 0 {
            out.push(Metric::new(
                "Walk steps accepted",
                format!("{:.0}%", 100.0 * self.moved as f64 / self.proposed as f64),
            ));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let xy: Vec<f64> = self.live.iter().flat_map(|l| [l[0], l[1]]).collect();
        s.dots(Ink::Frame, &xy, 2.2, 0.8);
        if self.left > 0 || !self.path.is_empty() {
            let w = self.live[self.worst];
            if self.left > 0 {
                s.ring(Ink::Reject, [w[0], w[1]], 6.0, 0.95);
                s.ellipse(
                    Ink::Frame,
                    [self.walker[0], self.walker[1]],
                    self.chol,
                    1.0,
                    0.5,
                    flag::DASHED,
                );
            }
            s.with_role(flag::LINK, |s| s.path(Ink::Focus, &self.path, 1.5, 0.9));
            s.marker(Ink::Focus, [self.walker[0], self.walker[1]], 4.5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    /// log of the integral of the density over the domain, by a fine Riemann sum.
    fn log_z_exact(t: &Target) -> f64 {
        let b = t.domain();
        let n = 600;
        let mut acc = f64::NEG_INFINITY;
        for i in 0..n {
            for j in 0..n {
                let p = [
                    b[0] + (b[1] - b[0]) * (i as f64 + 0.5) / n as f64,
                    b[2] + (b[3] - b[2]) * (j as f64 + 0.5) / n as f64,
                ];
                acc = crate::targets::log_add_exp(acc, t.log_prob(p));
            }
        }
        acc + ((b[1] - b[0]) * (b[3] - b[2]) / (n * n) as f64).ln()
    }

    #[test]
    fn evidence_matches_a_riemann_sum() {
        for id in [TargetId::Banana, TargetId::FourModes, TargetId::Bod, TargetId::Funnel, TargetId::StudentT] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(12);
            let mut s = Nested::new(&o, [f64::NAN, f64::NAN], &mut rng);
            while s.z_runs.len() < 6 {
                s.step(&o, &mut rng);
            }
            let (got, want) = (s.log_z().unwrap(), log_z_exact(&o.target));
            assert!((got - want).abs() < 0.2, "{id:?}: log Z {got:.3} vs {want:.3}");
        }
    }

    #[test]
    fn walker_stays_inside_the_contour() {
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(2);
        let mut s = Nested::new(&o, [f64::NAN, f64::NAN], &mut rng);
        for _ in 0..20_000 {
            let floor = s.live.get(s.worst).map_or(f64::NEG_INFINITY, |p| p[2]);
            let walking = s.left > 0;
            s.step(&o, &mut rng);
            if walking && s.left > 0 {
                assert!(s.walker[2] >= floor && s.inside([s.walker[0], s.walker[1]]));
            }
        }
    }
}
