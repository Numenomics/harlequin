//! Multi-path Pathfinder (Zhang, Carpenter, Gelman & Vehtari 2022), compared in the Eval suite
//! and the starting point of harlequin project 04 (`projects/04_beating_pathfinder`).
//!
//! Each path runs quasi-Newton descent on `U = −log π` from a dispersed start. Every iterate
//! brings an inverse-Hessian estimate `H`, so it also defines a Gaussian
//! `N(x + H ∇log π(x), H)`. Pathfinder scores each Gaussian with a Monte Carlo ELBO and keeps the
//! best one of the path, which is often *not* the last. The winners form an equal mixture, and
//! draws from it carry importance weights `π / q`.
//!
//! In 2D the full BFGS matrix is as cheap as the limited-memory form, so the atlas uses BFGS.
//! The original resamples by Pareto-smoothed weights. The atlas shows the raw weights.

use crate::core::{at, mat, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::weights::{kish_ess_log, log_sum_exp, push_log_weighted, CachedParetoK};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::TAU;

const ELBO_DRAWS: usize = 25;
const MAX_ITERS: usize = 40;

#[derive(Clone, Copy, Debug)]
struct Gaussian {
    mean: [f64; 2],
    l: [f64; 3],
    elbo: f64,
}

impl Gaussian {
    fn log_q(&self, x: [f64; 2]) -> f64 {
        let u = mat::lsolve(self.l, [x[0] - self.mean[0], x[1] - self.mean[1]]);
        -0.5 * (u[0] * u[0] + u[1] * u[1]) - mat::log_det_l(self.l) - TAU.ln()
    }

    fn sample(&self, rng: &mut Rng) -> [f64; 2] {
        let d = mat::lmul(self.l, [rng.normal(), rng.normal()]);
        [self.mean[0] + d[0], self.mean[1] + d[1]]
    }
}

struct Path {
    x: [f64; 2],
    lp: f64,
    g: [f64; 2],
    /// Inverse-Hessian estimate of `U`.
    h: Option<[[f64; 2]; 2]>,
    trace: Vec<f64>,
    fits: Vec<Gaussian>,
    iters: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    Nothing,
    Started,
    Iterated { improved: bool },
    Converged,
    Froze,
    Drew,
}

pub struct Pathfinder {
    starts: Vec<[f64; 2]>,
    span: [f64; 2],
    paths: Vec<Path>,
    done: usize,
    winners: Vec<Gaussian>,
    did: Did,
    last: Option<([f64; 2], f64, usize)>,
    log_w: Vec<f64>,
    pareto_k: CachedParetoK,
    draws: Draws,
    reference: f64,
    error: Option<String>,
}

impl Pathfinder {
    /// `params[0]`: number of paths.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let b = o.target.bounds();
        let n = if params[0].is_finite() {
            params[0].round().clamp(1.0, 12.0) as usize
        } else {
            4
        };
        let mut starts = vec![o.target.init_point()];
        while starts.len() < n {
            starts.push([
                b[0] + (b[1] - b[0]) * (0.1 + 0.8 * rng.uniform()),
                b[2] + (b[3] - b[2]) * (0.1 + 0.8 * rng.uniform()),
            ]);
        }
        Self {
            starts,
            span: [b[1] - b[0], b[3] - b[2]],
            paths: Vec::new(),
            done: 0,
            winners: Vec::new(),
            did: Did::Nothing,
            last: None,
            log_w: Vec::new(),
            pareto_k: CachedParetoK::default(),
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
            error: None,
        }
    }

    fn start(&mut self, o: &Oracle) {
        let x = self.starts[self.paths.len()];
        let (lp, g) = o.lp_grad(x);
        self.paths.push(Path { x, lp, g, h: None, trace: x.to_vec(), fits: Vec::new(), iters: 0 });
        self.did = Did::Started;
    }

    /// One BFGS iteration on `U` with a backtracking line search, then the local Gaussian and
    /// its ELBO. Returns `false` when the path cannot descend any further.
    fn iterate(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let span = self.span;
        let p = self.paths.last_mut().unwrap();
        let size = p.g[0].hypot(p.g[1]);
        if !(size > 1e-6 && size.is_finite() && p.lp.is_finite()) || p.iters >= MAX_ITERS {
            return false;
        }
        p.iters += 1;
        // Descent on U is ascent on log π. The first step has no curvature: move a set distance.
        let mut dir = match p.h {
            Some(h) => [h[0][0] * p.g[0] + h[0][1] * p.g[1], h[1][0] * p.g[0] + h[1][1] * p.g[1]],
            None => p.g.map(|v| 0.06 * span[0].min(span[1]) * v / size),
        };
        let long = (dir[0] / span[0]).hypot(dir[1] / span[1]) / 0.3;
        if long > 1.0 {
            dir = dir.map(|v| v / long);
        }
        let slope = dir[0] * p.g[0] + dir[1] * p.g[1];
        let mut t = 1.0;
        let mut found = None;
        for _ in 0..25 {
            let y = [p.x[0] + t * dir[0], p.x[1] + t * dir[1]];
            let (ly, gy) = o.lp_grad(y);
            if ly.is_finite() && ly >= p.lp + 1e-4 * t * slope && gy.iter().all(|v| v.is_finite()) {
                found = Some((y, ly, gy));
                break;
            }
            t *= 0.5;
        }
        let Some((y, ly, gy)) = found else { return false };
        let s = [y[0] - p.x[0], y[1] - p.x[1]];
        let d = [p.g[0] - gy[0], p.g[1] - gy[1]];
        let gained = ly - p.lp;
        (p.x, p.lp, p.g) = (y, ly, gy);
        p.trace.extend_from_slice(&y);
        let sy = s[0] * d[0] + s[1] * d[1];
        let yy = d[0] * d[0] + d[1] * d[1];
        // Curvature must be positive along the step, or the update would lose definiteness.
        if sy > 1e-10 * yy.sqrt() * s[0].hypot(s[1]) {
            let h = p.h.unwrap_or([[sy / yy, 0.0], [0.0, sy / yy]]);
            p.h = Some(bfgs(h, s, d, sy));
        }
        if let Some(h) = p.h {
            if let Some(l) = mat::chol(h) {
                let mean = [
                    y[0] + h[0][0] * gy[0] + h[0][1] * gy[1],
                    y[1] + h[1][0] * gy[0] + h[1][1] * gy[1],
                ];
                let mut q = Gaussian { mean, l, elbo: 0.0 };
                q.elbo = (0..ELBO_DRAWS)
                    .map(|_| {
                        let z = q.sample(rng);
                        o.lp(z) - q.log_q(z)
                    })
                    .sum::<f64>()
                    / ELBO_DRAWS as f64;
                if q.elbo.is_nan() {
                    q.elbo = f64::NEG_INFINITY;
                }
                let improved = p.fits.iter().all(|f| f.elbo < q.elbo);
                p.fits.push(q);
                self.did = Did::Iterated { improved };
                return gained > 1e-8;
            }
        }
        self.did = Did::Iterated { improved: false };
        gained > 1e-8
    }

    fn freeze(&mut self) {
        self.winners = self.paths.iter().filter_map(best).filter(|g| g.elbo.is_finite()).collect();
        if self.winners.is_empty() {
            self.error = Some("No path produced a usable Gaussian.".into());
        }
        self.did = Did::Froze;
    }

    fn draw(&mut self, o: &Oracle, rng: &mut Rng) {
        let k = (rng.uniform() * self.winners.len() as f64) as usize % self.winners.len();
        let x = self.winners[k].sample(rng);
        let parts: Vec<f64> = self.winners.iter().map(|g| g.log_q(x)).collect();
        let lw = o.lp(x) - (log_sum_exp(&parts) - (parts.len() as f64).ln());
        self.log_w.push(lw);
        self.pareto_k.update(&self.log_w);
        push_log_weighted(&mut self.draws, &mut self.reference, x, lw);
        self.last = Some((x, lw, k));
        self.did = Did::Drew;
    }

    fn stage(&self) -> usize {
        match self.did {
            Did::Froze => 1,
            Did::Drew => 2,
            _ => 0,
        }
    }
}

fn best(p: &Path) -> Option<Gaussian> {
    p.fits.iter().copied().max_by(|a, b| a.elbo.total_cmp(&b.elbo))
}

/// BFGS update of an inverse Hessian for step `s` and gradient change `y`, with `sy = s·y > 0`.
fn bfgs(h: [[f64; 2]; 2], s: [f64; 2], y: [f64; 2], sy: f64) -> [[f64; 2]; 2] {
    let r = 1.0 / sy;
    let a = [[1.0 - r * s[0] * y[0], -r * s[0] * y[1]], [-r * s[1] * y[0], 1.0 - r * s[1] * y[1]]];
    let mut out = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for m in 0..2 {
                    out[i][j] += a[i][k] * h[k][m] * a[j][m];
                }
            }
            out[i][j] += r * s[i] * s[j];
        }
    }
    let off = 0.5 * (out[0][1] + out[1][0]);
    out[0][1] = off;
    out[1][0] = off;
    out
}

impl Sampler for Pathfinder {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.did {
            Did::Froze | Did::Drew => {
                self.draw(o, rng);
                return true;
            }
            Did::Nothing => self.start(o),
            Did::Converged if self.done == self.starts.len() => self.freeze(),
            Did::Converged => self.start(o),
            Did::Started | Did::Iterated { .. } => {
                if !self.iterate(o, rng) {
                    self.done += 1;
                    self.did = Did::Converged;
                }
            }
        }
        false
    }

    fn halted(&self) -> bool {
        self.error.is_some()
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        self.did != Did::Nothing && index == self.stage()
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let now = self.stage();
        ["Descend and score", "Keep the best Gaussians", "Draw and weight"]
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), if i < now { 2 } else { u8::from(i == now) }))
            .collect()
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        let (k, n) = (self.paths.len(), self.starts.len());
        let it = self.paths.last().map_or(0, |p| p.iters);
        match self.did {
            Did::Nothing => Phase::new("Ready", Tone::Idle),
            Did::Started => Phase::new(format!("Path {k}/{n} starts"), Tone::Secondary),
            Did::Iterated { .. } => Phase::new(format!("Path {k}/{n}, iteration {it}"), Tone::Active),
            Did::Converged => Phase::new(format!("Path {k}/{n} finished"), Tone::Good),
            Did::Froze => Phase::new(format!("{} Gaussians kept", self.winners.len()), Tone::Secondary),
            Did::Drew => Phase::new("Drew and weighted one point", Tone::Active),
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "No path produced a usable Gaussian proposal.");
        }
        let k = self.paths.len();
        let path = self.paths.last();
        match self.did {
            Did::Nothing => Narration::new(
                "Ready to launch optimization paths",
                format!("{} quasi-Newton paths will optimize from dispersed starting points.", self.starts.len()),
                "Pathfinder evaluates a local Gaussian along every optimization step and keeps the best-fitting one rather than waiting for full MCMC warmup.",
            ),
            Did::Started => Narration::new(
                format!("Started path {k}"),
                format!("Launched BFGS optimization from {}.", at(path.map_or([0.0; 2], |p| p.x))),
                "Running multiple starts helps the mixture capture separate modes.",
            ),
            Did::Iterated { improved } => {
                let p = path.unwrap();
                let mut said = Narration::new(
                    format!("BFGS step {} on path {k}", p.iters),
                    match p.fits.last() {
                        None => format!("Moved to {}; curvature is not estimated yet.", at(p.x)),
                        Some(_) if improved => format!(
                            "Moved to {} and fitted a Gaussian with a new highest ELBO on this path.", at(p.x)
                        ),
                        Some(_) => format!(
                            "Moved to {}; an earlier Gaussian along this path still holds the best ELBO.", at(p.x)
                        ),
                    },
                    "Gradient changes along the step update the BFGS inverse Hessian, defining a local Gaussian whose quality is measured by Monte Carlo ELBO.",
                )
                .fact("log π", signed(p.lp));
                if let (Some(f), Some(b)) = (p.fits.last(), best(p)) {
                    said = said.fact("Step ELBO", signed(f.elbo)).fact("Best path ELBO", signed(b.elbo));
                }
                said
            }
            Did::Converged => {
                let p = path.unwrap();
                let mut said = Narration::new(
                    format!("Path {k} converged"),
                    format!("Stopped at {} after {} iterations.", at(p.x), p.iters),
                    "The local mode does not always give the best global approximation, so Pathfinder keeps whichever iterate achieved the highest ELBO.",
                );
                if let Some(b) = best(p) {
                    said = said.fact("Best ELBO", signed(b.elbo)).fact("Gaussian center", at(b.mean));
                }
                said
            }
            Did::Froze => Narration::new(
                "Built mixture proposal",
                format!("Combined the {} winning Gaussians with equal mixture weights.", self.winners.len()),
                "With optimization finished, drawing independent proposals from the Gaussian mixture is cheap.",
            ),
            Did::Drew => {
                let (x, lw, j) = self.last.unwrap();
                let mean = log_sum_exp(&self.log_w) - (self.log_w.len() as f64).ln();
                Narration::new(
                    "Sampled and weighted a draw",
                    format!("Component {} proposed {}, weighted by target density over the full mixture density.", j + 1, at(x)),
                    "Weights far above average flag regions where the Gaussian mixture under-covers the posterior.",
                )
                .fact("Weight", format!("{:.2}× mean", (lw - mean).exp()))
                .fact("ESS", format!("{:.0} of {}", kish_ess_log(&self.log_w), self.log_w.len()))
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Paths finished", format!("{} of {}", self.done, self.starts.len())));
        if let Some(b) = self.paths.iter().filter_map(best).map(|g| g.elbo).max_by(f64::total_cmp) {
            out.push(Metric::new("Best ELBO", signed(b)));
        }
        if !self.log_w.is_empty() {
            out.push(Metric::new("Weighted ESS", format!("{:.0}", kish_ess_log(&self.log_w))));
        }
        if let Some(k) = self.pareto_k.get() {
            out.push(Metric::new("Pareto k̂", format!("{k:.2}")));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let drawing = !self.winners.is_empty();
        for (i, p) in self.paths.iter().enumerate() {
            let live = !drawing && i + 1 == self.paths.len();
            s.path(if live { Ink::Primary } else { Ink::Ghost }, &p.trace, if live { 2.0 } else { 1.2 }, if live { 0.95 } else { 0.5 });
            s.dots(if live { Ink::Primary } else { Ink::Ghost }, &p.trace, 2.4, 0.8);
            s.ring(Ink::Ghost, [p.trace[0], p.trace[1]], 4.0, 0.7);
            if live {
                // The ellipses grow and turn as the optimiser learns the curvature.
                let n = p.fits.len();
                for (j, f) in p.fits.iter().enumerate().skip(n.saturating_sub(6)) {
                    let fresh = j + 1 == n;
                    s.ellipse(Ink::Frame, f.mean, f.l, 1.0, if fresh { 0.9 } else { 0.25 }, if fresh { 0 } else { flag::DASHED });
                }
                if let Some(b) = best(p) {
                    s.ellipse(Ink::Accept, b.mean, b.l, 1.0, 0.95, 0);
                    s.label(Ink::Accept, b.mean, format!("best ELBO {}", signed(b.elbo)));
                }
                s.marker(Ink::Primary, p.x, 5.0);
            } else if !drawing {
                if let Some(b) = best(p) {
                    s.ellipse(Ink::Accept, b.mean, b.l, 1.0, 0.6, 0);
                }
            }
        }
        for g in &self.winners {
            s.ellipse(Ink::Accept, g.mean, g.l, 1.0, 0.9, 0);
            s.ellipse(Ink::Accept, g.mean, g.l, 2.0, 0.6, flag::DASHED);
        }
        if let Some((x, _, k)) = self.last {
            let c = self.winners[k].mean;
            s.with_role(flag::LINK, |s| s.dashed(Ink::Primary, &[c[0], c[1], x[0], x[1]], 1.3, 0.8));
            s.marker(Ink::Primary, x, 4.5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn recovers_the_stiff_gaussian() {
        // A Gaussian target has an exact answer: BFGS learns its covariance, so the winner's
        // ELBO approaches log Z and the weights become nearly equal.
        let o = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut rng = Rng::new(2);
        let mut p = Pathfinder::new(&o, [f64::NAN; 2], &mut rng);
        while p.draws.len() < 1000 {
            p.step(&o, &mut rng);
        }
        let log_z = (TAU * 2.4 * 0.1).ln();
        let top = p.winners.iter().map(|g| g.elbo).fold(f64::NEG_INFINITY, f64::max);
        assert!((top - log_z).abs() < 0.3, "ELBO {top}, log Z {log_z}");
        assert!(kish_ess_log(&p.log_w) > 400.0, "ESS {}", kish_ess_log(&p.log_w));
    }
}
