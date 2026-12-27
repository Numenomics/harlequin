//! Stein variational gradient descent (Liu & Wang 2016), after harlequin project 02
//! (`projects/02_highd_svgd`). The project uses matrix-valued and sliced kernels for high
//! dimension. In 2D the original RBF kernel with the median bandwidth is enough.
//!
//! All particles move together along `φ(x) = mean_j [k(x_j, x) ∇log π(x_j) + ∇_{x_j} k(x_j, x)]`.
//! The first term pulls them downhill in energy. The second pushes neighbours apart. One
//! micro-step is one update of the cloud. After a fixed number of updates the cloud is published
//! and a fresh one starts.
//!
//! This is an optimiser, not a Markov chain. A finite cloud is biased, usually too narrow, and
//! publishing more clouds does not remove that bias.

use crate::core::{at, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{Ink, Scene};

pub struct Svgd {
    n: usize,
    iters: usize,
    /// View size per axis over ten. The cloud lives in these units so one step size suits all.
    unit: [f64; 2],
    centre: [f64; 2],
    x: Vec<[f64; 2]>,
    before: Vec<[f64; 2]>,
    /// AdaGrad accumulator.
    acc: Vec<[f64; 2]>,
    /// Pull and push on particle 0, in the units above.
    pull: [f64; 2],
    push: [f64; 2],
    bandwidth: f64,
    moved: f64,
    k: usize,
    clouds: usize,
    published: bool,
    draws: Draws,
}

impl Svgd {
    /// `params[0]`: particles; `params[1]`: updates per cloud.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let b = o.target.bounds();
        Self {
            n: if params[0].is_finite() {
                params[0].round().clamp(5.0, 200.0) as usize
            } else {
                80
            },
            iters: if params[1].is_finite() {
                params[1].round().clamp(10.0, 600.0) as usize
            } else {
                200
            },
            unit: [0.1 * (b[1] - b[0]), 0.1 * (b[3] - b[2])],
            centre: [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])],
            x: Vec::new(),
            before: Vec::new(),
            acc: Vec::new(),
            pull: [0.0; 2],
            push: [0.0; 2],
            bandwidth: 1.0,
            moved: 0.0,
            k: 0,
            clouds: 0,
            published: false,
            draws: Draws::new(DrawKind::Weighted),
        }
    }

    fn update(&mut self, o: &Oracle) {
        let n = self.n;
        let u = self.unit;
        let z: Vec<[f64; 2]> = self.x.iter().map(|x| [x[0] / u[0], x[1] / u[1]]).collect();
        let score: Vec<[f64; 2]> = self
            .x
            .iter()
            .map(|&x| {
                let g = o.grad(x);
                // Cap the pull so a particle high on a steep wall cannot overflow the step.
                let g = [g[0] * u[0], g[1] * u[1]].map(|v| if v.is_finite() { v } else { 0.0 });
                let c = (100.0 / g[0].hypot(g[1]).max(1e-300)).min(1.0);
                [c * g[0], c * g[1]]
            })
            .collect();
        let mut d2: Vec<f64> = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| (z[i][0] - z[j][0]).powi(2) + (z[i][1] - z[j][1]).powi(2))
            .collect();
        let mid = d2.len() / 2;
        let median = *d2.select_nth_unstable_by(mid, f64::total_cmp).1;
        // k(a, b) = exp(−|a − b|² / h) with h = median² / log n.
        let h = (median / (n as f64).ln()).max(1e-6);
        self.bandwidth = h.sqrt();
        self.before = self.x.clone();
        self.moved = 0.0;
        for i in 0..n {
            let (mut pull, mut push) = ([0.0; 2], [0.0; 2]);
            for j in 0..n {
                let d = [z[i][0] - z[j][0], z[i][1] - z[j][1]];
                let k = (-(d[0] * d[0] + d[1] * d[1]) / h).exp();
                for a in 0..2 {
                    pull[a] += k * score[j][a] / n as f64;
                    push[a] += k * 2.0 * d[a] / h / n as f64;
                }
            }
            if i == 0 {
                (self.pull, self.push) = (pull, push);
            }
            for a in 0..2 {
                let phi = pull[a] + push[a];
                self.acc[i][a] = if self.k == 0 {
                    phi * phi
                } else {
                    0.9 * self.acc[i][a] + 0.1 * phi * phi
                };
                // Steps shrink over the run so the cloud settles instead of rattling.
                let eta = 0.2 / (1.0 + 4.0 * self.k as f64 / self.iters as f64);
                let step = eta * phi / (self.acc[i][a].sqrt() + 1e-3);
                self.x[i][a] += u[a] * step;
                self.moved += step.abs() / n as f64;
            }
        }
        self.k += 1;
    }
}

impl Sampler for Svgd {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.x.is_empty() || self.published {
            // Start in one clump off to the side, so the spreading is visible.
            let side = [rng.normal(), rng.normal()];
            let c = [0, 1].map(|a| self.centre[a] + 1.5 * self.unit[a] * side[a]);
            self.x = (0..self.n)
                .map(|_| [0, 1].map(|a| c[a] + 1.2 * self.unit[a] * rng.normal()))
                .collect();
            self.before.clear();
            self.acc = vec![[0.0; 2]; self.n];
            self.k = 0;
            self.published = false;
            return false;
        }
        if self.k < self.iters {
            self.update(o);
            return false;
        }
        for &x in &self.x {
            self.draws.push(x, 1.0);
        }
        self.clouds += 1;
        self.published = true;
        true
    }

    fn phase(&self) -> Phase {
        if self.x.is_empty() {
            Phase::new("Ready", Tone::Idle)
        } else if self.published {
            Phase::new(format!("Cloud {} published", self.clouds), Tone::Good)
        } else if self.k == 0 {
            Phase::new("Initialized particle cluster", Tone::Secondary)
        } else {
            Phase::new(format!("Update {}/{}", self.k, self.iters), Tone::Active)
        }
    }

    fn narrate(&self) -> Narration {
        if self.x.is_empty() {
            return Narration::new(
                "Ready to initialize particles",
                format!("The first step places a cluster of {} particles off to one side of the posterior.", self.n),
                "SVGD updates all particles deterministically together; there is no randomness after initialization.",
            );
        }
        if self.published {
            return Narration::new(
                "Published the particle set",
                format!("After {} deterministic updates, the particles approximate the posterior.", self.iters),
                "With a finite particle count, SVGD is an approximation that tends to underestimate tail spread, with no Metropolis correction.",
            )
            .fact("Clouds published", self.clouds.to_string());
        }
        if self.k == 0 {
            return Narration::new(
                "Placed initial particles",
                format!("Initialized {} particles clustered near {}.", self.n, at(self.x[0])),
                "To cover the posterior instead of collapsing onto a single mode like gradient descent, the particles need both gradient attraction and mutual repulsion.",
            );
        }
        let size = |v: [f64; 2]| v[0].hypot(v[1]);
        let (pull, push) = (size(self.pull), size(self.push));
        Narration::new(
            format!("Updated all particles (step {} of {})", self.k, self.iters),
            if pull > push {
                "On the highlighted particle, the kernel-smoothed gradient pull is stronger than repulsion from its neighbors."
            } else {
                "On the highlighted particle, repulsion from neighboring particles is stronger than the gradient pull."
            },
            "The attractive term pulls particles toward high density while the repulsive kernel gradient keeps them spread apart; the cloud settles when both forces balance.",
        )
        .fact("Pull magnitude", format!("{pull:.2}"))
        .fact("Push magnitude", format!("{push:.2}"))
        .fact("Pull-push cosine", signed(
            (self.pull[0] * self.push[0] + self.pull[1] * self.push[1]) / (pull * push).max(1e-300),
        ))
        .fact("Mean step", format!("{:.3} (viewport units)", self.moved))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Particles", self.n.to_string()));
        out.push(Metric::new("Kernel width", format!("{:.2}", self.bandwidth)));
        out.push(Metric::new("Clouds published", self.clouds.to_string()));
        out.push(Metric::new("Guarantee", "approximate"));
    }

    fn scene(&self, s: &mut Scene) {
        if self.x.is_empty() {
            return;
        }
        let hops: Vec<f64> = self
            .before
            .iter()
            .zip(&self.x)
            .flat_map(|(a, b)| [a[0], a[1], b[0], b[1]])
            .collect();
        s.segments(Ink::Ghost, &hops, 1.0, 0.6);
        s.dots(if self.published { Ink::Accept } else { Ink::Primary }, self.x.as_flattened(), 3.0, 0.9);
        if self.k == 0 || self.published {
            return;
        }
        let x = self.x[0];
        // Both arrows share one scale, so their lengths can be compared.
        let largest = self.pull[0].hypot(self.pull[1]).max(self.push[0].hypot(self.push[1])).max(1e-12);
        let tip = |v: [f64; 2]| [0, 1].map(|a| x[a] + 1.2 * self.unit[a] * v[a] / largest);
        s.arrow(Ink::Secondary, x, tip(self.pull), 2.0, 1.0);
        s.arrow(Ink::Focus, x, tip(self.push), 2.0, 1.0);
        s.label(Ink::Secondary, tip(self.pull), "pull");
        s.label(Ink::Focus, tip(self.push), "push");
        s.marker(Ink::Primary, x, 5.0);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn particles_spread_instead_of_collapsing() {
        let mut e = crate::Engine::new("stiff_gaussian", 1, "svgd", 2, f64::NAN, f64::NAN);
        assert_eq!(e.step_draws(3), 3);
        let xyw = e.samples(10_000);
        let along: Vec<f64> = xyw.chunks_exact(3).map(|p| 0.866 * p[0] + 0.5 * p[1]).collect();
        let m = along.iter().sum::<f64>() / along.len() as f64;
        let sd = (along.iter().map(|v| (v - m).powi(2)).sum::<f64>() / along.len() as f64).sqrt();
        assert!((1.0..3.2).contains(&sd), "long-axis sd {sd}, exact 2.4");
    }
}
