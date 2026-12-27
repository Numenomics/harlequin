//! Teaching version of project 159. The determinant selection is incremental so
//! each step can show where a new reading would add independent information.
//! Coordinates inside the algorithm are fractions of the viewport.

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::psis_is::push_log_weighted;
use crate::scene::{Ink, Scene};
use std::f64::consts::TAU;

const GRID: usize = 12;
const SIDE: usize = 32;
const CELLS: usize = SIDE * SIDE;
const DEFENSIVE: f64 = 0.05;

fn center(i: usize) -> [f64; 2] {
    [i / SIDE, i % SIDE].map(|j| (j as f64 + 0.5) / SIDE as f64)
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

pub struct FermiSea {
    bounds: [f64; 4],
    length: f64,
    budget: usize,
    probes: Vec<([f64; 2], f64)>,
    amplitude: Vec<f64>,
    remaining: Vec<f64>,
    basis: Vec<Vec<f64>>,
    mass: Vec<f64>,
    draws: Draws,
    reference: f64,
}

impl FermiSea {
    pub fn new(o: &Oracle, [length, budget]: [f64; 2]) -> Self {
        Self {
            bounds: o.target.bounds(),
            length: if length.is_finite() {
                length.clamp(0.025, 0.1)
            } else {
                0.063
            },
            budget: if budget.is_finite() {
                budget.round().clamp(16.0, 112.0) as usize
            } else {
                112
            },
            probes: Vec::new(),
            amplitude: Vec::new(),
            remaining: Vec::new(),
            basis: Vec::new(),
            mass: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
        }
    }

    fn world(&self, uv: [f64; 2]) -> [f64; 2] {
        let [a, b, c, d] = self.bounds;
        [a + uv[0] * (b - a), c + uv[1] * (d - c)]
    }

    fn measure(&mut self, o: &Oracle, uv: [f64; 2]) {
        self.probes.push((uv, o.lp(self.world(uv))));
    }

    fn survey_row(&mut self, o: &Oracle) {
        let row = self.probes.len() / GRID;
        for col in 0..GRID {
            self.measure(o, [row, col].map(|j| j as f64 / (GRID - 1) as f64));
        }
        if row + 1 < GRID {
            return;
        }
        // Bilinear log interpolation for the pilot. Only the relative scores matter.
        for i in 0..CELLS {
            let [x, y] = center(i).map(|u| u * (GRID - 1) as f64);
            let j = x.floor() as usize * GRID + y.floor() as usize;
            let col = |k: usize| (1.0 - y.fract()) * self.probes[k].1 + y.fract() * self.probes[k + 1].1;
            self.amplitude
                .push((1.0 - x.fract()) * col(j) + x.fract() * col(j + GRID));
        }
        let peak = self.amplitude.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for a in &mut self.amplitude {
            *a = 0.025
                + if peak.is_finite() {
                    (0.2 * (*a - peak)).exp()
                } else {
                    1.0
                };
            self.remaining.push(*a * *a);
        }
    }

    fn select(&mut self, o: &Oracle) {
        // Pivoted Cholesky on K_ij = a_i a_j exp(-||i-j||² / (2 length²)).
        // A pivot removes its direction from all candidate squared lengths.
        let j = (0..CELLS)
            .reduce(|a, b| if self.remaining[b] > self.remaining[a] { b } else { a })
            .unwrap();
        let norm = self.remaining[j].sqrt();
        let pivot = center(j);
        let mut row = Vec::with_capacity(CELLS);
        for i in 0..CELLS {
            let kernel = (-0.5 * dist2(pivot, center(i)) / self.length.powi(2)).exp();
            let projection: f64 = self.basis.iter().map(|b| b[i] * b[j]).sum();
            let value = (self.amplitude[i] * self.amplitude[j] * kernel - projection) / norm;
            self.remaining[i] = (self.remaining[i] - value * value).max(0.0);
            row.push(value);
        }
        self.remaining[j] = 0.0;
        self.basis.push(row);
        self.measure(o, pivot);
    }

    fn freeze(&mut self) {
        // Nearest-probe reconstruction on equal-area cells. Sampling a cell uses
        // its reconstructed mass, so a cluster of probes gets no extra votes.
        let peak = self.probes.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        self.mass = (0..CELLS)
            .map(|i| {
                let uv = center(i);
                let nearest = self
                    .probes
                    .iter()
                    .min_by(|a, b| dist2(a.0, uv).total_cmp(&dist2(b.0, uv)))
                    .unwrap();
                (nearest.1 - peak).exp()
            })
            .collect();
        let total: f64 = self.mass.iter().sum();
        for m in &mut self.mass {
            *m = if total > 0.0 { *m / total } else { 1.0 / CELLS as f64 };
        }
    }

    fn draw(&mut self, o: &Oracle, rng: &mut Rng) {
        // A broad Gaussian reaches beyond the picture. Use the full mixture
        // density even for a Gaussian draw that lands inside a grid cell.
        let uv = if rng.uniform() < DEFENSIVE {
            [0.5 + 0.5 * rng.normal(), 0.5 + 0.5 * rng.normal()]
        } else {
            let mut r = rng.uniform();
            let i = self
                .mass
                .iter()
                .position(|m| {
                    r -= m;
                    r <= 0.0
                })
                .unwrap_or(CELLS - 1);
            [i / SIDE, i % SIDE].map(|j| (j as f64 + rng.uniform()) / SIDE as f64)
        };
        let mut q = DEFENSIVE * (-2.0 * dist2(uv, [0.5; 2])).exp() / (TAU * 0.25);
        if uv.iter().all(|u| (0.0..1.0).contains(u)) {
            let [i, j] = uv.map(|u| (u * SIDE as f64) as usize);
            q += (1.0 - DEFENSIVE) * self.mass[i * SIDE + j] * CELLS as f64;
        }
        // The viewport Jacobian is constant and cancels in relative weights.
        let x = self.world(uv);
        push_log_weighted(&mut self.draws, &mut self.reference, x, o.lp(x) - q.ln());
    }

    fn stage(&self) -> usize {
        if self.amplitude.is_empty() {
            0
        } else if self.basis.len() < self.budget {
            1
        } else if self.mass.is_empty() {
            2
        } else {
            3
        }
    }
}

impl Sampler for FermiSea {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => self.survey_row(o),
            1 => self.select(o),
            2 => self.freeze(),
            _ => {
                self.draw(o, rng);
                return true;
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage() {
            0 => Phase::new(
                format!("Survey · {} of {} columns", self.probes.len() / GRID, GRID),
                Tone::Active,
            ),
            1 => Phase::new(
                format!("Exclusion · {} of {} probes", self.basis.len(), self.budget),
                Tone::Secondary,
            ),
            2 => Phase::new("Build the frozen proposal", Tone::Active),
            _ => Phase::new("Draw and importance weight", Tone::Good),
        }
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        (index != 0 || !self.probes.is_empty()) && self.stages().get(index).is_some_and(|s| s.1 == 1)
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let now = self.stage();
        ["Survey", "Exclude", "Freeze", "Draw"]
            .iter()
            .enumerate()
            .map(|(i, label)| {
                (
                    label.to_string(),
                    if i < now {
                        2
                    } else if i == now {
                        1
                    } else {
                        0
                    },
                )
            })
            .collect()
    }

    fn narrate(&self) -> Narration {
        let said = match self.stage() {
            0 if self.probes.is_empty() => Narration::new(
                "Ready to survey the viewport",
                format!("Will evaluate the target density on an initial {GRID} × {GRID} pilot grid."),
                "The pilot grid gives a coarse map of where probability mass sits before placing adaptive probes.",
            ),
            0 => Narration::new(
                "Evaluated a pilot column",
                format!("Measured the density at {GRID} grid probes along this column."),
                "A coarse grid misses narrow ridges; the next stage adds probes where remaining uncertainty is highest.",
            ),
            1 => match self.probes.get(GRID * GRID..).and_then(|p| p.last()) {
                None => Narration::new(
                    "Finished the pilot survey",
                    "Interpolated the pilot readings into a priority score for every candidate cell (darker dots score higher).",
                    "Next, pivoted Cholesky selects high-scoring probes while suppressing neighbors so probes spread out.",
                ),
                Some(&(uv, _)) => Narration::new(
                    "Placed an exclusion probe",
                    format!("Picked the highest-scoring remaining cell at {} and suppressed nearby scores within the exclusion length.", at(self.world(uv))),
                    "Like fermions in a Fermi sea, nearby probes exclude one another so each evaluation captures new information.",
                )
                .fact("Adaptive probes", format!("{} of {}", self.basis.len(), self.budget)),
            },
            2 => Narration::new(
                "Completed probe placement",
                format!("Finished evaluating all {} probes across the viewport.", self.probes.len()),
                "The next step converts the probe values into a piecewise-constant tiled proposal.",
            ),
            _ if self.draws.is_empty() => Narration::new(
                "Froze the tiled proposal",
                "Assigned each fine grid cell the density of its nearest probe to build a normalized proposal.",
                "Piecewise-constant tiles are fast to sample, and importance weights correct any local mismatch against the true density.",
            ),
            _ => {
                let d = &self.draws.xyw[self.draws.xyw.len() - 3..];
                Narration::new(
                    "Sampled and weighted a draw",
                    format!("Selected a tile by its mass and drew {} inside it.", at([d[0], d[1]])),
                    "Each draw is weighted by π(x) / q(x). A 5% defensive Gaussian mixture component guarantees coverage even outside the viewport.",
                )
                .fact("Relative weight (max = 1)", format!("{:.3}", d[2]))
            }
        };
        said.fact("Pilot evaluations", self.probes.len().to_string())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot queries", self.probes.len().to_string()));
        if !self.draws.is_empty() {
            out.push(Metric::new(
                "ESS / draws",
                format!("{:.1}%", 100.0 * self.draws.ess() / self.draws.len() as f64),
            ));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let drawing = !self.mass.is_empty();
        let weights = if drawing { &self.mass } else { &self.remaining };
        let mut dots = Vec::with_capacity(3 * weights.len());
        for (i, &weight) in weights.iter().enumerate() {
            dots.extend(self.world(center(i)));
            dots.push(weight);
        }
        s.weighted_dots(Ink::Secondary, &dots, 4.0, if drawing { 0.18 } else { 0.65 });
        if !drawing {
            for (i, &(uv, _)) in self.probes.iter().enumerate() {
                let ink = if i < GRID * GRID { Ink::Frame } else { Ink::Primary };
                s.dots(ink, &self.world(uv), 2.3, 0.8);
            }
            if let Some(&(uv, _)) = self.probes.last() {
                s.marker(Ink::Focus, self.world(uv), 5.0);
            }
        } else if let Some(last) = self.draws.xyw.chunks_exact(3).last() {
            s.marker(Ink::Accept, [last[0], last[1]], 4.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn weighted_draws_recover_the_stronger_trace_and_mass_beyond_the_view() {
        let o = Oracle::new(Target::new(TargetId::CrossingTraces, 1));
        let mut f = FermiSea::new(&o, [f64::NAN; 2]);
        let mut rng = Rng::new(42);
        while f.draws.len() < 32_768 {
            f.step(&o, &mut rng);
        }

        let (mut signal, mut separated, mut tails, mut total) = (0.0, 0.0, 0.0, 0.0);
        for draw in f.draws.xyw.chunks_exact(3) {
            let (x, y, w) = (draw[0], draw[1], draw[2]);
            total += w;
            if x.abs() > 5.0 {
                tails += w;
            }
            // Away from crossings, the sign of logit(v) identifies the branch.
            let u = 1.0 / (1.0 + (-x).exp());
            let wave = 0.28 * (TAU * (u + 0.08)).sin();
            if wave.abs() > 0.1 {
                separated += w;
                if wave * y > 0.0 {
                    signal += w;
                }
            }
        }
        assert!((signal / separated - 0.7).abs() < 0.03);
        // The u marginal is uniform up to negligible truncation of the two ridges.
        let tail_probability = 2.0 / (1.0 + 5.0_f64.exp());
        assert!((tails / total - tail_probability).abs() < 0.008);
    }

    #[test]
    fn exclusion_shrinks_scores_without_reusing_sites() {
        let o = Oracle::new(Target::new(TargetId::CrossingTraces, 1));
        let mut rng = Rng::new(1);
        for length in [0.025, 0.063, 0.1] {
            let before = o.evals();
            let mut f = FermiSea::new(&o, [length, 112.0]);
            while f.stage() == 0 {
                assert!(!f.step(&o, &mut rng));
            }
            while f.stage() == 1 {
                let previous = f.remaining.clone();
                assert!(!f.step(&o, &mut rng));
                assert!(previous.iter().zip(&f.remaining).all(|(a, b)| b <= a && *b >= 0.0));
                let (last, others) = f.probes.split_last().unwrap();
                assert!(others.iter().all(|p| p.0 != last.0));
            }
            assert!(!f.step(&o, &mut rng));
            assert_eq!(o.evals() - before, 256);
            assert!((f.mass.iter().sum::<f64>() - 1.0).abs() < 1e-10);
            assert!(f.draws.is_empty());
            assert!(f.step(&o, &mut rng));
            assert_eq!(o.evals() - before, 257);
        }
    }
}
