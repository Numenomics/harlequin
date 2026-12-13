//! Cascade v0.4. Fit cascade-next's conditional shell to a live NUTS pilot.
//! A ShellPlan contains proposals and random uniforms, never evaluated draws.
//! Apply the independence correction one oracle call at a time.
use super::nuts::Nuts;
use crate::core::{mat, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use cascade_next::{shell_plan, ShellFit, ShellPlan};

const DISCARD: usize = 32;

pub struct CascadeV04 {
    count: usize,
    budget: u64,
    pilot: Nuts,
    plan: Option<ShellPlan>,
    next: usize,
    current: usize,
    ratio: f64,
    accepted: usize,
    draws: Draws,
    error: Option<String>,
}

impl CascadeV04 {
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let count = if params[0].is_finite() {
            params[0].round().clamp(50., 4000.) as usize
        } else {
            1000
        };
        let budget = if params[1].is_finite() {
            params[1].round().clamp(10., 60.) as u64 * 1000
        } else {
            45000
        };
        Self {
            count,
            budget,
            pilot: Nuts::new(o, [0.15, 5.]),
            plan: None,
            next: 0,
            current: 0,
            ratio: f64::NEG_INFINITY,
            accepted: 0,
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn stage(&self) -> usize {
        if self.plan.is_none() {
            0
        } else if self.next <= DISCARD + 1 {
            1
        } else {
            2
        }
    }
}
impl Sampler for CascadeV04 {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if o.evals() >= self.budget {
            self.error = Some("Evaluation budget reached".into());
            return false;
        }
        let Some(plan) = &self.plan else {
            if self.pilot.draws().len() < self.count {
                // Keep each pilot step small even when a tree reaches its depth limit.
                for _ in 0..16 {
                    if self.pilot.step(o, rng) || o.evals() >= self.budget {
                        break;
                    }
                }
            } else {
                let cloud: Vec<_> = self
                    .pilot
                    .draws()
                    .xyw
                    .chunks_exact(3)
                    .map(|p| p[..2].to_vec())
                    .collect();
                match shell_plan(&cloud, rng.next_u64(), ShellFit::Conditional) {
                    Ok(plan) => self.plan = Some(plan),
                    Err(e) => self.error = Some(format!("Could not fit a shell ({e:?})")),
                }
            }
            return false;
        };
        let i = self.next;
        let x = &plan.proposals[i];
        let ratio = o.lp([x[0], x[1]]) - plan.scores[i];
        if ratio.is_finite() && plan.log_uniforms[i] < ratio - self.ratio {
            self.current = i;
            self.ratio = ratio;
            if i > DISCARD {
                self.accepted += 1;
            }
        }
        self.next += 1;
        if i <= DISCARD {
            return false;
        }
        if !self.ratio.is_finite() {
            self.error = Some("No proposal reached the support.".into());
            return false;
        }
        let p = &plan.proposals[self.current];
        self.draws.push([p[0], p[1]], 1.0);
        true
    }
    fn checkpoint(&mut self, index: usize) -> bool {
        index == self.stage()
            && match index {
                0 => self.pilot.draws().len() >= self.count,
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
                    if i < self.stage() || self.halted() {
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
        self.error.is_some() || self.draws.len() >= self.count
    }
    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        match self.stage() {
            0 => Phase::new(
                format!("Pilot point {} of {}", self.pilot.draws().len(), self.count),
                Tone::Secondary,
            ),
            1 => Phase::new("Checking the frozen proposal", Tone::Secondary),
            _ => Phase::new(format!("{} of {} draws", self.draws.len(), self.count), Tone::Good),
        }
    }
    fn draws(&self) -> &Draws {
        &self.draws
    }
    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new(
            "Geometry",
            if self.plan.is_some() {
                "Conditional shell"
            } else {
                "Pilot tree"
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
        if self.next > 0 {
            let x = &p.proposals[self.current];
            let j = self.next - 1;
            let y = &p.proposals[j];
            s.dashed(Ink::Primary, &[x[0], x[1], y[0], y[1]], 1.4, 0.9);
            s.ring(
                if j == self.current { Ink::Accept } else { Ink::Reject },
                [y[0], y[1]],
                6.,
                1.,
            );
            s.marker(Ink::Primary, [x[0], x[1]], 4.);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn production_scores_each_new_proposal() {
        let mut engine = crate::Engine::new("banana", 1, "cascade_v04", 42, 100., 45.);
        assert!(engine.advance_to_stage(1));
        assert_eq!(engine.sample_count(), 0);
        assert_eq!(engine.step_draws(1), 1);
        let before = engine.evals();
        assert_eq!(engine.step_draws(99), 99);
        assert_eq!(engine.evals(), before + 99.);
        assert!(engine.halted());
    }
}
