//! Cascade v0.4. Fit cascade-next's transport shell to a live NUTS pilot.
//! A ShellPlan contains proposals and random uniforms, never evaluated draws.
//! Apply the independence correction one oracle call at a time, refilling
//! proposal batches from the same frozen pilot cloud so the chain runs continuously.
use super::nuts::Nuts;
use crate::core::{at, chance, mat, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use cascade_next::{shell_plan, ShellFit, ShellPlan};

const DISCARD: usize = 32;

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
