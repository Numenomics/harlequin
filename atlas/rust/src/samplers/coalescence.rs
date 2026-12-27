//! Paper 10, CE-HMC, driven by `numenomics_algo::coalescence`.
//!
//! Each pair is one call to the engine's `run_coalescence_traced_replicate`: the engine
//! runs the lead-in X_0 → X_L, then the coupled kernel on (X_t, Y_{t−L}) (synchronous HMC
//! or two-scale reflection-maximal MALA, shared uniforms) until the chains are exactly
//! equal and the averaging window [k, m] is complete, or until its step cap. It returns
//! the stored paths, the meeting time and the streaming Glynn–Rhee estimate of E[x₁];
//! E[x₂] comes from the engine's `glynn_rhee_from_stored_path` on the same paths.
//!
//! The averaging window and the full meeting trace appear together.

use crate::core::{DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::coalescence::{
    glynn_rhee_from_stored_path, run_coalescence_traced_replicate, CoalescenceConfig, CoupledReplicateTrace,
};
use numenomics_core::oracle::CapabilitySet;
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};

const TAIL: usize = 24;

fn device() -> ExecutionDevice {
    if cfg!(target_arch = "wasm32") {
        ExecutionDevice::wasm()
    } else {
        ExecutionDevice::cpu()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// No pair yet, or the last one has been shown in full.
    NeedPair,
    /// Pair shown in full; next micro-step computes a new one.
    Done,
    /// The engine refused the configuration or the target.
    Failed,
}

pub struct Coalescence {
    cfg: CoalescenceConfig,
    seed: u64,
    replicate: u32,
    stage: Stage,
    trace: Option<CoupledReplicateTrace>,
    t: usize,
    tail_x: Vec<f64>,
    tail_y: Vec<f64>,
    error: String,
    draws: Draws,
    pairs: u64,
    censored: u64,
    sum_h: [f64; 2],
    sum_h2: [f64; 2],
    sum_meet: u64,
}

impl Coalescence {
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let lag = if params[0].is_finite() {
            (params[0] as usize).clamp(1, 12)
        } else {
            4
        };
        let hmc_prob = if params[1].is_finite() {
            params[1].clamp(0.0, 1.0)
        } else {
            0.5
        };
        // Start pairs on the scale of the viewport (the engine draws N(0, s² I)).
        let b = o.target.bounds();
        let span = (b[1] - b[0]).min(b[3] - b[2]);
        let cfg = CoalescenceConfig {
            observable_id: "x1".to_owned(),
            lag,
            hmc_prob,
            init_scale: (span / 6.0).clamp(0.5, 2.0),
            ..CoalescenceConfig::default()
        };
        Self {
            cfg,
            seed: rng.next_u64(),
            replicate: 0,
            stage: Stage::NeedPair,
            trace: None,
            t: 0,
            tail_x: Vec::new(),
            tail_y: Vec::new(),
            error: String::new(),
            draws: Draws::new(DrawKind::Markov),
            pairs: 0,
            censored: 0,
            sum_h: [0.0; 2],
            sum_h2: [0.0; 2],
            sum_meet: 0,
        }
    }

    fn plan(&self) -> InferencePlan {
        InferencePlan {
            method_name: "Coalescence-HMC".to_owned(),
            output_request: OutputRequest::UnbiasedExpectation,
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: false,
            n_chains: 1,
            n_warmup: 0,
            n_draws: 1,
            seed: self.seed,
        }
    }

    /// Ask the engine for the next coupled replicate.
    fn next_pair(&mut self, o: &Oracle) {
        let target = NmxTarget::new(o);
        let plan = self.plan();
        let trace = plan
            .prepare(&target, &device())
            .map_err(|e| format!("{e:?}"))
            .and_then(|run| {
                run_coalescence_traced_replicate(&run, &self.cfg, self.replicate, |x| x[0])
                    .map_err(|e| format!("{e:?}"))
            });
        self.replicate += 1;
        match trace {
            Ok(tr) => {
                self.t = 0;
                self.tail_x = tr.x_path[0].clone();
                self.tail_y = tr.y_path[0].clone();
                self.trace = Some(tr);
            }
            Err(e) => {
                self.error = e;
                self.stage = Stage::Failed;
            }
        }
    }

    fn y_at(tr: &CoupledReplicateTrace, t: usize, lag: usize) -> &[f64] {
        &tr.y_path[t.saturating_sub(lag).min(tr.y_path.len() - 1)]
    }

    fn met_by(&self, t: usize) -> bool {
        self.trace
            .as_ref()
            .and_then(|tr| tr.meeting_time)
            .is_some_and(|tau| t as u64 >= tau)
    }

    /// Fold the finished pair into the running unbiased estimate.
    fn finish_pair(&mut self) {
        let tr = self.trace.as_ref().unwrap();
        match tr.meeting_time {
            Some(tau) => {
                let (k, m, lag) = (self.cfg.window_start, self.cfg.window_end, self.cfg.lag);
                let h1 = tr.streaming_estimate;
                let h2 = glynn_rhee_from_stored_path(&tr.x_path, &tr.y_path, tau as usize, lag, k, m, |x| x[1]);
                let h = [h1, h2];
                self.pairs += 1;
                self.sum_meet += tau;
                for d in 0..2 {
                    self.sum_h[d] += h[d];
                    self.sum_h2[d] += h[d] * h[d];
                }
            }
            None => self.censored += 1,
        }
        self.stage = Stage::Done;
    }

    pub fn unbiased_mean(&self) -> Option<[f64; 2]> {
        (self.pairs > 0).then(|| [self.sum_h[0] / self.pairs as f64, self.sum_h[1] / self.pairs as f64])
    }
}

impl Sampler for Coalescence {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        self.next_pair(o);
        if self.stage == Stage::Failed {
            return false;
        }
        let tr = self.trace.as_ref().unwrap();
        self.t = tr.x_path.len() - 1;
        for x in tr
            .x_path
            .iter()
            .take(self.cfg.window_end + 1)
            .skip(self.cfg.window_start)
        {
            self.draws.push([x[0], x[1]], 1.0);
        }
        self.tail_x = tr
            .x_path
            .iter()
            .skip(tr.x_path.len().saturating_sub(TAIL))
            .flatten()
            .copied()
            .collect();
        self.tail_y = tr
            .y_path
            .iter()
            .skip(tr.y_path.len().saturating_sub(TAIL))
            .flatten()
            .copied()
            .collect();
        self.finish_pair();
        true
    }

    fn halted(&self) -> bool {
        matches!(self.stage, Stage::Failed)
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Failed => Phase::new(format!("Engine refused: {}", self.error), Tone::Bad),
            Stage::NeedPair => Phase::new("Ready", Tone::Idle),
            Stage::Done => match self.trace.as_ref().and_then(|t| t.meeting_time) {
                Some(tau) => Phase::new(format!("Pair done, met at t = {tau}"), Tone::Good),
                None => Phase::new(format!("Pair censored at {} steps", self.cfg.max_steps), Tone::Bad),
            },
        }
    }

    fn narrate(&self) -> Narration {
        match (self.stage, self.trace.as_ref()) {
            (Stage::Failed, _) => Narration::new("Run stopped", self.error.clone(), "The engine refused this configuration."),
            (Stage::NeedPair, _) | (_, None) => Narration::new(
                "Ready to run a coupled pair",
                format!("Two chains will start independently, with the second trailing by a lag of {} steps.", self.cfg.lag),
                "Coupling their randomness pulls the chains onto the exact same trajectory so finite-run bias cancels out.",
            ),
            (Stage::Done, Some(tr)) => match tr.meeting_time {
                Some(tau) => Narration::new(
                    "Coupled chains coalesced",
                    format!("At step {tau}, both chains landed on the exact same point and stayed locked together afterward."),
                    "Summing the differences before meeting yields a Glynn–Rhee correction that removes burn-in bias from expectation estimates.",
                )
                .fact("Meeting time τ", tau.to_string())
                .fact("Completed pairs", self.pairs.to_string()),
                None => Narration::new(
                    "Coupled pair timed out",
                    format!("The two chains had not met by the {}-step limit, so this pair was censored.", self.cfg.max_steps),
                    "Excluding censored pairs breaks strict unbiasedness, signaling that coupling is slow on this target.",
                )
                .fact("Censored pairs", self.censored.to_string()),
            },
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pairs finished", format!("{}", self.pairs)));
        if let Some(m) = self.unbiased_mean() {
            let n = self.pairs as f64;
            out.push(Metric::new(
                "Mean meeting time",
                format!("{:.1}", self.sum_meet as f64 / n),
            ));
            let se = |d: usize| ((self.sum_h2[d] / n - m[d] * m[d]).max(0.0) / n).sqrt();
            let (label1, label2) = if self.censored > 0 {
                ("Met-pair E[x₁]", "Met-pair E[x₂]")
            } else {
                ("Unbiased E[x₁]", "Unbiased E[x₂]")
            };
            out.push(Metric::new(label1, format!("{:.2} ± {:.2}", m[0], se(0))));
            out.push(Metric::new(label2, format!("{:.2} ± {:.2}", m[1], se(1))));
        }
        if self.censored > 0 {
            out.push(Metric::new("Censored pairs", format!("{}", self.censored)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let Some(tr) = self.trace.as_ref() else { return };
        let t = self.t;
        let x = &tr.x_path[t];
        let y = Self::y_at(tr, t, self.cfg.lag);
        let met = self.met_by(t);
        s.with_role(flag::LINK, |s| s.path(Ink::Primary, &self.tail_x, 1.4, 0.55));
        {
            s.with_role(flag::LINK, |s| s.path(Ink::Secondary, &self.tail_y, 1.4, 0.55));
        }
        if t > 0 && self.stage == Stage::Done {
            let px = &tr.x_path[t - 1];
            s.with_role(flag::LINK, |s| s.arrow(Ink::Primary, [px[0], px[1]], [x[0], x[1]], 1.6, 0.9));
            if t > self.cfg.lag && !met {
                let py = &tr.y_path[t - 1 - self.cfg.lag];
                s.with_role(flag::LINK, |s| s.arrow(Ink::Secondary, [py[0], py[1]], [y[0], y[1]], 1.6, 0.9));
            }
        }
        if !met {
            s.with_role(flag::LINK, |s| s.dashed(Ink::Field, &[x[0], x[1], y[0], y[1]], 1.0, 0.5));
        }
        if let Some(m) = self.unbiased_mean() {
            s.ring(Ink::Accept, m, 7.0, 0.9);
            s.label(
                Ink::Accept,
                m,
                if self.censored > 0 {
                    "met-pair mean (censored)"
                } else {
                    "unbiased mean"
                },
            );
        }
        if met {
            let tau = tr.meeting_time.unwrap() as usize;
            let meet = &tr.x_path[tau];
            s.ring(Ink::Accept, [meet[0], meet[1]], 12.0, 1.0);
            s.marker(Ink::Accept, [x[0], x[1]], 5.5);
        } else {
            s.marker(Ink::Secondary, [y[0], y[1]], 4.5);
            s.marker(Ink::Primary, [x[0], x[1]], 5.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn engine_pairs_meet_and_estimate_is_unbiased_on_donut() {
        // The donut is symmetric about the origin, so E[x] = 0.
        let o = Oracle::new(Target::new(TargetId::Donut, 1));
        let mut rng = Rng::new(2025);
        let mut s = Coalescence::new(&o, [4.0, 0.5], &mut rng);
        let mut guard = 0;
        while s.pairs < 300 && guard < 1_000_000 {
            s.step(&o, &mut rng);
            if s.stage == Stage::Done && s.met_by(s.t) {
                let tr = s.trace.as_ref().unwrap();
                assert_eq!(tr.x_path[s.t], *Coalescence::y_at(tr, s.t, s.cfg.lag));
            }
            guard += 1;
        }
        assert!(s.stage != Stage::Failed, "{}", s.error);
        assert!(s.pairs >= 100, "only {} pairs met", s.pairs);
        // Unbiased but heavy-tailed: judge against the replicate standard error.
        let m = s.unbiased_mean().unwrap();
        let n = s.pairs as f64;
        for d in 0..2 {
            let se = ((s.sum_h2[d] / n - m[d] * m[d]).max(0.0) / n).sqrt();
            assert!(
                m[d].abs() < 4.0 * se + 0.05,
                "coord {d}: {} ± {se} over {} pairs",
                m[d],
                s.pairs
            );
        }
    }
}
