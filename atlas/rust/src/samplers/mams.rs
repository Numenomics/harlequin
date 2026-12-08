//! Metropolis-adjusted microcanonical sampler (MAMS), new in the v0.2 engine
//! (`numenomics_algo::mams::run_mams_chain`).
//!
//! The engine has no per-transition entry point, so each micro-step either runs one whole engine
//! chain (warmup and draws) or replays one of its draws. Everything numeric on the sheet is
//! engine output: the draws, the adapted step size and scales, the acceptance rate. The
//! constant-speed path between two draws is not exposed by the engine and is not drawn.

use crate::core::{Draws, DrawKind, Metric, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::mams::{run_mams_chain, MamsChainOutput, MamsConfig};
use std::collections::VecDeque;

const WARMUP: usize = 300;
const DRAWS: usize = 400;
const RECENT: usize = 40;

pub struct Mams {
    config: MamsConfig,
    seed: u64,
    chain: u32,
    start: [f64; 2],
    queue: VecDeque<[f64; 2]>,
    last: Option<MamsChainOutput>,
    path: Vec<f64>,
    moved: u64,
    replayed: u64,
    draws: Draws,
    error: Option<String>,
    label: String,
}

impl Mams {
    /// `params[0]`: target acceptance; `params[1]`: steps per trajectory (0 = the engine's choice).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let config = MamsConfig {
            n_warmup: WARMUP,
            n_draws: DRAWS,
            target_accept: if params[0].is_finite() { params[0].clamp(0.5, 0.95) } else { 0.75 },
            n_leapfrog_steps: if params[1].is_finite() { params[1].round().clamp(0.0, 24.0) as usize } else { 0 },
            ..MamsConfig::default()
        };
        Self {
            config,
            seed: rng.next_u64(),
            chain: 0,
            start: o.target.init_point(),
            queue: VecDeque::new(),
            last: None,
            path: Vec::new(),
            moved: 0,
            replayed: 0,
            draws: Draws::new(DrawKind::Markov),
            error: None,
            label: "Ready".into(),
        }
    }
}

impl Sampler for Mams {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        if self.error.is_some() {
            return false;
        }
        if self.queue.is_empty() {
            let mut e = NmxTarget::new(o).eval();
            match run_mams_chain(&mut e, &self.start, &self.config, self.seed, self.chain) {
                Ok(out) => {
                    self.chain += 1;
                    self.queue.extend(out.draws.chunks(2).map(|c| [c[0], c[1]]));
                    self.label = format!(
                        "Engine ran chain {}: {WARMUP} warmup + {DRAWS} draws, {} steps of ε = {:.3} each",
                        self.chain, out.n_leapfrog, out.step_size
                    );
                    self.last = Some(out);
                    self.path.clear();
                    if self.queue.is_empty() {
                        self.error = Some("the engine returned no draws".into());
                    }
                }
                Err(err) => self.error = Some(err.to_string()),
            }
            return false;
        }
        let th = self.queue.pop_front().expect("queued draw");
        let n = self.path.len();
        if n >= 2 {
            self.replayed += 1;
            if self.path[n - 2] != th[0] || self.path[n - 1] != th[1] {
                self.moved += 1;
            }
        }
        self.path.extend_from_slice(&th);
        if self.path.len() > 2 * RECENT {
            self.path.drain(..2);
        }
        self.start = th;
        self.draws.push(th, 1.0);
        self.label = format!("Chain {}: draw {}/{DRAWS} (replayed)", self.chain, DRAWS - self.queue.len());
        true
    }

    fn phase(&self) -> Phase {
        match &self.error {
            Some(e) => Phase::new(format!("Stopped: {e}"), Tone::Bad),
            None if self.queue.len() == DRAWS => Phase::new(self.label.clone(), Tone::Secondary),
            None => Phase::new(self.label.clone(), if self.draws.is_empty() { Tone::Idle } else { Tone::Active }),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn halted(&self) -> bool {
        self.error.is_some()
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        if let Some(c) = &self.last {
            out.push(Metric::new("Step size ε", format!("{:.3}", c.step_size)));
            out.push(Metric::new("Steps per trajectory", c.n_leapfrog.to_string()));
            out.push(Metric::new("Acceptance (engine)", format!("{:.0}%", 100.0 * c.accept_rate)));
            out.push(Metric::new("Divergences", c.n_divergent.to_string()));
            if let [a, b] = c.scales[..] {
                out.push(Metric::new("Adapted scales", format!("{a:.2}, {b:.2}")));
            }
        }
    }

    fn scene(&self, s: &mut Scene) {
        let n = self.path.len();
        if n < 2 {
            return;
        }
        let at = [self.path[n - 2], self.path[n - 1]];
        if let Some(c) = &self.last {
            if let [a, b] = c.scales[..] {
                // The engine's adapted diagonal scales: the unit ball the dynamics treats as round.
                s.ellipse(Ink::Frame, at, [a, 0.0, b], 1.0, 0.55, flag::DASHED);
            }
        }
        s.path(Ink::Secondary, &self.path, 1.3, 0.6);
        s.dots(Ink::Secondary, &self.path, 1.8, 0.7);
        if n >= 4 {
            s.arrow(Ink::Primary, [self.path[n - 4], self.path[n - 3]], at, 1.8, 0.95);
        }
        s.marker(Ink::Primary, at, 5.0);
    }
}
