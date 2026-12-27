//! Adapt the MAMS metric once. Each subsequent transition starts at the last endpoint.
use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::mams::{
    run_mams_chain_with_metric, run_mams_warmup, MamsChainOutput, MamsConfig, MamsWarmupState,
};

const WARMUP: usize = 300;

const RECENT: usize = 40;

pub struct Mams {
    config: MamsConfig,
    seed: u64,
    chain: u32,
    start: [f64; 2],
    /// Where the last production move began.
    from: [f64; 2],
    warm: Option<MamsWarmupState>,
    last: Option<MamsChainOutput>,
    path: Vec<f64>,
    draws: Draws,
    error: Option<String>,
    label: String,
}

impl Mams {
    /// `params[0]`: target acceptance; `params[1]`: steps per trajectory (0 = the engine's choice).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let config = MamsConfig {
            n_warmup: WARMUP,
            n_draws: 1,
            target_accept: if params[0].is_finite() {
                params[0].clamp(0.5, 0.95)
            } else {
                0.75
            },
            n_leapfrog_steps: if params[1].is_finite() {
                params[1].round().clamp(0.0, 24.0) as usize
            } else {
                0
            },
            ..MamsConfig::default()
        };
        Self {
            config,
            seed: rng.next_u64(),
            chain: 0,
            start: o.target.init_point(),
            from: o.target.init_point(),
            warm: None,
            last: None,
            path: Vec::new(),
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
        let mut eval = NmxTarget::new(o).eval();
        let Some(warm) = &self.warm else {
            match run_mams_warmup(&mut eval, &self.start, &self.config, self.seed, 0) {
                Ok(w) => {
                    self.start = [w.theta[0], w.theta[1]];
                    self.path = self.start.to_vec();
                    self.config = w.production_config(&self.config);
                    self.label = format!("Metric frozen at ε = {:.3}", w.step_size);
                    self.warm = Some(w);
                }
                Err(e) => self.error = Some(e.to_string()),
            }
            return false;
        };
        self.chain += 1;
        let out = match run_mams_chain_with_metric(
            &mut eval,
            &self.start,
            &warm.metric,
            warm.step_size,
            &self.config,
            self.seed,
            self.chain,
        ) {
            Ok(out) => out,
            Err(e) => {
                self.error = Some(e.to_string());
                return false;
            }
        };
        let th = [out.draws[0], out.draws[1]];
        self.from = self.start;
        self.last = Some(out);
        self.path.extend_from_slice(&th);
        if self.path.len() > 2 * RECENT {
            self.path.drain(..2);
        }
        self.start = th;
        self.draws.push(th, 1.0);
        self.label = format!("Microcanonical move {}", self.chain);
        true
    }

    fn phase(&self) -> Phase {
        match &self.error {
            Some(e) => Phase::new(format!("Stopped: {e}"), Tone::Bad),
            None if self.draws.is_empty() && self.warm.is_some() => Phase::new(self.label.clone(), Tone::Secondary),
            None => Phase::new(
                self.label.clone(),
                if self.draws.is_empty() {
                    Tone::Idle
                } else {
                    Tone::Active
                },
            ),
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "The engine could not continue from this state.");
        }
        let Some(warm) = &self.warm else {
            return Narration::new(
                "Ready for warmup",
                "The first step runs the engine's warmup to tune the step size and diagonal metric.",
                "Adapting per-axis scales before sampling keeps microcanonical trajectories well conditioned.",
            );
        };
        let Some(c) = &self.last else {
            return Narration::new(
                "Warmup complete",
                format!("Froze the step size at ε = {:.3} and locked the diagonal metric.", warm.step_size),
                "Warmup states are discarded so production draws come from a fixed, valid kernel.",
            );
        };
        let to = self.start;
        let moved = self.from != to;
        Narration::new(
            if moved { "Completed a microcanonical move" } else { "Rejected the microcanonical move" },
            if moved {
                format!("The engine integrated {} steps from {} to {} (the plot connects the endpoints).", c.n_leapfrog, at(self.from), at(to))
            } else {
                format!("The engine integrated a {}-step trajectory, rejected it, and stayed at {}.", c.n_leapfrog, at(to))
            },
            "Microcanonical dynamics keep speed constant while the score steers the direction toward higher density, preventing the particle from stalling in flat regions.",
        )
        .fact("Step size ε", format!("{:.3}", c.step_size))
        .fact("Steps", c.n_leapfrog.to_string())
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
            out.push(Metric::new(
                "Acceptance (engine)",
                format!("{:.0}%", 100.0 * c.accept_rate),
            ));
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
