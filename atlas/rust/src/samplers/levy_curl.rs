//! Paper 04: Lévy-curl transport, run on the numenomics engine.
//!
//! Engine work: `fit_levy_curl_plan` runs a short pilot (gradient probes from the origin) and
//! freezes a transport plan: a Gaussian base, a quadratic annealing schedule, step sizes and a
//! skew-symmetric curl matrix J. `run_levy_curl_with_plan` then moves antithetic particle
//! pairs from the base to the target: at each temperature a Metropolis-adjusted proposal
//! whose drift is (½h²I + hJ)∇log π_β, with h scaled by an (α/2)-stable subordinator draw, and
//! annealed-importance weights. The engine is batch-only, so the atlas runs it in chunks of
//! 16 particles (one seed each) and replays the output one particle at a time.
//!
//! Atlas work: the curl field picture (J∇log π on a grid, from the engine's frozen J), the
//! start points of each pair (recomputed from the engine's own random stream, see
//! `pair_starts`), pooling of weights across chunks, and the replay.
//!
//! The paper is a negative result: in its 10D factorial study neither the stable jumps nor
//! the curl drift beat the plain annealed bridge. The picture makes both mechanisms easy to
//! see; it does not make them better.

use crate::core::{DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::samplers::psis_is::{engine_seed, kish_ess_log, pareto_k, push_log_weighted, weighted_particles};
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::levy_curl::{
    fit_levy_curl_plan, run_levy_curl_with_plan, summarize_levy_curl_evidence, FittedTransportPlan, LevyCurlConfig,
};
use numenomics_core::oracle::CapabilitySet;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::rng::{PhaseDomain, Substream};
use std::collections::VecDeque;

/// Particles per engine call (8 antithetic pairs).
const CHUNK: usize = 16;
const FIELD_GRID: usize = 9;
/// How many replayed pairs keep their start-to-end trail on screen.
const TRAILS: usize = 24;

fn plan_for(n: usize, seed: u64) -> InferencePlan {
    InferencePlan {
        method_name: "Levy-Curl".to_owned(),
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        ..InferencePlan::weighted_importance(n, seed)
    }
}

/// Base draws `mu ± sigma z0` of each antithetic pair, recomputed from the engine's random
/// stream (`Production` substream `pair`, first `dim` normals). This mirrors the engine's
/// draw order; if the engine changes that order these starts become wrong, which the module
/// test `pair_starts_match_the_engine` catches.
fn pair_starts(plan: &FittedTransportPlan, seed: u64, pair: usize) -> [[f64; 2]; 2] {
    let mut r = Substream::new(seed, PhaseDomain::Production, 0, pair as u64);
    let z = [r.normal_f64(), r.normal_f64()];
    let (m, s) = (&plan.base_mean, &plan.base_scale);
    [[m[0] + s[0] * z[0], m[1] + s[1] * z[1]], [m[0] - s[0] * z[0], m[1] - s[1] * z[1]]]
}

#[derive(Clone, Copy)]
struct Replay {
    start: [f64; 2],
    end: [f64; 2],
    log_w: f64,
}

pub struct LevyCurl {
    config: LevyCurlConfig,
    plan: Option<FittedTransportPlan>,
    queue: VecDeque<Replay>,
    trails: VecDeque<Replay>,
    log_w: Vec<f64>,
    draws: Draws,
    reference: f64,
    field: Vec<f64>,
    accept: Vec<f64>,
    engine_error: Option<String>,
}

impl LevyCurl {
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let b = o.target.bounds();
        let extent = 0.5 * ((b[1] - b[0]) + (b[3] - b[2]));
        Self {
            config: LevyCurlConfig {
                alpha: if params[0].is_finite() { params[0].clamp(1.1, 2.0) } else { 1.6 },
                curl_strength: if params[1].is_finite() { params[1].clamp(0.0, 3.0) } else { 0.8 },
                // The engine's defaults assume a unit-scale target; atlas viewports vary.
                base_scale: 0.2 * extent,
                step_size: (0.04 * extent).clamp(0.02, 1.0),
                n_steps: 16,
                pilot_budget: 48,
            },
            plan: None,
            queue: VecDeque::new(),
            trails: VecDeque::new(),
            log_w: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
            field: Vec::new(),
            accept: Vec::new(),
            engine_error: None,
        }
    }

    fn fit(&mut self, o: &Oracle, rng: &mut Rng) {
        let target = NmxTarget::new(o);
        let fitted = plan_for(CHUNK, engine_seed(rng))
            .prepare(&target, &ExecutionDevice::cpu())
            .map_err(|e| e.to_string())
            .and_then(|run| fit_levy_curl_plan(&run, &self.config).map_err(|e| e.to_string()));
        match fitted {
            Ok(p) => {
                self.update_field(o, &p);
                self.plan = Some(p);
            }
            Err(e) => self.engine_error = Some(e),
        }
    }

    /// The rotational part of the drift, J∇log π, on a grid (unmetered; illustration only).
    fn update_field(&mut self, o: &Oracle, plan: &FittedTransportPlan) {
        self.field.clear();
        let j01 = plan.curl_matrix[1];
        if j01 == 0.0 {
            return;
        }
        let b = o.target.bounds();
        let cell = ((b[1] - b[0]) / FIELD_GRID as f64).min((b[3] - b[2]) / FIELD_GRID as f64);
        for i in 0..FIELD_GRID {
            for k in 0..FIELD_GRID {
                let x = [
                    b[0] + (i as f64 + 0.5) * (b[1] - b[0]) / FIELD_GRID as f64,
                    b[2] + (k as f64 + 0.5) * (b[3] - b[2]) / FIELD_GRID as f64,
                ];
                let g = o.target.grad_log_prob(x);
                let v = [j01 * g[1], -j01 * g[0]];
                let n = (v[0] * v[0] + v[1] * v[1]).sqrt();
                if !(n.is_finite() && n > 0.0) {
                    continue;
                }
                let len = 0.4 * cell * (n / (1.0 + n));
                self.field.extend_from_slice(&[x[0], x[1], x[0] + len * v[0] / n, x[1] + len * v[1] / n]);
            }
        }
    }

    fn run_chunk(&mut self, o: &Oracle, rng: &mut Rng) {
        let Some(plan) = self.plan.clone() else {
            self.queue.push_back(Replay { start: o.target.init_point(), end: o.target.init_point(), log_w: f64::NEG_INFINITY });
            return;
        };
        let seed = engine_seed(rng);
        let target = NmxTarget::new(o);
        let res = plan_for(CHUNK, seed)
            .prepare(&target, &ExecutionDevice::cpu())
            .map_err(|e| e.to_string())
            .and_then(|run| run_levy_curl_with_plan(run, &plan).map_err(|e| e.to_string()));
        match res {
            Ok(res) => {
                if let Some(rate) = res
                    .provenance()
                    .notes
                    .iter()
                    .find_map(|n| n.strip_prefix("mh_accept_rate=")?.parse::<f64>().ok())
                {
                    self.accept.push(rate);
                }
                if let Some((xy, lw)) = weighted_particles(&res) {
                    for (i, (x, &w)) in xy.chunks_exact(2).zip(lw).enumerate() {
                        let start = pair_starts(&plan, seed, i / 2)[i % 2];
                        self.queue.push_back(Replay { start, end: [x[0], x[1]], log_w: w });
                    }
                }
            }
            Err(e) => self.engine_error = Some(e),
        }
        if self.queue.is_empty() {
            self.queue.push_back(Replay { start: o.target.init_point(), end: o.target.init_point(), log_w: f64::NEG_INFINITY });
        }
    }
}

impl Sampler for LevyCurl {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.plan.is_none() && self.engine_error.is_none() {
            self.fit(o, rng);
            return false;
        }
        if self.queue.is_empty() {
            self.run_chunk(o, rng);
        }
        let r = self.queue.pop_front().expect("chunk is non-empty");
        self.log_w.push(r.log_w);
        push_log_weighted(&mut self.draws, &mut self.reference, r.end, r.log_w);
        self.trails.push_back(r);
        while self.trails.len() > TRAILS {
            self.trails.pop_front();
        }
        true
    }

    fn phase(&self) -> Phase {
        match &self.plan {
            None => Phase::new("Engine pilot: fitting the transport plan", Tone::Secondary),
            Some(p) => Phase::new(
                format!(
                    "{} bridge steps, α = {:.2}{}",
                    p.step_sizes.len(),
                    p.alpha,
                    if self.queue.len() % 2 == 1 { ", antithetic partner next" } else { "" }
                ),
                Tone::Active,
            ),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        if let Some(p) = &self.plan {
            out.push(Metric::new("Curl J₁₂", format!("{:.2}", p.curl_matrix[1])));
        }
        if !self.accept.is_empty() {
            let a = self.accept.iter().sum::<f64>() / self.accept.len() as f64;
            out.push(Metric::new("MH accept", format!("{:.0}%", 100.0 * a)));
        }
        out.push(Metric::new("Particle ESS", format!("{:.0}", kish_ess_log(&self.log_w))));
        if let Some(ev) = summarize_levy_curl_evidence(&self.log_w) {
            out.push(Metric::new("log Ẑ", format!("{:.2}", ev.log_z_hat_biased)));
        }
        if let Some(k) = pareto_k(&self.log_w) {
            out.push(Metric::new("Pareto k̂", format!("{:.2}", k)));
        }
        if let Some(e) = &self.engine_error {
            out.push(Metric::new("Engine", e.clone()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        s.segments(Ink::Field, &self.field, 1.0, 0.55);
        if let Some(p) = &self.plan {
            let l = [p.base_scale[0], 0.0, p.base_scale[1]];
            let c = [p.base_mean[0], p.base_mean[1]];
            s.ellipse(Ink::Frame, c, l, 1.0, 0.6, 0);
            s.ellipse(Ink::Frame, c, l, 2.0, 0.35, flag::DASHED);
            s.marker(Ink::Frame, c, 4.0);
            s.label(Ink::Frame, [c[0] + 2.0 * l[0], c[1]], "base, β = 0");
        }
        let n = self.trails.len();
        let mut old = Vec::new();
        for (i, r) in self.trails.iter().enumerate() {
            if i + 2 >= n {
                continue;
            }
            old.extend_from_slice(&[r.start[0], r.start[1], r.end[0], r.end[1]]);
        }
        s.segments(Ink::Ghost, &old, 1.0, 0.45);
        // The newest particle and, if replayed, its antithetic partner.
        for r in self.trails.iter().skip(n.saturating_sub(2)) {
            s.ring(Ink::Secondary, r.start, 4.0, 0.9);
            s.arrow(Ink::Focus, r.start, r.end, 1.6, 0.9);
            s.marker(if r.log_w.is_finite() { Ink::Accept } else { Ink::Reject }, r.end, 4.5);
        }
        if let (Some(p), Some(r)) = (&self.plan, self.trails.back()) {
            let c = [p.base_mean[0], p.base_mean[1]];
            s.dashed(Ink::Secondary, &[r.start[0], r.start[1], 2.0 * c[0] - r.start[0], 2.0 * c[1] - r.start[1]], 1.0, 0.5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    /// With tiny steps and no curl, particles hardly move, so each engine output must sit
    /// next to the start point the atlas recomputes from the engine's stream.
    #[test]
    fn pair_starts_match_the_engine() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let target = NmxTarget::new(&o);
        let cfg = LevyCurlConfig { alpha: 2.0, curl_strength: 0.0, step_size: 0.02, n_steps: 2, ..LevyCurlConfig::default() };
        let seed = 1234;
        let run = plan_for(CHUNK, seed).prepare(&target, &ExecutionDevice::cpu()).unwrap();
        let plan = fit_levy_curl_plan(&run, &cfg).unwrap();
        let res = run_levy_curl_with_plan(run, &plan).unwrap();
        let (xy, _) = weighted_particles(&res).unwrap();
        for (i, x) in xy.chunks_exact(2).enumerate() {
            let st = pair_starts(&plan, seed, i / 2)[i % 2];
            let d = ((x[0] - st[0]).powi(2) + (x[1] - st[1]).powi(2)).sqrt();
            assert!(d < 0.25, "particle {i}: start {st:?}, end {x:?}");
        }
    }

    #[test]
    fn replays_one_engine_particle_per_step() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(777);
        let mut s = LevyCurl::new(&o, [1.45, 1.2], &mut rng);
        assert!(!s.step(&o, &mut rng), "fitting the plan is not a draw");
        assert!(s.plan.is_some(), "{:?}", s.engine_error);
        let before = o.evals();
        assert!(s.step(&o, &mut rng));
        assert!(o.evals() > before, "the engine evaluates through the atlas oracle");
        let after = o.evals();
        for _ in 1..CHUNK {
            assert!(s.step(&o, &mut rng));
        }
        assert_eq!(o.evals(), after, "replay costs no evaluations");
        assert_eq!(s.draws().len(), CHUNK);
        assert!(s.log_w.iter().any(|w| w.is_finite()));
    }
}
