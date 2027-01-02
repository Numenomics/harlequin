//! Fit the Lévy-curl plan, then transport one antithetic pair per draw.
use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::samplers::weights::{
    engine_seed, kish_ess_log, log_sum_exp, push_log_weighted, weighted_particles, CachedParetoK,
};
use crate::scene::{flag, Ink, Scene};
use crate::vendored::levy_curl::{
    fit_levy_curl_plan, run_levy_curl_with_plan, summarize_levy_curl_evidence, FittedTransportPlan, LevyCurlConfig,
};
use numenomics_core::oracle::CapabilitySet;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::rng::{PhaseDomain, Substream};
use std::collections::VecDeque;

/// Particles per engine call (one antithetic pair).
const CHUNK: usize = 2;
/// Arrows across one viewport. A wider domain gets more arrows at the same spacing.
const FIELD_GRID: usize = 9;
/// How many pairs keep their start-to-end trail on screen.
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
    [
        [m[0] + s[0] * z[0], m[1] + s[1] * z[1]],
        [m[0] - s[0] * z[0], m[1] - s[1] * z[1]],
    ]
}

#[derive(Clone, Copy)]
struct Particle {
    start: [f64; 2],
    end: [f64; 2],
    log_w: f64,
}

pub struct LevyCurl {
    config: LevyCurlConfig,
    plan: Option<FittedTransportPlan>,

    trails: VecDeque<Particle>,
    log_w: Vec<f64>,
    pareto_k: CachedParetoK,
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
                alpha: if params[0].is_finite() {
                    params[0].clamp(1.1, 2.0)
                } else {
                    1.6
                },
                curl_strength: if params[1].is_finite() {
                    params[1].clamp(0.0, 3.0)
                } else {
                    0.8
                },
                // The engine's defaults assume a unit-scale target; atlas viewports vary.
                base_scale: 0.2 * extent,
                step_size: (0.04 * extent).clamp(0.02, 1.0),
                n_steps: 16,
                pilot_budget: 48,
            },
            plan: None,

            trails: VecDeque::new(),
            log_w: Vec::new(),
            pareto_k: CachedParetoK::default(),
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
        let (v, b) = (o.target.bounds(), o.target.domain());
        let count = |size: f64, view: f64| (FIELD_GRID as f64 * size / view).round();
        let (nx, ny) = (count(b[1] - b[0], v[1] - v[0]), count(b[3] - b[2], v[3] - v[2]));
        let (dx, dy) = ((b[1] - b[0]) / nx, (b[3] - b[2]) / ny);
        let cell = dx.min(dy);
        for i in 0..nx as usize {
            for k in 0..ny as usize {
                let x = [b[0] + (i as f64 + 0.5) * dx, b[2] + (k as f64 + 0.5) * dy];
                let g = o.target.grad_log_prob(x);
                let v = [j01 * g[1], -j01 * g[0]];
                let n = (v[0] * v[0] + v[1] * v[1]).sqrt();
                if !(n.is_finite() && n > 0.0) {
                    continue;
                }
                let len = 0.4 * cell * (n / (1.0 + n));
                self.field
                    .extend_from_slice(&[x[0], x[1], x[0] + len * v[0] / n, x[1] + len * v[1] / n]);
            }
        }
    }

    fn pair(&mut self, o: &Oracle, rng: &mut Rng) {
        let Some(plan) = &self.plan else {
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
                        let end = [x[0], x[1]];
                        self.log_w.push(w);
                        push_log_weighted(&mut self.draws, &mut self.reference, end, w);
                        self.trails.push_back(Particle { start, end, log_w: w });
                    }
                    self.pareto_k.update(&self.log_w);
                }
            }
            Err(e) => self.engine_error = Some(e),
        }
    }
}

impl Sampler for LevyCurl {
    fn halted(&self) -> bool {
        self.engine_error.is_some()
    }

    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.plan.is_none() && self.engine_error.is_none() {
            self.fit(o, rng);
            return false;
        }
        let n = self.draws.len();
        self.pair(o, rng);
        if self.draws.len() == n {
            self.engine_error.get_or_insert_with(|| "Missing particle pair".into());
            return false;
        }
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
                    ", antithetic pair"
                ),
                Tone::Active,
            ),
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.engine_error {
            return Narration::new("Run stopped", e.clone(), "The engine could not complete this step.");
        }
        let Some(p) = &self.plan else {
            return Narration::new(
                "Ready to fit transport plan",
                "The pilot step fits a base Gaussian and calibrates the tempering schedule and curl matrix.",
                "Freezing the plan before sampling ensures every antithetic particle pair shares the same transport map.",
            );
        };
        let Some(r) = self.trails.back() else {
            return Narration::new(
                "Froze the transport plan",
                "The ellipses show the base Gaussian at β = 0 and the short segments trace the rotational curl drift J∇log π.",
                "The non-reversible curl component slides particles along density contours, speeding up mixing without altering the target.",
            )
            .fact("Curl J₁₂", format!("{:.2}", p.curl_matrix[1]));
        };
        let mean = log_sum_exp(&self.log_w) - (self.log_w.len() as f64).ln();
        Narration::new(
            "Transported an antithetic pair",
            format!("Launched two mirrored particles from opposite sides of the base center; the latest traveled from {} to {}.", at(r.start), at(r.end)),
            "Heavy-tailed α-stable step lengths allow occasional long jumps across gaps, while antithetic starting points reduce estimator variance.",
        )
        .fact("Bridge steps", p.step_sizes.len().to_string())
        .fact("Latest weight", format!("{:.2}× mean", (r.log_w - mean).exp()))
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
        if let Some(k) = self.pareto_k.get() {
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
        s.with_role(flag::LINK, |s| s.segments(Ink::Ghost, &old, 1.0, 0.45));
        // The newest particle and its antithetic partner.
        for r in self.trails.iter().skip(n.saturating_sub(2)) {
            s.ring(Ink::Secondary, r.start, 4.0, 0.9);
            s.with_role(flag::LINK, |s| s.arrow(Ink::Focus, r.start, r.end, 1.6, 0.9));
            s.marker(if r.log_w.is_finite() { Ink::Accept } else { Ink::Reject }, r.end, 4.5);
        }
        if let (Some(p), Some(r)) = (&self.plan, self.trails.back()) {
            let c = [p.base_mean[0], p.base_mean[1]];
            s.with_role(flag::LINK, |s| {
                s.dashed(
                    Ink::Secondary,
                    &[r.start[0], r.start[1], 2.0 * c[0] - r.start[0], 2.0 * c[1] - r.start[1]],
                    1.0,
                    0.5,
                );
            });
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
        let cfg = LevyCurlConfig {
            alpha: 2.0,
            curl_strength: 0.0,
            step_size: 0.02,
            n_steps: 2,
            ..LevyCurlConfig::default()
        };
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
    fn advances_one_pair_per_step() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(777);
        let mut s = LevyCurl::new(&o, [1.45, 1.2], &mut rng);
        assert!(!s.step(&o, &mut rng), "fitting the plan is not a draw");
        assert!(s.plan.is_some(), "{:?}", s.engine_error);
        let before = o.evals();
        assert!(s.step(&o, &mut rng));
        assert!(o.evals() > before, "the engine evaluates through the atlas oracle");
        let after = o.evals();
        assert!(s.step(&o, &mut rng));
        assert!(o.evals() > after);
        assert_eq!(s.draws().len(), 4);
        assert!(s.log_w.iter().any(|w| w.is_finite()));
    }
}
