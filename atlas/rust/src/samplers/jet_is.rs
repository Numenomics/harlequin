//! Paper 01: Jet-IS, the jet-sheaf atlas, run on the numenomics engine.
//!
//! Engine work: `numenomics_algo::jet_sheaf::run_jet_sheaf_local` does the sampling. For each
//! particle it picks a chart by weight, draws a random direction, takes a fourth-order Taylor
//! jet of log π along that ray from the chart centre (here from the atlas adapter's 7-point
//! stencil), collapses the jet into a Student-t(3) radial proposal, draws a radius from it,
//! and weights the point with a partition of unity across charts. The engine also estimates
//! each chart's covariance by finite differences at its centre. The atlas requests one particle per call.
//!
//! Atlas work: finding the chart centres (Newton ascent from a grid of starts), the chart
//! weights (Laplace mass at each mode), and the picture. The drawn chart ellipses
//! are the atlas's own Laplace fit, not the engine's private estimate. The ray of each particle
//! is exact: a jet-sheaf point always lies on the ray from its chart centre. Which chart a
//! particle came from is recomputed from the engine's random stream (see `particle_chart`).
//!
//! The engine differs from the paper: one Newton-collapsed radial proposal per ray, no
//! Halley refinement in log-radius and no sinh-arcsinh tails.

use crate::core::{at, mat, modes, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NmxTarget;
use crate::rng::Rng;
use crate::samplers::psis_is::{
    engine_seed, k_regime, k_tone, kish_ess_log, log_sum_exp, push_log_weighted, weighted_particles, CachedParetoK,
};
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::jet_sheaf::{run_jet_sheaf_local, AffineChartSpec, JetSheafConfig};
use numenomics_core::oracle::CapabilitySet;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::rng::{PhaseDomain, Substream};
use std::collections::VecDeque;

const GRID: usize = 4;
/// How many recent rays stay on screen.
const RAYS: usize = 40;

#[derive(Clone, Copy)]
struct Chart {
    center: [f64; 2],
    /// Laplace Cholesky factor (atlas illustration).
    l: [f64; 3],
    /// Unnormalised weight given to the engine.
    weight: f64,
}

#[derive(Clone, Copy)]
struct Ray {
    x: [f64; 2],
    log_w: f64,
    chart: usize,
}

/// Which chart the engine used for particle `i` of a run with `seed`: the engine's first draw
/// on `Production` substream `i` is the categorical uniform (only when there are two or more
/// charts). Mirrors the engine's arithmetic; the module test `chart_replay_matches_the_engine`
/// catches drift.
fn particle_chart(weights: &[f64], seed: u64, i: usize) -> usize {
    if weights.len() < 2 {
        return 0;
    }
    let sum_w: f64 = weights.iter().map(|w| w.max(1e-12)).sum();
    let u = Substream::new(seed, PhaseDomain::Production, 0, i as u64).uniform_f64();
    let mut acc = 0.0;
    for (k, w) in weights.iter().enumerate() {
        acc += (w.max(1e-12) / sum_w).ln().exp();
        if u <= acc {
            return k;
        }
    }
    weights.len() - 1
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Discover,
    Draw,
}

pub struct JetIs {
    max_charts: usize,
    radial_cap: f64,
    stage: Stage,
    starts: Vec<[f64; 2]>,
    paths: Vec<[f64; 4]>,
    found: Vec<([f64; 2], f64)>,
    charts: Vec<Chart>,
    merge: f64,

    recent: VecDeque<Ray>,
    per_chart: Vec<usize>,
    log_w: Vec<f64>,
    pareto_k: CachedParetoK,
    draws: Draws,
    reference: f64,
    engine_error: Option<String>,
}

impl JetIs {
    pub fn new(o: &Oracle, params: [f64; 2], _rng: &mut Rng) -> Self {
        let b = o.target.bounds();
        Self {
            max_charts: if params[0].is_finite() {
                params[0].round().clamp(1.0, 16.0) as usize
            } else {
                8
            },
            radial_cap: if params[1].is_finite() {
                params[1].clamp(0.5, 8.0)
            } else {
                8.0
            },
            stage: Stage::Discover,
            starts: modes::grid_starts(b, GRID),
            paths: Vec::new(),
            found: Vec::new(),
            charts: Vec::new(),
            merge: 0.04 * ((b[1] - b[0]) + (b[3] - b[2])),

            recent: VecDeque::new(),
            per_chart: Vec::new(),
            log_w: Vec::new(),
            pareto_k: CachedParetoK::default(),
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
            engine_error: None,
        }
    }

    /// Turn the distinct modes into weighted charts (Laplace mass e^f · |Σ|^½).
    fn build_charts(&mut self, o: &Oracle) {
        let mut found = self.found.clone();
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        found.truncate(self.max_charts);
        if found.is_empty() {
            found.push((o.target.init_point(), o.lp(o.target.init_point())));
        }
        let f_max = found[0].1;
        self.charts = found
            .iter()
            .map(|&(c, f)| {
                let cov = mat::cov_from_neg_hessian(o.hessian(c), 1e-3);
                let l = mat::chol(cov).unwrap_or([1.0, 0.0, 1.0]);
                let weight = ((f - f_max) + mat::log_det_l(l)).exp().max(1e-12);
                Chart { center: c, l, weight }
            })
            .collect();
        self.per_chart = vec![0; self.charts.len()];
    }

    fn particle(&mut self, o: &Oracle, rng: &mut Rng) -> Option<Ray> {
        let seed = engine_seed(rng);
        let weights: Vec<f64> = self.charts.iter().map(|c| c.weight).collect();
        let config = JetSheafConfig {
            charts: self
                .charts
                .iter()
                .map(|c| AffineChartSpec {
                    center: c.center.to_vec(),
                    diag_scale: None,
                    weight: c.weight,
                })
                .collect(),
            max_radial_scale: self.radial_cap,
            ..JetSheafConfig::default()
        };
        let plan = InferencePlan {
            method_name: "JetSheaf".to_owned(),
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::TAYLOR_JET_AFFINE,
            ..InferencePlan::weighted_importance(1, seed)
        };
        let target = NmxTarget::new(o);
        let res = plan
            .prepare(&target, &ExecutionDevice::cpu())
            .map_err(|e| e.to_string())
            .and_then(|run| run_jet_sheaf_local(run, &config).map_err(|e| e.to_string()));
        match res {
            Ok(res) => {
                if let Some((xy, lw)) = weighted_particles(&res) {
                    for (i, (x, &w)) in xy.chunks_exact(2).zip(lw).enumerate() {
                        let chart = particle_chart(&weights, seed, i);
                        return Some(Ray {
                            x: [x[0], x[1]],
                            log_w: w,
                            chart,
                        });
                    }
                }
            }
            Err(e) => self.engine_error = Some(e),
        }
        self.engine_error.get_or_insert_with(|| "Missing jet particle".into());
        None
    }
}

impl Sampler for JetIs {
    fn halted(&self) -> bool {
        self.engine_error.is_some()
    }

    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Discover => {
                let s = self.starts[self.paths.len()];
                let (m, f) = modes::ascend(o, s, 40);
                self.paths.push([s[0], s[1], m[0], m[1]]);
                let dup = self
                    .found
                    .iter_mut()
                    .find(|(q, _)| ((q[0] - m[0]).powi(2) + (q[1] - m[1]).powi(2)).sqrt() < self.merge);
                match dup {
                    Some(q) if f > q.1 => *q = (m, f),
                    Some(_) => {}
                    None if f.is_finite() => self.found.push((m, f)),
                    None => {}
                }
                if self.paths.len() == self.starts.len() {
                    self.build_charts(o);
                    self.stage = Stage::Draw;
                }
                false
            }
            Stage::Draw => {
                let Some(r) = self.particle(o, rng) else {
                    return false;
                };
                self.log_w.push(r.log_w);
                self.pareto_k.update(&self.log_w);
                if let Some(n) = self.per_chart.get_mut(r.chart) {
                    *n += 1;
                }
                push_log_weighted(&mut self.draws, &mut self.reference, r.x, r.log_w);
                self.recent.push_back(r);
                while self.recent.len() > RAYS {
                    self.recent.pop_front();
                }
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Discover => Phase::new(
                format!(
                    "Finding chart centers, start {}/{}, {} found",
                    self.paths.len() + 1,
                    self.starts.len(),
                    self.found.len()
                ),
                Tone::Secondary,
            ),
            Stage::Draw => match self.pareto_k.get() {
                Some(k) => Phase::new(
                    format!(
                        "Jet rays from {} charts, k̂ = {:.2} ({})",
                        self.charts.len(),
                        k,
                        k_regime(k)
                    ),
                    k_tone(k),
                ),
                None => Phase::new(format!("Jet rays from {} charts", self.charts.len()), Tone::Active),
            },
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.engine_error {
            return Narration::new("Run stopped", e.clone(), "The engine could not complete this step.");
        }
        if self.stage == Stage::Discover {
            return match self.paths.last() {
                None => Narration::new(
                    "Ready to discover chart centers",
                    format!("{} grid starts will optimize to locate posterior modes.", self.starts.len()),
                    "Each mode becomes a chart center from which radial probes are fired.",
                ),
                Some(p) => Narration::new(
                    "Optimized a starting point",
                    format!("Climbed from {} to {}.", at([p[0], p[1]]), at([p[2], p[3]])),
                    "Nearby endpoints merge into a single chart center so rays are not duplicated on the same mode.",
                )
                .fact("Centers found", self.found.len().to_string()),
            };
        }
        let Some(r) = self.recent.back() else {
            return Narration::new(
                "Built weighted charts",
                format!("Assigned Laplace covariance ellipses and mixture weights to {} chart centers.", self.charts.len()),
                "Charts receive ray shares proportional to their estimated Laplace mass.",
            );
        };
        let c = self.charts[r.chart.min(self.charts.len() - 1)].center;
        let mean = log_sum_exp(&self.log_w) - (self.log_w.len() as f64).ln();
        Narration::new(
            "Sampled along a radial jet",
            format!("Fired a ray from {} and drew {} at radius {:.2}.", at(c), at(r.x), (r.x[0] - c[0]).hypot(r.x[1] - c[1])),
            "Along a random direction, four derivatives of log π predict where radial mass concentrates, fitting a custom Student-t(3) proposal for that ray.",
        )
        .fact("Weight", format!("{:.2}× mean", (r.log_w - mean).exp()))
        .fact("Rays from this chart", self.per_chart.get(r.chart).copied().unwrap_or(0).to_string())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new(
            "Charts",
            format!("{}", self.charts.len().max(self.found.len())),
        ));
        if !self.log_w.is_empty() {
            out.push(Metric::new("Raw ESS", format!("{:.0}", kish_ess_log(&self.log_w))));
            let lz = log_sum_exp(&self.log_w) - (self.log_w.len() as f64).ln();
            out.push(Metric::new("log Ẑ", format!("{:.2}", lz)));
        }
        if let Some(k) = self.pareto_k.get() {
            out.push(Metric::new("Pareto k̂", format!("{:.2}", k)));
        }
        if let Some(e) = &self.engine_error {
            out.push(Metric::new("Engine", e.clone()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Discover {
            for p in &self.paths {
                s.segments(Ink::Ghost, p, 1.0, 0.6);
                s.ring(Ink::Ghost, [p[0], p[1]], 3.0, 0.6);
            }
            for (m, _) in &self.found {
                s.marker(Ink::Primary, *m, 5.0);
            }
            if let Some(&st) = self.starts.get(self.paths.len()) {
                s.ring(Ink::Focus, st, 6.0, 1.0);
            }
            return;
        }
        let w_sum: f64 = self.charts.iter().map(|c| c.weight).sum();
        for (k, c) in self.charts.iter().enumerate() {
            s.ellipse(Ink::Frame, c.center, c.l, 1.5, 0.75, 0);
            s.ellipse(Ink::Frame, c.center, c.l, 3.0, 0.3, flag::DASHED);
            s.marker(Ink::Frame, c.center, 4.0);
            let share = if w_sum > 0.0 { c.weight / w_sum } else { 0.0 };
            s.label(
                Ink::Frame,
                c.center,
                format!(
                    "{:.0}% · {} rays",
                    100.0 * share,
                    self.per_chart.get(k).copied().unwrap_or(0)
                ),
            );
        }
        // Rays: chart centre to particle. Older ones faint, the newest bright.
        let n = self.recent.len();
        let mut old = Vec::new();
        for (i, r) in self.recent.iter().enumerate() {
            let c = self.charts[r.chart.min(self.charts.len() - 1)].center;
            if i + 1 < n {
                old.extend_from_slice(&[c[0], c[1], r.x[0], r.x[1]]);
            }
        }
        s.with_role(flag::LINK, |s| s.segments(Ink::Secondary, &old, 1.0, 0.35));
        if let Some(r) = self.recent.back() {
            let c = self.charts[r.chart.min(self.charts.len() - 1)].center;
            s.with_role(flag::LINK, |s| s.arrow(Ink::Focus, c, r.x, 1.6, 0.95));
            s.marker(if r.log_w.is_finite() { Ink::Accept } else { Ink::Reject }, r.x, 4.5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    /// With fixed diagonal charts, θ − centre = r · diag(s) · u with r > 0, so the chart the
    /// atlas recomputes must place every particle on a ray of the right direction.
    #[test]
    fn chart_replay_matches_the_engine() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let centers = [[-2.5, -2.2], [2.5, -2.0], [2.4, 2.3], [-2.2, 2.5]];
        let weights = [0.3, 0.25, 0.25, 0.2];
        let config = JetSheafConfig {
            charts: centers
                .iter()
                .zip(weights)
                .map(|(c, w)| AffineChartSpec {
                    center: c.to_vec(),
                    diag_scale: Some(vec![0.42, 0.42]),
                    weight: w,
                })
                .collect(),
            ..JetSheafConfig::default()
        };
        let seed = 99;
        let plan = InferencePlan::weighted_importance(64, seed);
        let res = run_jet_sheaf_local(
            plan.prepare(&NmxTarget::new(&o), &ExecutionDevice::cpu()).unwrap(),
            &config,
        )
        .unwrap();
        let (xy, _) = weighted_particles(&res).unwrap();
        for (i, x) in xy.chunks_exact(2).enumerate() {
            let k = particle_chart(&weights, seed, i);
            let mut r = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
            let _ = r.uniform_f64();
            let u = [r.normal_f64(), r.normal_f64()];
            let d = [(x[0] - centers[k][0]) / 0.42, (x[1] - centers[k][1]) / 0.42];
            let cross = d[0] * u[1] - d[1] * u[0];
            let dot = d[0] * u[0] + d[1] * u[1];
            let un = (u[0] * u[0] + u[1] * u[1]).sqrt();
            let dn = (d[0] * d[0] + d[1] * d[1]).sqrt();
            assert!(
                dot > 0.0 && cross.abs() < 1e-9 * un * dn.max(1.0),
                "particle {i}: chart {k}"
            );
        }
    }

    #[test]
    fn finds_all_four_modes_and_spreads_rays() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(4);
        let mut s = JetIs::new(&o, [f64::NAN, f64::NAN], &mut rng);
        while s.draws().len() < 256 {
            s.step(&o, &mut rng);
        }
        assert!(s.engine_error.is_none(), "{:?}", s.engine_error);
        assert_eq!(s.charts.len(), 4);
        assert!(s.per_chart.iter().all(|&n| n > 20), "{:?}", s.per_chart);
    }

    /// The partition-of-unity weights estimate the evidence. On the banana one chart's rays
    /// miss the curved tips, so the weights are heavy-tailed (k̂ ≈ 0.8) and Ẑ runs low; the
    /// tolerance reflects the engine's real accuracy, not a target.
    #[test]
    fn banana_evidence_is_close() {
        // log Z of the banana is log(2π · 1.6 · 0.35) (the shear has unit Jacobian).
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(8);
        let mut s = JetIs::new(&o, [f64::NAN, f64::NAN], &mut rng);
        while s.draws().len() < 2048 {
            s.step(&o, &mut rng);
        }
        let lz = log_sum_exp(&s.log_w) - (s.log_w.len() as f64).ln();
        let truth = (2.0 * std::f64::consts::PI * 1.6 * 0.35).ln();
        assert!((lz - truth).abs() < 0.35, "log Ẑ = {lz}, truth {truth}");
    }
}
