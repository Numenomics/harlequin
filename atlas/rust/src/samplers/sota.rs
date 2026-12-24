//! Cascade v0.5. Scout paths are independent Pathfinder fits. The library then
//! fits its own frozen plan, which we keep and advance one chain at a time.
use crate::core::{modes, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::nuts::run_nuts_chain_with_pretrained_metric;
use numenomics_core::rng::PhaseDomain;
use numenomics_vnext::{
    sampling::{stream, StreamTag},
    sota::{
        fit_sota_plan, BridgeChart, EvalBudget, LatentGeometry, MultiChartResidualBridge, PlanKernel,
        RowIntegrator, RowMhmcSampler, RowState, SotaKernel, SotaPlan, SotaRunConfig, Stopwatch,
    },
    target::{Target as VNextTarget, TargetEvaluator},
    tce::pathfinder::{pathfinder, PathfinderConfig},
};
use std::sync::Mutex;

const N_CHAINS: usize = 2;
const CHAIN_INKS: [Ink; N_CHAINS] = [Ink::Primary, Ink::Secondary];
const NAMES: [&str; 4] = [
    "Pilot & basin discovery",
    "CGTT frame check",
    "Freeze geometry",
    "Live chain stepping",
];

struct AtlasTarget<'a> {
    o: &'a Oracle,
    trace: Option<Mutex<Vec<[f64; 2]>>>,
}

impl<'a> AtlasTarget<'a> {
    fn tracing(o: &'a Oracle) -> Self {
        Self {
            o,
            trace: Some(Mutex::new(Vec::new())),
        }
    }
    fn path(self) -> Vec<[f64; 2]> {
        self.trace.unwrap().into_inner().unwrap()
    }
}

impl VNextTarget for AtlasTarget<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if x.len() != 2 || !(x[0].is_finite() && x[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.o.lp([x[0], x[1]])
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() != 2 || grad.len() != 2 || !(x[0].is_finite() && x[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
        if let Some(trace) = &self.trace {
            trace.lock().unwrap().push([x[0], x[1]]);
        }
        let (lp, g) = self.o.lp_grad([x[0], x[1]]);
        grad[0] = g[0];
        grad[1] = g[1];
        if !(g[0].is_finite() && g[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
        lp
    }
}

fn kernel_name(k: Option<SotaKernel>) -> &'static str {
    match k {
        Some(SotaKernel::WalnutsNuts) => "WALNUTS-NUTS",
        Some(SotaKernel::RowMhmc) => "Split-Harmonic ROW-MHMC",
        Some(SotaKernel::MultiChartBridge) => "Multi-Chart Bridge",
        None => "n/a",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pilot,
    Frame,
    Freeze,
    Chain,
}

struct Anchor {
    center: [f64; 2],
    chol: [f64; 3],
}

pub struct Sota {
    stage: Stage,
    seed: u64,
    enable_cgtt: bool,
    force_kernel: Option<SotaKernel>,
    probes: Vec<[f64; 2]>,
    paths: Vec<Vec<[f64; 2]>>,
    anchors: Vec<Anchor>,
    plan: Option<SotaPlan>,
    heads: [[f64; 2]; N_CHAINS],
    trajectory: Vec<[f64; 2]>,
    draws: Draws,
    bounds: [f64; 4],
    error: Option<String>,
}

impl Sota {
    /// `params[0]`: route override (0 auto, 1 WALNUTS-NUTS, 2 Split-Harmonic ROW-MHMC,
    /// 3 Multi-Chart Bridge).
    /// `params[1]`: 1 (or non-finite) enables the CGTT coordinate warp, 0 disables it.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let force_kernel = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(1) => Some(SotaKernel::WalnutsNuts),
            Some(2) => Some(SotaKernel::RowMhmc),
            Some(3) => Some(SotaKernel::MultiChartBridge),
            _ => None,
        };
        let enable_cgtt = !params[1].is_finite() || params[1] >= 0.5;
        Self {
            stage: Stage::Pilot,
            seed: rng.next_u64(),
            enable_cgtt,
            force_kernel,
            probes: modes::grid_starts(o.target.bounds(), 4),
            paths: vec![],
            anchors: vec![],
            plan: None,
            heads: [[0.0; 2]; N_CHAINS],
            trajectory: vec![],
            draws: Draws::new(DrawKind::Markov),
            bounds: o.target.bounds(),
            error: None,
        }
    }

    fn scout(&mut self, o: &Oracle, rng: &mut Rng) {
        let x = self.probes[self.paths.len()];
        let t = AtlasTarget::tracing(o);
        let cfg = PathfinderConfig::new(192, rng.next_u64(), 0.05);
        if let Ok(p) = pathfinder(&t, Some(&x), &cfg) {
            let q = p.laplace.unwrap_or(p.q);
            let center = [q.mean[0], q.mean[1]];
            let chol = [q.chol[0], q.chol[2], q.chol[3]];
            if !self
                .anchors
                .iter()
                .any(|a| (a.center[0] - center[0]).hypot(a.center[1] - center[1]) < 0.1 * chol[0].min(chol[2]))
            {
                self.anchors.push(Anchor { center, chol });
            }
        }
        self.paths.push(t.path());
    }

    fn fit(&mut self, o: &Oracle) {
        let cfg = SotaRunConfig {
            parallel_chains: false,
            max_evals: 120_000,
            max_seconds: None,
            n_chains: N_CHAINS,
            draws_per_chain: 500,
            warmup_frac: 0.25,
            seed: self.seed,
            require_coupled_burnin: false,
            enable_cgtt: self.enable_cgtt,
            force_kernel: self.force_kernel,
        };
        let t = AtlasTarget { o, trace: None };
        let plan = fit_sota_plan(&t, &cfg, &EvalBudget::new(cfg.max_evals as u64), &Stopwatch::start());
        for (i, head) in self.heads.iter_mut().enumerate() {
            let x = match &plan.kernel {
                PlanKernel::Bridge { charts, states, .. } => {
                    let cold = states[i].last().expect("cold replica");
                    charts[cold.chart].forward(&cold.z)
                }
                _ => plan.geometry.to_theta(&plan.inits[i]),
            };
            *head = [x[0], x[1]];
        }
        self.plan = Some(plan);
        self.stage = Stage::Frame;
    }

    fn transition(&mut self, o: &Oracle, rng: &mut Rng) -> Result<(), String> {
        let i = self.draws.len() % N_CHAINS;
        let t = AtlasTarget::tracing(o);
        let plan = self.plan.as_mut().unwrap();
        let geo = &plan.geometry;
        let latent = geo.pullback(&t);
        let x = match &mut plan.kernel {
            PlanKernel::Row { config, model } => {
                let sampler = RowMhmcSampler::new(&latent, config.clone(), RowIntegrator::SplitHarmonic(model.clone()))
                    .map_err(|e| e.to_string())?;
                let mut state = RowState::new(&latent, plan.inits[i].clone()).ok_or("Invalid ROW start")?;
                let mut sub = stream(
                    self.seed,
                    PhaseDomain::Production,
                    i as u64,
                    StreamTag::Kernel,
                    (self.draws.len() / N_CHAINS) as u64,
                );
                sampler.transition(&mut state, &mut sub);
                plan.inits[i] = state.q;
                geo.to_theta(&plan.inits[i])
            }
            PlanKernel::Nuts {
                metric,
                step_sizes,
                config,
                ..
            } => {
                let out = run_nuts_chain_with_pretrained_metric(
                    &mut TargetEvaluator::new(&latent),
                    &plan.inits[i],
                    metric.clone(),
                    step_sizes[i],
                    0,
                    1,
                    config,
                    rng.next_u64(),
                    i as u32,
                    |_, _| {},
                )
                .map_err(|e| e.to_string())?;
                plan.diagnostics.n_divergent += out.n_divergent;
                plan.diagnostics.n_walnuts_reversibility_rejects +=
                    out.n_walnuts_reversibility_rejects;
                plan.inits[i] = out.draws;
                geo.to_theta(&plan.inits[i])
            }
            PlanKernel::Bridge {
                charts,
                weights,
                config,
                states,
                ..
            } => {
                let bridge = MultiChartResidualBridge::new(&t, charts.clone(), weights).map_err(|e| e.to_string())?;
                // A complete even/odd swap cycle. Retain all replicas for the next move.
                let run = bridge
                    .run_deo(&states[i], config, 2, rng.next_u64())
                    .map_err(|e| e.to_string())?;
                states[i] = run.states;
                run.draws.into_iter().last().ok_or("Missing cold replica")?
            }
        };
        if !x.iter().all(|v| v.is_finite()) {
            return Err("Nonfinite chain state".into());
        }
        self.trajectory = if matches!(plan.kernel, PlanKernel::Bridge { .. }) {
            vec![self.heads[i]]
        } else {
            t.path()
        };
        self.heads[i] = [x[0], x[1]];
        self.trajectory.push(self.heads[i]);
        self.draws.push(self.heads[i], 1.0);
        Ok(())
    }

    /// Break a mapped curve at invalid or distant points so it cannot jump across the plot.
    fn mapped_line(&self, points: impl Iterator<Item = Vec<f64>>, mut draw: impl FnMut(&[f64])) {
        let [xmin, xmax, ymin, ymax] = self.bounds;
        let (w, h) = (xmax - xmin, ymax - ymin);
        let mut xy = Vec::with_capacity(2 * points.size_hint().0);
        for p in points {
            if (xmin - w..=xmax + w).contains(&p[0]) && (ymin - h..=ymax + h).contains(&p[1]) {
                xy.extend_from_slice(&p[..2]);
            } else {
                if xy.len() >= 4 {
                    draw(&xy);
                }
                xy.clear();
            }
        }
        if xy.len() >= 4 {
            draw(&xy);
        }
    }

    fn draw_grid(&self, s: &mut Scene, geometry: &LatentGeometry) {
        for i in -4..=4 {
            let fixed = i as f64 * 0.5;
            let alpha = if i == 0 { 0.45 } else { 0.24 };
            for vertical in [false, true] {
                let points = (-20..=20).map(|j| {
                    let t = j as f64 / 10.0;
                    let y = if vertical { [fixed, t] } else { [t, fixed] };
                    geometry.to_theta(&y)
                });
                self.mapped_line(points, |xy| s.path(Ink::Frame, xy, 1.0, alpha));
            }
        }
    }

    fn draw_charts(&self, s: &mut Scene, charts: &[BridgeChart], weights: &[f64]) {
        fn boundary(chart: &BridgeChart, n: usize) -> impl Iterator<Item = Vec<f64>> + '_ {
            (0..=n).map(move |i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                chart.forward(&[angle.cos(), angle.sin()])
            })
        }
        if let Some(defensive) = charts.first() {
            self.mapped_line(boundary(defensive, 64), |xy| {
                s.path_flags(Ink::Frame, xy, 1.1, 0.35, flag::DASHED)
            });
        }
        let mut modes: Vec<_> = charts.iter().zip(weights).skip(1).collect();
        if modes.len() > 12 {
            modes.sort_by(|a, b| b.1.total_cmp(a.1));
            modes.truncate(12);
        }
        for (chart, &w) in modes {
            let alpha = (0.35 + 0.55 * w.sqrt()).clamp(0.35, 0.85);
            self.mapped_line(boundary(chart, 48), |xy| s.path(Ink::Frame, xy, 1.35, alpha));
            let c = chart.center();
            s.ring(Ink::Frame, [c[0], c[1]], 3.5, 0.80);
        }
    }

    fn geometry(&self, s: &mut Scene, plan: &SotaPlan) {
        if let PlanKernel::Bridge { charts, weights, .. } = &plan.kernel {
            self.draw_charts(s, charts, weights);
        } else if plan.diagnostics.cgtt_rank > 0 {
            s.transport(
                flag::GRID,
                |p| Some(plan.geometry.from_theta(p)),
                |s| self.draw_grid(s, &plan.geometry),
            );
        } else {
            let c = plan.geometry.center();
            let l = plan.geometry.chol();
            for r in [1.0, 2.0] {
                s.ellipse(
                    Ink::Frame,
                    [c[0], c[1]],
                    [l[0], l[2], l[3]],
                    r,
                    0.78,
                    if r == 1.0 { 0 } else { flag::DASHED },
                );
            }
        }
    }
}

impl Sampler for Sota {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.halted() {
            return false;
        }
        match self.stage {
            Stage::Pilot if self.paths.len() < self.probes.len() => self.scout(o, rng),
            Stage::Pilot => self.fit(o),
            Stage::Frame => self.stage = Stage::Freeze,
            Stage::Freeze => self.stage = Stage::Chain,
            Stage::Chain => match self.transition(o, rng) {
                Ok(()) => return true,
                Err(e) => self.error = Some(e),
            },
        }
        false
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        Phase::new(NAMES[self.stage as usize], Tone::Active)
    }
    fn draws(&self) -> &Draws {
        &self.draws
    }
    fn halted(&self) -> bool {
        self.error.is_some()
    }
    fn stages(&self) -> Vec<(String, u8)> {
        NAMES
            .iter()
            .enumerate()
            .map(|(i, &name)| {
                (
                    name.into(),
                    if i < self.stage as usize {
                        2
                    } else if i == self.stage as usize {
                        1
                    } else {
                        0
                    },
                )
            })
            .collect()
    }
    fn checkpoint(&mut self, index: usize) -> bool {
        index == self.stage as usize
            && match self.stage {
                Stage::Pilot => self.paths.len() == self.probes.len(),
                Stage::Chain => !self.draws.is_empty(),
                _ => true,
            }
    }
    fn metrics(&self, out: &mut Vec<Metric>) {
        if let Some(p) = &self.plan {
            let d = &p.diagnostics;
            out.push(Metric::new("Routed kernel", kernel_name(d.kernel)));
            out.push(Metric::new("Basins", d.n_basins_effective.to_string()));
            out.push(Metric::new("CGTT rank", d.cgtt_rank.to_string()));
            out.push(Metric::new(
                "Geometry",
                match &p.kernel {
                    PlanKernel::Bridge { .. } => "Mode charts",
                    _ if d.cgtt_rank > 0 => "Warped grid",
                    _ => "Whitened axes",
                },
            ));
            if d.n_divergent > 0 {
                out.push(Metric::new("Divergences", d.n_divergent.to_string()));
            }
            if d.n_walnuts_reversibility_rejects > 0 {
                out.push(Metric::new(
                    "Reversibility rejects",
                    d.n_walnuts_reversibility_rejects.to_string(),
                ));
            }
        } else {
            out.push(Metric::new(
                "Probes",
                format!("{} / {}", self.paths.len(), self.probes.len()),
            ));
            out.push(Metric::new("Candidate basins", self.anchors.len().to_string()));
            out.push(Metric::new("Geometry", "Local ellipses"));
        }
    }
    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Pilot {
            s.dots(Ink::Frame, self.probes[..self.paths.len()].as_flattened(), 3.0, 0.9);
            for path in &self.paths {
                s.path(Ink::Frame, path.as_flattened(), 1.15, 0.48);
            }
        }
        if matches!(self.stage, Stage::Pilot | Stage::Frame) {
            for a in &self.anchors {
                let [x, y] = a.center;
                let [l, m, n] = a.chol;
                if self.stage == Stage::Frame {
                    s.with_role(flag::LOCAL, |s| {
                        s.segments(Ink::Frame, &[x - l, y - m, x + l, y + m, x, y - n, x, y + n], 1.5, 0.8);
                    });
                }
                s.ellipse(Ink::Frame, a.center, a.chol, 1.0, 0.62, flag::DASHED);
                s.ring(Ink::Frame, a.center, 4.0, 0.85);
            }
        }
        if let Some(p) = &self.plan {
            self.geometry(s, p);
        }
        if matches!(self.stage, Stage::Freeze | Stage::Chain) {
            for (head, ink) in self.heads.iter().zip(CHAIN_INKS) {
                s.marker(if self.stage == Stage::Freeze { Ink::Frame } else { ink }, *head, 5.0);
            }
            if !self.trajectory.is_empty() {
                s.path(
                    CHAIN_INKS[(self.draws.len() - 1) % N_CHAINS],
                    self.trajectory.as_flattened(),
                    1.85,
                    0.95,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};
    use crate::Engine;

    #[test]
    fn mapped_line_splits_at_invalid_and_out_of_view_points() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let s = Sota::new(&o, [f64::NAN; 2], &mut Rng::new(1));
        let xs = [0.0, 1.0, f64::NAN, 2.0, 3.0, 1e20, 1.0, 0.0];
        let mut lines = Vec::new();
        s.mapped_line(xs.into_iter().map(|x| vec![x, 0.0]), |xy| lines.push(xy.to_vec()));
        assert_eq!(
            lines,
            [[0.0, 0.0, 1.0, 0.0], [2.0, 0.0, 3.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        );
    }

    #[test]
    fn multi_seed_routing_and_coverage() {
        for (target, route) in [
            ("two_moons", "Multi-Chart Bridge"),
            ("four_modes", "Multi-Chart Bridge"),
            ("ring_of_eight", "Multi-Chart Bridge"),
            ("spike_slab", "Multi-Chart Bridge"),
            ("student_t", "Multi-Chart Bridge"),
            ("phase_aliases", "Multi-Chart Bridge"),
            ("rosensweig_crown", "Multi-Chart Bridge"),
            ("induced_fit", "Multi-Chart Bridge"),
            ("miura_accordion", "Multi-Chart Bridge"),
            ("mixture", "Multi-Chart Bridge"),
            ("comb", "Multi-Chart Bridge"),
            ("squiggle", "Multi-Chart Bridge"),
            ("crossing_traces", "Multi-Chart Bridge"),
            ("moire_lattice", "Multi-Chart Bridge"),
            ("gp_periodic", "Multi-Chart Bridge"),
            ("banana", "WALNUTS-NUTS"),
            ("funnel", "WALNUTS-NUTS"),
            ("donut", "WALNUTS-NUTS"),
            ("motorcycle", "WALNUTS-NUTS|Multi-Chart Bridge"),
            ("fuzzed", "WALNUTS-NUTS"),
            ("eight_schools", "WALNUTS-NUTS"),
            ("logistic", "WALNUTS-NUTS"),
            ("stiff_gaussian", "Split-Harmonic ROW-MHMC"),
            ("bod", "WALNUTS-NUTS|Multi-Chart Bridge"),
            ("meta_d", "WALNUTS-NUTS"),
            ("ordinal", "WALNUTS-NUTS"),
            ("neural_net", "WALNUTS-NUTS|Multi-Chart Bridge"),
        ] {
            for seed in [42, 1, 7, 123, 2026] {
                let (route_arg, cgtt_arg) = if seed == 42 { (f64::NAN, f64::NAN) } else { (0.0, 1.0) };
                let mut e = Engine::new(target, 1, "sota", seed, route_arg, cgtt_arg);
                assert_eq!(e.step_draws(1000), 1000, "{target} seed {seed}");
                let metrics = e.metrics();
                assert!(
                    route.split('|').any(|r| metrics.contains(r)),
                    "{target} seed {seed}: {metrics}"
                );
                assert!(
                    !metrics.contains("Divergences") && !metrics.contains("Reversibility rejects"),
                    "{target} seed {seed}: {metrics}"
                );
                let tv = e.tv_to_truth();
                assert!(tv.is_finite() && tv < 0.30, "{target} seed {seed}: TV {tv:.3}");
            }
        }
    }

    #[test]
    fn periodic_gp_does_not_drop_the_secondary_modes() {
        for seed in 1..=64 {
            let mut e = Engine::new("gp_periodic", 1, "sota", seed, 0.0, 1.0);
            assert!(e.advance_to_stage(2));
            assert!(
                e.metrics().contains("Multi-Chart Bridge"),
                "seed {seed}: {}",
                e.metrics()
            );
        }
    }

    #[test]
    fn inspect_and_resume_each_route() {
        for route in 0..=3 {
            let mut e = Engine::new("banana", 1, "sota", 42, route as f64, 1.0);
            for i in [3, 0, 1, 2, 3] {
                assert!(e.advance_to_stage(i));
                assert_eq!(e.sampler.stages()[i].1, 1);
                assert!(!e.scene().is_empty());
                assert_eq!(e.sample_count(), u32::from(i == 3));
            }
            if route > 0 {
                assert!(e.metrics().contains(["", "WALNUTS", "ROW-MHMC", "Bridge"][route]));
            }
            assert_eq!(e.step_draws(1250), 1250);
            assert!(!e.halted());
            assert_eq!(e.sample_count(), 1251);
            assert!(e.samples(1300).iter().all(|x| x.is_finite()));
        }
        let mut no_cgtt = Engine::new("banana", 1, "sota", 42, 0.0, 0.0);
        assert!(no_cgtt.advance_to_stage(2));
        assert!(no_cgtt.metrics().contains("CGTT rank\u{1f}0"));
    }
}
