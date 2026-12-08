//! Numenomics Cascade v0.2 (Cascade v5.4), driven by the real engine
//! (`numenomics_algo::{transform, cascade}`).
//!
//! The atlas does not re-implement any part of the method. It calls the engine and animates
//! what comes back:
//!
//! - Phase 1 is one engine call (`build_frozen_transform`). Every oracle query it makes is
//!   recorded, then replayed a few at a time. The replay is split into the engine's own
//!   sub-phases (scout, funnel probe, charting, whitening, basin audit, ridge shear). The scout,
//!   funnel and shear boundaries come from comparing the query log with two shadow builds on an
//!   uncounted copy of the target (funnel toggled, shear off). The whitening block is found by
//!   its shape: the engine's Hessian stencil is `2d` queries at `mode ± h e_j` in the funnel's
//!   `u` coordinates. Everything between the first whitening and the shear is the Phase 1D basin
//!   audit, which whitens the modes it admits itself. The frozen `T = T_nc ∘ T_aff ∘ T_qtm` is
//!   drawn by applying the engine's `forward` map to a regular z-grid.
//! - Phase 2 calls `evaluate_routing_gate` and `select_cascade_route`. The pilot particles shown
//!   are re-drawn from the engine's `DefensiveMixture` with the engine's own substream keys, so
//!   they are the exact particles the gate scored; their densities come from the recorded queries
//!   (`pilot_mismatch` measures the agreement and a test pins it to zero).
//! - Phase 3 steps the engine's per-particle functions one micro-step at a time for the
//!   importance routes. The chain routes (flattened NUTS, MAMS, Suwa–Todo pool) have no
//!   per-transition API, so whole engine chains are run and their draws replayed one per step.
//!   For the pool route the seven fresh `q₀` candidates of each transition are re-drawn from the
//!   engine's substream, as for the gate pilot.
//!
//! Two places where the page shows less than the full driver (`run_cascade_local`), because the
//! driver's versions are private to the engine:
//!
//! - Tempered SMC steps the engine's public per-particle kernels (`init_smc_prod_particle`,
//!   `smc_prod_reweight_and_resample`, `mutate_smc_prod_particle`) on the pilot's frozen ladder.
//!   The driver's production run is the waste-free variant of the same kernels, which keeps three
//!   states per ancestor.
//! - The chain routes run the engine's single-chain runners, one chain after another. The driver
//!   runs its NUTS chains together with a pooled warmup metric, and adds a global `q₀`
//!   independence move; neither is shown.
//!
//! All evaluations, including Phase 1, the gate and the Tier-1 pilot, go through the atlas
//! `Oracle`. The shadow builds use a separate, uncounted oracle and exist only to label phases.

use crate::core::{DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::nmx::{DensityEvaluator, EvalOutcome, GradEvaluator, LocalOracle, NmxEval, NmxTarget, OracleError};
use crate::rng::Rng;
use crate::scene::{Ink, Scene};
use numenomics_algo::cascade::{
    evaluate_routing_gate, finalize_smc_particles, init_smc_prod_particle, mutate_smc_prod_particle,
    run_flattened_mams_chain, run_flattened_nuts_chain, run_smc_pilot_local, run_suwa_todo_pool_chain,
    run_tier0_particle, run_tier1_particle, select_cascade_route,
    smc_prod_reweight_and_resample, CascadeConfig, CascadeRoute, DefensiveMixture, RoutingGate, SmcParticle, SmcPlan,
};
use numenomics_algo::transform::{
    build_frozen_transform, stage_chain_id, AffineWhitening, FlattenedEvaluator, FrozenTransform, FunnelTransform,
    LocalChart, Phase1Options, QuadraticShear, STAGE_GATE_PILOT, STAGE_NUTS,
};
use numenomics_core::plan::InferencePlan;
use numenomics_core::rng::{PhaseDomain, Substream};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Draws per plan; the engine sizes `M_prod` and the SMC particle count from it.
const PLAN_DRAWS: usize = 256;
/// Queries revealed per Phase 1 replay micro-step.
const REVEAL_CHUNK: usize = 24;
/// Gate pilot particles revealed per micro-step.
const PILOT_CHUNK: usize = 16;
/// SMC production particles mutated per micro-step (twice as many are initialised).
const SMC_CHUNK: usize = 32;
/// One engine chain (flattened NUTS, MAMS or Suwa–Todo pool): warmup and kept draws.
const NUTS_WARMUP: usize = 300;
const NUTS_DRAWS: usize = 500;
/// Fresh `q₀` candidates per Suwa–Todo pool transition (the engine's `POOL_SIZE - 1`).
const POOL_FRESH: usize = 7;
/// Recent production particles kept for drawing.
const RECENT: usize = 48;

// ============================================================================
// Recording evaluator: forwards to the atlas oracle and logs every query
// ============================================================================

fn value(r: &EvalOutcome<f64>) -> f64 {
    match r {
        EvalOutcome::Finite(v) => *v,
        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    }
}

/// `[θ₁, θ₂, log p]` per query, in call order.
type Query = [f64; 3];

struct Recorder<'a, 'l> {
    inner: NmxEval<'a>,
    log: &'l mut Vec<Query>,
}

impl DensityEvaluator for Recorder<'_, '_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let r = self.inner.log_density(theta)?;
        self.log.push([theta[0], theta[1], value(&r)]);
        Ok(r)
    }
}

impl GradEvaluator for Recorder<'_, '_> {
    fn log_density_grad(&mut self, theta: &[f64], grad_out: &mut [f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let r = self.inner.log_density_grad(theta, grad_out)?;
        self.log.push([theta[0], theta[1], value(&r)]);
        Ok(r)
    }
}

fn phase1(o: &Oracle, seed: u64, funnel: bool, shear: bool) -> (Result<FrozenTransform, OracleError>, Vec<Query>) {
    let mut log = Vec::new();
    let desc = NmxTarget::new(o).descriptor();
    let opts = Phase1Options { enable_funnel_transform: funnel, enable_quadratic_shear: shear, max_evals: 0 };
    let r = {
        let mut rec = Recorder { inner: NmxTarget::new(o).eval(), log: &mut log };
        build_frozen_transform(&mut rec, &desc, seed, &opts)
    };
    (r, log)
}

// ============================================================================
// Phase 1 trace, split into the engine's sub-phases
// ============================================================================

const SEGMENTS: [&str; 6] = ["Scout", "Funnel probe", "Charting (L-BFGS)", "Whitening", "Basin audit", "Ridge shear"];

struct Trace {
    q: Vec<Query>,
    /// End index (exclusive) of each segment in `SEGMENTS`.
    ends: [usize; 6],
}

fn same(a: &Query, b: &Query) -> bool {
    a[0] == b[0] && a[1] == b[1]
}

fn close(a: &Query, b: &Query) -> bool {
    let tol = |x: f64, y: f64| (x - y).abs() <= 1e-8 * (1.0 + x.abs().max(y.abs()));
    tol(a[0], b[0]) && tol(a[1], b[1])
}

/// Whether four consecutive queries, in the funnel's `u` coordinates, are the engine's dense
/// Hessian stencil around one centre: `c + h₀e₀, c − h₀e₀, c + h₁e₁, c − h₁e₁` with each `h` in
/// the engine's `[1e-5, 1e-3]` range. L-BFGS iterates and audit ascents never line up like this.
fn is_stencil(u: &[[f64; 2]]) -> bool {
    if u.len() < 4 || !u[..4].iter().all(|p| finite2(*p)) {
        return false;
    }
    let scale = 1.0 + u[..4].iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let tol = 1e-8 * scale;
    let pair = |a: [f64; 2], b: [f64; 2], j: usize| {
        let h = 0.5 * (a[j] - b[j]);
        (a[1 - j] - b[1 - j]).abs() <= tol && h > 0.9e-5 && h < 1.1e-3 * scale
    };
    let mid = |a: [f64; 2], b: [f64; 2]| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    let (m0, m1) = (mid(u[0], u[1]), mid(u[2], u[3]));
    pair(u[0], u[1], 0) && pair(u[2], u[3], 1) && (m0[0] - m1[0]).abs() <= tol && (m0[1] - m1[1]).abs() <= tol
}

/// Label the real query log:
/// - toggling the funnel probe changes the run right after the scout, so the common prefix with
///   a shadow build is the scout; the toggled run's first chart query (a scout end point) marks
///   where charting starts in the real log;
/// - with the shear off, the real log minus the shadow log is the shear;
/// - charting ends at the first Hessian stencil (`is_stencil`). The engine whitens every mode it
///   kept in one block, then runs the basin audit, so the run of stencils is the whitening and
///   the rest up to the shear is the audit. Without an audit the stencils sit right before the
///   shear (or the end) and the audit segment is empty.
fn segment(o: &Oracle, seed: u64, funnel_on: bool, shear_on: bool, t: &FrozenTransform, q: Vec<Query>) -> Trace {
    let shadow = Oracle::new(o.target.clone());
    let (_, toggled) = phase1(&shadow, seed, !funnel_on, false);
    let scout_end = q.iter().zip(&toggled).take_while(|(a, b)| same(a, b)).count();
    let funnel_end = match (funnel_on, toggled.get(scout_end)) {
        // The real run probes the funnel; the toggled run went straight to charting.
        (true, Some(first_chart)) => {
            q[scout_end..].iter().position(|p| close(p, first_chart)).map_or(scout_end, |i| scout_end + i)
        }
        // Otherwise the real run's charting starts right after the scout.
        _ => scout_end,
    };
    let shear_start =
        (if shear_on { phase1(&shadow, seed, funnel_on, false).1.len().min(q.len()) } else { q.len() }).max(funnel_end);
    let u: Vec<[f64; 2]> = q[funnel_end..shear_start]
        .iter()
        .map(|p| {
            let v = t.funnel.inverse(&p[..2]);
            [v[0], v[1]]
        })
        .collect();
    let (whiten_start, whiten_end) = match (0..u.len().saturating_sub(3)).find(|&i| is_stencil(&u[i..])) {
        Some(i) => {
            let mut j = i;
            while j + 4 <= u.len() && is_stencil(&u[j..]) {
                j += 4;
            }
            (funnel_end + i, funnel_end + j)
        }
        None => (shear_start, shear_start),
    };
    Trace { ends: [scout_end, funnel_end, whiten_start, whiten_end, shear_start, q.len()], q }
}

/// A plan the engine can always sample from, used only if Phase 1 itself errors.
fn fallback_transform(o: &Oracle) -> FrozenTransform {
    let c = o.target.init_point();
    FrozenTransform {
        dim: 2,
        funnel: FunnelTransform::identity(2),
        affine: AffineWhitening::identity(2),
        shear: QuadraticShear::identity(2),
        charts: vec![LocalChart { center: c.to_vec(), scale: AffineWhitening::identity(2), weight: 1.0, mode_lp: 0.0 }],
        pathfinder_starts: Vec::new(),
        mode_converged: false,
        phase1_evals: 0,
        phase1_nonfinite: 0,
    }
}

fn fwd(t: &FrozenTransform, z: &[f64]) -> [f64; 2] {
    let (th, _) = t.forward(z);
    [th[0], th[1]]
}

fn finite2(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

/// Routes that run whole engine chains and replay their draws.
fn is_chain_route(r: CascadeRoute) -> bool {
    matches!(r, CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams | CascadeRoute::SuwaTodoPool)
}

fn shell_text(g: &RoutingGate) -> String {
    if g.shell_inconclusive {
        "inconclusive (no probe in support)".to_string()
    } else {
        format!("{:+.1} nats{}", g.shell_max_excess, if g.shell_flagged { " (flagged)" } else { "" })
    }
}

fn route_name(r: CascadeRoute) -> &'static str {
    match r {
        CascadeRoute::Tier0DefensiveIS => "Tier-0 defensive IS",
        CascadeRoute::Tier1RadialJetPoU => "Tier-1 radial jet IS",
        CascadeRoute::TemperedSmc => "Tempered SMC",
        CascadeRoute::FlattenedNuts => "Flattened NUTS",
        CascadeRoute::MicrocanonicalMams => "Flattened MAMS",
        CascadeRoute::SuwaTodoPool => "Suwa–Todo pool",
    }
}

// ============================================================================
// The sampler
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    Plan,
    Reveal,
    Frozen,
    Gate,
    Pilot(usize),
    Shell,
    Route,
    SmcPilot,
    Produce,
}

struct Smc {
    plan: SmcPlan,
    particles: Vec<SmcParticle>,
    round: u64,
    /// Temperature step being run (0 = initialising particles).
    t: usize,
    /// Next particle to initialise or mutate.
    next: usize,
    /// Whether step `t` has been reweighted and resampled.
    resampled: bool,
    log_z: f64,
    last_log_z: Option<f64>,
}

/// One engine chain at a time, replayed draw by draw.
struct ChainReplay {
    queue: VecDeque<[f64; 2]>,
    chain: usize,
    divergences: u64,
    step_size: f64,
    path: Vec<f64>,
    /// Suwa–Todo pool only: the fresh `q₀` candidates of the transition just replayed, `[θ₁, θ₂]*`.
    pool: Vec<f64>,
    /// Suwa–Todo pool only: transitions replayed, and how many moved to a fresh candidate.
    pool_steps: u64,
    pool_moves: u64,
}

pub struct Cascade {
    stage: Stage,
    seed: u64,
    plan: InferencePlan,
    config: CascadeConfig,
    transforms_on: bool,
    bounds: [f64; 4],
    draws: Draws,
    phase_label: String,
    phase_tone: Tone,
    note: String,
    // Phase 1
    transform: Option<FrozenTransform>,
    trace: Option<Trace>,
    cursor: usize,
    // Phase 2
    gate: Option<RoutingGate>,
    /// Gate pilot particles `[θ₁, θ₂, w]`, `w` relative to the best pilot weight.
    pilot: Vec<f64>,
    /// Best raw pilot log-weight; production weights are reported relative to it.
    pilot_lw_max: f64,
    /// Largest gap between a re-drawn pilot particle and the point the engine queried.
    pilot_mismatch: f64,
    shown_pilot: usize,
    shell: Vec<f64>,
    tier1_probe: Vec<f64>,
    route: Option<CascadeRoute>,
    // Phase 3
    particle: u64,
    recent: Vec<f64>,
    smc: Option<Smc>,
    nuts: Option<ChainReplay>,
}

impl Cascade {
    /// `params[0]`: route override (0 auto, 1 Tier-0 IS, 2 Tier-1 radial, 3 SMC, 4 NUTS, 5 MAMS,
    /// 6 Suwa–Todo pool).
    /// `params[1]`: 1 enables the funnel probe and ridge shear, 0 keeps only whitening.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let force_route = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(1) => Some(CascadeRoute::Tier0DefensiveIS),
            Some(2) => Some(CascadeRoute::Tier1RadialJetPoU),
            Some(3) => Some(CascadeRoute::TemperedSmc),
            Some(4) => Some(CascadeRoute::FlattenedNuts),
            Some(5) => Some(CascadeRoute::MicrocanonicalMams),
            Some(6) => Some(CascadeRoute::SuwaTodoPool),
            _ => None,
        };
        let transforms_on = !params[1].is_finite() || params[1] >= 0.5;
        let seed = rng.next_u64();
        let config = CascadeConfig {
            force_route,
            enable_funnel_transform: transforms_on,
            enable_quadratic_shear: transforms_on,
            ..CascadeConfig::default()
        };
        Self {
            stage: Stage::Plan,
            seed,
            plan: InferencePlan::nuts(1, NUTS_WARMUP, PLAN_DRAWS, seed),
            config,
            transforms_on,
            bounds: o.target.bounds(),
            draws: Draws::new(DrawKind::Weighted),
            phase_label: "Ready".into(),
            phase_tone: Tone::Idle,
            note: String::new(),
            transform: None,
            trace: None,
            cursor: 0,
            gate: None,
            pilot: Vec::new(),
            pilot_lw_max: 0.0,
            pilot_mismatch: 0.0,
            shown_pilot: 0,
            shell: Vec::new(),
            tier1_probe: Vec::new(),
            route: None,
            particle: 0,
            recent: Vec::new(),
            smc: None,
            nuts: None,
        }
    }

    pub fn route(&self) -> Option<CascadeRoute> {
        self.route
    }

    pub fn transform(&self) -> Option<&FrozenTransform> {
        self.transform.as_ref()
    }

    fn set_phase(&mut self, label: impl Into<String>, tone: Tone) {
        self.phase_label = label.into();
        self.phase_tone = tone;
    }

    // ---------------- Phase 1 ----------------

    fn do_plan(&mut self, o: &Oracle) -> bool {
        let (r, q) = phase1(o, self.seed, self.transforms_on, self.transforms_on);
        let t = r.unwrap_or_else(|e| {
            self.note = format!("engine Phase 1 failed ({e}); using an identity plan");
            fallback_transform(o)
        });
        self.trace = Some(segment(o, self.seed, self.transforms_on, self.transforms_on, &t, q));
        self.transform = Some(t);
        self.cursor = 0;
        self.stage = Stage::Reveal;
        self.set_phase("Phase 1: the engine built the frozen plan; replaying its queries", Tone::Active);
        false
    }

    fn do_reveal(&mut self) -> bool {
        let trace = self.trace.as_ref().expect("trace");
        let n = trace.q.len();
        let Some(seg) = trace.ends.iter().position(|&e| self.cursor < e) else {
            self.stage = Stage::Frozen;
            return false;
        };
        let end = trace.ends[seg];
        let seg_len = end - if seg == 0 { 0 } else { trace.ends[seg - 1] };
        self.cursor = (self.cursor + REVEAL_CHUNK).min(end);
        if self.cursor >= n {
            self.stage = Stage::Frozen;
        }
        self.set_phase(format!("{}: {} engine queries", SEGMENTS[seg], seg_len), Tone::Active);
        false
    }

    fn do_frozen(&mut self) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let k = t.charts.len();
        let label = if k > 1 {
            format!("T frozen with {k} charts; q₀ is a {k}-chart defensive mixture")
        } else if !t.shear.is_identity() {
            "T = T_nc ∘ T_aff ∘ T_qtm frozen; the grid is T applied to a z-grid".to_string()
        } else {
            "T frozen; the grid is T applied to a regular z-grid".to_string()
        };
        self.set_phase(label, Tone::Good);
        self.stage = Stage::Gate;
        false
    }

    // ---------------- Phase 2 ----------------

    fn do_gate(&mut self, o: &Oracle) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let mut log = Vec::new();
        let gate = {
            let mut rec = Recorder { inner: NmxTarget::new(o).eval(), log: &mut log };
            let mut flat = FlattenedEvaluator::new(&mut rec, t);
            evaluate_routing_gate(&mut flat, t, &self.plan, &self.config)
        };
        match gate {
            Ok(g) => {
                // Re-draw the gate's own particles from the engine's mixture and substreams and
                // attach the recorded densities, so the dots are exactly what the gate scored.
                let q0 = DefensiveMixture::new(t);
                let mut k = 0;
                for i in 0..g.m_gate {
                    let mut s = Substream::new(self.seed, PhaseDomain::Pilot, stage_chain_id(STAGE_GATE_PILOT, 0), i as u64);
                    let z = q0.sample(&mut s);
                    let (th, ld) = t.forward(&z);
                    let queried = z.iter().chain(&th).all(|v| v.is_finite()) && ld.is_finite();
                    let lp = if queried && k < log.len() {
                        k += 1;
                        let gap = (log[k - 1][0] - th[0]).abs().max((log[k - 1][1] - th[1]).abs());
                        self.pilot_mismatch = self.pilot_mismatch.max(gap);
                        log[k - 1][2]
                    } else {
                        f64::NEG_INFINITY
                    };
                    self.pilot.extend_from_slice(&[th[0], th[1], lp + ld - q0.log_density(&z)]);
                }
                for p in &log[k..] {
                    self.shell.extend_from_slice(&[p[0], p[1]]);
                }
                let mx = self.pilot.chunks(3).map(|c| c[2]).filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
                self.pilot_lw_max = if mx.is_finite() { mx } else { 0.0 };
                for c in self.pilot.chunks_mut(3) {
                    c[2] = if c[2].is_finite() { (c[2] - self.pilot_lw_max).exp() } else { 0.0 };
                }
                self.set_phase(format!("Gate: {} independent pilot draws from q₀", g.m_gate), Tone::Active);
                self.gate = Some(g);
                self.stage = Stage::Pilot(0);
            }
            Err(e) => {
                self.note = format!("routing gate failed ({e})");
                self.stage = Stage::Route;
            }
        }
        false
    }

    fn do_pilot(&mut self, c: usize) -> bool {
        let total = self.pilot.len() / 3;
        self.shown_pilot = ((c + 1) * PILOT_CHUNK).min(total);
        self.set_phase(format!("Gate pilot: {}/{} particles weighted", self.shown_pilot, total), Tone::Active);
        self.stage = if self.shown_pilot >= total { Stage::Shell } else { Stage::Pilot(c + 1) };
        false
    }

    fn do_shell(&mut self) -> bool {
        let g = self.gate.as_ref().expect("gate");
        let tone = if g.tier0_passed { Tone::Good } else { Tone::Warning };
        let label = format!(
            "Gate {}: safe k̂ = {:.2}, ESS/M = {:.2}, outer shells {}",
            if g.tier0_passed { "passed" } else { "failed" },
            g.k_hat_safe,
            g.min_eff,
            shell_text(g)
        );
        self.set_phase(label, tone);
        self.stage = Stage::Route;
        false
    }

    fn do_route(&mut self, o: &Oracle) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let route = match &self.gate {
            Some(g) => {
                let mut log = Vec::new();
                let r = {
                    let mut rec = Recorder { inner: NmxTarget::new(o).eval(), log: &mut log };
                    let mut flat = FlattenedEvaluator::new(&mut rec, t);
                    select_cascade_route(&mut flat, t, g, &self.plan, &self.config)
                };
                for p in &log {
                    self.tier1_probe.extend_from_slice(&[p[0], p[1]]);
                }
                r.unwrap_or_else(|e| {
                    self.note = format!("route selection failed ({e}); defaulting to Tier-0");
                    CascadeRoute::Tier0DefensiveIS
                })
            }
            None => self.config.force_route.unwrap_or(CascadeRoute::Tier0DefensiveIS),
        };
        self.begin_route(route);
        if route == CascadeRoute::TemperedSmc {
            self.stage = Stage::SmcPilot;
        }
        false
    }

    fn begin_route(&mut self, route: CascadeRoute) {
        self.route = Some(route);
        self.draws = Draws::new(if is_chain_route(route) { DrawKind::Markov } else { DrawKind::Weighted });
        self.recent.clear();
        self.stage = Stage::Produce;
        let why = if self.config.force_route.is_some() {
            "forced"
        } else if !self.tier1_probe.is_empty() {
            "after the Tier-1 radial pilot"
        } else {
            "from the gate"
        };
        self.set_phase(format!("Route: {} ({why})", route_name(route)), Tone::Good);
    }

    /// Any engine error in production falls back to Tier-0 defensive IS, which cannot fail.
    fn fall_back(&mut self, what: &str, e: OracleError) {
        self.note = format!("{what} failed ({e}); fell back to Tier-0");
        self.smc = None;
        self.nuts = None;
        self.begin_route(CascadeRoute::Tier0DefensiveIS);
    }

    fn do_smc_pilot(&mut self, o: &Oracle) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let r = {
            let mut e = NmxTarget::new(o).eval();
            let mut flat = FlattenedEvaluator::new(&mut e, t);
            run_smc_pilot_local(&mut flat, t, &self.plan, &self.config)
        };
        match r {
            // The engine never jumps blindly to β = 1: an incomplete ladder escalates to NUTS.
            Ok(plan) if !plan.complete => {
                let beta = plan.ladder.last().copied().unwrap_or(0.0);
                self.note = format!("SMC pilot ladder stopped at β = {beta:.3}; the engine escalates to flattened NUTS");
                self.begin_route(CascadeRoute::FlattenedNuts);
            }
            Ok(plan) => {
                let steps = plan.ladder.len() - 1;
                self.set_phase(format!("SMC pilot froze a {steps}-step temperature ladder"), Tone::Secondary);
                self.smc = Some(Smc {
                    plan,
                    particles: Vec::new(),
                    round: 0,
                    t: 0,
                    next: 0,
                    resampled: false,
                    log_z: 0.0,
                    last_log_z: None,
                });
                self.stage = Stage::Produce;
            }
            Err(e) => self.fall_back("SMC pilot", e),
        }
        false
    }

    // ---------------- Phase 3 ----------------

    /// Raw importance weights, as the engine's weighted archive stores them, relative to the
    /// best gate pilot weight so the numbers stay in floating-point range.
    fn push_weighted(&mut self, th: [f64; 2], lw: f64) {
        let w = if lw.is_finite() { (lw - self.pilot_lw_max).clamp(-700.0, 700.0).exp() } else { 0.0 };
        if finite2(th) {
            self.draws.push(th, w);
            self.recent.extend_from_slice(&[th[0], th[1], w]);
            if self.recent.len() > 3 * RECENT {
                self.recent.drain(..3);
            }
        }
    }

    fn do_produce(&mut self, o: &Oracle) -> bool {
        let route = self.route.expect("route");
        match route {
            CascadeRoute::Tier0DefensiveIS | CascadeRoute::Tier1RadialJetPoU => {
                let t = self.transform.as_ref().expect("transform");
                let r = {
                    let mut e = NmxTarget::new(o).eval();
                    let mut flat = FlattenedEvaluator::new(&mut e, t);
                    if route == CascadeRoute::Tier0DefensiveIS {
                        run_tier0_particle(&mut flat, t, self.seed, self.particle)
                    } else {
                        run_tier1_particle(&mut flat, t, self.seed, self.particle)
                    }
                };
                match r {
                    Ok((th, lw)) => {
                        self.particle += 1;
                        self.push_weighted([th[0], th[1]], lw);
                        let m = self.gate.as_ref().map_or(0, |g| g.m_prod);
                        self.set_phase(format!("{}: particle {} (engine planned M = {m})", route_name(route), self.particle), Tone::Active);
                    }
                    Err(e) => {
                        self.fall_back(route_name(route), e);
                        return false;
                    }
                }
                true
            }
            CascadeRoute::TemperedSmc => self.smc_step(o),
            CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams | CascadeRoute::SuwaTodoPool => {
                self.chain_step(o, route)
            }
        }
    }

    fn smc_step(&mut self, o: &Oracle) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let Some(smc) = self.smc.as_mut() else {
            self.stage = Stage::SmcPilot;
            return false;
        };
        let q0 = DefensiveMixture::new(t);
        // Round 0 is exactly the engine's production run; later rounds use derived seeds.
        let seed = self.seed.wrapping_add(smc.round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = smc.plan.n_prod;
        let steps = smc.plan.ladder.len() - 1;
        let mut e = NmxTarget::new(o).eval();
        let mut flat = FlattenedEvaluator::new(&mut e, t);
        if smc.t == 0 {
            if smc.next == 0 {
                smc.particles.clear();
                smc.log_z = 0.0;
            }
            let end = (smc.next + 2 * SMC_CHUNK).min(n);
            for i in smc.next..end {
                match init_smc_prod_particle(&mut flat, &q0, 2, seed, i as u64) {
                    Ok(p) => smc.particles.push(p),
                    Err(err) => {
                        self.fall_back("SMC init", err);
                        return false;
                    }
                }
            }
            smc.next = end;
            let label = format!("SMC round {}: {end}/{n} fresh particles from q₀", smc.round + 1);
            if end >= n {
                smc.t = 1;
                smc.next = 0;
                smc.resampled = false;
            }
            self.set_phase(label, Tone::Active);
            return false;
        }
        let (bp, bt, eps) = (smc.plan.ladder[smc.t - 1], smc.plan.ladder[smc.t], smc.plan.step_sizes[smc.t - 1]);
        if !smc.resampled {
            match smc_prod_reweight_and_resample(&mut smc.particles, &q0, seed, smc.t, steps, bp, bt) {
                Ok(inc) => smc.log_z += inc,
                Err(_) => {
                    // Every particle lost its weight; the engine reports this as an error.
                    // Start a fresh round.
                    smc.round += 1;
                    smc.t = 0;
                    smc.next = 0;
                    return false;
                }
            }
            smc.resampled = true;
            let label = format!("SMC β = {bt:.3}: reweight and resample (step {}/{steps})", smc.t);
            self.set_phase(label, Tone::Warning);
            return false;
        }
        let end = (smc.next + SMC_CHUNK).min(smc.particles.len());
        for i in smc.next..end {
            if let Err(err) = mutate_smc_prod_particle(&mut flat, &q0, &mut smc.particles[i], seed, smc.t, i as u64, bt, eps) {
                self.fall_back("SMC mutation", err);
                return false;
            }
        }
        smc.next = end;
        if end < smc.particles.len() {
            let label = format!("SMC β = {bt:.3}: HMC moves {end}/{}", smc.particles.len());
            self.set_phase(label, Tone::Active);
            return false;
        }
        smc.next = 0;
        smc.resampled = false;
        if smc.t < steps {
            smc.t += 1;
            let label = format!("SMC β = {bt:.3} reached (step {}/{steps})", smc.t - 1);
            self.set_phase(label, Tone::Active);
            return false;
        }
        let (xy, _) = finalize_smc_particles(&smc.particles, t);
        smc.last_log_z = Some(smc.log_z);
        smc.round += 1;
        smc.t = 0;
        let label = format!("SMC round {} done: {n} unit-weight particles, log Ẑ = {:.2}", smc.round, smc.log_z);
        for c in xy.chunks(2) {
            if c[0].is_finite() && c[1].is_finite() {
                self.draws.push([c[0], c[1]], 1.0);
            }
        }
        self.set_phase(label, Tone::Good);
        true
    }

    fn chain_step(&mut self, o: &Oracle, route: CascadeRoute) -> bool {
        let t = self.transform.as_ref().expect("transform");
        let nuts = self.nuts.get_or_insert_with(|| ChainReplay {
            queue: VecDeque::new(),
            chain: 0,
            divergences: 0,
            step_size: f64::NAN,
            path: Vec::new(),
            pool: Vec::new(),
            pool_steps: 0,
            pool_moves: 0,
        });
        if nuts.queue.is_empty() {
            let mut e = NmxTarget::new(o).eval();
            let run = match route {
                CascadeRoute::MicrocanonicalMams => {
                    run_flattened_mams_chain(&mut e, t, nuts.chain, NUTS_WARMUP, NUTS_DRAWS, self.seed)
                }
                CascadeRoute::SuwaTodoPool => {
                    run_suwa_todo_pool_chain(&mut e, t, nuts.chain, NUTS_WARMUP, NUTS_DRAWS, self.seed)
                }
                _ => run_flattened_nuts_chain(&mut e, t, nuts.chain, NUTS_WARMUP, NUTS_DRAWS, self.seed, &self.config.nuts),
            };
            match run {
                Ok((out, _, _, _)) => {
                    nuts.chain += 1;
                    nuts.divergences += out.n_divergent;
                    nuts.step_size = out.final_step_size;
                    nuts.path.clear();
                    nuts.pool.clear();
                    nuts.queue.extend(out.draws.chunks(2).map(|c| [c[0], c[1]]));
                    let label = format!(
                        "Engine ran {} chain {} in z: {NUTS_WARMUP} warmup + {NUTS_DRAWS} draws",
                        route_name(route),
                        nuts.chain
                    );
                    self.set_phase(label, Tone::Secondary);
                    return false;
                }
                Err(err) => {
                    self.fall_back(route_name(route), err);
                    return false;
                }
            }
        }
        let step = NUTS_DRAWS - nuts.queue.len();
        let th = nuts.queue.pop_front().expect("queued draw");
        if route == CascadeRoute::SuwaTodoPool {
            // The engine keys production transition `step` of chain `c` by this substream and
            // draws its seven fresh candidates from q₀ first.
            let q0 = DefensiveMixture::new(t);
            let id = stage_chain_id(STAGE_NUTS, (nuts.chain - 1) as u32);
            let mut s = Substream::new(self.seed, PhaseDomain::Production, id, step as u64);
            nuts.pool.clear();
            for _ in 0..POOL_FRESH {
                let c = fwd(t, &q0.sample(&mut s));
                if finite2(c) {
                    nuts.pool.extend_from_slice(&c);
                }
            }
            let m = nuts.path.len();
            nuts.pool_steps += 1;
            if m >= 2 && (nuts.path[m - 2] != th[0] || nuts.path[m - 1] != th[1]) {
                nuts.pool_moves += 1;
            }
        }
        nuts.path.extend_from_slice(&th);
        if nuts.path.len() > 2 * RECENT {
            nuts.path.drain(..2);
        }
        let label = format!("{} chain {}: draw {}/{NUTS_DRAWS}", route_name(route), nuts.chain, step + 1);
        if finite2(th) {
            self.draws.push(th, 1.0);
        }
        self.set_phase(label, Tone::Active);
        true
    }

    /// The itinerary shown under the sheet: `(label, state)` with state 0 = ahead, 1 = now,
    /// 2 = done, 3 = skipped (the engine spent no queries there).
    fn itinerary(&self) -> Vec<(String, u8)> {
        let mut out = Vec::with_capacity(9);
        let frozen = !matches!(self.stage, Stage::Plan | Stage::Reveal);
        for (i, name) in ["Scout", "Funnel probe", "Charting", "Whitening", "Basin audit", "Ridge shear"].iter().enumerate() {
            let state = match &self.trace {
                None => 0,
                Some(tr) => {
                    let start = if i == 0 { 0 } else { tr.ends[i - 1] };
                    if tr.ends[i] == start {
                        3
                    } else if frozen || self.cursor >= tr.ends[i] {
                        2
                    } else if self.cursor >= start {
                        1
                    } else {
                        0
                    }
                }
            };
            out.push((name.to_string(), state));
        }
        let gate = match self.stage {
            Stage::Plan | Stage::Reveal | Stage::Frozen => 0,
            Stage::Gate | Stage::Pilot(_) | Stage::Shell => 1,
            _ => 2,
        };
        out.push(("Pilot gate".to_string(), gate));
        let producing = matches!(self.stage, Stage::Produce) && self.route.is_some();
        let routing = matches!(self.stage, Stage::Route | Stage::SmcPilot);
        out.push(("Route".to_string(), if producing { 2 } else if routing { 1 } else { 0 }));
        let last = self.route.filter(|_| producing).map_or("Production", route_name);
        out.push((last.to_string(), u8::from(producing)));
        out
    }

    // ---------------- Drawing ----------------

    /// Map a z-polyline through T and draw it, split wherever it leaves a wide box.
    fn mapped_line(&self, s: &mut Scene, t: &FrozenTransform, zs: &[[f64; 2]], ink: Ink, width: f64, alpha: f64) {
        let b = self.bounds;
        let (w, h) = (b[1] - b[0], b[3] - b[2]);
        let inside = |p: [f64; 2]| finite2(p) && p[0] > b[0] - w && p[0] < b[1] + w && p[1] > b[2] - h && p[1] < b[3] + h;
        let mut cur: Vec<f64> = Vec::new();
        for z in zs {
            let th = fwd(t, z);
            if inside(th) {
                cur.extend_from_slice(&th);
            } else {
                if cur.len() >= 4 {
                    s.path(ink, &cur, width, alpha);
                }
                cur.clear();
            }
        }
        if cur.len() >= 4 {
            s.path(ink, &cur, width, alpha);
        }
    }

    /// The engine's frozen map applied to a regular grid in `[lo, hi]` (z-coordinates).
    fn draw_grid(&self, s: &mut Scene, t: &FrozenTransform, lo: [f64; 2], hi: [f64; 2]) {
        let (n_lines, n_pts) = (13, 48);
        let at = |a: f64, b: f64| [lo[0] + (hi[0] - lo[0]) * a, lo[1] + (hi[1] - lo[1]) * b];
        for i in 0..n_lines {
            let f = i as f64 / (n_lines - 1) as f64;
            let alpha = if i == n_lines / 2 { 0.55 } else { 0.25 };
            let row: Vec<[f64; 2]> = (0..n_pts).map(|j| at(j as f64 / (n_pts - 1) as f64, f)).collect();
            let col: Vec<[f64; 2]> = (0..n_pts).map(|j| at(f, j as f64 / (n_pts - 1) as f64)).collect();
            self.mapped_line(s, t, &row, Ink::Frame, 1.0, alpha);
            self.mapped_line(s, t, &col, Ink::Frame, 1.0, alpha);
        }
    }

    /// For K = 1 the grid is T applied to z ∈ [-3, 3]². For K > 1 there is no global whitening,
    /// so if T_nc is present the grid is T_nc applied to the viewport's own u-box.
    fn draw_frozen_grid(&self, s: &mut Scene, t: &FrozenTransform) {
        if t.charts.len() == 1 {
            self.draw_grid(s, t, [-3.0, -3.0], [3.0, 3.0]);
        } else if !t.funnel.is_identity() {
            self.draw_funnel_grid(s, t);
        }
    }

    fn draw_funnel_grid(&self, s: &mut Scene, t: &FrozenTransform) {
        let only_nc = FrozenTransform {
            affine: AffineWhitening::identity(2),
            shear: QuadraticShear::identity(2),
            ..t.clone()
        };
        let b = self.bounds;
        // The child's u-range at the viewport's widest point: invert both corners.
        let mut lo = [b[0], b[2]];
        let mut hi = [b[1], b[3]];
        for c in &t.funnel.children {
            let mut span: f64 = 0.0;
            for y in [b[2], b[3], 0.5 * (b[2] + b[3])] {
                for x in [b[0], b[1]] {
                    let mut p = [0.0; 2];
                    p[c.parent_idx] = if c.parent_idx == 1 { y } else { x };
                    p[c.child_idx] = if c.child_idx == 0 { x } else { y };
                    span = span.max(t.funnel.inverse(&p)[c.child_idx].abs());
                }
            }
            let span = span.clamp(1.0, 3.0);
            lo[c.child_idx] = -span;
            hi[c.child_idx] = span;
        }
        self.draw_grid(s, &only_nc, lo, hi);
    }

    /// Each chart's 1σ and 2σ contours of q₀ (centre + S·circle), pushed through T.
    fn draw_charts(&self, s: &mut Scene, t: &FrozenTransform) {
        for ch in &t.charts {
            for (r, alpha) in [(1.0, 0.75), (2.0, 0.4)] {
                let pts: Vec<[f64; 2]> = (0..=48)
                    .map(|j| {
                        let a = 2.0 * PI * j as f64 / 48.0;
                        let e = ch.scale.apply_linear(&[r * a.cos(), r * a.sin()]);
                        [ch.center[0] + e[0], ch.center[1] + e[1]]
                    })
                    .collect();
                self.mapped_line(s, t, &pts, Ink::Frame, 1.4, alpha * (0.5 + 0.5 * ch.weight.sqrt()));
            }
            let c = fwd(t, &ch.center);
            if finite2(c) {
                s.ring(Ink::Accept, c, 6.0, 0.9);
            }
        }
    }

    fn draw_trace(&self, s: &mut Scene, faded: bool) {
        let Some(tr) = &self.trace else { return };
        let shown = self.cursor.min(tr.q.len());
        let a = if faded { 0.2 } else { 0.85 };
        let mut start = 0;
        for (seg, &end) in tr.ends.iter().enumerate() {
            let stop = end.min(shown);
            if stop > start {
                let xy: Vec<f64> = tr.q[start..stop]
                    .iter()
                    .filter(|p| p[0].is_finite() && p[1].is_finite())
                    .flat_map(|p| [p[0], p[1]])
                    .collect();
                match seg {
                    0 => {
                        s.path(Ink::Secondary, &xy, 1.2, a * 0.6);
                        s.dots(Ink::Secondary, &xy, 2.2, a);
                    }
                    1 => s.dots(Ink::Focus, &xy, 2.6, a),
                    2 => {
                        s.path(Ink::Primary, &xy, 1.0, a * 0.45);
                        s.dots(Ink::Primary, &xy, 1.8, a);
                    }
                    3 => s.dots(Ink::Accept, &xy, 3.0, a),
                    4 => s.dots(Ink::Frame, &xy, 2.0, a * 0.8),
                    _ => s.dots(Ink::Ghost, &xy, 2.4, a),
                }
            }
            start = start.max(end);
        }
    }
}

impl Sampler for Cascade {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Plan => self.do_plan(o),
            Stage::Reveal => self.do_reveal(),
            Stage::Frozen => self.do_frozen(),
            Stage::Gate => self.do_gate(o),
            Stage::Pilot(c) => self.do_pilot(c),
            Stage::Shell => self.do_shell(),
            Stage::Route => self.do_route(o),
            Stage::SmcPilot => self.do_smc_pilot(o),
            Stage::Produce => self.do_produce(o),
        }
    }

    fn phase(&self) -> Phase {
        Phase::new(self.phase_label.clone(), self.phase_tone)
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Route", self.route.map_or_else(|| "planning".to_string(), |r| route_name(r).to_string())));
        let frozen = !matches!(self.stage, Stage::Plan | Stage::Reveal);
        if let (Some(t), true) = (&self.transform, frozen) {
            out.push(Metric::new("Charts K", t.charts.len().to_string()));
            let funnel = if t.funnel.children.is_empty() {
                "none".to_string()
            } else {
                let parts: Vec<String> = t
                    .funnel
                    .children
                    .iter()
                    .map(|c| format!("x{} scales x{}, α {:.2}", c.parent_idx + 1, c.child_idx + 1, c.alpha))
                    .collect();
                parts.join("; ")
            };
            out.push(Metric::new("Funnel T_nc", funnel));
            let shear = if !t.shear.is_identity() {
                format!("on, ρ {:.2} → {:.2}", t.shear.rho_before, t.shear.rho_after)
            } else if self.transforms_on {
                "off".to_string()
            } else {
                "disabled".to_string()
            };
            out.push(Metric::new("Ridge shear", shear));
            out.push(Metric::new("Phase 1 evals", t.phase1_evals.to_string()));
        }
        if let (Some(g), false) = (&self.gate, matches!(self.stage, Stage::Gate | Stage::Pilot(_))) {
            out.push(Metric::new("Pilot k̂ (safe)", format!("{:.2} ({:.2})", g.k_hat, g.k_hat_safe)));
            out.push(Metric::new("Pilot ESS/M", format!("{:.2}", g.min_eff)));
            out.push(Metric::new("Shell audit", shell_text(g)));
            out.push(Metric::new("Tier-0 gate", if g.tier0_passed { "passed" } else { "failed" }));
        }
        match self.route {
            Some(CascadeRoute::Tier0DefensiveIS | CascadeRoute::Tier1RadialJetPoU) => {
                if let Some(g) = &self.gate {
                    out.push(Metric::new("Planned M", g.m_prod.to_string()));
                }
            }
            Some(CascadeRoute::TemperedSmc) => {
                if let Some(smc) = &self.smc {
                    out.push(Metric::new("Ladder", format!("{} temperatures", smc.plan.ladder.len())));
                    out.push(Metric::new("Particles", smc.plan.n_prod.to_string()));
                    if let Some(z) = smc.last_log_z {
                        out.push(Metric::new("log Ẑ", format!("{z:.2}")));
                    }
                }
            }
            Some(CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams) => {
                if let Some(n) = &self.nuts {
                    out.push(Metric::new("Step size ε", format!("{:.3}", n.step_size)));
                    out.push(Metric::new("Divergences", n.divergences.to_string()));
                }
            }
            Some(CascadeRoute::SuwaTodoPool) => {
                if let Some(n) = &self.nuts {
                    out.push(Metric::new("Pool", format!("current + {POOL_FRESH} fresh from q₀")));
                    if n.pool_steps > 0 {
                        let rate = 100.0 * n.pool_moves as f64 / n.pool_steps as f64;
                        out.push(Metric::new("Moved to a fresh candidate", format!("{rate:.0}%")));
                    }
                }
            }
            None => {}
        }
        if !self.note.is_empty() {
            out.push(Metric::new("Note", self.note.clone()));
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        self.itinerary()
    }

    fn scene(&self, s: &mut Scene) {
        let producing = matches!(self.stage, Stage::Produce);
        let frozen = !matches!(self.stage, Stage::Plan | Stage::Reveal);
        if let (Some(t), Some(tr)) = (&self.transform, &self.trace) {
            if frozen {
                self.draw_frozen_grid(s, t);
                if t.charts.len() > 1 {
                    self.draw_charts(s, t);
                } else {
                    let c = fwd(t, &t.charts[0].center);
                    if finite2(c) {
                        s.ring(Ink::Accept, c, 6.0, 0.9);
                    }
                }
            } else if self.cursor >= tr.ends[1] && !t.funnel.is_identity() {
                // Once the funnel probe has been replayed, show the engine's T_nc on its own.
                self.draw_funnel_grid(s, t);
                for c in &t.funnel.children {
                    let mut at = [0.5 * (self.bounds[0] + self.bounds[1]), 0.5 * (self.bounds[2] + self.bounds[3])];
                    at[c.parent_idx] = c.anchor_c;
                    s.label(Ink::Focus, at, format!("T_nc: x{} scales x{}", c.parent_idx + 1, c.child_idx + 1));
                }
            }
        }
        self.draw_trace(s, frozen);
        if !producing && self.shown_pilot > 0 {
            s.weighted_dots(Ink::Focus, &self.pilot[..3 * self.shown_pilot], 3.5, 0.9);
        }
        if matches!(self.stage, Stage::Route | Stage::SmcPilot) {
            let flagged = self.gate.as_ref().is_some_and(|g| g.shell_flagged);
            s.dots(if flagged { Ink::Reject } else { Ink::Ghost }, &self.shell, 2.6, 0.85);
        }
        if producing && self.draws.is_empty() && !self.tier1_probe.is_empty() {
            s.dots(Ink::Ghost, &self.tier1_probe, 1.8, 0.6);
        }
        match self.route {
            Some(CascadeRoute::Tier0DefensiveIS | CascadeRoute::Tier1RadialJetPoU) => {
                s.weighted_dots(Ink::Primary, &self.recent, 4.0, 1.0);
                let n = self.recent.len();
                if n >= 3 {
                    s.ring(Ink::Primary, [self.recent[n - 3], self.recent[n - 2]], 7.0, 1.0);
                }
            }
            Some(CascadeRoute::TemperedSmc) => {
                if let (Some(smc), Some(t)) = (&self.smc, &self.transform) {
                    let to_xy = |ps: &[SmcParticle]| -> Vec<f64> {
                        ps.iter().map(|p| fwd(t, &p.z)).filter(|th| finite2(*th)).flatten().collect()
                    };
                    s.dots(Ink::Primary, &to_xy(&smc.particles), 2.6, 0.85);
                    if smc.resampled && smc.next > 0 {
                        let lo = smc.next.saturating_sub(SMC_CHUNK);
                        s.dots(Ink::Focus, &to_xy(&smc.particles[lo..smc.next]), 3.2, 1.0);
                    }
                }
            }
            Some(CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams | CascadeRoute::SuwaTodoPool) => {
                if let Some(n) = &self.nuts {
                    let m = n.path.len();
                    if m >= 2 && !n.pool.is_empty() {
                        // The pool: every fresh candidate the engine weighed against the state.
                        let at = [n.path[m - 2], n.path[m - 1]];
                        let from = if m >= 4 { [n.path[m - 4], n.path[m - 3]] } else { at };
                        let spokes: Vec<f64> = n.pool.chunks(2).flat_map(|c| [from[0], from[1], c[0], c[1]]).collect();
                        s.segments(Ink::Focus, &spokes, 1.0, 0.35);
                        s.dots(Ink::Focus, &n.pool, 3.2, 0.9);
                    }
                    s.path(Ink::Secondary, &n.path, 1.4, 0.7);
                    let m = n.path.len();
                    if m >= 2 {
                        s.marker(Ink::Primary, [n.path[m - 2], n.path[m - 1]], 5.0);
                    }
                }
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId, ALL_TARGETS};

    fn run_until_route(id: TargetId, seed: u64) -> (Oracle, Cascade) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(seed);
        let mut c = Cascade::new(&o, [f64::NAN, f64::NAN], &mut rng);
        let mut guard = 0;
        while c.route.is_none() && guard < 5000 {
            c.step(&o, &mut rng);
            guard += 1;
        }
        assert!(c.route.is_some(), "{id:?}: no route after {guard} micro-steps");
        (o, c)
    }

    #[test]
    fn routes_by_target() {
        let mut lines = Vec::new();
        for &id in &ALL_TARGETS {
            let (o, c) = run_until_route(id, 11);
            let t = c.transform().unwrap();
            let g = c.gate.as_ref().unwrap();
            let tr = c.trace.as_ref().unwrap();
            lines.push(format!(
                "{:<14} {:<22} K={} funnel={} shear={} k̂={:.2} ess/M={:.2} shell={:+.1} evals={} segs={:?}",
                id.key(),
                route_name(c.route.unwrap()),
                t.charts.len(),
                t.funnel.children.len(),
                !t.shear.is_identity(),
                g.k_hat,
                g.min_eff,
                g.shell_max_excess,
                o.evals(),
                tr.ends
            ));
        }
        println!("{}", lines.join("\n"));
    }

    #[test]
    fn phase1_segments_are_ordered_and_cover_the_log() {
        for &id in &ALL_TARGETS {
            let (o, c) = run_until_route(id, 5);
            let tr = c.trace.as_ref().unwrap();
            let t = c.transform().unwrap();
            assert!(tr.ends[0] > 0, "{id:?}: empty scout");
            assert!(tr.ends.windows(2).all(|w| w[0] <= w[1]), "{id:?}: {:?}", tr.ends);
            assert_eq!(tr.ends[5], tr.q.len());
            assert_eq!(tr.q.len(), t.phase1_evals, "{id:?}: query log vs engine count");
            assert!(o.evals() as usize >= tr.q.len());
            // The whitening block is whole Hessian stencils, and there is one whenever the
            // engine's mode search converged (otherwise it may fall back to a diagonal fit).
            let whitening = tr.ends[3] - tr.ends[2];
            assert_eq!(whitening % 4, 0, "{id:?}: whitening is not whole stencils: {:?}", tr.ends);
            if t.mode_converged {
                assert!(whitening >= 4, "{id:?}: converged but no whitening stencil found: {:?}", tr.ends);
            }
            // An audit that admits a mode whitens it itself, so the first block can only be
            // smaller than the final chart count.
            assert!(whitening / 4 <= t.charts.len().max(1), "{id:?}: {:?} vs K = {}", tr.ends, t.charts.len());
        }
    }

    #[test]
    fn gate_pilot_replay_is_what_the_engine_scored() {
        for &id in &ALL_TARGETS {
            let (_, c) = run_until_route(id, 5);
            let g = c.gate.as_ref().unwrap();
            assert_eq!(c.pilot.len(), 3 * g.m_gate, "{id:?}");
            assert!(c.pilot_mismatch < 1e-9, "{id:?}: re-drawn pilot is {:.3e} off the engine's queries", c.pilot_mismatch);
            // The engine then probes 32 shell points; whatever the log holds beyond the pilot is
            // those (probes that leave the support are skipped by the flattened evaluator).
            assert!(c.shell.len() / 2 <= 32, "{id:?}: {} shell probes", c.shell.len() / 2);
        }
    }

    // The routes below are the engine's own decisions at v0.2 (see `routes_by_target`).
    #[test]
    fn simple_unimodal_targets_take_tier0() {
        for id in [TargetId::StiffGaussian, TargetId::Logistic] {
            let (_, c) = run_until_route(id, 11);
            assert_eq!(c.transform().unwrap().charts.len(), 1, "{id:?}");
            assert_eq!(c.route, Some(CascadeRoute::Tier0DefensiveIS), "{id:?}");
        }
    }

    #[test]
    fn separated_modes_get_one_chart_each() {
        for (id, modes) in [(TargetId::FourModes, 4), (TargetId::RingOfEight, 8)] {
            let (_, c) = run_until_route(id, 11);
            assert!(c.transform().unwrap().charts.len() >= modes, "{id:?}: K = {}", c.transform().unwrap().charts.len());
        }
    }

    #[test]
    fn funnel_coupling_is_found() {
        let (_, c) = run_until_route(TargetId::Funnel, 11);
        let f = &c.transform().unwrap().funnel;
        assert_eq!(f.children.len(), 1, "no T_nc on the funnel");
        assert_eq!((f.children[0].parent_idx, f.children[0].child_idx), (1, 0));
    }

    fn forced(id: TargetId, route: f64, draws: usize) -> (Oracle, Cascade) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(9);
        let mut c = Cascade::new(&o, [route, f64::NAN], &mut rng);
        let mut guard = 0;
        while c.draws.len() < draws && guard < 200_000 {
            c.step(&o, &mut rng);
            guard += 1;
        }
        assert!(c.draws.len() >= draws, "{id:?} route {route}: {} draws after {guard} steps ({})", c.draws.len(), c.note);
        (o, c)
    }

    #[test]
    fn every_forced_route_produces_draws() {
        for (code, route) in [
            (1.0, CascadeRoute::Tier0DefensiveIS),
            (2.0, CascadeRoute::Tier1RadialJetPoU),
            (4.0, CascadeRoute::FlattenedNuts),
            (5.0, CascadeRoute::MicrocanonicalMams),
            (6.0, CascadeRoute::SuwaTodoPool),
        ] {
            let (_, c) = forced(TargetId::Banana, code, 200);
            assert_eq!(c.route, Some(route), "{}", c.note);
            let st = c.itinerary();
            assert_eq!(st.len(), 9);
            assert_eq!(st[8], (route_name(route).to_string(), 1));
        }
        // SMC either completes its ladder or, as in the engine, escalates to flattened NUTS.
        let (_, c) = forced(TargetId::FourModes, 3.0, 200);
        assert!(matches!(c.route, Some(CascadeRoute::TemperedSmc | CascadeRoute::FlattenedNuts)), "{:?}", c.route);
    }

    #[test]
    fn pool_candidates_are_the_engines() {
        // Each replayed transition either stays or moves to one of the re-drawn q₀ candidates.
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(4);
        let mut c = Cascade::new(&o, [6.0, f64::NAN], &mut rng);
        let (mut prev, mut moves, mut seen) = (None::<[f64; 2]>, 0, 0);
        for _ in 0..20_000 {
            if !c.step(&o, &mut rng) {
                continue;
            }
            let n = c.nuts.as_ref().unwrap();
            let m = n.path.len();
            let now = [n.path[m - 2], n.path[m - 1]];
            if let Some(p) = prev {
                if p != now {
                    moves += 1;
                    let hit = n.pool.chunks(2).any(|q| (q[0] - now[0]).abs() < 1e-9 && (q[1] - now[1]).abs() < 1e-9);
                    assert!(hit, "draw {seen}: moved to {now:?}, not among the re-drawn candidates {:?}", n.pool);
                }
            }
            // A new chain starts from its own state.
            prev = (!n.queue.is_empty()).then_some(now);
            seen += 1;
            if seen >= 400 {
                break;
            }
        }
        assert!(moves > 50, "only {moves} moves in {seen} pool transitions");
    }

    fn tv_after(key: &str, n: u32) -> f64 {
        let mut e = crate::Engine::new(key, 1, "cascade", 5, f64::NAN, f64::NAN);
        let mut guard = 0;
        while e.sample_count() < n && guard < 5000 {
            e.step_draws(1);
            guard += 1;
        }
        e.tv_to_truth()
    }

    #[test]
    fn eight_schools_and_four_modes_reach_the_posterior() {
        let tv8 = tv_after("eight_schools", 1500);
        let tv4 = tv_after("four_modes", 1500);
        println!("TV eight_schools {tv8:.3}, four_modes {tv4:.3}");
        assert!(tv8 < 0.2, "eight schools TV {tv8:.3}");
        assert!(tv4 < 0.2, "four modes TV {tv4:.3}");
    }
}
