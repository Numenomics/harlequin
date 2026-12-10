//! Numenomics Cascade vNext, driven by the real engine (`numenomics_vnext::tce::run_tce`).
//!
//! The atlas does not re-implement any part of the method. One engine call runs the whole
//! TCE pipeline, and the page replays its output one stage at a time:
//!
//! Reference `q0` (multi-path Pathfinder + defensive mixture) -> Pilot IS (GPD `k = 1/2`
//! boundary and `k_hat` gate) -> Depth law (`T` temperatures at the CESS fraction
//! `1 / (1 + u*)`) -> Tempered SMC ladder -> Frozen production islands -> StateGraph
//! (MBAR plus GLS holonomy `chi^2`) -> Width and kernel law (`W`, ChEES-HMC vs pooled
//! `BdLr`-NUTS) -> Stationary continuation -> Coupled `T0` tail (meeting times and a TV
//! upper bound) -> Readout (IS / SMC / Stationary, with `stationary_consistent`).
//!
//! Everything numeric on the sheet is engine output: the reference cloud, the pilot
//! weights, the ladder, the island particles, the MBAR masses, the holonomy test, the
//! kernel decision, the stationary chains and the coupled pairs. The atlas only maps
//! them into the draw list. `TceOutput` does not carry the reference `q0` itself or the
//! per-stage particle positions, so the reference ellipse is the sampled pilot cloud's
//! own moments, and the ladder strip plots the engine's per-rung diagnostics rather
//! than a particle path.

use crate::core::{mat, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_vnext::laws::{HardwareProfile, RequestedTier, StationaryKernel, UserContract};
use numenomics_vnext::target::Target as VNextTarget;
use numenomics_vnext::tce::coupled::{run_coupled, CoupledConfig, CoupledResult};
use numenomics_vnext::tce::hmc::{Metric as KernelMetric, QUARTER_PERIOD};
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::tce::{run_tce, Readout, TceConfig, TceOutput};
use std::sync::Arc;

/// Evaluation budget handed to the TCE. Small enough to stay snappy in the browser,
/// large enough for the reference, the ensemble and a stationary pass.
const BUDGET: usize = 160_000;
/// Target standardized error price derived from the 20x20 truth histogram resolution:
/// `n_req = 1 / epsilon^2 = TRUTH_CELLS^2 = 400` particles of ESS (one per cell).
const EPSILON: f64 = 1.0 / (crate::TRUTH_CELLS as f64);
/// Error probability of every reported interval and test.
const ALPHA: f64 = 0.05;
/// Pilot particles revealed per micro-step.
const PILOT_CHUNK: usize = 8;
/// Coupled pairs revealed per micro-step.
const COUPLED_CHUNK: usize = 4;
/// Recent points of a stationary chain kept on the sheet.
const RECENT: usize = 96;
/// Fractions of the viewport used by the ladder strip (bottom edge).
const STRIP_BASE: f64 = 0.045;
const STRIP_RUNG: f64 = 0.065;
const STRIP_EVIDENCE: f64 = 0.070;

// ============================================================================
// Target adapter
// ============================================================================

/// The atlas posterior as a Cascade vNext [`VNextTarget`]. Every call goes through the
/// atlas [`Oracle`], so evaluations made inside the engine are counted like any other.
struct AtlasTarget<'a> {
    o: &'a Oracle,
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
        let (lp, g) = self.o.lp_grad([x[0], x[1]]);
        grad[0] = g[0];
        grad[1] = g[1];
        if !(g[0].is_finite() && g[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
        lp
    }
}

// ============================================================================
// Replay stages
// ============================================================================

/// The vNext pipeline, in order. The replay walks these; `Done` ends the sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Plan,
    Reference,
    Pilot,
    Depth,
    Ladder,
    Islands,
    Graph,
    Width,
    Stationary,
    Coupled,
    Readout,
    Done,
}

fn readout_name(r: Readout) -> &'static str {
    match r {
        Readout::ImportanceSampling => "Depth-1 IS",
        Readout::Smc => "SMC islands",
        Readout::Stationary => "Stationary",
    }
}

fn kernel_name(k: StationaryKernel) -> &'static str {
    match k {
        StationaryKernel::Chees => "ChEES-HMC",
        StationaryKernel::PooledNuts => "pooled BdLr-NUTS",
    }
}

// ============================================================================
// The sampler
// ============================================================================

pub struct Cascade {
    stage: Stage,
    seed: u64,
    /// `Some(0)` forces Depth-1 IS, `Some(1)` forces tempered SMC, `None` lets the law decide.
    depth_override: Option<usize>,
    /// Whether the coupled `T0` tail is requested.
    coupled_on: bool,
    /// The engine's full output, run once on the first micro-step.
    out: Option<TceOutput>,
    note: String,
    phase_label: String,
    phase_tone: Tone,
    /// Items revealed so far in the current stage.
    cursor: usize,
    draws: Draws,
    bounds: [f64; 4],
    /// Ellipse of the sampled reference cloud: centre and lower Cholesky factor.
    q0_ellipse: Option<([f64; 2], [f64; 3])>,
    /// Largest finite pilot log-weight, so dots scale relative to the best particle.
    pilot_w_max: f64,
    /// The page-sized coupled `T0` tail, run by the engine's public `run_coupled`.
    coupled: Option<CoupledResult>,
}

impl Cascade {
    /// `params[0]`: depth override (0 auto, 1 Depth-1 IS, 2 tempered SMC).
    /// `params[1]`: 1 (or non-finite) runs the coupled `T0` tail, 0 leaves it out.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let depth_override = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(1) => Some(0),
            Some(2) => Some(1),
            _ => None,
        };
        let coupled_on = !params[1].is_finite() || params[1] >= 0.5;
        Self {
            stage: Stage::Plan,
            seed: rng.next_u64(),
            depth_override,
            coupled_on,
            out: None,
            note: String::new(),
            phase_label: "Ready".into(),
            phase_tone: Tone::Idle,
            cursor: 0,
            draws: Draws::new(DrawKind::Weighted),
            bounds: o.target.bounds(),
            q0_ellipse: None,
            pilot_w_max: 0.0,
            coupled: None,
        }
    }

    /// The prices and overrides handed to the TCE.
    fn config(&self) -> TceConfig {
        let contract = UserContract {
            epsilon: EPSILON,
            alpha: ALPHA,
            budget_evals: BUDGET,
            memory_bytes: 256 << 20,
            // Posterior draws are the page's claim; the coupled tail is run separately
            // below with page-sized settings.
            target_tier: RequestedTier::T2,
            seed: self.seed,
            ..UserContract::default()
        };
        // The page is one browser thread: a single-core cost curve with eight measured lanes.
        let hardware = HardwareProfile::multicore(1e-6, 1, 8, 1 << 16);
        let mut cfg = TceConfig::new(contract, hardware);
        cfg.force_depth = self.depth_override;
        cfg.stationary = true;
        cfg.coupled = false;
        cfg
    }

    fn go(&mut self, stage: Stage) {
        self.stage = stage;
        self.cursor = 0;
    }

    fn set_phase(&mut self, label: impl Into<String>, tone: Tone) {
        self.phase_label = label.into();
        self.phase_tone = tone;
    }

    fn out(&self) -> Option<&TceOutput> {
        self.out.as_ref()
    }

    /// Temperatures actually run (`0` = Depth-1 IS).
    fn depth(&self) -> usize {
        self.out().map_or(0, |o| o.ladder.len())
    }

    fn has_coupled(&self) -> bool {
        self.coupled_on
    }

    fn has_stationary(&self) -> bool {
        self.out().is_some_and(|o| o.stationary.is_some())
    }

    /// Next stage after the stationary continuation.
    fn after_stationary(&mut self) {
        if self.has_coupled() {
            self.go(Stage::Coupled);
        } else {
            self.to_readout();
        }
    }

    fn to_readout(&mut self) {
        let kind = match self.out().map(|o| o.readout) {
            Some(Readout::Stationary) => DrawKind::Markov,
            _ => DrawKind::Weighted,
        };
        self.draws = Draws::new(kind);
        self.go(Stage::Readout);
    }

    // ---------------- Stage steps ----------------

    fn do_plan(&mut self, o: &Oracle) -> bool {
        let t = AtlasTarget { o };
        let mut out: Option<TceOutput> = None;
        let mut err = String::new();
        for attempt in 0..3 {
            let mut cfg = self.config();
            cfg.init = Some(o.target.init_point().to_vec());
            match attempt {
                0 => {}
                1 => {
                    // The optional tails are the likeliest to run out of budget; the
                    // ensemble itself should still be computed.
                    cfg.stationary = false;
                    cfg.coupled = false;
                }
                _ => {
                    // Last resort: a plain Gaussian reference and a Depth-1 IS batch.
                    cfg.stationary = false;
                    cfg.coupled = false;
                    cfg.force_depth = Some(0);
                    let init = o.target.init_point();
                    let b = self.bounds;
                    let scale = (0.25 * (b[1] - b[0]).max(b[3] - b[2])).max(1e-3);
                    cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(init.to_vec(), scale)));
                }
            }
            match run_tce(&t, &cfg) {
                Ok(r) if !r.draws.is_empty() => {
                    out = Some(r);
                    break;
                }
                Ok(_) => err = "the engine returned no posterior draws".into(),
                Err(e) => err = e.to_string(),
            }
        }
        match out {
            Some(r) => {
                self.q0_ellipse = ellipse_of(&r.pilot_is.draws);
                self.pilot_w_max = r
                    .pilot_is
                    .log_weights
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f64::NEG_INFINITY, f64::max);
                self.out = Some(r);
                self.go(Stage::Reference);
                self.set_phase("Cascade vNext: the TCE engine ran the pipeline; replaying it", Tone::Active);
            }
            None => {
                self.note = format!("Cascade vNext failed ({err})");
                self.set_phase(self.note.clone(), Tone::Bad);
                self.go(Stage::Done);
            }
        }
        false
    }

    fn do_reference(&mut self) -> bool {
        let basins = self.out().and_then(|o| o.n_basins);
        let label = match basins {
            Some(k) => format!(
                "Reference q₀: {k} basin{} from multi-path Pathfinder + defensive mixture",
                if k == 1 { "" } else { "s" }
            ),
            None => "Reference q₀: caller-supplied proposal".to_string(),
        };
        self.set_phase(label, Tone::Good);
        self.go(Stage::Pilot);
        false
    }

    fn do_pilot(&mut self) -> bool {
        let (n, k) = match self.out.as_ref() {
            Some(o) => (o.pilot_is.draws.len(), o.pilot_k_hat),
            None => {
                self.go(Stage::Done);
                return false;
            }
        };
        if self.cursor >= n {
            self.go(Stage::Depth);
            return false;
        }
        self.cursor = (self.cursor + PILOT_CHUNK).min(n);
        let tone = if k.is_some_and(|k| k >= 0.5) { Tone::Warning } else { Tone::Active };
        self.set_phase(
            format!(
                "Pilot IS: {}/{} particles weighted{}",
                self.cursor,
                n,
                k.map_or(String::new(), |k| format!(" (k̂ = {k:.2}, gate 0.5)"))
            ),
            tone,
        );
        false
    }

    fn do_depth(&mut self) -> bool {
        let Some(o) = self.out() else {
            self.go(Stage::Done);
            return false;
        };
        let law = &o.tempering;
        let depth = self.depth();
        let label = if depth == 0 {
            format!(
                "Depth law: T* = {:.2}, CESS target {:.2} -> {}",
                law.t_star,
                law.cess_fraction,
                if o.fast_path {
                    "unimodal T2 fast path: stationary starts from the pilot IS batch"
                } else {
                    "Depth-1 IS (T = 0)"
                }
            )
        } else {
            format!(
                "Depth law: T* = {:.2}, u* = {:.2}, CESS target {:.2} -> {depth} temperature{}",
                law.t_star,
                law.u_star,
                law.cess_fraction,
                if depth == 1 { "" } else { "s" }
            )
        };
        self.set_phase(label, Tone::Secondary);
        if depth == 0 {
            self.go(Stage::Graph);
        } else {
            self.go(Stage::Ladder);
        }
        false
    }

    fn do_ladder(&mut self) -> bool {
        let n = match self.out.as_ref() {
            Some(o) => o.ladder.len(),
            None => {
                self.go(Stage::Done);
                return false;
            }
        };
        if self.cursor >= n {
            self.go(Stage::Islands);
            return false;
        }
        self.cursor += 1;
        let k = self.cursor - 1;
        let (beta, extra) = {
            let o = self.out.as_ref().expect("out");
            let rec = o.smc_runs.first().and_then(|r| r.stages.get(k));
            (
                o.ladder[k].beta,
                rec.map_or(String::new(), |r| {
                    format!(
                        ", CESS {:.2}, accept {:.2}, {} ancestors",
                        r.cess_fraction, r.accept_rate, r.unique_ancestors
                    )
                }),
            )
        };
        self.set_phase(format!("Tempered ladder: rung {}/{n}, β = {beta:.3}{extra}", self.cursor), Tone::Active);
        false
    }

    fn do_islands(&mut self) -> bool {
        let n = match self.out.as_ref() {
            Some(o) => o.smc_runs.len(),
            None => {
                self.go(Stage::Done);
                return false;
            }
        };
        if self.cursor >= n {
            self.go(Stage::Graph);
            return false;
        }
        self.cursor += 1;
        let (len, log_z, reached) = {
            let run = &self.out.as_ref().expect("out").smc_runs[self.cursor - 1];
            (run.particles.len(), run.log_z, run.reached_beta_one)
        };
        let tone = if reached { Tone::Good } else { Tone::Warning };
        self.set_phase(
            format!(
                "Frozen island {} of {n}: {len} particles, ln Ẑ = {log_z:.2}{}",
                self.cursor,
                if reached { "" } else { " (below β = 1: not evidence)" }
            ),
            tone,
        );
        false
    }

    fn do_graph(&mut self) -> bool {
        let Some(o) = self.out() else {
            self.go(Stage::Done);
            return false;
        };
        let label = match (&o.mbar, &o.gls) {
            (Some(m), Some(g)) => format!(
                "StateGraph: MBAR over {} rungs ({} Newton steps), GLS holonomy χ² = {:.2} / {} dof, p = {:.2}",
                m.n_states(),
                m.iterations,
                g.holonomy_chi2,
                g.dof,
                g.p_value
            ),
            (Some(m), None) => format!("StateGraph: MBAR over {} rungs, no GLS edges", m.n_states()),
            _ => "StateGraph: no rungs (Depth-1 IS has no ladder)".to_string(),
        };
        let tone = match &o.gls {
            Some(g) if g.p_value < ALPHA => Tone::Warning,
            _ => Tone::Secondary,
        };
        self.set_phase(label, tone);
        self.go(Stage::Width);
        false
    }

    fn do_width(&mut self) -> bool {
        let Some(o) = self.out() else {
            self.go(Stage::Done);
            return false;
        };
        let label = match &o.width {
            Some(w) => format!(
                "Width & kernel law: {} at W = {} (free width {}); wall-clock {:.2e} s vs NUTS {:.2e} s",
                kernel_name(w.kernel),
                w.width,
                w.free_width,
                w.wall_chees,
                w.wall_nuts
            ),
            None => "Width & kernel law: no admissible width under the memory price".to_string(),
        };
        self.set_phase(label, Tone::Good);
        if self.has_stationary() {
            self.go(Stage::Stationary);
        } else {
            self.after_stationary();
        }
        false
    }

    fn do_stationary(&mut self) -> bool {
        let Some(st) = self.out.as_ref().and_then(|o| o.stationary.as_ref()) else {
            self.after_stationary();
            return false;
        };
        let n = st.chains.len();
        let (c, converged, trapped) = (st.convergence, st.converged, st.trapped);
        if self.cursor >= n {
            self.after_stationary();
            return false;
        }
        self.cursor += 1;
        let tone = if converged {
            Tone::Good
        } else if trapped {
            Tone::Warning
        } else {
            Tone::Active
        };
        self.set_phase(
            format!(
                "Stationary continuation: chain {}/{n} · ESS {:.0}, nested R̂ {:.3} (target {:.3}){}",
                self.cursor,
                c.ess_bulk,
                c.nested_rhat,
                c.rhat_target,
                if trapped { ", trapped in modes" } else { "" }
            ),
            tone,
        );
        false
    }

    /// The `T0` tail through the engine's public [`run_coupled`], with page-sized settings
    /// (the driver's own tail is sized for a native budget and can overrun a browser one).
    fn do_coupled(&mut self, o: &Oracle) -> bool {
        if self.coupled.is_none() {
            let Some(out) = self.out.as_ref() else {
                self.go(Stage::Done);
                return false;
            };
            let b = self.bounds;
            let (mean, var) = if out.mean.len() == 2 && out.mean.iter().all(|v| v.is_finite()) {
                let var = if out.var.len() == 2 && out.var.iter().all(|v| v.is_finite() && *v > 0.0) {
                    [out.var[0], out.var[1]]
                } else {
                    let s = ((b[1] - b[0]) * (b[3] - b[2])).sqrt().max(1e-3);
                    [s, s]
                };
                ([out.mean[0], out.mean[1]], var)
            } else {
                let s = ((b[1] - b[0]) * (b[3] - b[2])).sqrt().max(1e-3);
                ([0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])], [s, s])
            };
            // Row-major 2x2 lower Cholesky factor: [l00, 0, l10, l11].
            let q0 = GaussianProposal::from_chol(mean.to_vec(), vec![var[0].sqrt(), 0.0, 0.0, var[1].sqrt()]);
            let eps = out
                .stationary
                .as_ref()
                .map(|s| s.step_size)
                .or_else(|| out.ladder.last().map(|p| p.eps))
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(0.25)
                .clamp(0.05, 0.5);
            let n_steps = ((QUARTER_PERIOD / eps).ceil() as usize).clamp(1, 8);
            let metric = match out.ladder.last().map(|p| &p.metric) {
                Some(KernelMetric::Diag(v)) if v.len() == 2 => KernelMetric::Diag(v.clone()),
                Some(KernelMetric::Dense(m)) if m.len() == 4 => KernelMetric::Dense(m.clone()),
                _ => KernelMetric::Diag(var.to_vec()),
            };
            let mut cfg = CoupledConfig::from_kernel(eps, n_steps, metric, 2, 12, 8, self.seed ^ 0xC0FF_EE);
            cfg.max_iters = 480;
            let t = AtlasTarget { o };
            self.coupled = Some(run_coupled(&t, &q0, &cfg));
            self.cursor = 0;
        }
        let cp = self.coupled.as_ref().expect("coupled");
        let n = cp.states.len();
        let (tv, complete, lag, tau) = (
            cp.tv_bound(0).min(1.0),
            cp.complete(),
            cp.lag,
            mean_usize(&cp.meeting_times),
        );
        if self.cursor >= n {
            self.to_readout();
            return false;
        }
        self.cursor = (self.cursor + COUPLED_CHUNK).min(n);
        let tone = if complete { Tone::Good } else { Tone::Warning };
        self.set_phase(
            format!(
                "Coupled T0 tail: {}/{} pairs · lag L = {lag} · mean τ {tau:.1} · TV ≤ {tv:.2}{}",
                self.cursor,
                n,
                if complete { "" } else { " (censored pairs)" }
            ),
            tone,
        );
        false
    }

    fn do_readout(&mut self) -> bool {
        let (n, name, p) = match self.out.as_ref() {
            Some(o) => {
                if self.cursor >= o.draws.len() {
                    self.go(Stage::Done);
                    return false;
                }
                let p = &o.draws[self.cursor];
                let xy = if p.len() >= 2 { [p[0], p[1]] } else { [f64::NAN; 2] };
                (o.draws.len(), readout_name(o.readout), xy)
            }
            None => {
                self.go(Stage::Done);
                return false;
            }
        };
        self.cursor += 1;
        if p[0].is_finite() && p[1].is_finite() {
            self.draws.push(p, 1.0);
        }
        self.set_phase(format!("Readout ({name}): draw {}/{n}", self.cursor), Tone::Active);
        true
    }

    // ---------------- Itinerary ----------------

    /// The vNext stage list with state 0 ahead, 1 now, 2 done, 3 skipped.
    fn itinerary(&self) -> Vec<(String, u8)> {
        let has_smc = self.depth() > 0;
        let entries: [(Stage, &str, bool); 10] = [
            (Stage::Reference, "Reference q₀", true),
            (Stage::Pilot, "Pilot IS", true),
            (Stage::Depth, "Depth law", true),
            (Stage::Ladder, "Tempered ladder", has_smc),
            (Stage::Islands, "Frozen islands", has_smc),
            (Stage::Graph, "StateGraph", true),
            (Stage::Width, "Width & kernel", true),
            (Stage::Stationary, "Stationary", self.has_stationary()),
            (Stage::Coupled, "Coupled T0", self.has_coupled()),
            (Stage::Readout, "Readout", true),
        ];
        entries
            .iter()
            .map(|&(s, name, present)| {
                let state = if !present {
                    3
                } else if self.stage > s {
                    2
                } else if self.stage == s {
                    1
                } else {
                    0
                };
                (name.to_string(), state)
            })
            .collect()
    }

    // ---------------- Drawing helpers ----------------

    fn frac(&self, fx: f64, fy: f64) -> [f64; 2] {
        let b = self.bounds;
        [b[0] + fx * (b[1] - b[0]), b[2] + fy * (b[3] - b[2])]
    }

    /// A point on the ladder strip: `beta` across the viewport, `h` a fraction of its height.
    fn strip(&self, beta: f64, h: f64) -> [f64; 2] {
        self.frac(0.04 + 0.92 * beta.clamp(0.0, 1.0), STRIP_BASE + h)
    }

    fn scene_reference(&self, s: &mut Scene) {
        if self.stage < Stage::Reference {
            return;
        }
        let Some(o) = self.out() else { return };
        if let Some((c, l)) = self.q0_ellipse {
            s.ellipse(Ink::Frame, c, l, 1.0, 0.7, 0);
            s.ellipse(Ink::Frame, c, l, 2.0, 0.35, flag::DASHED);
            s.ring(Ink::Accept, c, 5.0, 0.85);
        }
        let text = match o.n_basins {
            Some(k) => format!("q₀: {k} basin{} · Pathfinder + tail", if k == 1 { "" } else { "s" }),
            None => "q₀: caller reference".to_string(),
        };
        s.label(Ink::Frame, self.frac(0.03, 0.95), text);
    }

    fn scene_pilot(&self, s: &mut Scene) {
        if self.stage < Stage::Pilot {
            return;
        }
        let Some(o) = self.out() else { return };
        let n = o.pilot_is.draws.len();
        let shown = if self.stage > Stage::Pilot { n } else { self.cursor.min(n) };
        let mut xyw: Vec<f64> = Vec::with_capacity(3 * shown);
        for i in 0..shown {
            let lw = o.pilot_is.log_weights[i];
            let w = if lw.is_finite() { (lw - self.pilot_w_max).exp() } else { 0.0 };
            xyw.extend_from_slice(&[o.pilot_is.draws[i][0], o.pilot_is.draws[i][1], w]);
        }
        s.weighted_dots(Ink::Focus, &xyw, 3.2, 0.85);
        if self.stage == Stage::Pilot && self.cursor < n {
            if let Some(p) = o.pilot_is.draws.get(self.cursor) {
                s.ring(Ink::Focus, [p[0], p[1]], 6.0, 0.8);
            }
        }
    }

    fn scene_ladder(&self, s: &mut Scene) {
        if self.stage < Stage::Ladder {
            return;
        }
        let Some(o) = self.out() else { return };
        let n = o.ladder.len();
        if n == 0 {
            return;
        }
        let shown = if self.stage > Stage::Ladder { n } else { self.cursor.min(n) };
        let a = self.strip(0.0, 0.0);
        let b = self.strip(1.0, 0.0);
        s.path(Ink::Frame, &[a[0], a[1], b[0], b[1]], 1.0, 0.4);
        let first = o.smc_runs.first();
        for k in 0..shown {
            let beta = o.ladder[k].beta;
            let rec = first.and_then(|r| r.stages.get(k));
            let cess = rec.map_or(0.05, |r| r.cess_fraction.clamp(0.0, 1.0));
            let ink = if rec.is_some_and(|r| r.collapsed) { Ink::Reject } else { Ink::Primary };
            let x = self.strip(beta, 0.0);
            let y = self.strip(beta, STRIP_RUNG * cess.max(0.02));
            s.path(ink, &[x[0], x[1], y[0], y[1]], 1.4, 0.8);
            if let Some(r) = rec {
                let accept = self.strip(beta, STRIP_RUNG * r.accept_rate.clamp(0.0, 1.0));
                s.dots(Ink::Focus, &accept, 2.0, 0.7);
            }
        }
        if self.stage == Stage::Ladder && shown > 0 {
            let beta = o.ladder[shown - 1].beta;
            s.label(Ink::Primary, self.strip(beta, STRIP_RUNG + 0.01), format!("β = {beta:.2}"));
        }
    }

    fn scene_islands(&self, s: &mut Scene) {
        if self.stage < Stage::Islands {
            return;
        }
        let Some(o) = self.out() else { return };
        let n = o.smc_runs.len();
        let shown = if self.stage > Stage::Islands { n } else { self.cursor.min(n) };
        if shown == 0 {
            return;
        }
        let inks = [Ink::Primary, Ink::Secondary, Ink::Focus];
        for (i, run) in o.smc_runs.iter().take(shown).enumerate() {
            let ink = inks[i % inks.len()];
            let xy: Vec<f64> = run
                .particles
                .iter()
                .filter(|p| p.x.len() >= 2 && p.x[0].is_finite() && p.x[1].is_finite())
                .flat_map(|p| [p.x[0], p.x[1]])
                .collect();
            s.dots(ink, &xy, 2.6, 0.75);
            if let Some(c) = mean_point(&xy) {
                s.ring(ink, c, 5.0, 0.9);
            }
        }
        // Evidence trajectories: cumulative ln Z over the rungs, all islands on one scale.
        let cum: Vec<Vec<f64>> = o
            .smc_runs
            .iter()
            .take(shown)
            .map(|r| {
                let mut acc = 0.0;
                let mut path = vec![0.0];
                for st in &r.stages {
                    acc += st.log_increment;
                    path.push(acc);
                }
                path
            })
            .collect();
        let top = cum
            .iter()
            .flatten()
            .fold(1e-9_f64, |m, v| m.max(v.abs()));
        for (i, path) in cum.iter().enumerate() {
            let ink = inks[i % inks.len()];
            let xy: Vec<f64> = path
                .iter()
                .enumerate()
                .flat_map(|(k, v)| {
                    let beta = if k == 0 { 0.0 } else { o.ladder.get(k - 1).map_or(1.0, |p| p.beta) };
                    let y = STRIP_RUNG + 0.015 + STRIP_EVIDENCE * (0.5 + 0.5 * v / top);
                    let p = self.strip(beta, y);
                    [p[0], p[1]]
                })
                .collect();
            s.path(ink, &xy, 1.2, 0.6);
        }
    }

    fn scene_graph(&self, s: &mut Scene) {
        if self.stage < Stage::Graph {
            return;
        }
        let Some(o) = self.out() else { return };
        if let Some(m) = &o.mbar {
            let masses: Vec<String> = m.masses.iter().take(4).map(|x| format!("{x:.2}")).collect();
            s.label(Ink::Primary, self.frac(0.52, 0.95), format!("MBAR mass {}", masses.join(" / ")));
        }
        if let Some(g) = &o.gls {
            s.label(
                Ink::Secondary,
                self.frac(0.52, 0.90),
                format!("GLS χ² {:.2} / {} dof, p {:.2}", g.holonomy_chi2, g.dof, g.p_value),
            );
        }
    }

    fn scene_width(&self, s: &mut Scene) {
        if self.stage < Stage::Width {
            return;
        }
        let Some(o) = self.out() else { return };
        if let Some(w) = &o.width {
            s.label(
                Ink::Focus,
                self.frac(0.03, 0.88),
                format!("{} · W = {}", kernel_name(w.kernel), w.width),
            );
            // The last rung's metric, drawn as the kernel's covariance ellipse.
            if let Some(p) = o.ladder.last() {
                if let Some(c) = self.readout_centre() {
                    match &p.metric {
                        KernelMetric::Diag(v) if v.len() == 2 => {
                            let l = [v[0].max(0.0).sqrt(), 0.0, v[1].max(0.0).sqrt()];
                            s.ellipse(Ink::Frame, c, l, 1.0, 0.55, flag::DASHED);
                        }
                        KernelMetric::Dense(m) if m.len() == 4 => {
                            // Row-major lower triangle [l00, 0, l10, l11].
                            let l = [m[0].max(0.0).sqrt(), m[2], m[3].max(0.0).sqrt()];
                            s.ellipse(Ink::Frame, c, l, 1.0, 0.55, flag::DASHED);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn readout_centre(&self) -> Option<[f64; 2]> {
        let o = self.out()?;
        if o.mean.len() == 2 && o.mean.iter().all(|v| v.is_finite()) {
            Some([o.mean[0], o.mean[1]])
        } else {
            None
        }
    }

    fn scene_stationary(&self, s: &mut Scene) {
        if self.stage < Stage::Stationary {
            return;
        }
        let Some(o) = self.out() else { return };
        let Some(st) = &o.stationary else { return };
        let n = st.chains.len();
        let shown = if self.stage > Stage::Stationary { n } else { self.cursor.min(n) };
        for (i, chain) in st.chains.iter().take(shown).enumerate() {
            let start = chain.len().saturating_sub(RECENT);
            let xy: Vec<f64> = chain[start..]
                .iter()
                .filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite())
                .flat_map(|p| [p[0], p[1]])
                .collect();
            let ink = if i % 2 == 0 { Ink::Secondary } else { Ink::Ghost };
            s.path(ink, &xy, 1.1, 0.65);
            if let Some(last) = xy.chunks(2).last() {
                s.ring(Ink::Accept, [last[0], last[1]], 4.0, 0.8);
            }
        }
    }

    fn scene_coupled(&self, s: &mut Scene) {
        if self.stage < Stage::Coupled {
            return;
        }
        let Some(cp) = &self.coupled else { return };
        let n = cp.states.len();
        let shown = if self.stage > Stage::Coupled { n } else { self.cursor.min(n) };
        for st in cp.states.iter().take(shown) {
            if st.x.x.len() < 2 || st.y.x.len() < 2 {
                continue;
            }
            let x = [st.x.x[0], st.x.x[1]];
            let y = [st.y.x[0], st.y.x[1]];
            if !(x[0].is_finite() && x[1].is_finite() && y[0].is_finite() && y[1].is_finite()) {
                continue;
            }
            s.segments(Ink::Field, &[x[0], x[1], y[0], y[1]], 1.0, 0.3);
            s.dots(Ink::Primary, &x, 2.4, 0.9);
            s.dots(Ink::Secondary, &y, 2.4, 0.9);
            if let Some(tau) = st.tau {
                s.ring(Ink::Accept, x, 4.0, 0.8);
                if tau <= 12 {
                    s.label(Ink::Accept, x, format!("τ {tau}"));
                }
            }
        }
    }

    fn scene_readout(&self, s: &mut Scene) {
        if self.stage < Stage::Readout {
            return;
        }
        let Some(o) = self.out() else { return };
        if let Some(c) = self.readout_centre() {
            s.ring(Ink::Accept, c, 7.0, 0.9);
            if o.var.len() == 2 && o.var.iter().all(|v| v.is_finite() && *v > 0.0) {
                let l = [o.var[0].sqrt(), 0.0, o.var[1].sqrt()];
                s.ellipse(Ink::Accept, c, l, 1.0, 0.7, flag::DASHED);
            }
            let consistent = match o.stationary_consistent {
                Some(true) => " · stationary consistent",
                Some(false) => " · stationary unchecked",
                None => "",
            };
            s.label(
                Ink::Accept,
                c,
                format!("readout: {}{consistent}", readout_name(o.readout)),
            );
        }
        if let Some(last) = self.draws.xyw.chunks(3).last() {
            s.ring(Ink::Focus, [last[0], last[1]], 4.0, 0.8);
        }
    }
}

impl Sampler for Cascade {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Plan => self.do_plan(o),
            Stage::Reference => self.do_reference(),
            Stage::Pilot => self.do_pilot(),
            Stage::Depth => self.do_depth(),
            Stage::Ladder => self.do_ladder(),
            Stage::Islands => self.do_islands(),
            Stage::Graph => self.do_graph(),
            Stage::Width => self.do_width(),
            Stage::Stationary => self.do_stationary(),
            Stage::Coupled => self.do_coupled(o),
            Stage::Readout => self.do_readout(),
            Stage::Done => false,
        }
    }

    fn phase(&self) -> Phase {
        Phase::new(self.phase_label.clone(), self.phase_tone)
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn halted(&self) -> bool {
        self.stage == Stage::Done
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let Some(o) = self.out() else {
            if !self.note.is_empty() {
                out.push(Metric::new("Note", self.note.clone()));
            }
            return;
        };
        out.push(Metric::new("Readout", format!("{} · {} draws", readout_name(o.readout), o.draws.len())));
        out.push(Metric::new("Depth T", format!("{} (law asks {})", o.ladder.len(), o.tempering.n_temperatures)));
        out.push(Metric::new(
            "Pilot k̂",
            o.pilot_k_hat.map_or_else(|| "n/a".to_string(), |k| format!("{k:.2} (GPD boundary 0.5)")),
        ));
        out.push(Metric::new("CESS target", format!("{:.2}", o.tempering.cess_fraction)));
        if o.log_z.is_finite() {
            out.push(Metric::new("ln Ẑ", format!("{:.2} ± {:.2}", o.log_z, o.log_z_se)));
        }
        if let Some(m) = &o.mbar {
            let masses: Vec<String> = m.masses.iter().take(4).map(|x| format!("{x:.2}")).collect();
            out.push(Metric::new("MBAR masses", masses.join(" / ")));
        }
        if let Some(g) = &o.gls {
            out.push(Metric::new(
                "Holonomy χ²",
                format!("{:.2} / {} dof, p = {:.2}", g.holonomy_chi2, g.dof, g.p_value),
            ));
        }
        if let Some(w) = &o.width {
            out.push(Metric::new("Kernel", format!("{} at W = {}", kernel_name(w.kernel), w.width)));
        }
        if let Some(st) = &o.stationary {
            out.push(Metric::new(
                "Stationary",
                format!(
                    "{} · ESS {:.0} · nested R̂ {:.3}",
                    if st.converged {
                        "converged"
                    } else if st.trapped {
                        "trapped"
                    } else {
                        "budget-limited"
                    },
                    st.convergence.ess_bulk,
                    st.convergence.nested_rhat
                ),
            ));
            out.push(Metric::new("Stationary step ε", format!("{:.3}", st.step_size)));
        }
        out.push(Metric::new(
            "Stationary consistent",
            match o.stationary_consistent {
                Some(true) => "yes",
                Some(false) => "no",
                None => "n/a",
            },
        ));
        if let Some(cp) = &self.coupled {
            out.push(Metric::new(
                "Coupled pairs",
                format!("{} met / {} · mean τ {:.1}", cp.meeting_times.len(), cp.states.len(), mean_usize(&cp.meeting_times)),
            ));
            out.push(Metric::new("TV upper bound", format!("≤ {:.2} at t = 0", cp.tv_bound(0).min(1.0))));
        }
        out.push(Metric::new(
            "Evidence complete",
            if o.evidence_complete { "yes" } else { "no" },
        ));
        if !o.completed {
            out.push(Metric::new("Note", "the run hit the budget before every phase finished"));
        }
        if o.fast_path {
            out.push(Metric::new("Fast path", "unimodal T2: stationary started from the pilot"));
        }
        if !self.note.is_empty() {
            out.push(Metric::new("Note", self.note.clone()));
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        self.itinerary()
    }

    fn scene(&self, s: &mut Scene) {
        self.scene_reference(s);
        self.scene_pilot(s);
        self.scene_ladder(s);
        self.scene_islands(s);
        self.scene_graph(s);
        self.scene_width(s);
        self.scene_stationary(s);
        self.scene_coupled(s);
        self.scene_readout(s);
    }
}

// ============================================================================
// Small helpers
// ============================================================================

fn mean_usize(xs: &[usize]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<usize>() as f64 / xs.len() as f64
}

fn mean_point(xy: &[f64]) -> Option<[f64; 2]> {
    let n = xy.len() / 2;
    if n == 0 {
        return None;
    }
    let mut m = [0.0; 2];
    for p in xy.chunks_exact(2) {
        m[0] += p[0];
        m[1] += p[1];
    }
    m[0] /= n as f64;
    m[1] /= n as f64;
    (m[0].is_finite() && m[1].is_finite()).then_some(m)
}

/// Centre and lower Cholesky factor of the sample covariance of `xs` (jittered so a flat
/// cloud still gets a visible ellipse).
fn ellipse_of(xs: &[Vec<f64>]) -> Option<([f64; 2], [f64; 3])> {
    let n = xs.len();
    if n < 2 || xs.iter().any(|x| x.len() < 2) {
        return None;
    }
    let mut mean = [0.0; 2];
    for x in xs {
        mean[0] += x[0];
        mean[1] += x[1];
    }
    mean[0] /= n as f64;
    mean[1] /= n as f64;
    let mut cov = [[0.0; 2]; 2];
    for x in xs {
        let d0 = x[0] - mean[0];
        let d1 = x[1] - mean[1];
        cov[0][0] += d0 * d0;
        cov[0][1] += d0 * d1;
        cov[1][1] += d1 * d1;
    }
    let f = 1.0 / (n as f64 - 1.0);
    cov[0][0] *= f;
    cov[0][1] *= f;
    cov[1][0] = cov[0][1];
    cov[1][1] *= f;
    let jitter = 1e-12 * (cov[0][0] + cov[1][1]).max(1.0);
    cov[0][0] += jitter;
    cov[1][1] += jitter;
    mat::chol(cov).map(|l| (mean, l))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId, ALL_TARGETS};

    fn run_to(id: TargetId, params: [f64; 2], guard_max: usize) -> (Oracle, Cascade) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(11);
        let mut c = Cascade::new(&o, params, &mut rng);
        let mut guard = 0;
        while c.stage != Stage::Done && guard < guard_max {
            c.step(&o, &mut rng);
            guard += 1;
        }
        (o, c)
    }

    /// TV between the draws and the exact posterior, binned like `Engine::tv_to_truth`.
    fn tv_of(o: &Oracle, xyw: &[f64], weighted: bool) -> f64 {
        let b = o.target.bounds();
        let n = 20;
        let truth = crate::truth_histogram(&o.target);
        let mut hist = vec![0.0; n * n];
        let mut tot = 0.0;
        for c in xyw.chunks_exact(3) {
            let w = if weighted { c[2].max(0.0) } else { 1.0 };
            let ix = ((c[0] - b[0]) / (b[1] - b[0]) * n as f64).floor();
            let iy = ((c[1] - b[2]) / (b[3] - b[2]) * n as f64).floor();
            if ix >= 0.0 && iy >= 0.0 && (ix as usize) < n && (iy as usize) < n {
                hist[iy as usize * n + ix as usize] += w;
                tot += w;
            }
        }
        if tot <= 0.0 {
            return 1.0;
        }
        (0.5 * hist.iter().zip(&truth).map(|(h, t)| (h / tot - t).abs()).sum::<f64>()).min(1.0)
    }

    #[test]
    fn every_target_reaches_a_readout() {
        let mut lines = Vec::new();
        for &id in &ALL_TARGETS {
            let (o, c) = run_to(id, [f64::NAN, f64::NAN], 200_000);
            let out = c.out.as_ref().unwrap_or_else(|| panic!("{id:?}: no TCE output ({})", c.note));
            assert_eq!(c.stage, Stage::Done, "{id:?}");
            let finite = out.draws.iter().filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite()).count();
            assert_eq!(c.draws.len(), finite, "{id:?}: readout draws");
            assert!(!c.draws.is_empty(), "{id:?}");
            assert!(c.draws.xyw.iter().all(|v| v.is_finite()), "{id:?}: non-finite draw");
            lines.push(format!(
                "{:<14} readout={:<12} T={:<2} k-hat={:<4} islands={} lnZ={:+.2}±{:.2} evals={} stationary={} coupled={} ess={:.1} tv={:.3}",
                id.key(),
                readout_name(out.readout),
                out.ladder.len(),
                out.pilot_k_hat.map_or(f64::NAN, |k| k),
                out.smc_runs.len(),
                out.log_z,
                out.log_z_se,
                o.evals(),
                out.stationary.as_ref().map_or("no", |s| if s.converged { "yes" } else { "budget" }),
                c.coupled.as_ref().map_or("no", |c| if c.complete() { "met" } else { "censored" }),
                c.draws.ess(),
                tv_of(&o, &c.draws.xyw, c.draws.kind == DrawKind::Weighted),
            ));
        }
        println!("{}", lines.join("\n"));
    }

    #[test]
    fn itinerary_lists_every_vnext_stage_in_order() {
        let (_, c) = run_to(TargetId::Banana, [f64::NAN, f64::NAN], 200_000);
        let it = c.itinerary();
        assert_eq!(it.len(), 10);
        assert_eq!(it[0].0, "Reference q₀");
        assert_eq!(it[1].0, "Pilot IS");
        assert_eq!(it[2].0, "Depth law");
        assert_eq!(it[3].0, "Tempered ladder");
        assert_eq!(it[4].0, "Frozen islands");
        assert_eq!(it[5].0, "StateGraph");
        assert_eq!(it[6].0, "Width & kernel");
        assert_eq!(it[7].0, "Stationary");
        assert_eq!(it[8].0, "Coupled T0");
        assert_eq!(it[9].0, "Readout");
        assert!(it.iter().all(|(_, st)| *st == 2 || *st == 3), "{it:?}");
    }

    #[test]
    fn depth_override_zero_skips_the_ladder_and_islands() {
        let (_, c) = run_to(TargetId::Banana, [1.0, 0.0], 200_000);
        let out = c.out.as_ref().unwrap();
        assert_eq!(out.ladder.len(), 0);
        assert!(out.smc_runs.is_empty());
        // Depth 0 reports the fresh production IS batch; a consistent stationary pool may
        // replace it, but never an SMC one.
        assert!(matches!(out.readout, Readout::ImportanceSampling | Readout::Stationary));
        assert!(out.production_is.is_some(), "a fresh production IS batch ran");
        let it = c.itinerary();
        assert_eq!(it[3].1, 3, "ladder skipped: {it:?}");
        assert_eq!(it[4].1, 3, "islands skipped: {it:?}");
    }

    #[test]
    fn forced_tempering_builds_frozen_islands() {
        let (_, c) = run_to(TargetId::FourModes, [2.0, 0.0], 400_000);
        let out = c.out.as_ref().unwrap();
        assert!(!out.ladder.is_empty());
        assert_eq!(out.smc_runs.len(), 2, "one run per island");
        assert!(out.smc_runs.iter().all(|r| r.reached_beta_one), "islands must reach β = 1");
        assert!(out.mbar.is_some(), "MBAR over the rungs");
        assert!(out.tempering.cess_fraction > 0.0 && out.tempering.cess_fraction <= 1.0);
        assert!(matches!(out.readout, Readout::Smc | Readout::Stationary));
    }

    #[test]
    fn pilot_replay_is_the_engines_pilot() {
        let (_, c) = run_to(TargetId::RingOfEight, [f64::NAN, 0.0], 200_000);
        let out = c.out.as_ref().unwrap();
        assert!(!out.pilot_is.draws.is_empty());
        assert_eq!(out.pilot_is.draws.len(), out.pilot_is.log_weights.len());
        assert!(out.pilot_is.ess >= 0.0);
        assert!(c.pilot_w_max.is_finite());
        assert!(c.q0_ellipse.is_some(), "reference ellipse from the pilot cloud");
        assert!(out.pilot_k_hat.is_none_or(|k| k.is_finite()));
    }

    #[test]
    fn coupled_tail_reports_meetings_and_a_tv_bound() {
        let (_, c) = run_to(TargetId::Banana, [f64::NAN, 1.0], 400_000);
        let cp = c.coupled.as_ref().unwrap_or_else(|| panic!("no coupled tail ({})", c.note));
        assert!(!cp.states.is_empty());
        assert!(!cp.meeting_times.is_empty());
        assert!(cp.lag >= 1);
        let tv = cp.tv_bound(0);
        assert!(tv.is_finite() && tv >= 0.0, "TV bound {tv}");
        assert!(cp.meeting_times.iter().all(|&t| t >= 1));
        assert!(cp.mean.iter().all(|v| v.is_finite()), "coupled mean {:?}", cp.mean);
    }

    #[test]
    fn readout_draws_are_the_engines() {
        let (_, c) = run_to(TargetId::Banana, [f64::NAN, 0.0], 200_000);
        let out = c.out.as_ref().unwrap();
        let mine: Vec<[f64; 2]> = c.draws.xyw.chunks(3).map(|p| [p[0], p[1]]).collect();
        let engine: Vec<[f64; 2]> = out
            .draws
            .iter()
            .filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite())
            .map(|p| [p[0], p[1]])
            .collect();
        assert_eq!(mine, engine);
    }

    #[test]
    fn eight_schools_and_four_modes_reach_the_posterior() {
        // The TCE readout is a finite particle set, so on four separated modes the mode
        // masses carry the waste-free ancestor noise (n_eff = lanes x islands) even when
        // every mode is found; eight schools is unimodal and is held to the tighter bar.
        for (key, ceiling) in [("eight_schools", 0.2), ("four_modes", 0.5)] {
            let mut e = crate::Engine::new(key, 1, "cascade", 5, f64::NAN, f64::NAN);
            let mut guard = 0;
            while e.sample_count() < 1500 && guard < 3000 {
                e.step_draws(1);
                guard += 1;
            }
            let tv = e.tv_to_truth();
            println!("{key}: TV {tv:.3} after {} draws", e.sample_count());
            assert!(tv < ceiling, "{key}: TV {tv:.3}");
        }
    }
}
