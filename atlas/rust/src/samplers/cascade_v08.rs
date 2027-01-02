//! Cascade v0.8 (Layer-1 black-box two-layer engine: `numenomics_cascade::cascade::engine`).
//!
//! Runs the real Cascade v0.8 engine with an in-memory [`TraceSink`] capturing Phase-0
//! mode scouting, coordinate-symmetry discovery, warmup basin-evidence screening, and
//! per-stage chain histories. It then plays production back one leapfrog step at a time
//! (see [`crate::orbits`]) and refills with independent batches for continuous stepping.
//!
//! Like every Markov method in the atlas it runs one chain, so that draws, evaluations and
//! mixing compare directly. The engine's own default is four, for its R-hat check.
use crate::core::{at, mat, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::orbits::{self, Eval, Move, Orbit, Visit};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_cascade::{
    cascade::engine::{
        run_cascade,
        trace::{Trace, TraceSink},
        CascadeConfig, CascadeDiagnostics, CascadeKernel, OutputContract, SubspaceFunnel,
    },
    target::Target as CascadeTarget,
};
use serde_json::Value;
use std::sync::{Arc, Mutex};

const INITIAL_DRAWS: usize = 500;
const REFILL_DRAWS: usize = 1000;
const NAMES: [&str; 4] = [
    "Scout & symmetry",
    "Warmup & basin evidence",
    "Freeze plan",
    "Production chain",
];

struct AtlasTarget<'a> {
    o: &'a Oracle,
    /// Every gradient call in order, after the number of evaluations that came before it.
    log: Mutex<Vec<(u64, Eval)>>,
}

impl CascadeTarget for AtlasTarget<'_> {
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
        let before = self.o.evals();
        let (lp, g) = self.o.lp_grad([x[0], x[1]]);
        grad.copy_from_slice(&g);
        let lp = if g[0].is_finite() && g[1].is_finite() {
            lp
        } else {
            f64::NEG_INFINITY
        };
        self.log.lock().unwrap().push((before, Eval { x: [x[0], x[1]], lp, g }));
        lp
    }
}

#[derive(Clone)]
struct TracedBasin {
    mode: [f64; 2],
    scale: f64,
    weight: f64,
    pruned: bool,
}

#[derive(Default)]
struct CapturedTrace {
    basins: Vec<TracedBasin>,
    /// Separate strided polylines per stage so stage transitions never draw false jumps.
    warmup_paths: Vec<Vec<[f64; 2]>>,
    /// Final recorded warmup position (in sampling coordinates).
    warmup_end: Option<[f64; 2]>,
    /// The funnel maps that the engine fits to each stage it reports, in order.
    funnels: Vec<Vec<SubspaceFunnel>>,
    tournament_explorers: usize,
    tournament_dropped: usize,
}

struct AtlasTraceSink {
    inner: Arc<Mutex<CapturedTrace>>,
}

impl TraceSink for AtlasTraceSink {
    fn event(&self, name: &str, data: Value) {
        let mut cap = self.inner.lock().unwrap();
        if name == "scout" {
            // Reset per-attempt state so symmetry-refutation retries never concatenate stale data.
            cap.basins.clear();
            cap.warmup_paths.clear();
            cap.warmup_end = None;
            cap.funnels.clear();
            cap.tournament_explorers = 0;
            cap.tournament_dropped = 0;
            let n_pruned = data.get("pruned_traps").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(arr) = data.get("basins").and_then(Value::as_array) {
                let n_surviving = arr.len().saturating_sub(n_pruned);
                for (idx, b) in arr.iter().enumerate() {
                    let Some(m) = b.get("mode").and_then(Value::as_array) else {
                        continue;
                    };
                    if m.len() < 2 {
                        continue;
                    }
                    let (Some(x), Some(y)) = (m[0].as_f64(), m[1].as_f64()) else {
                        continue;
                    };
                    if !(x.is_finite() && y.is_finite()) {
                        continue;
                    }
                    let s_min = b.get("scale_min").and_then(Value::as_f64).unwrap_or(0.3);
                    let s_max = b.get("scale_max").and_then(Value::as_f64).unwrap_or(0.3);
                    let scale = if s_min.is_finite() && s_max.is_finite() && s_min > 0.0 && s_max > 0.0 {
                        (s_min * s_max).sqrt().clamp(0.05, 4.0)
                    } else {
                        0.3
                    };
                    let weight = b.get("weight").and_then(Value::as_f64).unwrap_or(0.0);
                    cap.basins.push(TracedBasin {
                        mode: [x, y],
                        scale,
                        weight: if weight.is_finite() { weight } else { 0.0 },
                        pruned: idx >= n_surviving,
                    });
                }
            }
        } else if name == "explorers" {
            cap.tournament_explorers = data.get("explorers").and_then(Value::as_u64).unwrap_or(0) as usize;
            cap.tournament_dropped = data.get("negligible").and_then(Value::as_u64).unwrap_or(0) as usize;
        }
    }

    fn history(&self, stage: &str, _chain: usize, positions: &[Vec<f64>], grads: &[Vec<f64>]) {
        if positions.is_empty() {
            return;
        }
        let mut cap = self.inner.lock().unwrap();
        // The engine looks for a funnel after these two stages, with this fit on these draws.
        if stage == "stage1" || stage == "stage2" {
            let found = SubspaceFunnel::fit(&[(positions, grads)]);
            if !found.is_empty() {
                cap.funnels.push(found);
            }
        }
        let stride = (positions.len() / 64).max(1);
        let mut path = Vec::with_capacity((positions.len() / stride) + 1);
        for p in positions.iter().step_by(stride) {
            if p.len() >= 2 && p[0].is_finite() && p[1].is_finite() {
                path.push([p[0], p[1]]);
            }
        }
        if let Some(last) = positions.last() {
            if last.len() >= 2 && last[0].is_finite() && last[1].is_finite() {
                let end = [last[0], last[1]];
                if path.last().copied() != Some(end) {
                    path.push(end);
                }
                cap.warmup_end = Some(end);
            }
        }
        if path.len() >= 2 {
            cap.warmup_paths.push(path);
            if cap.warmup_paths.len() > 16 {
                let drop_n = cap.warmup_paths.len() - 16;
                cap.warmup_paths.drain(..drop_n);
            }
        }
    }
}

fn kernel_name(k: Option<CascadeKernel>) -> &'static str {
    match k {
        Some(CascadeKernel::AdaptiveWalnuts) => "Adaptive WALNUTS",
        Some(CascadeKernel::FrozenStudentImh) => "Frozen Student-t IMH",
        Some(CascadeKernel::MultiChartBridge) => "Multi-Chart Bridge",
        Some(CascadeKernel::RowMhmc) => "Split-Harmonic ROW-MHMC",
        None => "n/a",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Scout,
    Warmup,
    Freeze,
    Chain,
}

pub struct CascadeV08 {
    stage: Stage,
    seed: u64,
    force_kernel: Option<CascadeKernel>,
    enable_symmetry_and_funnel: bool,
    solved: bool,
    skipped_warmup: bool,
    diag: Option<CascadeDiagnostics>,
    total_divergences: u64,
    basins: Vec<TracedBasin>,
    warmup_paths: Vec<Vec<[f64; 2]>>,
    warmup_end: Option<[f64; 2]>,
    tournament_explorers: usize,
    tournament_dropped: usize,
    fit_ellipse: Option<([f64; 2], [f64; 3])>,
    /// The draws of the current batch, and the trajectory behind each if the kernel integrates.
    chain: Vec<[f64; 2]>,
    orbits: Vec<Orbit>,
    /// The transition on screen, how many of its moves are done, and whether it has drawn.
    cursor: usize,
    shown: usize,
    landed: bool,
    /// Incrementally maintained trajectory sides for the active orbit (avoids rebuilding on 65Hz calls).
    front: Side,
    back: Side,
    draws: Draws,
    error: Option<String>,
}

impl CascadeV08 {
    /// `params[0]`: route override (0 auto, 1 Adaptive WALNUTS, 2 Frozen Student-t IMH,
    /// 3 Multi-Chart Bridge, 4 Split-Harmonic ROW-MHMC).
    /// `params[1]`: 1 (or non-finite) enables coordinate symmetry and black-box funnel
    /// conditioning; 0 disables both.
    pub fn new(_o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let force_kernel = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(1) => Some(CascadeKernel::AdaptiveWalnuts),
            Some(2) => Some(CascadeKernel::FrozenStudentImh),
            Some(3) => Some(CascadeKernel::MultiChartBridge),
            Some(4) => Some(CascadeKernel::RowMhmc),
            _ => None,
        };
        let enable_symmetry_and_funnel = !params[1].is_finite() || params[1] >= 0.5;
        Self {
            stage: Stage::Scout,
            seed: rng.next_u64(),
            force_kernel,
            enable_symmetry_and_funnel,
            solved: false,
            skipped_warmup: false,
            diag: None,
            total_divergences: 0,
            basins: Vec::new(),
            warmup_paths: Vec::new(),
            warmup_end: None,
            tournament_explorers: 0,
            tournament_dropped: 0,
            fit_ellipse: None,
            chain: Vec::new(),
            orbits: Vec::new(),
            cursor: 0,
            shown: 0,
            landed: false,
            front: Side::default(),
            back: Side::default(),
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn reset_flight(&mut self) {
        self.front.clear();
        self.back.clear();
        if let Some(orbit) = self.orbits.get(self.cursor) {
            self.front.init(orbit.start);
            self.back.init(orbit.start);
        }
    }

    fn extend_flight(&mut self, move_idx: usize) {
        if let Some(Move::Step { forward, to, drift, .. }) =
            self.orbits.get(self.cursor).and_then(|o| o.moves.get(move_idx))
        {
            let side = if *forward { &mut self.front } else { &mut self.back };
            side.push(*to, drift);
        }
    }

    fn run_batch(&mut self, o: &Oracle, draws_per_chain: usize, seed: u64, initial: bool) {
        let first_eval = o.evals();
        let cap = Arc::new(Mutex::new(CapturedTrace::default()));
        let trace = Some(Trace::new(AtlasTraceSink {
            inner: Arc::clone(&cap),
        }));
        let cfg = CascadeConfig {
            max_evals: 0,
            max_seconds: None,
            n_chains: 1,
            draws_per_chain,
            warmup_frac: 0.30,
            seed,
            parallel_chains: false,
            output_contract: OutputContract::IndependentBatch,
            enable_funnel: self.enable_symmetry_and_funnel,
            enable_symmetry: self.enable_symmetry_and_funnel,
            force_kernel: self.force_kernel,
            trace,
            ..CascadeConfig::default()
        };
        let t = AtlasTarget {
            o,
            log: Mutex::default(),
        };
        let out = run_cascade(&t, &cfg);
        let evals = t.log.into_inner().unwrap();
        if out.abstained || out.chains.is_empty() || out.chains.iter().all(Vec::is_empty) {
            self.error = Some(
                out.abstain_reason
                    .unwrap_or_else(|| "Cascade abstained on this posterior".into()),
            );
            return;
        }
        let chain: Vec<[f64; 2]> = out.chains[0]
            .iter()
            .filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite())
            .map(|p| [p[0], p[1]])
            .collect();
        if chain.is_empty() {
            self.error = Some("No finite draws returned".into());
            return;
        }
        // Refresh diagnostics, basins, and empirical target-space geometry on every batch so
        // independent refills never display stale routing or connect unrelated chains.
        let transformed_warmup = out.diagnostics.cond_gaussian_active || out.diagnostics.subspace_funnel_active;
        let captured = cap.lock().unwrap();
        self.basins = captured.basins.clone();
        self.tournament_explorers = captured.tournament_explorers;
        self.tournament_dropped = captured.tournament_dropped;
        if transformed_warmup {
            // `TraceSink::history` records sampling coordinates; omit overlay when a funnel
            // bijection was active so we never plot transformed coordinates in target space.
            self.warmup_paths.clear();
            self.warmup_end = None;
        } else {
            self.warmup_paths = captured.warmup_paths.clone();
            self.warmup_end = captured.warmup_end;
        }
        if initial {
            self.skipped_warmup =
                captured.warmup_paths.is_empty() && out.diagnostics.kernel != Some(CascadeKernel::AdaptiveWalnuts);
        }
        let d = out.diagnostics;
        self.orbits = if d.kernel == Some(CascadeKernel::AdaptiveWalnuts) {
            // With a funnel, the kernel integrates in the coordinates of one of the maps or of
            // both composed. Only the right one explains the evaluations.
            let charts = if d.subspace_funnel_active {
                let mut charts = captured.funnels.clone();
                charts.push(captured.funnels.concat());
                charts
            } else {
                vec![Vec::new()]
            };
            let cut = evals.partition_point(|(n, _)| n - first_eval < d.warmup_evals);
            let evals: Vec<Eval> = evals.into_iter().map(|(_, e)| e).collect();
            let (warmup, production) = evals.split_at(cut);
            orbits::recover(warmup, production, &chain, d.walnuts_max_halvings as u8, &charts).unwrap_or_default()
        } else {
            Vec::new()
        };
        drop(captured);
        self.total_divergences += d.n_divergent;
        self.fit_ellipse = Self::empirical_ellipse(&chain);
        self.diag = Some(d);
        self.chain = chain;
        self.cursor = 0;
        self.shown = 0;
        self.landed = false;
        self.reset_flight();
        self.solved = true;
    }

    fn empirical_ellipse(pts: &[[f64; 2]]) -> Option<([f64; 2], [f64; 3])> {
        if pts.len() < 4 {
            return None;
        }
        let n = pts.len() as f64;
        let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
        let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
        let mut cxx = 0.0;
        let mut cxy = 0.0;
        let mut cyy = 0.0;
        for p in pts {
            let dx = p[0] - mx;
            let dy = p[1] - my;
            cxx += dx * dx;
            cxy += dx * dy;
            cyy += dy * dy;
        }
        let denom = (n - 1.0).max(1.0);
        let chol = mat::chol([[cxx / denom + 1e-6, cxy / denom], [cxy / denom, cyy / denom + 1e-6]])?;
        Some(([mx, my], chol))
    }

    /// The next move of the current trajectory, or its draw once every move is done. A kernel
    /// without trajectories draws on every step.
    fn advance(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.landed {
            self.landed = false;
            self.shown = 0;
            self.cursor += 1;
            if self.cursor == self.chain.len() {
                let seed = rng.next_u64();
                self.run_batch(o, REFILL_DRAWS, seed, false);
                if self.error.is_some() {
                    return false;
                }
            } else {
                self.reset_flight();
            }
        }
        if self
            .orbits
            .get(self.cursor)
            .is_some_and(|orbit| self.shown < orbit.moves.len())
        {
            let idx = self.shown;
            self.shown += 1;
            self.extend_flight(idx);
            return false;
        }
        self.landed = true;
        self.draws.push(self.chain[self.cursor], 1.0);
        true
    }

    /// Borrowed view of the incrementally maintained trajectory on screen.
    fn flight(&self) -> Option<Flight<'_>> {
        let orbit = self.orbits.get(self.cursor)?;
        let last = self.shown.checked_sub(1).and_then(|i| orbit.moves.get(i));
        Some(Flight {
            orbit,
            front: &self.front,
            back: &self.back,
            last,
        })
    }

    /// The draw before the current one in this batch. Batches are independent.
    fn previous(&self) -> Option<[f64; 2]> {
        self.cursor.checked_sub(1).map(|i| self.chain[i])
    }
}

struct Flight<'a> {
    orbit: &'a Orbit,
    front: &'a Side,
    back: &'a Side,
    last: Option<&'a Move>,
}

/// One end of the trajectory, from the starting state outwards.
#[derive(Default)]
struct Side {
    visits: Vec<Visit>,
    visits_xy: Vec<f64>,
    path: Vec<f64>,
}

impl Side {
    fn clear(&mut self) {
        self.visits.clear();
        self.visits_xy.clear();
        self.path.clear();
    }

    fn init(&mut self, start: Visit) {
        self.visits.push(start);
        self.visits_xy.extend_from_slice(&start.x);
        self.path.extend_from_slice(&start.x);
    }

    fn push(&mut self, to: Visit, drift: &[[f64; 2]]) {
        self.visits.push(to);
        self.visits_xy.extend_from_slice(&to.x);
        self.path.extend(drift.as_flattened());
    }
}

impl Flight<'_> {
    fn states(&self) -> usize {
        self.front.visits.len() + self.back.visits.len() - 1
    }

    fn energy_chart(&self) -> Chart {
        let steps = self.back.visits[1..]
            .iter()
            .rev()
            .chain(&self.front.visits)
            .flat_map(|v| [v.u, v.k])
            .collect();
        Chart::Energy {
            start: self.orbit.start.u + self.orbit.start.k,
            steps,
        }
    }
}

/// The size of a leapfrog step at a WALNUTS level.
fn step_size(level: u8) -> String {
    match level {
        0 => "h".into(),
        _ => format!("h/{}", 1u32 << level),
    }
}

fn kernel_integrates(d: &CascadeDiagnostics) -> bool {
    d.kernel == Some(CascadeKernel::AdaptiveWalnuts)
}

impl Sampler for CascadeV08 {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.halted() {
            return false;
        }
        if !self.solved {
            self.run_batch(o, INITIAL_DRAWS, self.seed, true);
            return false;
        }
        match self.stage {
            Stage::Scout => {
                self.stage = if self.skipped_warmup {
                    Stage::Freeze
                } else {
                    Stage::Warmup
                };
                false
            }
            Stage::Warmup => {
                self.stage = Stage::Freeze;
                false
            }
            Stage::Freeze => {
                self.stage = Stage::Chain;
                false
            }
            Stage::Chain => self.advance(o, rng),
        }
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        if !self.solved {
            return Phase::new("Running Phase-0 scout & routing", Tone::Secondary);
        }
        if self.stage == Stage::Chain && !self.landed {
            if let Some(f) = self.flight() {
                return match f.last {
                    Some(Move::Step { level: 0, .. }) => Phase::new("WALNUTS step", Tone::Active),
                    Some(Move::Step { level, .. }) => {
                        Phase::new(format!("WALNUTS step at {}", step_size(*level)), Tone::Active)
                    }
                    Some(Move::Coarse { level, .. }) => {
                        Phase::new(format!("{} too coarse, halving", step_size(*level)), Tone::Warning)
                    }
                    None => Phase::new(NAMES[Stage::Chain as usize], Tone::Active),
                };
            }
        }
        Phase::new(NAMES[self.stage as usize], Tone::Active)
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new(
                "Run stopped",
                e.clone(),
                "The engine could not continue from this state.",
            );
        }
        let Some(d) = &self.diag else {
            return Narration::new(
                "Ready to run Cascade v0.8",
                "The first step runs Phase-0 scouting, warmup, and the initial production batch inside the engine.",
                "Subsequent steps walk through the captured stages one at a time before streaming production draws.",
            );
        };
        let kernel = kernel_name(d.kernel);
        let found = self.basins.iter().filter(|b| !b.pruned).count();
        match self.stage {
            Stage::Scout => Narration::new(
                "Mapped posterior basins",
                format!("Multi-start scouts located {found} active basins and estimated their local scales."),
                "Knowing the basin layout and any exact coordinate symmetries lets Cascade select a matching kernel instead of relying on one fixed sampler.",
            )
            .fact("Basins kept", d.n_basins_effective.to_string())
            .fact("Traps pruned", d.n_pruned_traps.to_string()),
            Stage::Warmup => Narration::new(
                "Completed adaptive warmup",
                "Ran warmup chains to screen basin evidence, test funnel conditioning, and estimate preconditioning scales.",
                "Warmup tunes step sizes and covariance geometry before locking them; none of these warmup states count as production draws.",
            ),
            Stage::Freeze => Narration::new(
                "Froze sampling plan",
                format!("Routed this posterior to {kernel} and locked all tuning parameters."),
                "Freezing the metric, step size, and routing before production guarantees a stationary target distribution.",
            )
            .fact("Kernel", kernel),
            Stage::Chain => {
                let flight = self.flight();
                if !self.landed && flight.as_ref().is_none_or(|f| f.last.is_none()) {
                    return Narration::new(
                        "Ready for production draws",
                        "The chain starts from where warmup ended.",
                        "Warmup fixed the metric and the step size, so from here on the chain keeps the posterior exactly.",
                    );
                }
                let q = self.chain[self.cursor];
                let Some(f) = flight else {
                    return Narration::new(
                        "Recorded a draw",
                        match self.previous() {
                            Some(p) if p == q => format!("The chain stayed at {} and records it again.", at(q)),
                            Some(p) => format!("The chain moved from {} to {}.", at(p), at(q)),
                            None => format!("The first draw of this batch landed at {}.", at(q)),
                        },
                        if kernel_integrates(d) {
                            "The dashed arc connects consecutive draws. It does not show the trajectory between them."
                        } else {
                            "This kernel jumps to a proposal without visiting the space in between, which the dashed arc spans."
                        },
                    )
                    .fact("Kernel", kernel);
                };
                let said = match f.last {
                    _ if self.landed => {
                        let chosen = f.orbit.chosen;
                        let n = f.states();
                        if chosen == q {
                            Narration::new(
                                "Drew a state from the trajectory",
                                format!("Selected {} from {n} states.", at(q)),
                                "States with less energy error are more likely. Then the chain draws a new momentum and rolls on from here.",
                            )
                        } else {
                            Narration::new(
                                "Drew a state and moved it to a mirror image",
                                format!("Selected {} from {n} states and recorded its image {}.", at(chosen), at(q)),
                                "Scouting found that the density has this symmetry. Sending each draw to a random copy covers all copies equally.",
                            )
                        }
                    }
                    Some(Move::Coarse { level, .. }) => Narration::new(
                        "Turned down a coarse step",
                        format!("A trial at {} failed the energy check for this curvature.", step_size(*level)),
                        "WALNUTS tries the same stretch again with half the step size. The chain can pass a narrow neck and still take long steps elsewhere.",
                    ),
                    Some(Move::Step { level, .. }) if *level > 0 => Narration::new(
                        format!("Took a leapfrog step at {}", step_size(*level)),
                        format!("One of {} short steps that replace a whole step here.", 1u32 << level),
                        "The step size follows the local curvature. Trials back from the end correct for how likely this choice was.",
                    ),
                    _ => Narration::new(
                        "Took a leapfrog step",
                        "Extended one end of the trajectory by a full step.",
                        "The trajectory doubles in length until it starts to turn back on itself, as in NUTS.",
                    ),
                };
                let end = match f.last {
                    Some(Move::Step { to, .. }) => Some(to.u + to.k - f.orbit.start.u - f.orbit.start.k),
                    _ => None,
                };
                let said = said.fact("Trajectory states", f.states().to_string());
                match end.filter(|_| !self.landed) {
                    Some(dh) => said.fact("Energy error ΔH", signed(dh)),
                    None => said,
                }
                .chart(f.energy_chart())
            }
        }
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
                let st = if i == Stage::Warmup as usize && self.skipped_warmup {
                    3
                } else if i < self.stage as usize {
                    2
                } else if i == self.stage as usize {
                    1
                } else {
                    0
                };
                (name.into(), st)
            })
            .collect()
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        if !self.solved {
            return false;
        }
        index == self.stage as usize
            && match self.stage {
                Stage::Chain => !self.draws.is_empty(),
                _ => true,
            }
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let Some(d) = &self.diag else {
            out.push(Metric::new("Routed kernel", "Pending"));
            out.push(Metric::new("Geometry", "Basins & empirical spread"));
            return;
        };
        out.push(Metric::new("Routed kernel", kernel_name(d.kernel)));
        let basins = if d.n_pruned_traps > 0 {
            format!("{} ({} pruned)", d.n_basins_effective, d.n_pruned_traps)
        } else {
            d.n_basins_effective.to_string()
        };
        out.push(Metric::new("Basins", basins));
        if d.symmetry_ln_order > 0.01 {
            let order = d.symmetry_ln_order.exp().round().max(2.0) as u64;
            let mode = if d.symmetry_spread {
                "spread"
            } else if d.kernel == Some(CascadeKernel::FrozenStudentImh) {
                "unfolded"
            } else {
                "folded"
            };
            out.push(Metric::new("Symmetry", format!("|G| = {order} · {mode}")));
        } else {
            out.push(Metric::new("Symmetry", "none"));
        }
        let cond = if d.cond_gaussian_active {
            "Cond-Gaussian"
        } else if d.subspace_funnel_active {
            "Subspace funnel"
        } else if d.kernel != Some(CascadeKernel::AdaptiveWalnuts) {
            "Delegated"
        } else if d.metric_dense {
            "Dense Fisher"
        } else if d.metric_rank > 0 {
            "Block-LR Fisher"
        } else {
            "Diag Fisher"
        };
        out.push(Metric::new("Conditioning", cond));
        if d.kernel == Some(CascadeKernel::AdaptiveWalnuts) {
            out.push(Metric::new(
                "WALNUTS",
                if d.walnuts_active {
                    format!("k_max = {}", d.walnuts_max_halvings)
                } else {
                    "smooth off".into()
                },
            ));
        }
        let explorers = self.tournament_explorers.max(d.n_basin_explorers);
        if explorers > 0 {
            let txt = if self.tournament_dropped > 0 {
                format!("{explorers} explorers · {} dropped", self.tournament_dropped)
            } else {
                format!("{explorers} explorers")
            };
            out.push(Metric::new("Basin evidence", txt));
        }
        out.push(Metric::new(
            "Geometry",
            match d.kernel {
                Some(CascadeKernel::MultiChartBridge | CascadeKernel::FrozenStudentImh) => "Mode charts",
                _ => "Empirical ellipse",
            },
        ));
        if self.total_divergences > 0 {
            out.push(Metric::new("Divergences", self.total_divergences.to_string()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if !self.solved {
            return;
        }
        let multimodal_charts = matches!(
            self.diag.as_ref().and_then(|d| d.kernel),
            Some(CascadeKernel::MultiChartBridge | CascadeKernel::FrozenStudentImh)
        );
        // Basin rings and local scales during Scout, or as mode charts for delegated multimodal kernels.
        if self.stage == Stage::Scout || multimodal_charts {
            for b in &self.basins {
                let l = [b.scale, 0.0, b.scale];
                if b.pruned {
                    if self.stage == Stage::Scout {
                        s.ellipse(Ink::Frame, b.mode, l, 0.85, 0.25, flag::DASHED);
                        s.ring(Ink::Frame, b.mode, 3.0, 0.35);
                    }
                } else {
                    let alpha = (0.45 + 0.45 * b.weight.sqrt()).clamp(0.45, 0.85);
                    s.ellipse(Ink::Frame, b.mode, l, 1.0, alpha, 0);
                    s.ring(Ink::Frame, b.mode, 4.0, 0.85);
                }
            }
        }

        // Original-coordinate warmup trajectories during Warmup stage (omitted when a funnel map is active).
        if self.stage == Stage::Warmup {
            for path in &self.warmup_paths {
                if path.len() >= 2 {
                    s.path(Ink::Frame, path.as_flattened(), 1.1, 0.45);
                }
            }
        }

        // Empirical target-space covariance ellipse for unimodal/WALNUTS/ROW-MHMC routes.
        if !multimodal_charts && matches!(self.stage, Stage::Warmup | Stage::Freeze | Stage::Chain) {
            if let Some((mean, chol)) = self.fit_ellipse {
                for r in [1.0, 2.0] {
                    s.ellipse(Ink::Frame, mean, chol, r, 0.75, if r == 1.0 { 0 } else { flag::DASHED });
                }
            }
        }

        // Genuine warmup endpoints in Freeze (when available in target coordinates); live chain
        // markers and intra-batch moves during Production.
        if self.stage == Stage::Freeze {
            if let Some(end) = self.warmup_end {
                s.marker(Ink::Frame, end, 5.0);
            }
        } else if self.stage == Stage::Chain {
            match self.flight() {
                Some(f) => self.draw_flight(&f, s),
                None if self.landed => {
                    let q = self.chain[self.cursor];
                    if let Some(p) = self.previous() {
                        arc(s, Ink::Primary, p, q);
                    }
                    s.marker(Ink::Primary, q, 5.0);
                }
                None => {}
            }
        }
    }
}

/// A jump. The arc is not a path.
fn arc(s: &mut Scene, ink: Ink, from: [f64; 2], to: [f64; 2]) {
    s.with_role(flag::LINK, |s| {
        s.dashed(ink, &[from[0], from[1], to[0], to[1]], 1.5, 0.85)
    });
}

impl CascadeV08 {
    fn draw_flight(&self, f: &Flight, s: &mut Scene) {
        let start = f.orbit.start;
        if self.landed {
            let q = self.chain[self.cursor];
            for side in [f.front, f.back] {
                s.path(Ink::Accept, &side.path, 2.0, 0.7);
            }
            s.ring(Ink::Accept, f.orbit.chosen, 9.0, 0.9);
            if f.orbit.chosen != q {
                arc(s, Ink::Focus, f.orbit.chosen, q);
            }
            s.marker(Ink::Primary, q, 5.0);
            return;
        }
        // The total energy bounds the trajectory. With a funnel map it also counts the map's
        // volume, which is not a level of the density.
        if self.diag.as_ref().is_some_and(|d| !d.subspace_funnel_active) {
            s.level(Ink::Focus, -(start.u + start.k), 1.4, 0.55, flag::DASHED);
        }
        let grown = match f.last {
            Some(Move::Step { forward, .. }) => Some(*forward),
            _ => None,
        };
        for (forward, ink, side) in [(true, Ink::Primary, f.front), (false, Ink::Secondary, f.back)] {
            s.with_role(if grown == Some(forward) { flag::ROLL } else { 0 }, |s| {
                s.path(ink, &side.path, 2.0, 0.95);
                s.dots(ink, &side.visits_xy, 1.8, 0.8);
            });
        }
        s.ring(Ink::Frame, start.x, 6.0, 0.7);
        match f.last {
            Some(Move::Step { forward, drift, .. }) => {
                let path = if *forward { &f.front.path } else { &f.back.path };
                s.head(Ink::Primary, &path[path.len() - 2 * (drift.len() + 1)..], 5.0);
            }
            Some(Move::Coarse { path, .. }) => {
                s.dashed(Ink::Reject, path.as_flattened(), 1.6, 0.8);
                s.ring(Ink::Reject, path[path.len() - 1], 5.0, 0.9);
                s.marker(Ink::Primary, path[0], 5.0);
            }
            None => s.marker(Ink::Primary, start.x, 5.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    /// Every WALNUTS batch plays back as real leapfrog steps, through the funnel maps as well,
    /// and each trajectory begins where the one before it selected a state.
    #[test]
    fn walnuts_draws_come_from_recovered_trajectories() {
        let (mut mapped, mut halved, mut mirrored) = (0, 0, 0);
        for id in crate::targets::ALL_TARGETS {
            for seed in 0..6 {
                let o = Oracle::new(crate::targets::Target::new(id, 1));
                let mut s = CascadeV08::new(&o, [f64::NAN; 2], &mut Rng::new(seed));
                s.run_batch(&o, 250, 77 * seed + 5, true);
                let d = s.diag.as_ref().unwrap();
                if d.kernel != Some(CascadeKernel::AdaptiveWalnuts) {
                    assert!(s.orbits.is_empty());
                    continue;
                }
                assert_eq!(s.orbits.len(), s.chain.len(), "{} seed {seed}: not recovered", id.key());
                mapped += usize::from(d.subspace_funnel_active);
                for (i, orbit) in s.orbits.iter().enumerate() {
                    if i > 0 {
                        assert_eq!(orbit.start.x, s.orbits[i - 1].chosen);
                    }
                    let mut visited = vec![orbit.start];
                    let mut ends = [orbit.start.x; 2];
                    for m in &orbit.moves {
                        match m {
                            Move::Step { forward, to, drift, .. } => {
                                visited.push(*to);
                                let from = std::mem::replace(&mut ends[usize::from(*forward)], to.x);
                                assert_eq!(drift.last(), Some(&to.x));
                                assert_eq!(drift.len() > 1, d.subspace_funnel_active);
                                // A curve through the wrong map would jump at one of its ends.
                                let curve: Vec<_> = std::iter::once(&from).chain(drift).collect();
                                let pieces = curve.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
                                let (longest, sum) = pieces.fold((0.0, 0.0), |(m, s), l| (l.max(m), s + l));
                                assert!(drift.len() == 1 || longest < 0.6 * sum, "{curve:?}");
                            }
                            Move::Coarse { .. } => halved += 1,
                        }
                    }
                    assert!(visited.iter().any(|v| v.x == orbit.chosen));
                    assert!(visited.iter().all(|v| v.k >= 0.0));
                    mirrored += usize::from(orbit.chosen != s.chain[i]);
                }
            }
        }
        assert!(mapped > 0 && halved > 0 && mirrored > 0, "{mapped} {halved} {mirrored}");
    }

    #[test]
    fn cascade_v08_runs_and_approaches_key_geometries() {
        for (target, expected_kernel) in [
            ("stiff_gaussian", "Split-Harmonic ROW-MHMC"),
            ("student_t", "Frozen Student-t IMH"),
            ("banana", "Adaptive WALNUTS"),
            ("four_modes", ""),
        ] {
            let mut e = Engine::new(target, 1, "cascade_v08", 42, f64::NAN, f64::NAN);
            assert_eq!(e.step_draws(600), 600, "{target}");
            let m = e.metrics();
            if !expected_kernel.is_empty() {
                assert!(m.contains(expected_kernel), "{target}: {m}");
            }
            let tv = e.tv_to_truth();
            assert!(tv.is_finite() && tv < 0.30, "{target}: TV {tv:.3} ({m})");
        }
    }

    #[test]
    fn cascade_v08_refills_continuously_past_first_batch() {
        let mut e = Engine::new("banana", 1, "cascade_v08", 42, f64::NAN, f64::NAN);
        assert_eq!(e.step_draws(750), 750);
        assert!(!e.halted());
        assert_eq!(e.sample_count(), 750);
        assert!(e.samples(800).iter().all(|x| x.is_finite()));
    }
}
