//! Cascade v0.8 (Layer-1 black-box two-layer engine: `numenomics_cascade::cascade::engine`).
//!
//! Runs the real Cascade v0.8 engine with an in-memory [`TraceSink`] capturing Phase-0
//! mode scouting, coordinate-symmetry discovery, warmup basin-evidence screening, and
//! per-stage chain histories, then publishes production draws live across two chains
//! and refills with independent batches for continuous stepping.
use crate::core::{at, mat, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_cascade::{
    cascade::engine::{
        run_cascade,
        trace::{Trace, TraceSink},
        CascadeConfig, CascadeDiagnostics, CascadeKernel, OutputContract,
    },
    target::Target as CascadeTarget,
};
use serde_json::Value;
use std::sync::{Arc, Mutex};

const N_CHAINS: usize = 2;
const INITIAL_DRAWS_PER_CHAIN: usize = 250;
const REFILL_DRAWS_PER_CHAIN: usize = 500;
const CHAIN_INKS: [Ink; N_CHAINS] = [Ink::Primary, Ink::Secondary];
const NAMES: [&str; 4] = [
    "Scout & symmetry",
    "Warmup & basin evidence",
    "Freeze plan",
    "Production chains",
];

struct AtlasTarget<'a> {
    o: &'a Oracle,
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
        let (lp, g) = self.o.lp_grad([x[0], x[1]]);
        grad[0] = g[0];
        grad[1] = g[1];
        if !(g[0].is_finite() && g[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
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
    /// Separate strided polylines per `(stage, chain)` so stage transitions never draw false jumps.
    warmup_paths: Vec<Vec<[f64; 2]>>,
    /// Final recorded warmup position per chain (in sampling coordinates).
    warmup_ends: [Option<[f64; 2]>; N_CHAINS],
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
            cap.warmup_ends = [None; N_CHAINS];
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

    fn history(&self, _stage: &str, chain: usize, positions: &[Vec<f64>], _grads: &[Vec<f64>]) {
        if positions.is_empty() {
            return;
        }
        let mut cap = self.inner.lock().unwrap();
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
                if chain < N_CHAINS {
                    cap.warmup_ends[chain] = Some(end);
                }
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
    warmup_ends: [Option<[f64; 2]>; N_CHAINS],
    tournament_explorers: usize,
    tournament_dropped: usize,
    fit_ellipse: Option<([f64; 2], [f64; 3])>,
    chains: [Vec<[f64; 2]>; N_CHAINS],
    cursor: [usize; N_CHAINS],
    heads: [Option<[f64; 2]>; N_CHAINS],
    prev_head: Option<[f64; 2]>,
    last_chain: usize,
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
            warmup_ends: [None; N_CHAINS],
            tournament_explorers: 0,
            tournament_dropped: 0,
            fit_ellipse: None,
            chains: [Vec::new(), Vec::new()],
            cursor: [0; N_CHAINS],
            heads: [None; N_CHAINS],
            prev_head: None,
            last_chain: 0,
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn run_batch(&mut self, o: &Oracle, draws_per_chain: usize, seed: u64, initial: bool) {
        let cap = Arc::new(Mutex::new(CapturedTrace::default()));
        let trace = Some(Trace::new(AtlasTraceSink { inner: Arc::clone(&cap) }));
        let cfg = CascadeConfig {
            max_evals: 0,
            max_seconds: None,
            n_chains: N_CHAINS,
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
        let t = AtlasTarget { o };
        let out = run_cascade(&t, &cfg);
        if out.abstained || out.chains.is_empty() || out.chains.iter().all(Vec::is_empty) {
            self.error = Some(
                out.abstain_reason
                    .unwrap_or_else(|| "Cascade abstained on this posterior".into()),
            );
            return;
        }
        let mut new_chains: [Vec<[f64; 2]>; N_CHAINS] = [Vec::new(), Vec::new()];
        for (c, raw) in out.chains.iter().take(N_CHAINS).enumerate() {
            new_chains[c] = raw
                .iter()
                .filter(|p| p.len() >= 2 && p[0].is_finite() && p[1].is_finite())
                .map(|p| [p[0], p[1]])
                .collect();
        }
        if new_chains.iter().all(Vec::is_empty) {
            self.error = Some("No finite draws returned".into());
            return;
        }
        // Refresh diagnostics, basins, and empirical target-space geometry on every batch so
        // independent refills never display stale routing or connect unrelated chains.
        let transformed_warmup =
            out.diagnostics.cond_gaussian_active || out.diagnostics.subspace_funnel_active;
        let captured = cap.lock().unwrap();
        self.basins = captured.basins.clone();
        self.tournament_explorers = captured.tournament_explorers;
        self.tournament_dropped = captured.tournament_dropped;
        if transformed_warmup {
            // `TraceSink::history` records sampling coordinates; omit overlay when a funnel
            // bijection was active so we never plot transformed coordinates in target space.
            self.warmup_paths.clear();
            self.warmup_ends = [None; N_CHAINS];
        } else {
            self.warmup_paths = captured.warmup_paths.clone();
            self.warmup_ends = captured.warmup_ends;
        }
        if initial {
            self.skipped_warmup = captured.warmup_paths.is_empty()
                && out.diagnostics.kernel != Some(CascadeKernel::AdaptiveWalnuts);
        }
        self.total_divergences += out.diagnostics.n_divergent;
        self.fit_ellipse = Self::empirical_ellipse(&new_chains);
        self.diag = Some(out.diagnostics);
        self.chains = new_chains;
        self.cursor = [0; N_CHAINS];
        // Clear chain heads on batch boundaries so production never draws a zero-length move
        // on draw 0 or connects the end of one independent run to the start of the next.
        self.heads = [None; N_CHAINS];
        self.prev_head = None;
        self.solved = true;
    }

    fn empirical_ellipse(chains: &[Vec<[f64; 2]>; N_CHAINS]) -> Option<([f64; 2], [f64; 3])> {
        let pts: Vec<[f64; 2]> = chains.iter().flatten().copied().collect();
        if pts.len() < 4 {
            return None;
        }
        let n = pts.len() as f64;
        let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
        let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
        let mut cxx = 0.0;
        let mut cxy = 0.0;
        let mut cyy = 0.0;
        for p in &pts {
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

    fn emit_draw(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let mut chosen = None;
        let start = self.draws.len() % N_CHAINS;
        for offset in 0..N_CHAINS {
            let c = (start + offset) % N_CHAINS;
            if self.cursor[c] < self.chains[c].len() {
                chosen = Some(c);
                break;
            }
        }
        let c = match chosen {
            Some(c) => c,
            None => {
                let next_seed = rng.next_u64();
                self.run_batch(o, REFILL_DRAWS_PER_CHAIN, next_seed, false);
                if self.error.is_some() {
                    return false;
                }
                (0..N_CHAINS).find(|&i| self.cursor[i] < self.chains[i].len()).unwrap_or(0)
            }
        };
        if self.cursor[c] >= self.chains[c].len() {
            return false;
        }
        let pt = self.chains[c][self.cursor[c]];
        self.cursor[c] += 1;
        self.prev_head = self.heads[c];
        self.heads[c] = Some(pt);
        self.last_chain = c;
        self.draws.push(pt, 1.0);
        true
    }

    fn is_jump_kernel(&self) -> bool {
        let Some(d) = &self.diag else {
            return false;
        };
        d.symmetry_spread
            || matches!(
                d.kernel,
                Some(CascadeKernel::FrozenStudentImh | CascadeKernel::MultiChartBridge)
            )
    }
}

impl Sampler for CascadeV08 {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.halted() {
            return false;
        }
        if !self.solved {
            self.run_batch(o, INITIAL_DRAWS_PER_CHAIN, self.seed, true);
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
            Stage::Chain => self.emit_draw(o, rng),
        }
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        if !self.solved {
            return Phase::new("Running Phase-0 scout & routing", Tone::Secondary);
        }
        Phase::new(NAMES[self.stage as usize], Tone::Active)
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "The engine could not continue from this state.");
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
                let Some(q) = self.heads[self.last_chain] else {
                    return Narration::new(
                        "Ready for production draws",
                        "Both chains start from their converged warmup endpoints.",
                        "Running two independent chains lets you compare convergence and mixing directly.",
                    );
                };
                let mut said = Narration::new(
                    format!("Chain {} emitted a draw", self.last_chain + 1),
                    match self.prev_head {
                        Some(p) if p == q => format!("Chain stayed at {}, recording it again.", at(q)),
                        Some(p) => format!("Chain moved from {} to {}.", at(p), at(q)),
                        None => format!("First draw of this batch landed at {}.", at(q)),
                    },
                    if self.is_jump_kernel() {
                        "The dashed arc connects consecutive draws across a nonlocal jump without traversing the space between them."
                    } else {
                        "The line connects consecutive chain draws; the underlying trajectory followed curved local dynamics between them."
                    },
                )
                .fact("Kernel", kernel);
                if let (Some(p), false) = (self.prev_head, self.is_jump_kernel()) {
                    said = said.fact("Displacement", format!("{:.2}", (q[0] - p[0]).hypot(q[1] - p[1])));
                }
                said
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
                    s.ellipse(
                        Ink::Frame,
                        mean,
                        chol,
                        r,
                        0.75,
                        if r == 1.0 { 0 } else { flag::DASHED },
                    );
                }
            }
        }

        // Genuine warmup endpoints in Freeze (when available in target coordinates); live chain
        // markers and intra-batch moves during Production.
        if self.stage == Stage::Freeze {
            for end in self.warmup_ends.iter().flatten() {
                s.marker(Ink::Frame, *end, 5.0);
            }
        } else if self.stage == Stage::Chain {
            for (c, head) in self.heads.iter().enumerate() {
                if let Some(p) = *head {
                    s.marker(CHAIN_INKS[c], p, 5.0);
                }
            }
            if let (Some(prev), Some(curr)) = (self.prev_head, self.heads[self.last_chain]) {
                let ink = CHAIN_INKS[self.last_chain];
                let seg = [prev[0], prev[1], curr[0], curr[1]];
                if self.is_jump_kernel() {
                    s.with_role(flag::LINK, |s| s.dashed(ink, &seg, 1.5, 0.85));
                } else {
                    s.path(ink, &seg, 1.85, 0.92);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Engine;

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
