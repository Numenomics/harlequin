//! Inference Atlas core. One `Engine` runs one sampler on one 2D posterior and exposes
//! draws, a draw list of the sampler's machinery, and readouts to the web page.

pub mod core;
pub mod nmx;
pub(crate) mod orbits;
pub mod rng;
pub mod samplers;
pub mod scene;
pub mod targets;
pub(crate) mod vendored;

use crate::core::{Chart, DrawKind, Metric, Oracle, Sampler};
use crate::rng::Rng;
use crate::scene::Scene;
use crate::targets::{Target, TargetId, ALL_TARGETS};
use wasm_bindgen::prelude::*;

/// Safety cap so one "draw" can never hang the page.
const MAX_MICRO_STEPS_PER_DRAW: usize = 20_000;
/// Cells per axis of the reference histogram used for the distance-to-truth readout.
pub(crate) const TRUTH_CELLS: usize = 20;

#[wasm_bindgen]
pub struct Engine {
    oracle: Oracle,
    rng: Rng,
    sampler: Box<dyn Sampler>,
    method: String,
    draws_done: u64,
    micro_steps: u64,
    seed: u32,
    params: [f64; 2],
    labels: Vec<String>,
    narration_chart: Vec<f64>,
}

#[wasm_bindgen]
impl Engine {
    /// `params` are the method's two slider values; non-finite values select defaults.
    #[wasm_bindgen(constructor)]
    pub fn new(target: &str, target_seed: u32, method: &str, seed: u32, p1: f64, p2: f64) -> Engine {
        let id = TargetId::from_key(target).unwrap_or(TargetId::Banana);
        let oracle = Oracle::new(Target::new(id, target_seed));
        let mut rng = Rng::new(seed as u64 * 0x9E37_79B9 + 1);
        let sampler = samplers::build(method, &oracle, [p1, p2], &mut rng)
            .unwrap_or_else(|| samplers::build("hmc", &oracle, [p1, p2], &mut rng).unwrap());
        Engine {
            oracle,
            rng,
            sampler,
            method: method.to_string(),
            draws_done: 0,
            micro_steps: 0,
            seed,
            params: [p1, p2],
            labels: Vec::new(),
            narration_chart: Vec::new(),
        }
    }

    /// Update live slider parameters in-place when the sampler supports preserving its frozen
    /// pilot. Restores `micro_steps` and `rng` to the exact post-setup state so `Back`/replay
    /// remains bit-exact. Returns `true` if handled in-place; `false` if the caller should rebuild.
    pub fn refit_params(&mut self, p1: f64, p2: f64) -> bool {
        if let Some(base_micro_steps) = self.sampler.refit_params([p1, p2], &self.oracle, &mut self.rng) {
            self.params = [p1, p2];
            self.draws_done = self.sampler.draws().len() as u64;
            self.micro_steps = base_micro_steps;
            true
        } else {
            false
        }
    }

    pub fn method(&self) -> String {
        self.method.clone()
    }

    /// One micro-step. Returns `true` if it completed a draw.
    pub fn step_micro(&mut self) -> bool {
        if self.sampler.halted() {
            return false;
        }
        self.micro_steps += 1;
        let done = self.sampler.step(&self.oracle, &mut self.rng);
        if done {
            self.draws_done += 1;
        }
        done
    }

    /// Up to `n` complete draws. Returns how many completed.
    pub fn step_draws(&mut self, n: u32) -> u32 {
        let mut completed = 0;
        for _ in 0..n {
            let mut finished = false;
            for _ in 0..MAX_MICRO_STEPS_PER_DRAW {
                if self.sampler.halted() {
                    return completed;
                }
                if self.step_micro() {
                    finished = true;
                    break;
                }
            }
            if !finished {
                break;
            }
            completed += 1;
        }
        completed
    }

    /// Advance to the next stage change, algorithmic phase shift, or completed draw.
    ///
    /// For multi-stage samplers, steps until the active stage changes (so preparation
    /// stages are visited one by one rather than skipped). Once no further stage changes
    /// remain, or for single-stage samplers, steps until a phase change or the next draw.
    pub fn step_next_phase(&mut self) -> bool {
        if self.sampler.halted() {
            return false;
        }
        let start_stages = self.sampler.stages();
        let has_stages = !start_stages.is_empty();
        let has_ahead_stage = start_stages.iter().any(|(_, state)| *state == 0);
        let start_phase = phase_family(&self.sampler.phase().label);
        let start_had_draws = !self.sampler.draws().is_empty();

        for _ in 0..MAX_MICRO_STEPS_PER_DRAW {
            if self.sampler.halted() {
                return false;
            }
            let drew = self.step_micro();
            if has_stages {
                if self.sampler.stages() != start_stages {
                    return true;
                }
                if !has_ahead_stage && drew {
                    return true;
                }
            } else {
                if drew {
                    return true;
                }
                let now_phase = phase_family(&self.sampler.phase().label);
                if !start_had_draws && now_phase != start_phase && !is_substep_phase(&now_phase) {
                    return true;
                }
            }
        }
        false
    }

    pub fn halted(&self) -> bool {
        self.sampler.halted()
    }

    /// Seek from the same seed. A checkpoint is a real, resumable sampler state.
    /// Stage indices are zero-based. A skipped stage has no checkpoint.
    pub fn advance_to_stage(&mut self, index: usize) -> bool {
        let n = self.sampler.stages().len();
        if index >= n.max(1) {
            return false;
        }
        let [a, b] = self.params;
        let t = &self.oracle.target;
        let mut next = Self::new(t.id.key(), t.seed, &self.method, self.seed, a, b);
        if n == 0 {
            next.step_micro();
            *self = next;
            return true;
        }
        for _ in 0..MAX_MICRO_STEPS_PER_DRAW {
            if next.halted() {
                break;
            }
            if next.sampler.checkpoint(index) {
                *self = next;
                return true;
            }
            if next.sampler.stages().get(index).is_some_and(|r| r.1 == 3) {
                break;
            }
            next.step_micro();
        }
        false
    }

    pub fn bounds(&self) -> Vec<f64> {
        self.oracle.target.bounds().to_vec()
    }

    pub fn phase_label(&self) -> String {
        self.sampler.phase().label
    }

    pub fn phase_tone(&self) -> u32 {
        self.sampler.phase().tone as u32
    }

    pub fn evals(&self) -> f64 {
        self.oracle.evals() as f64
    }

    pub fn draws_done(&self) -> f64 {
        self.draws_done as f64
    }

    pub fn micro_steps(&self) -> f64 {
        self.micro_steps as f64
    }

    pub fn sample_count(&self) -> u32 {
        self.sampler.draws().len() as u32
    }

    /// Monotonic counter incremented whenever draws are pushed, cleared, or reweighted.
    pub fn draw_epoch(&self) -> f64 {
        self.sampler.draws().epoch() as f64
    }

    /// Monotonic counter incremented only when existing prefix draws/weights are cleared or rewritten.
    pub fn draw_rewrite_epoch(&self) -> f64 {
        self.sampler.draws().rewrite_epoch() as f64
    }

    /// 0 = Markov chain, 1 = weighted, 2 = exact.
    pub fn draw_kind(&self) -> u32 {
        match self.sampler.draws().kind {
            DrawKind::Markov => 0,
            DrawKind::Weighted => 1,
            DrawKind::Exact => 2,
        }
    }

    pub fn ess(&self) -> f64 {
        self.sampler.ess()
    }

    /// The most recent `max` draws as `[x, y, w]*`.
    pub fn samples(&self, max: u32) -> Vec<f64> {
        let xyw = &self.sampler.draws().xyw;
        let keep = (max as usize) * 3;
        if xyw.len() <= keep {
            xyw.clone()
        } else {
            xyw[xyw.len() - keep..].to_vec()
        }
    }

    /// Histograms of all draws over the view: `bins` counts along x, then `bins` along y.
    /// Weighted draws count by weight. Only draws inside the view on both axes count.
    pub fn marginals(&self, bins: u32) -> Vec<f64> {
        let n = bins as usize;
        let mut h = vec![0.0; 2 * n];
        let d = self.sampler.draws();
        let b = self.oracle.target.bounds();
        let weighted = d.kind == DrawKind::Weighted;
        for p in d.xyw.chunks_exact(3) {
            let i = ((p[0] - b[0]) / (b[1] - b[0]) * n as f64).floor();
            let j = ((p[1] - b[2]) / (b[3] - b[2]) * n as f64).floor();
            if i >= 0.0 && j >= 0.0 && i < n as f64 && j < n as f64 {
                let w = if weighted { p[2].max(0.0) } else { 1.0 };
                h[i as usize] += w;
                h[n + j as usize] += w;
            }
        }
        h
    }

    /// Draw list of the sampler's machinery (see `scene.rs` for the format).
    /// Also captures the labels that `scene_labels` returns.
    pub fn scene(&mut self) -> Vec<f64> {
        let mut s = Scene::new();
        self.sampler.scene(&mut s);
        self.labels = s.labels;
        s.ops
    }

    /// Interleaved latent (u, v) at surface vertices, increasing y first by row.
    pub fn transport_grid(&self, bounds: &[f64], n: usize) -> Vec<f64> {
        let Ok(bounds) = bounds.try_into() else { return Vec::new() };
        if !(2..=512).contains(&n) {
            return Vec::new();
        }
        let mut scene = Scene::for_grid(bounds, n);
        self.sampler.scene(&mut scene);
        scene.grid
    }

    /// Labels referenced by `LABEL` ops of the last `scene()` call, joined by U+001F.
    pub fn scene_labels(&self) -> String {
        self.labels.join("\u{1f}")
    }

    /// Method readouts as `label U+001F value` records joined by U+001E.
    pub fn metrics(&self) -> String {
        let mut out: Vec<Metric> = Vec::new();
        self.sampler.metrics(&mut out);
        out.iter()
            .map(|m| format!("{}\u{1f}{}", m.label, m.value))
            .collect::<Vec<_>>()
            .join("\u{1e}")
    }

    /// The last micro-step in words: `title, what, why` joined by U+001F, then the facts as
    /// `label U+001F value` records, all joined by U+001E.
    pub fn narration(&self) -> String {
        format_narration(&self.sampler.narrate())
    }

    /// The chart that goes with `narration`: a kind (0 none, 1 energy, 2 ladder, 3 bands), then data.
    /// Energy data starts with the total at the start of the path, then has `U, K` per step.
    pub fn narration_chart(&self) -> Vec<f64> {
        encode_chart(self.sampler.narrate().chart)
    }

    /// Evaluate `narrate()` once, caching its chart for `take_narration_chart()`.
    pub fn narrate_step(&mut self) -> String {
        let n = self.sampler.narrate();
        let text = format_narration(&n);
        self.narration_chart = encode_chart(n.chart);
        text
    }

    /// Drain the chart captured by the last `narrate_step()` call.
    pub fn take_narration_chart(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.narration_chart)
    }

    /// The method's stage itinerary as `label U+001F state` records joined by U+001E; empty for
    /// methods without stages. States: 0 ahead, 1 now, 2 done, 3 skipped.
    pub fn stages(&self) -> String {
        self.sampler
            .stages()
            .iter()
            .map(|(l, st)| format!("{l}\u{1f}{st}"))
            .collect::<Vec<_>>()
            .join("\u{1e}")
    }

    /// Total variation distance between the (weighted) draws and the exact posterior,
    /// both binned on a 20x20 grid over the viewport. 0 is perfect, 1 is disjoint.
    pub fn tv_to_truth(&self) -> f64 {
        let draws = self.sampler.draws();
        let n = draws.len();
        if n == 0 {
            return 1.0;
        }
        let b = self.oracle.target.bounds();
        let mut hist = vec![0.0; TRUTH_CELLS * TRUTH_CELLS];
        let mut tot = 0.0;
        for c in draws.xyw.chunks_exact(3) {
            let w = if draws.kind == DrawKind::Weighted {
                c[2].max(0.0)
            } else {
                1.0
            };
            let ix = ((c[0] - b[0]) / (b[1] - b[0]) * TRUTH_CELLS as f64).floor();
            let iy = ((c[1] - b[2]) / (b[3] - b[2]) * TRUTH_CELLS as f64).floor();
            if ix >= 0.0 && iy >= 0.0 && (ix as usize) < TRUTH_CELLS && (iy as usize) < TRUTH_CELLS {
                hist[iy as usize * TRUTH_CELLS + ix as usize] += w;
                tot += w;
            }
        }
        if tot <= 0.0 {
            return 1.0;
        }
        // Two histograms that each sum to 1 are at most 1 apart; the cap only removes rounding.
        (0.5 * hist
            .iter()
            .zip(cached_truth(&self.oracle.target))
            .map(|(h, t)| (h / tot - t).abs())
            .sum::<f64>())
        .min(1.0)
    }
}

thread_local! {
    /// The last reference histogram, keyed by posterior. Restarting or changing a method keeps
    /// the posterior, and the motorcycle density is too slow to re-grid on every restart.
    static TRUTH: std::cell::RefCell<Option<(TargetId, u32, Vec<f64>)>> = const { std::cell::RefCell::new(None) };
}

fn cached_truth(t: &Target) -> Vec<f64> {
    TRUTH.with(|c| {
        let mut c = c.borrow_mut();
        match &*c {
            Some((id, seed, h)) if *id == t.id && *seed == t.seed => h.clone(),
            _ => {
                let h = truth_histogram(t);
                *c = Some((t.id, t.seed, h.clone()));
                h
            }
        }
    })
}

fn truth_histogram(t: &Target) -> Vec<f64> {
    let b = t.bounds();
    let sub = 6;
    let n = TRUTH_CELLS * sub;
    let mut lps = vec![0.0; n * n];
    let mut m = f64::NEG_INFINITY;
    for iy in 0..n {
        for ix in 0..n {
            let x = b[0] + (ix as f64 + 0.5) / n as f64 * (b[1] - b[0]);
            let y = b[2] + (iy as f64 + 0.5) / n as f64 * (b[3] - b[2]);
            let lp = t.log_prob([x, y]);
            lps[iy * n + ix] = lp;
            if lp > m {
                m = lp;
            }
        }
    }
    let mut hist = vec![0.0; TRUTH_CELLS * TRUTH_CELLS];
    for iy in 0..n {
        for ix in 0..n {
            hist[(iy / sub) * TRUTH_CELLS + ix / sub] += (lps[iy * n + ix] - m).exp();
        }
    }
    let tot: f64 = hist.iter().sum();
    hist.iter().map(|h| h / tot).collect()
}

/// Keys of all posteriors, comma-separated, in display order.
#[wasm_bindgen]
pub fn target_keys() -> String {
    ALL_TARGETS.iter().map(|t| t.key()).collect::<Vec<_>>().join(",")
}

/// Keys of all methods, comma-separated.
#[wasm_bindgen]
pub fn method_keys() -> String {
    samplers::METHOD_KEYS.join(",")
}

/// `name, blurb, x label, y label, equal aspect (0/1), xmin, xmax, ymin, ymax`, joined by U+001F.
#[wasm_bindgen]
pub fn target_info(key: &str, seed: u32) -> String {
    let t = Target::new(TargetId::from_key(key).unwrap_or(TargetId::Banana), seed);
    let (xl, yl) = t.axis_labels();
    let b = t.bounds();
    [
        t.name().to_string(),
        t.blurb().to_string(),
        xl.to_string(),
        yl.to_string(),
        (t.equal_aspect() as u8).to_string(),
        b[0].to_string(),
        b[1].to_string(),
        b[2].to_string(),
        b[3].to_string(),
    ]
    .join("\u{1f}")
}

/// Log-density on an `nx` x `ny` grid of cell centres over the viewport, shifted so the
/// maximum is 0. Row-major from the bottom row (ymin) up.
#[wasm_bindgen]
pub fn density_grid(key: &str, seed: u32, nx: usize, ny: usize) -> Vec<f64> {
    let t = Target::new(TargetId::from_key(key).unwrap_or(TargetId::Banana), seed);
    grid_in(&t, t.bounds(), nx, ny)
}

/// The unnormalized log-density at a point. The grids are shifted to a peak of zero, so the
/// page needs one absolute value to place a level set on them.
#[wasm_bindgen]
pub fn log_density(key: &str, seed: u32, x: f64, y: f64) -> f64 {
    Target::new(TargetId::from_key(key).unwrap_or(TargetId::Banana), seed).log_prob([x, y])
}

/// Log-density on an `n` x `n` grid over `Target::domain`, followed by that box. The 2D viewport
/// and its mass estimates are unchanged.
#[wasm_bindgen]
pub fn surface_grid(key: &str, seed: u32, n: usize) -> Vec<f64> {
    let t = Target::new(TargetId::from_key(key).unwrap_or(TargetId::Banana), seed);
    let b = t.domain();
    let mut data = grid_in(&t, b, n, n);
    data.extend(b);
    data
}

fn grid_in(t: &Target, b: [f64; 4], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(nx * ny);
    let mut m = f64::NEG_INFINITY;
    for iy in 0..ny {
        let y = b[2] + (iy as f64 + 0.5) / ny as f64 * (b[3] - b[2]);
        for ix in 0..nx {
            let x = b[0] + (ix as f64 + 0.5) / nx as f64 * (b[1] - b[0]);
            let lp = t.log_prob([x, y]);
            let lp = if lp.is_finite() { lp } else { f64::NEG_INFINITY };
            m = m.max(lp);
            out.push(lp);
        }
    }
    out.into_iter()
        .map(|v| if v.is_finite() { v - m } else { -1e9 })
        .collect()
}

fn format_narration(n: &crate::core::Narration) -> String {
    std::iter::once([n.title.as_str(), n.what.as_str(), n.why.as_str()].join("\u{1f}"))
        .chain(n.facts.iter().map(|m| format!("{}\u{1f}{}", m.label, m.value)))
        .collect::<Vec<_>>()
        .join("\u{1e}")
}

fn encode_chart(chart: Chart) -> Vec<f64> {
    let (kind, data) = match chart {
        Chart::None => (0.0, Vec::new()),
        Chart::Energy { start, steps } => (1.0, std::iter::once(start).chain(steps).collect()),
        Chart::Ladder(v) => (2.0, v),
        Chart::Bands(v) => (3.0, v),
    };
    std::iter::once(kind).chain(data).collect()
}

/// Normalize a phase label by stripping numeric counters so transitions between
/// genuinely different phases (e.g. `Locating modes` -> `Local MCMC`) are detected
/// while ignoring intra-step counters (`Leapfrog 1/12` -> `Leapfrog 2/12`).
fn phase_family(label: &str) -> String {
    label
        .chars()
        .filter(|c| !c.is_ascii_digit())
        .collect::<String>()
        .trim()
        .to_string()
}

fn is_substep_phase(family: &str) -> bool {
    let lower = family.to_ascii_lowercase();
    lower.starts_with("leapfrog")
        || lower.starts_with("forward")
        || lower.starts_with("backward")
        || lower.starts_with("momentum")
}

#[cfg(test)]
mod tests;

#[test]
fn step_next_phase_visits_stages_before_draws() {
    let mut cascade = Engine::new("funnel", 1, "cascade_v08", 1710, f64::NAN, f64::NAN);
    assert!(cascade.step_next_phase());
    assert_eq!(cascade.sample_count(), 0, "first Next phase should stop at an intermediate stage");
    let mut visited = vec![cascade.phase_label()];
    for _ in 0..4 {
        assert!(cascade.step_next_phase());
        visited.push(cascade.phase_label());
    }
    assert!(cascade.sample_count() > 0, "subsequent Next phase calls should reach draws: {visited:?}");

    let mut smc = Engine::new("funnel", 1, "smc", 1710, f64::NAN, f64::NAN);
    assert!(smc.step_next_phase());
    let first = smc.stages();
    assert!(smc.step_next_phase());
    assert_ne!(smc.stages(), first, "SMC Next phase should advance to the next stage");

    let mut hmc = Engine::new("banana", 1, "hmc", 42, f64::NAN, f64::NAN);
    assert!(hmc.step_next_phase());
    assert_eq!(hmc.draws_done(), 1.0, "single-stage HMC Next phase should complete one draw");
}

#[test]
fn no_method_precomputes_draws_in_new() {
    for &key in samplers::METHOD_KEYS {
        let mut engine = Engine::new("banana", 1, key, 42, f64::NAN, f64::NAN);
        assert_eq!(engine.sample_count(), 0, "{key}");
        assert!(engine.evals() <= 1.0, "{key}: {} evaluations", engine.evals());
        assert!(engine.scene().iter().all(|v| v.is_finite()), "{key}");
        let _ = (engine.metrics(), engine.phase_label(), engine.stages());
    }
}

#[test]
fn active_stage_checkpoints_are_resumable() {
    for &method in samplers::METHOD_KEYS {
        let mut engine = Engine::new("banana", 1, method, 42, f64::NAN, f64::NAN);
        if engine.sampler.stages().is_empty() {
            continue;
        }
        assert_eq!(engine.step_draws(2), 2, "{method}");
        for (i, (name, state)) in engine.sampler.stages().into_iter().enumerate() {
            if state == 3 {
                continue;
            }
            assert!(engine.advance_to_stage(i), "{method} / {name}");
            assert_eq!(engine.sampler.stages()[i].1, 1, "{method} / {name}");
            assert_eq!(engine.step_draws(1), 1, "{method} / {name}");
        }
    }
}
