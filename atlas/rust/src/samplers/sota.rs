//! Numenomics v0.5 · SotaPlan (Paper 16), driven by the real engine
//! (`numenomics_vnext::sota::run_sota_with_plan`).
//!
//! The atlas does not re-implement any part of the method. One engine call runs the whole
//! composed pipeline — Pathfinder basins, a CGTT conditional-subspace pullback, a routed
//! frozen kernel (WALNUTS-NUTS, split-harmonic ROW-MHMC, or the multi-chart bridge) — and
//! the page then reveals the engine's draws one at a time during the Readout stage.
//! Everything numeric on the sheet is engine output: the routed kernel, the effective
//! basin count, the CGTT rank, the PSIS `k̂`, the harmonic rank, the step size and the
//! warmup/total evaluation counts come straight from `SotaDiagnostics`. The atlas shows
//! the frozen plan geometry alongside the revealed portion of each chain.
//!
//! The engine may abstain honestly (budget exhausted before two draws per chain, or an
//! uncertified coupled burn-in when one is required). The config below never requires the
//! coupled certificate, and an abstention is shown as a note with no draws rather than
//! dressed up as a result. This sheet is a 2D teaching illustration of the mechanism;
//! quantitative benchmarks live in `apin`, not here.

use crate::core::{mat, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_vnext::sota::{
    run_sota_with_plan, BridgeChart, LatentGeometry, PlanKernel, SotaKernel, SotaPlan, SotaRunConfig,
    SotaRunOutput,
};
use numenomics_vnext::target::Target as VNextTarget;

/// Evaluation budget handed to SotaPlan. Browser-friendly: enough for the warmup
/// (basins, CGTT discovery, kernel fit) and two short chains, small enough to stay snappy.
const MAX_EVALS: usize = 120_000;
const N_CHAINS: usize = 2;
const CHAIN_INKS: [Ink; N_CHAINS] = [Ink::Primary, Ink::Secondary];

// ============================================================================
// Target adapter (identical in spirit to `cascade.rs`)
// ============================================================================

/// The atlas posterior as a SotaPlan [`VNextTarget`]. Every call goes through the atlas
/// [`Oracle`], so evaluations made inside the engine are counted like any other.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Plan,
    Readout,
    Done,
}

fn kernel_name(k: Option<SotaKernel>) -> &'static str {
    match k {
        Some(SotaKernel::WalnutsNuts) => "WALNUTS-NUTS",
        Some(SotaKernel::RowMhmc) => "Split-Harmonic ROW-MHMC",
        Some(SotaKernel::MultiChartBridge) => "Multi-Chart Bridge",
        None => "n/a",
    }
}

// ============================================================================
// The sampler
// ============================================================================

pub struct Sota {
    stage: Stage,
    seed: u64,
    draws_per_chain: usize,
    force_kernel: Option<SotaKernel>,
    out: Option<SotaRunOutput>,
    plan: Option<SotaPlan>,
    /// Round-robin (point, weight, source chain) readout.
    flat: Vec<([f64; 2], f64, usize)>,
    chain_revealed: [Vec<[f64; 2]>; N_CHAINS],
    cursor: usize,
    draws: Draws,
    bounds: [f64; 4],
    note: String,
    phase_label: String,
    phase_tone: Tone,
}

impl Sota {
    /// `params[0]`: draws per chain, 100..=1000 (default 500).
    /// `params[1]`: route override (0 auto, 1 WALNUTS-NUTS, 2 Split-Harmonic ROW-MHMC,
    /// 3 Multi-Chart Bridge).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let draws_per_chain = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(n) => n.clamp(100, 1000) as usize,
            None => 500,
        };
        let force_kernel = match params[1].is_finite().then(|| params[1].round() as i64) {
            Some(1) => Some(SotaKernel::WalnutsNuts),
            Some(2) => Some(SotaKernel::RowMhmc),
            Some(3) => Some(SotaKernel::MultiChartBridge),
            _ => None,
        };
        Self {
            stage: Stage::Plan,
            seed: rng.next_u64(),
            draws_per_chain,
            force_kernel,
            out: None,
            plan: None,
            flat: Vec::new(),
            chain_revealed: std::array::from_fn(|_| Vec::new()),
            cursor: 0,
            draws: Draws::new(DrawKind::Markov),
            bounds: o.target.bounds(),
            note: String::new(),
            phase_label: "Ready".into(),
            phase_tone: Tone::Idle,
        }
    }

    fn config(&self) -> SotaRunConfig {
        SotaRunConfig {
            parallel_chains: false,
            max_evals: MAX_EVALS,
            max_seconds: None,
            n_chains: N_CHAINS,
            draws_per_chain: self.draws_per_chain,
            warmup_frac: 0.25,
            seed: self.seed,
            require_coupled_burnin: false,
            enable_cgtt: true,
            force_kernel: self.force_kernel,
        }
    }

    fn frac(&self, fx: f64, fy: f64) -> [f64; 2] {
        let b = self.bounds;
        [b[0] + fx * (b[1] - b[0]), b[2] + fy * (b[3] - b[2])]
    }

    fn do_plan(&mut self, o: &Oracle) -> bool {
        let t = AtlasTarget { o };
        let (out, plan) = run_sota_with_plan(&t, &self.config());
        self.plan = plan;
        if out.abstained {
            self.note = format!(
                "SotaPlan abstained: {}",
                out.abstain_reason.clone().unwrap_or_else(|| "no reason given".to_string())
            );
            self.out = Some(out);
            self.stage = Stage::Done;
            self.set_phase(self.note.clone(), Tone::Bad);
            return false;
        }
        self.flat = Self::interleave(&out);
        let kind = if out.log_weights.is_some() { DrawKind::Weighted } else { DrawKind::Markov };
        self.draws = Draws::new(kind);
        self.out = Some(out);
        self.stage = Stage::Readout;
        self.set_phase("SotaPlan: warmup fitted the plan; revealing the readout draws", Tone::Active);
        false
    }

    fn interleave(out: &SotaRunOutput) -> Vec<([f64; 2], f64, usize)> {
        let w_max = out.log_weights.as_ref().map(|lw| {
            lw.iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let mut flat = Vec::with_capacity(out.chains.iter().map(Vec::len).sum());
        let max_len = out.chains.iter().map(Vec::len).max().unwrap_or(0);
        for t in 0..max_len {
            // Weights stay chain-major, including slots for any skipped points.
            let mut offset = 0;
            for (ci, chain) in out.chains.iter().enumerate() {
                let idx = offset + t;
                offset += chain.len();
                let Some(p) = chain.get(t) else { continue };
                let w = match (&out.log_weights, w_max) {
                    (Some(lw), Some(m)) if idx < lw.len() && lw[idx].is_finite() => (lw[idx] - m).exp(),
                    (Some(_), _) => 0.0,
                    _ => 1.0,
                };
                if p.len() >= 2 && p[0].is_finite() && p[1].is_finite() {
                    flat.push(([p[0], p[1]], w, ci));
                }
            }
        }
        flat
    }

    fn do_readout(&mut self) -> bool {
        let Some(&(p, w, ci)) = self.flat.get(self.cursor) else {
            self.stage = Stage::Done;
            return false;
        };
        self.cursor += 1;
        self.draws.push(p, w);
        self.chain_revealed[ci].push(p);
        let name = kernel_name(self.out.as_ref().and_then(|o| o.diagnostics.kernel));
        let n_chains = self.out.as_ref().map_or(N_CHAINS, |o| o.chains.len().max(1));
        self.set_phase(
            format!("Readout ({name}): draw {}/{} across {n_chains} chains", self.cursor, self.flat.len()),
            Tone::Active,
        );
        true
    }

    fn set_phase(&mut self, label: impl Into<String>, tone: Tone) {
        self.phase_label = label.into();
        self.phase_tone = tone;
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
            s.ring(Ink::Accept, [c[0], c[1]], 3.5, 0.80);
        }
    }

    fn draw_tails(&self, s: &mut Scene, limit: usize, alpha: f64) {
        for (ink, chain) in CHAIN_INKS.into_iter().zip(&self.chain_revealed) {
            let tail = &chain[chain.len().saturating_sub(limit)..];
            s.path(ink, tail.as_flattened(), 1.25, alpha);
        }
    }

    fn draw_heads(&self, s: &mut Scene) {
        for (ink, chain) in CHAIN_INKS.into_iter().zip(&self.chain_revealed) {
            if let Some(&head) = chain.last() {
                s.ring(ink, head, 4.5, 0.85);
            }
        }
    }

    fn draw_ellipses(s: &mut Scene, c: [f64; 2], l: [f64; 3]) {
        s.ellipse(Ink::Accept, c, l, 1.0, 0.7, flag::DASHED);
        s.ellipse(Ink::Accept, c, l, 2.0, 0.35, flag::DASHED);
        s.ring(Ink::Accept, c, 5.0, 0.85);
    }

    fn draw_plan(&self, s: &mut Scene, cgtt_rank: usize) {
        match (&self.plan, cgtt_rank) {
            (Some(plan), 1..) => {
                self.draw_grid(s, &plan.geometry);
                self.draw_tails(s, 96, 0.65);
            }
            (Some(plan), 0) => match &plan.kernel {
                PlanKernel::Bridge { charts, weights, .. } => {
                    self.draw_charts(s, charts, weights);
                    self.draw_heads(s);
                }
                PlanKernel::Row { .. } => {
                    let c = plan.geometry.center();
                    let l = plan.geometry.chol();
                    // Pack the row-major 2×2 lower triangle for Scene::ellipse.
                    Self::draw_ellipses(s, [c[0], c[1]], [l[0], l[2], l[3]]);
                    self.draw_tails(s, 96, 0.45);
                }
                PlanKernel::Nuts { .. } => {
                    self.draw_tails(s, 120, 0.72);
                    self.draw_heads(s);
                }
            },
            (None, _) => {
                if let Some((c, l)) = self.running_ellipse() {
                    Self::draw_ellipses(s, c, l);
                }
            }
        }
    }

    /// Running mean and Cholesky factor of the revealed draws (weighted when weighted).
    fn running_ellipse(&self) -> Option<([f64; 2], [f64; 3])> {
        let weighted = self.draws.kind == DrawKind::Weighted;
        let (mut sw, mut mean) = (0.0f64, [0.0f64; 2]);
        for c in self.draws.xyw.chunks_exact(3) {
            let w = if weighted { c[2].max(0.0) } else { 1.0 };
            sw += w;
            mean[0] += w * c[0];
            mean[1] += w * c[1];
        }
        if !(sw > 0.0) || self.draws.len() < 2 {
            return None;
        }
        mean[0] /= sw;
        mean[1] /= sw;
        let (mut c00, mut c01, mut c11) = (0.0f64, 0.0f64, 0.0f64);
        for c in self.draws.xyw.chunks_exact(3) {
            let w = if weighted { c[2].max(0.0) } else { 1.0 };
            let d0 = c[0] - mean[0];
            let d1 = c[1] - mean[1];
            c00 += w * d0 * d0;
            c01 += w * d0 * d1;
            c11 += w * d1 * d1;
        }
        c00 /= sw;
        c01 /= sw;
        c11 /= sw;
        let jitter = 1e-12 * (c00 + c11).max(1.0);
        mat::chol([[c00 + jitter, c01], [c01, c11 + jitter]]).map(|l| (mean, l))
    }
}

impl Sampler for Sota {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Plan => self.do_plan(o),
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
        let Some(o) = &self.out else {
            if !self.note.is_empty() {
                out.push(Metric::new("Note", self.note.clone()));
            }
            return;
        };
        let d = &o.diagnostics;
        if o.abstained {
            out.push(Metric::new("Abstained", "yes (no draws published)"));
        }
        out.push(Metric::new("Routed kernel", kernel_name(d.kernel).to_string()));
        out.push(Metric::new(
            "Basins (effective)",
            format!("{} of {} basins", d.n_basins_effective, d.n_basins),
        ));
        let cgtt = if d.cgtt_declined_at_stage0 {
            format!("{} (declined at Stage 0)", d.cgtt_rank)
        } else if !d.cgtt_attempted {
            "not attempted".to_string()
        } else {
            d.cgtt_rank.to_string()
        };
        out.push(Metric::new("CGTT rank", cgtt));
        out.push(Metric::new(
            "PSIS k̂",
            d.psis_k_hat.map_or_else(|| "n/a".to_string(), |k| format!("{k:.2}")),
        ));
        out.push(Metric::new("Harmonic rank", d.harmonic_rank.to_string()));
        out.push(Metric::new("Step size / thin", format!("{:.3} / {}", d.step_size, d.thin)));
        out.push(Metric::new("Warmup / total evals", format!("{} / {}", d.warmup_evals, d.total_evals)));
        if d.n_divergent > 0 {
            let label = if d.kernel == Some(SotaKernel::WalnutsNuts) {
                "Divergences / rev-stops"
            } else {
                "Divergences"
            };
            out.push(Metric::new(label, d.n_divergent.to_string()));
        }
        if !self.note.is_empty() {
            out.push(Metric::new("Note", self.note.clone()));
        } else if let Some(first) = d.notes.first() {
            out.push(Metric::new("Note", first.clone()));
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let names = ["1. Pathfinder Basins", "2. CGTT Subspace", "3. Frozen Kernel", "4. Readout"];
        let abstained = self.out.as_ref().is_some_and(|o| o.abstained);
        names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let s = match self.stage {
                    Stage::Plan => {
                        if i == 0 {
                            1
                        } else {
                            0
                        }
                    }
                    Stage::Readout => {
                        if i == 3 {
                            1
                        } else {
                            2
                        }
                    }
                    Stage::Done => {
                        if abstained && i == 3 {
                            3
                        } else {
                            2
                        }
                    }
                };
                (n.to_string(), s)
            })
            .collect()
    }

    fn scene(&self, s: &mut Scene) {
        if let Some(o) = &self.out {
            let d = &o.diagnostics;
            if o.abstained {
                s.label(Ink::Reject, self.frac(0.03, 0.92), "SotaPlan abstained — see Note");
            } else {
                self.draw_plan(s, d.cgtt_rank);
                s.label(
                    Ink::Frame,
                    self.frac(0.03, 0.95),
                    format!("SotaPlan · {}", kernel_name(d.kernel)),
                );
                s.label(
                    Ink::Secondary,
                    self.frac(0.03, 0.90),
                    format!("basins {} ({} effective) · CGTT rank {}", d.n_basins, d.n_basins_effective, d.cgtt_rank),
                );
            }
        }
        if let Some(last) = self.draws.xyw.chunks_exact(3).last() {
            s.ring(Ink::Focus, [last[0], last[1]], 4.0, 0.8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn run_to_done(id: TargetId, params: [f64; 2]) -> (Oracle, Sota) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(11);
        let mut s = Sota::new(&o, params, &mut rng);
        let mut guard = 0;
        while s.stage != Stage::Done && guard < 200_000 {
            s.step(&o, &mut rng);
            guard += 1;
        }
        (o, s)
    }

    #[test]
    fn interleaved_weights_keep_their_chain_major_indices() {
        let out = SotaRunOutput {
            chains: vec![
                vec![vec![1.0, 0.0], vec![f64::NAN, 0.0], vec![3.0, 0.0]],
                vec![vec![4.0, 0.0], vec![5.0, 0.0]],
            ],
            log_weights: Some(vec![0.0, -1.0, -2.0, -3.0, -4.0]),
            abstained: false,
            abstain_reason: None,
            diagnostics: Default::default(),
        };
        assert_eq!(
            Sota::interleave(&out),
            vec![
                ([1.0, 0.0], 1.0, 0),
                ([4.0, 0.0], (-3.0f64).exp(), 1),
                ([5.0, 0.0], (-4.0f64).exp(), 1),
                ([3.0, 0.0], (-2.0f64).exp(), 0),
            ]
        );
    }

    #[test]
    fn mapped_line_splits_at_invalid_and_out_of_view_points() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let s = Sota::new(&o, [f64::NAN; 2], &mut Rng::new(1));
        let xs = [0.0, 1.0, f64::NAN, 2.0, 3.0, 1e20, 1.0, 0.0];
        let mut lines = Vec::new();
        s.mapped_line(xs.into_iter().map(|x| vec![x, 0.0]), |xy| lines.push(xy.to_vec()));
        assert_eq!(lines, [[0.0, 0.0, 1.0, 0.0], [2.0, 0.0, 3.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
    }

    #[test]
    fn banana_reaches_the_readout() {
        let (_, s) = run_to_done(TargetId::Banana, [f64::NAN, f64::NAN]);
        let out = s.out.as_ref().expect("engine output");
        assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
        assert_eq!(s.stage, Stage::Done);
        assert!(!s.draws.is_empty());
        assert!(s.draws.xyw.iter().all(|v| v.is_finite()));
        let d = &out.diagnostics;
        println!(
            "banana sota: kernel={} basins={}/{} cgtt={} psis_khat={:?} harmonic={} step={:.3} thin={} evals={}/{} draws={}",
            kernel_name(d.kernel), d.n_basins, d.n_basins_effective, d.cgtt_rank,
            d.psis_k_hat, d.harmonic_rank, d.step_size, d.thin, d.warmup_evals, d.total_evals, s.draws.len()
        );
    }

    #[test]
    fn route_override_forces_the_kernel() {
        let (_, s) = run_to_done(TargetId::Banana, [f64::NAN, 1.0]);
        let out = s.out.as_ref().expect("engine output");
        assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
        assert_eq!(out.diagnostics.kernel, Some(SotaKernel::WalnutsNuts));
    }

    #[test]
    fn itinerary_is_the_four_sota_stages() {
        let (_, s) = run_to_done(TargetId::Banana, [f64::NAN, f64::NAN]);
        let it = s.stages();
        assert_eq!(it.len(), 4);
        assert_eq!(it[0].0, "1. Pathfinder Basins");
        assert_eq!(it[1].0, "2. CGTT Subspace");
        assert_eq!(it[2].0, "3. Frozen Kernel");
        assert_eq!(it[3].0, "4. Readout");
    }
}
