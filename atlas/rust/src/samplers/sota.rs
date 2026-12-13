//! Numenomics v0.5 · SotaPlan (Paper 16), driven by the real engine
//! (`numenomics_vnext::sota::run_sota`).
//!
//! The atlas does not re-implement any part of the method. One engine call runs the whole
//! composed pipeline — Pathfinder basins, a CGTT conditional-subspace pullback, a routed
//! frozen kernel (WALNUTS-NUTS, split-harmonic ROW-MHMC, or the multi-chart bridge) — and
//! the page then reveals the engine's draws one at a time during the Readout stage.
//! Everything numeric on the sheet is engine output: the routed kernel, the effective
//! basin count, the CGTT rank, the PSIS `k̂`, the harmonic rank, the step size and the
//! warmup/total evaluation counts come straight from `SotaDiagnostics`. The atlas only
//! maps the draws into the draw list and draws the running mean/ellipse of what has been
//! revealed so far.
//!
//! The engine may abstain honestly (budget exhausted before two draws per chain, or an
//! uncertified coupled burn-in when one is required). The config below never requires the
//! coupled certificate, and an abstention is shown as a note with no draws rather than
//! dressed up as a result. This sheet is a 2D teaching illustration of the mechanism;
//! quantitative benchmarks live in `apin`, not here.

use crate::core::{mat, DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_vnext::sota::{run_sota, SotaKernel, SotaRunConfig, SotaRunOutput};
use numenomics_vnext::target::Target as VNextTarget;

/// Evaluation budget handed to SotaPlan. Browser-friendly: enough for the warmup
/// (basins, CGTT discovery, kernel fit) and two short chains, small enough to stay snappy.
const MAX_EVALS: usize = 45_000;
/// Chains run by the engine. Two chains keep the page light while still showing the
/// pooled readout.
const N_CHAINS: usize = 2;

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
    /// Flat (point, weight) list revealed during Readout, chain-major.
    flat: Vec<([f64; 2], f64)>,
    total: usize,
    cursor: usize,
    draws: Draws,
    bounds: [f64; 4],
    note: String,
    phase_label: String,
    phase_tone: Tone,
}

impl Sota {
    /// `params[0]`: draws per chain, 50..=500 (default 250).
    /// `params[1]`: route override (0 auto, 1 WALNUTS-NUTS, 2 Split-Harmonic ROW-MHMC,
    /// 3 Multi-Chart Bridge).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let draws_per_chain = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(n) => (n.clamp(50, 500)) as usize,
            None => 250,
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
            flat: Vec::new(),
            total: 0,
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
        let out = run_sota(&t, &self.config());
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
        // Flatten chain-major, carrying importance weights when the engine produced any.
        let w_max = out.log_weights.as_ref().map(|lw| {
            lw.iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let mut flat: Vec<([f64; 2], f64)> = Vec::new();
        let mut idx = 0usize;
        for chain in &out.chains {
            for p in chain {
                let w = match (&out.log_weights, w_max) {
                    (Some(lw), Some(m)) if idx < lw.len() && lw[idx].is_finite() => (lw[idx] - m).exp(),
                    (Some(_), _) => 0.0,
                    _ => 1.0,
                };
                if p.len() >= 2 && p[0].is_finite() && p[1].is_finite() {
                    flat.push(([p[0], p[1]], w));
                }
                idx += 1;
            }
        }
        self.total = flat.len();
        let kind = if out.log_weights.is_some() { DrawKind::Weighted } else { DrawKind::Markov };
        self.draws = Draws::new(kind);
        self.flat = flat;
        self.out = Some(out);
        self.stage = Stage::Readout;
        self.cursor = 0;
        self.set_phase("SotaPlan: warmup fitted the plan; revealing the readout draws", Tone::Active);
        false
    }

    fn do_readout(&mut self) -> bool {
        if self.cursor >= self.total {
            self.stage = Stage::Done;
            return false;
        }
        let (p, w) = self.flat[self.cursor];
        self.cursor += 1;
        self.draws.push(p, w);
        let name = kernel_name(self.out.as_ref().and_then(|o| o.diagnostics.kernel));
        let n_chains = self.out.as_ref().map_or(N_CHAINS, |o| o.chains.len().max(1));
        self.set_phase(
            format!("Readout ({name}): draw {}/{} across {n_chains} chains", self.cursor, self.total),
            Tone::Active,
        );
        true
    }

    fn set_phase(&mut self, label: impl Into<String>, tone: Tone) {
        self.phase_label = label.into();
        self.phase_tone = tone;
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
            out.push(Metric::new("Divergences", d.n_divergent.to_string()));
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
        if let Some((c, l)) = self.running_ellipse() {
            s.ellipse(Ink::Accept, c, l, 1.0, 0.7, flag::DASHED);
            s.ellipse(Ink::Accept, c, l, 2.0, 0.35, flag::DASHED);
            s.ring(Ink::Accept, c, 5.0, 0.85);
        }
        if let Some(o) = &self.out {
            let d = &o.diagnostics;
            if o.abstained {
                s.label(Ink::Reject, self.frac(0.03, 0.92), "SotaPlan abstained — see Note");
            } else {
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
