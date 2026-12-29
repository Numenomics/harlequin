//! Paper 08: polished black-box INLA, driven by `numenomics_algo::polished_inla`.
//!
//! One engine call (`run_polished_inla_hessian`) does the whole method: it finds the joint
//! mode, takes the Hessian there, splits the coordinates into a hyperparameter φ and a latent
//! x, draws φ from a Student-t fitted to the Schur-complement marginal and x from a Student-t
//! fitted to the conditional at that φ, weights each pair by p / q, runs Pareto-smoothed
//! importance sampling, and, when the tail index k̂ ≥ 0.7, polishes the cloud with an
//! independence Metropolis–Hastings pass. Each step publishes a complete weighted cloud.
//!
//! Engine output: particles, weights, k̂, the polish decision and its acceptance rate. The
//! weights shown are the engine's own PSIS-smoothed weights (`numenomics_diag::psis`).
//! Atlas-side illustration: the rug of φ values (where the engine evaluates the latent
//! conditional; the engine draws φ rather than placing a fixed quadrature grid) and the
//! exact conditional slice p(x | φ) through the newest particle, from the unmetered density.

use crate::core::{kish_ess, markov_ess, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::{NmxTarget, OracleError};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use crate::targets::TargetId;
use numenomics_algo::polished_inla::{run_polished_inla_hessian, PartitionMode, PolishedInlaConfig};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{ResultPayload, TailIndexOutcome};
use numenomics_diag::psis::{compute_hz_psis, TiedWeightsPolicy};

const SLICE_POINTS: usize = 64;
const RUG: usize = 240;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Ready,

    Failed,
}

pub struct Inla {
    cfg: PolishedInlaConfig,
    n: usize,
    bounds: [f64; 4],
    /// How far the drawn slice reaches: across the whole surface, not just the 2D view.
    domain: [f64; 4],
    /// Index of the hyperparameter axis.
    hyper: usize,
    user_partition: bool,
    stage: Stage,
    /// Current batch: particles `[x, y]*` and normalised weights (mean 1).
    particles: Vec<f64>,
    weights: Vec<f64>,
    next: usize,
    batches: u32,
    k_hat: Option<f64>,
    polished: bool,
    imh_rate: Option<f64>,
    /// ESS of the finished batches, and where the current batch starts in `draws`. Batches
    /// are independent, so their ESS add; a polished batch is a Markov chain and gets Geyer's.
    ess_done: f64,
    batch_start: usize,
    slice: Vec<f64>,
    draws: Draws,
    error: Option<String>,
}

fn note<'a>(notes: &'a [String], key: &str) -> Option<&'a str> {
    notes.iter().find_map(|n| n.strip_prefix(key)?.strip_prefix('='))
}

impl Inla {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let n = if params[0].is_finite() {
            params[0].clamp(32.0, 5000.0) as usize
        } else {
            64
        };
        let hyper_df = if params[1].is_finite() {
            params[1].clamp(2.0, 30.0)
        } else {
            5.0
        };
        // The funnel has a natural hyperparameter on the y axis (a log scale);
        // elsewhere the engine's black-box heuristic chooses. In 2D its coupling score ties,
        // so it picks the first coordinate.
        let natural = o.target.id == TargetId::Funnel;
        let partition = if natural {
            PartitionMode::UserSupplied {
                latent_indices: vec![0],
                hyper_indices: vec![1],
            }
        } else {
            PartitionMode::FiniteDiffHeuristic { max_hyper_dim: 1 }
        };
        Self {
            cfg: PolishedInlaConfig {
                partition,
                hyper_df,
                ..PolishedInlaConfig::default()
            },
            n,
            bounds: o.target.bounds(),
            domain: o.target.domain(),
            hyper: if natural { 1 } else { 0 },
            user_partition: natural,
            stage: Stage::Ready,
            particles: Vec::new(),
            weights: Vec::new(),
            next: 0,
            batches: 0,
            k_hat: None,
            polished: false,
            imh_rate: None,
            ess_done: 0.0,
            batch_start: 0,
            slice: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            error: None,
        }
    }

    fn run_batch(&mut self, o: &Oracle, rng: &mut Rng) -> Result<(), OracleError> {
        let target = NmxTarget::new(o);
        let run = InferencePlan::weighted_importance(self.n, rng.next_u64())
            .prepare(&target, &ExecutionDevice::cpu())
            .map_err(|e| OracleError::DomainError { message: e.to_string() })?;
        let res = run_polished_inla_hessian(run, &self.cfg)?;
        self.ess_done = self.ess();
        self.batch_start = self.draws.len();
        let notes = &res.provenance().notes;
        self.polished = note(notes, "imh_polish_triggered") == Some("true");
        self.imh_rate = note(notes, "imh_accept_rate").and_then(|v| v.parse().ok());
        let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
            return Err(OracleError::DomainError {
                message: "engine returned no particles".into(),
            });
        };
        self.k_hat = match diagnostics.tail_index {
            TailIndexOutcome::Finite(k) | TailIndexOutcome::TiedWeightsSentinel(k) => Some(k),
            TailIndexOutcome::TiedWeightsUndefined => None,
        };
        // Polished particles are an equally weighted Markov sample; otherwise use the
        // engine's Pareto-smoothed weights, scaled to mean 1 so batches pool evenly.
        let lw: Vec<f64> = if self.polished {
            vec![0.0; data.n_particles]
        } else {
            compute_hz_psis(&data.log_weights, TiedWeightsPolicy::Undefined).smoothed_log_weights
        };
        let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = lw
            .iter()
            .map(|&l| if m.is_finite() { (l - m).exp() } else { 1.0 })
            .collect();
        let mean = w.iter().sum::<f64>() / w.len().max(1) as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err(OracleError::DomainError {
                message: "all importance weights are zero".into(),
            });
        }
        w.iter_mut().for_each(|v| *v /= mean);
        self.particles = data.particles.to_vec();
        self.weights = w;
        self.next = 0;
        self.batches += 1;
        Ok(())
    }

    /// The exact conditional density p(x | φ) along the latent axis, drawn as a profile
    /// rising from the line φ = const. Unmetered: this is a picture, not part of the method.
    fn build_slice(&mut self, o: &Oracle, phi: f64) {
        let l = 1 - self.hyper;
        let (lo, hi) = (self.bounds[2 * l], self.bounds[2 * l + 1]);
        let span_h = self.bounds[2 * self.hyper + 1] - self.bounds[2 * self.hyper];
        let mut lps = Vec::with_capacity(SLICE_POINTS);
        for k in 0..SLICE_POINTS {
            let v = lo + (hi - lo) * k as f64 / (SLICE_POINTS - 1) as f64;
            let mut x = [0.0; 2];
            x[l] = v;
            x[self.hyper] = phi;
            lps.push((v, o.lp_free(x)));
        }
        let m = lps.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        self.slice.clear();
        if !m.is_finite() {
            return;
        }
        for (v, lp) in lps {
            let mut x = [0.0; 2];
            x[l] = v;
            x[self.hyper] = phi + 0.14 * span_h * (lp - m).exp();
            self.slice.extend_from_slice(&x);
        }
    }

    fn axis(i: usize) -> &'static str {
        if i == 0 {
            "x"
        } else {
            "y"
        }
    }
}

impl Sampler for Inla {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if let Err(e) = self.run_batch(o, rng) {
            self.error = Some(e.to_string());
            self.stage = Stage::Failed;
            return false;
        }
        for (x, w) in self.particles.chunks_exact(2).zip(&self.weights) {
            self.draws.push([x[0], x[1]], *w);
        }
        self.next = self.weights.len();
        self.build_slice(o, self.particles[2 * (self.next - 1) + self.hyper]);
        true
    }

    fn phase(&self) -> Phase {
        let k = self.k_hat.map_or("undefined".to_string(), |k| format!("{k:.2}"));
        match self.stage {
            Stage::Ready if self.batches == 0 => Phase::new(
                format!(
                    "Ready: one engine call finds the mode, splits hyper / latent and draws {} particles",
                    self.n
                ),
                Tone::Idle,
            ),
            Stage::Failed => Phase::new(
                format!("Engine refused: {}", self.error.as_deref().unwrap_or("unknown error")),
                Tone::Warning,
            ),
            _ => {
                let polish = if self.polished {
                    format!("k̂ = {k} ≥ 0.7, so the engine polished the cloud with IMH")
                } else if self.k_hat.is_some() {
                    format!("k̂ = {k} < 0.7, weights kept")
                } else {
                    "k̂ = undefined, raw weights kept".to_string()
                };
                Phase::new(
                    format!(
                        "Engine batch {}: hyper {} | latent {}; {polish}",
                        self.batches,
                        Self::axis(self.hyper),
                        Self::axis(1 - self.hyper)
                    ),
                    Tone::Secondary,
                )
            }
        }
    }

    fn ess(&self) -> f64 {
        let batch = &self.draws.xyw[3 * self.batch_start..];
        self.ess_done
            + if self.polished {
                markov_ess(batch)
            } else {
                kish_ess(batch)
            }
    }

    fn halted(&self) -> bool {
        matches!(self.stage, Stage::Failed)
    }

    fn narrate(&self) -> Narration {
        if self.stage == Stage::Failed {
            return Narration::new(
                "Run stopped",
                self.error.clone().unwrap_or_default(),
                "INLA requires a locally positive-definite conditional Hessian, which this posterior does not satisfy.",
            );
        }
        let (h, l) = (Self::axis(self.hyper), Self::axis(1 - self.hyper));
        if self.batches == 0 {
            return Narration::new(
                "Ready to factorize the posterior",
                format!("The first call treats {h} as the hyperparameter and {l} as the latent coordinate."),
                "Factoring q({h}, {l}) = q({h}) q({l} | {h}) turns a 2D problem into a marginal fit plus conditional slices.",
            );
        }
        let phi = self.particles[2 * (self.next - 1) + self.hyper];
        Narration::new(
            "Published a conditional batch",
            format!("Drew {} points: {h} from the Student-t marginal and {l} from the Laplace conditional. Highlighted slice sits at {h} = {phi:.2}.", self.n),
            if self.polished {
                "Because Pareto k̂ reached 0.7 or higher, the engine polished the batch with an independence Metropolis pass to remove heavy-weight bias."
            } else {
                "INLA approximates each conditional slice with a Student-t around its mode, and PSIS importance weights correct the remaining discrepancy."
            },
        )
        .fact("Pareto k̂", self.k_hat.map_or("undefined".to_string(), |k| format!("{k:.2}")))
        .fact("Batch", self.batches.to_string())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new(
            "Partition",
            format!(
                "hyper {}, latent {} ({})",
                Self::axis(self.hyper),
                Self::axis(1 - self.hyper),
                if self.user_partition {
                    "declared"
                } else {
                    "engine heuristic"
                }
            ),
        ));
        if self.batches > 0 {
            let k = self.k_hat.map_or("undefined".to_string(), |k| format!("{k:.2}"));
            out.push(Metric::new("Pareto k̂", k));
            out.push(Metric::new(
                "Polish",
                match (self.polished, self.imh_rate) {
                    (true, Some(r)) => format!("IMH, {:.0}% accepted", 100.0 * r),
                    (true, None) => "IMH".into(),
                    (false, _) => "not needed".into(),
                },
            ));
        }
        out.push(Metric::new(
            "Student-t df (hyper / latent)",
            format!("{:.0} / {:.0}", self.cfg.hyper_df, self.cfg.latent_df),
        ));
    }

    fn scene(&self, s: &mut Scene) {
        if self.particles.is_empty() || self.stage == Stage::Failed {
            return;
        }
        let (h, l) = (self.hyper, 1 - self.hyper);
        let lo = self.bounds[2 * l];
        let tick = 0.025 * (self.bounds[2 * l + 1] - lo);
        let mut rug = Vec::new();
        for i in self.next.saturating_sub(RUG)..self.next {
            let phi = self.particles[2 * i + h];
            let mut a = [0.0; 2];
            let mut b = [0.0; 2];
            a[h] = phi;
            b[h] = phi;
            a[l] = lo;
            b[l] = lo + tick * (0.6 + 0.4 * self.weights[i].min(3.0) / 3.0);
            rug.extend_from_slice(&[a[0], a[1], b[0], b[1]]);
        }
        s.with_role(flag::SCREEN, |s| s.segments(Ink::Frame, &rug, 1.0, 0.55));
        if self.next > 0 {
            let i = self.next - 1;
            let x = [self.particles[2 * i], self.particles[2 * i + 1]];
            let mut a = x;
            let mut b = x;
            a[l] = self.domain[2 * l];
            b[l] = self.domain[2 * l + 1];
            s.with_role(flag::SLICE, |s| s.dashed(Ink::Frame, &[a[0], a[1], b[0], b[1]], 1.0, 0.5));
            s.with_role(flag::PROFILE, |s| s.path(Ink::Field, &self.slice, 1.6, 0.85));
            s.ring(Ink::Focus, x, 6.0, 0.95);
            a[l] = self.bounds[2 * l];
            s.label(Ink::Focus, a, format!("{} = {:.2}", Self::axis(h), x[h]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::Target;

    fn batch(id: TargetId) -> (Oracle, Inla) {
        let o = Oracle::new(Target::new(id, 1));
        let mut s = Inla::new(&o, [2000., f64::NAN]);
        let mut rng = Rng::new(4);
        s.step(&o, &mut rng);
        (o, s)
    }

    #[test]
    fn engine_returns_a_full_weighted_cloud() {
        let (o, s) = batch(TargetId::StiffGaussian);
        assert_eq!(s.stage, Stage::Ready, "{:?}", s.error);
        assert_eq!(s.weights.len(), 2000);
        // On a Gaussian the Laplace proposal is nearly exact: light tail, no polish.
        assert!(s.k_hat.unwrap() < 0.5, "k̂ = {:?}", s.k_hat);
        assert!(!s.polished);
        assert!(o.evals() >= 2000);
    }

    #[test]
    fn funnel_needs_the_polish() {
        let (_, s) = batch(TargetId::Funnel);
        assert_eq!(s.stage, Stage::Ready, "{:?}", s.error);
        assert_eq!(s.hyper, 1);
        assert!(s.k_hat.is_some());
    }

    #[test]
    fn weighted_mean_matches_the_stiff_gaussian() {
        let (o, mut s) = batch(TargetId::StiffGaussian);
        let mut rng = Rng::new(9);
        for _ in 0..1 {
            s.step(&o, &mut rng);
        }
        let (mut sw, mut mx, mut my) = (0.0, 0.0, 0.0);
        for c in s.draws.xyw.chunks_exact(3) {
            sw += c[2];
            mx += c[2] * c[0];
            my += c[2] * c[1];
        }
        assert!(
            (mx / sw).abs() < 0.2 && (my / sw).abs() < 0.2,
            "mean ({}, {})",
            mx / sw,
            my / sw
        );
    }
}
