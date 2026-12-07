//! Paper 11, speculative parallel-in-time HMC, driven by `numenomics_gpu::speculative_hmc`
//! (CPU path, `run_speculative_hmc`, Linear-Lookahead).
//!
//! Atlas side (the engine takes the surrogate as an input): Phase 1 freezes a quadratic
//! Laplace surrogate at the highest mode found, log p̃(q) = −½ (q − μ)ᵀ P (q − μ), and
//! starts the chain at μ + ½ · sd · ξ as in the paper. The mass matrix is diag(P).
//!
//! Engine side: everything else. The engine drafts K transitions with surrogate leapfrog
//! (assuming each is accepted), verifies all K proposals against the true density in one
//! batched call, and commits exact Metropolis–Hastings transitions up to and including the
//! first rejection; drafts after it started from the wrong state and are discarded.
//!
//! To animate it, this module calls the engine for a chunk of transitions at a time and
//! records what the engine touched: every surrogate-gradient point (the draft leapfrog
//! paths) and every batched verification (the proposals). Matching those against the
//! returned draws recovers each batch's accepted prefix, which is then replayed one
//! micro-step at a time. Engine evaluations happen when a chunk is computed.

use std::cell::RefCell;
use std::collections::VecDeque;

use crate::core::{mat, modes, Draws, DrawKind, Metric, Oracle, Phase, Sampler, Tone};
use crate::nmx::{NmxEval, NmxTarget};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, DensityEvaluator, DensityOracle, EvalOutcome, LocalOracle,
    OracleDescriptor, OracleError,
};
use numenomics_core::plan::ExecutionDevice;
use numenomics_core::result::ResultPayload;
use numenomics_gpu::speculative_hmc::{run_speculative_hmc, SpeculativeHmcConfig};

/// Surrogate leapfrog step size (the engine's default).
const STEP_SIZE: f64 = 0.15;
/// Lookahead windows per engine call.
const WINDOWS_PER_CALL: usize = 8;
const TAIL: usize = 30;

fn device() -> ExecutionDevice {
    if cfg!(target_arch = "wasm32") {
        ExecutionDevice::wasm()
    } else {
        ExecutionDevice::cpu()
    }
}

/// What the engine touched, in order.
enum Touch {
    SurrogateGrad([f64; 2]),
    Batch(Vec<[f64; 2]>),
}

/// The atlas oracle with batched evaluation, recording each batch the engine verifies.
struct Recorded<'a> {
    o: &'a Oracle,
    log: &'a RefCell<Vec<Touch>>,
}

struct RecordedEval<'a> {
    inner: NmxEval<'a>,
    log: &'a RefCell<Vec<Touch>>,
}

impl LocalOracle for Recorded<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        NmxTarget::new(self.o).descriptor()
    }
}

impl DensityOracle for Recorded<'_> {
    type Evaluator<'b>
        = RecordedEval<'b>
    where
        Self: 'b;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(RecordedEval { inner: NmxTarget::new(self.o).eval(), log: self.log })
    }
}

impl DensityEvaluator for RecordedEval<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.inner.log_density(theta)
    }
}

impl BatchLogDensityEvaluator for RecordedEval<'_> {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        if states_flat.len() != 2 * n_states || lps_out.len() < n_states {
            return Err(OracleError::DomainError { message: "batch shape mismatch".into() });
        }
        let mut rows = Vec::with_capacity(n_states);
        for (j, row) in states_flat.chunks_exact(2).enumerate() {
            lps_out[j] = self.inner.log_density(row)?;
            rows.push([row[0], row[1]]);
        }
        self.log.borrow_mut().push(Touch::Batch(rows));
        Ok(())
    }
}

/// One verified batch, reconstructed from the engine's trace.
struct Batch {
    /// Surrogate leapfrog path of each draft.
    paths: Vec<Vec<f64>>,
    proposals: Vec<[f64; 2]>,
    /// Exact Metropolis–Hastings outcome of each committed transition.
    accepted: Vec<bool>,
    /// State after each committed transition.
    states: Vec<[f64; 2]>,
    /// Index of the transition where draft and exact decisions disagreed.
    disagreement: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Plan,
    /// Showing drafts `0..n` of the front batch.
    Draft(usize),
    Verified,
    /// `n` transitions of the front batch committed.
    Commit(usize),
    Failed,
}

pub struct Speculative {
    k: usize,
    l_draft: usize,
    seed: u64,
    calls: u64,
    stage: Stage,
    mu: [f64; 2],
    chol: [f64; 3],
    prec: [[f64; 2]; 2],
    q: [f64; 2],
    queue: VecDeque<Batch>,
    shown: Option<Batch>,
    tail: Vec<f64>,
    draws: Draws,
    error: String,
    /// Replayed transitions (for the readout of what is on screen).
    committed: u64,
    accepted: u64,
    // Engine telemetry, summed over calls (runs ahead of the replay).
    t_batches: u64,
    t_evals: u64,
    t_committed: u64,
    t_accepted: u64,
    t_disagreements: u64,
}

impl Speculative {
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let q = o.target.init_point();
        Self {
            k: if params[0].is_finite() { (params[0] as usize).clamp(1, 32) } else { 8 },
            l_draft: if params[1].is_finite() { (params[1] as usize).clamp(1, 40) } else { 6 },
            seed: rng.next_u64(),
            calls: 0,
            stage: Stage::Plan,
            mu: q,
            chol: [1.0, 0.0, 1.0],
            prec: [[1.0, 0.0], [0.0, 1.0]],
            q,
            queue: VecDeque::new(),
            shown: None,
            tail: Vec::new(),
            draws: Draws::new(DrawKind::Markov),
            error: String::new(),
            committed: 0,
            accepted: 0,
            t_batches: 0,
            t_evals: 0,
            t_committed: 0,
            t_accepted: 0,
            t_disagreements: 0,
        }
    }

    /// Phase 1 (atlas side): Laplace surrogate at the highest mode and a dispersed start.
    fn plan(&mut self, o: &Oracle, rng: &mut Rng) {
        let mut starts = vec![o.target.init_point()];
        starts.extend(modes::grid_starts(o.target.bounds(), 3));
        if let Some(&(m, _)) = modes::find(o, &starts, 1.0).first() {
            let cov = mat::cov_from_neg_hessian(o.hessian(m), 1e-3);
            if let (Some(c), Some(p)) = (mat::chol(cov), mat::inv(cov)) {
                self.mu = m;
                self.chol = c;
                self.prec = p;
            }
        }
        let d = mat::lmul(self.chol, [0.5 * rng.normal(), 0.5 * rng.normal()]);
        self.q = [self.mu[0] + d[0], self.mu[1] + d[1]];
        self.draws.push(self.q, 1.0);
        self.tail = self.q.to_vec();
    }

    /// Run the engine for the next chunk of transitions and rebuild its batches.
    fn call_engine(&mut self, o: &Oracle) -> Result<(), String> {
        let n_draws = self.k * WINDOWS_PER_CALL;
        let log = RefCell::new(Vec::new());
        let oracle = Recorded { o, log: &log };
        let cfg = SpeculativeHmcConfig {
            n_chains: 1,
            n_warmup: 0,
            n_draws,
            lookahead_k: self.k,
            step_size: STEP_SIZE,
            n_leapfrog: self.l_draft,
            seed: self.seed.wrapping_add(self.calls.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            mass_diag: Some(vec![self.prec[0][0].max(1e-12), self.prec[1][1].max(1e-12)]),
            initial_positions: Some(vec![self.q.to_vec()]),
        };
        self.calls += 1;
        let (mu, p) = (self.mu, self.prec);
        let grad = |q: &[f64], g: &mut [f64]| {
            log.borrow_mut().push(Touch::SurrogateGrad([q[0], q[1]]));
            let d = [q[0] - mu[0], q[1] - mu[1]];
            g[0] = -(p[0][0] * d[0] + p[0][1] * d[1]);
            g[1] = -(p[1][0] * d[0] + p[1][1] * d[1]);
        };
        let out = run_speculative_hmc(&oracle, &device(), &cfg, grad).map_err(|e| e.to_string())?;
        let ResultPayload::ChainDraws { data, .. } = out.result.payload() else {
            return Err("engine returned no chain draws".into());
        };
        let draws: Vec<[f64; 2]> = (0..n_draws)
            .map(|i| [data.get(i, 0, 0).unwrap_or(f64::NAN), data.get(i, 0, 1).unwrap_or(f64::NAN)])
            .collect();

        // Group surrogate-gradient points into drafts (L + 1 per draft) and drafts into batches.
        let per_draft = self.l_draft + 1;
        let mut pending: Vec<Vec<f64>> = Vec::new();
        let mut cur: Vec<f64> = Vec::new();
        let mut raw: Vec<(Vec<Vec<f64>>, Vec<[f64; 2]>)> = Vec::new();
        for t in log.into_inner() {
            match t {
                Touch::SurrogateGrad(x) => {
                    cur.extend_from_slice(&x);
                    if cur.len() == 2 * per_draft {
                        pending.push(std::mem::take(&mut cur));
                    }
                }
                Touch::Batch(rows) => {
                    if rows.len() != pending.len() || !cur.is_empty() {
                        return Err("engine trace did not match the draft schedule".into());
                    }
                    raw.push((std::mem::take(&mut pending), rows));
                }
            }
        }

        // Walk the draws to find each batch's committed prefix.
        let mut s = 0;
        let mut prev = self.q;
        let mut disagreements = 0;
        for (paths, proposals) in raw {
            let kk = proposals.len();
            let mut b = Batch { paths, proposals, accepted: Vec::new(), states: Vec::new(), disagreement: None };
            for j in 0..kk {
                let Some(&state) = draws.get(s) else {
                    return Err("engine committed fewer draws than its batches imply".into());
                };
                let exact = state == b.proposals[j];
                if !exact && state != prev {
                    return Err("draw is neither the proposal nor the previous state".into());
                }
                b.accepted.push(exact);
                b.states.push(state);
                prev = state;
                s += 1;
                // Drafts assume acceptance, so the first exact rejection is the disagreement.
                if !exact {
                    b.disagreement = Some(j);
                    disagreements += 1;
                    break;
                }
            }
            self.queue.push_back(b);
        }
        if s != n_draws || disagreements != out.telemetry.total_disagreements {
            return Err(format!(
                "trace mismatch: {s}/{n_draws} draws, {disagreements}/{} disagreements",
                out.telemetry.total_disagreements
            ));
        }
        let t = &out.telemetry;
        self.t_batches += t.n_batches as u64;
        self.t_evals += t.total_speculative_evals as u64;
        self.t_committed += t.total_committed_steps as u64;
        self.t_accepted += t.total_accepted_steps as u64;
        self.t_disagreements += t.total_disagreements as u64;
        Ok(())
    }

    fn front(&self) -> Option<&Batch> {
        self.queue.front()
    }
}

impl Sampler for Speculative {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Failed => true,
            Stage::Plan => {
                self.plan(o, rng);
                self.stage = Stage::Draft(0);
                false
            }
            Stage::Draft(n) => {
                if self.queue.is_empty() {
                    if let Err(e) = self.call_engine(o) {
                        self.error = e;
                        self.stage = Stage::Failed;
                        return false;
                    }
                }
                if n == 0 {
                    self.shown = None;
                }
                let kk = self.front().map_or(0, |b| b.paths.len());
                self.stage = if n < kk { Stage::Draft(n + 1) } else { Stage::Verified };
                false
            }
            Stage::Verified | Stage::Commit(_) => {
                let n = if let Stage::Commit(n) = self.stage { n } else { 0 };
                let b = self.queue.front().unwrap();
                let state = b.states[n];
                let ok = b.accepted[n];
                let total = b.states.len();
                self.q = state;
                self.committed += 1;
                if ok {
                    self.accepted += 1;
                }
                self.draws.push(state, 1.0);
                self.tail.extend_from_slice(&state);
                if self.tail.len() > 2 * TAIL {
                    self.tail.drain(..2);
                }
                if n + 1 >= total {
                    self.shown = self.queue.pop_front();
                    self.stage = Stage::Draft(0);
                } else {
                    self.stage = Stage::Commit(n + 1);
                }
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Failed => Phase::new(format!("Engine refused: {}", self.error), Tone::Bad),
            Stage::Plan => Phase::new("Fitting the Laplace surrogate", Tone::Idle),
            Stage::Draft(0) => match &self.shown {
                Some(b) => match b.disagreement {
                    Some(j) => Phase::new(
                        format!("Disagreement at {}, {} drafts discarded", j + 1, b.paths.len() - j - 1),
                        Tone::Bad,
                    ),
                    None => Phase::new(format!("All {} committed", b.paths.len()), Tone::Good),
                },
                None => Phase::new("Surrogate frozen", Tone::Idle),
            },
            Stage::Draft(n) => Phase::new(
                format!("Drafting {}/{} on the surrogate", n, self.front().map_or(0, |b| b.paths.len())),
                Tone::Secondary,
            ),
            Stage::Verified => Phase::new(
                format!("Verified {} in one batch", self.front().map_or(0, |b| b.paths.len())),
                Tone::Warning,
            ),
            Stage::Commit(n) => Phase::new(
                format!("Committed {}/{}", n, self.front().map_or(0, |b| b.states.len())),
                Tone::Good,
            ),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        if self.t_batches > 0 {
            let n = self.t_committed as f64;
            out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * self.t_accepted as f64 / n)));
            out.push(Metric::new("Commits per batch", format!("{:.2} of {}", n / self.t_batches as f64, self.k)));
            out.push(Metric::new("Disagreements", format!("{}", self.t_disagreements)));
            out.push(Metric::new("Discarded drafts", format!("{}", self.t_evals - self.t_committed)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Plan {
            return;
        }
        s.ellipse(Ink::Frame, self.mu, self.chol, 1.0, 0.5, 0);
        s.ellipse(Ink::Frame, self.mu, self.chol, 2.0, 0.4, flag::DASHED);
        s.label(Ink::Frame, self.mu, "Laplace surrogate");
        s.path(Ink::Primary, &self.tail, 1.0, 0.35);

        // A finished batch stays on screen until the next draft appears.
        let (batch, drafted, checked, committed) = match self.stage {
            Stage::Draft(0) => (self.shown.as_ref(), usize::MAX, true, usize::MAX),
            Stage::Draft(n) => (self.front(), n, false, 0),
            Stage::Verified => (self.front(), usize::MAX, true, 0),
            Stage::Commit(n) => (self.front(), usize::MAX, true, n),
            _ => (None, 0, false, 0),
        };
        if let Some(b) = batch {
            for (j, (path, prop)) in b.paths.iter().zip(&b.proposals).enumerate() {
                if j >= drafted {
                    break;
                }
                let done = j < committed.min(b.states.len());
                let discarded = b.disagreement.is_some_and(|d| j > d) && committed == usize::MAX;
                if discarded {
                    s.dashed(Ink::Ghost, path, 1.2, 0.45);
                    s.ring(Ink::Ghost, *prop, 4.0, 0.6);
                } else if done && b.accepted[j] {
                    s.path(Ink::Accept, path, 1.6, 0.6);
                    s.ring(Ink::Accept, *prop, 5.0, 0.9);
                } else if done {
                    s.dashed(Ink::Reject, path, 1.4, 0.7);
                    s.ring(Ink::Reject, *prop, 6.0, 0.9);
                } else {
                    s.path(Ink::Secondary, path, 1.6, 0.85);
                    s.dots(Ink::Secondary, prop, 2.5, 0.9);
                    if checked {
                        s.ring(Ink::Focus, *prop, 7.0, 0.95);
                    }
                }
                if done && b.disagreement == Some(j) {
                    s.ring(Ink::Focus, *prop, 10.0, 1.0);
                }
            }
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn run(target: TargetId, k: f64, n: usize) -> Speculative {
        let o = Oracle::new(Target::new(target, 1));
        let mut rng = Rng::new(11);
        let mut s = Speculative::new(&o, [k, 6.0], &mut rng);
        let mut done = 0;
        while done < n {
            if s.step(&o, &mut rng) {
                done += 1;
            }
            assert!(s.stage != Stage::Failed, "{}", s.error);
        }
        s
    }

    #[test]
    fn replay_matches_engine_on_a_gaussian() {
        // On a Gaussian the surrogate is the target, so the engine accepts nearly every draft.
        // `call_engine` cross-checks every replayed batch against the engine's own telemetry.
        let s = run(TargetId::StiffGaussian, 8.0, 2000);
        assert!(s.t_accepted as f64 / s.t_committed as f64 > 0.9);
        assert_eq!(s.draws().len(), 2001);
    }

    #[test]
    fn lookahead_does_not_change_the_posterior() {
        // Compare with quadrature on the near-Gaussian logistic posterior for K = 1 and K = 6.
        let t = Target::new(TargetId::Logistic, 1);
        let b = t.bounds();
        let n = 400;
        let (mut z, mut m) = (0.0, [0.0; 2]);
        for iy in 0..n {
            for ix in 0..n {
                let p = [
                    b[0] + (ix as f64 + 0.5) / n as f64 * (b[1] - b[0]),
                    b[2] + (iy as f64 + 0.5) / n as f64 * (b[3] - b[2]),
                ];
                let w = t.log_prob(p).exp();
                z += w;
                m[0] += w * p[0];
                m[1] += w * p[1];
            }
        }
        let truth = [m[0] / z, m[1] / z];
        for k in [1.0, 6.0] {
            let s = run(TargetId::Logistic, k, 40_000);
            let xyw = &s.draws().xyw;
            let cnt = xyw.len() / 3;
            let est = [0, 1].map(|d| xyw.chunks_exact(3).map(|c| c[d]).sum::<f64>() / cnt as f64);
            for d in 0..2 {
                assert!((est[d] - truth[d]).abs() < 0.15, "K={k}: {est:?} vs {truth:?}");
            }
        }
    }
}
