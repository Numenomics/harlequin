//! Paper 13: single-pass generalised Bayes with an MBAR path bridge, engine-backed.
//!
//! The target is split into a prior and a likelihood ℓ (see [`Split`]). Each round:
//! 1. Engine NUTS (`numenomics_algo::nuts::run_nuts_chain`) runs one chain per anchor
//!    temperature η_k on the tempered density log π(θ) + η_k ℓ(θ).
//! 2. The pooled draws go to `numenomics_algo::genbayes::run_genbayes`, which solves MBAR
//!    across the anchors, scans the learning-rate path R(η) with a sandwich covariance, and
//!    either returns a calibrated η̂* with weighted particles or refuses with a reason.
//! 3. The page reweights the pooled draws to η = 1 (the posterior on the canvas) with MBAR
//!    and Pareto-smooths the weights with `numenomics_diag::psis`, publishing the whole set once the weights are known.
//!
//! Engine output: the anchor chains, the MBAR audit, η̂* and its particles, PSIS smoothing.
//! Atlas-side: the MBAR weights at η = 1 (the engine solves the same free energies but keeps
//! them private; a public `mbar_log_weights(reference, η)` would remove this), and the drawing.

use crate::core::{at, kish_ess, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::{DensityEvaluator, EvalOutcome, GradEvaluator, NutsChain, OracleError};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use crate::targets::TargetId;
use crate::vendored::genbayes::{
    run_genbayes, GenBayesConfig, GenBayesReferenceData, GenBayesStatus, PointwiseEval, PointwiseLogLikOracle,
};
use numenomics_algo::nuts::{
    run_nuts_segment_until, LowRankDiagMetric, NutsChainOutput, NutsConfig, NutsSegment,
};

use numenomics_core::result::ResultPayload;
use numenomics_diag::psis::{compute_hz_psis, TiedWeightsPolicy};

const WARMUP: usize = 150;
const WARMUP_CHUNK: usize = 25;
const WARMUP_CHUNKS: usize = WARMUP / WARMUP_CHUNK;
const PER_ANCHOR: usize = 200;
const TAIL: usize = 24;

/// How a target is split into prior × likelihood for tempering.
#[derive(Clone, Debug)]
pub enum Split {
    /// Logistic regression: N(0, 2.5²) prior, 16 Bernoulli observations. Natural.
    Logistic(Vec<[f64; 3]>),
    /// No data on the canvas: a broad Gaussian over the viewport is the prior and the rest of
    /// the density is one pseudo-observation. A placeholder, so η̂* carries no meaning.
    Broad { c: [f64; 2], s: [f64; 2] },
}

/// The atlas logistic data set (same generator and seed as `targets.rs`).
fn logistic_data() -> Vec<[f64; 3]> {
    let mut rng = Rng::new(20_241_207);
    let beta = [2.2, -1.6];
    (0..16)
        .map(|_| {
            let a = rng.normal();
            let b = rng.normal();
            let t = beta[0] * a + beta[1] * b;
            let p = 1.0 / (1.0 + (-t).exp());
            let label = if rng.uniform() < p { 1.0 } else { 0.0 };
            [a, b, label]
        })
        .collect()
}

fn log_sigmoid(t: f64) -> f64 {
    if t >= 0.0 {
        -(-t).exp().ln_1p()
    } else {
        t - t.exp().ln_1p()
    }
}

fn sigmoid(t: f64) -> f64 {
    1.0 / (1.0 + (-t).exp())
}

impl Split {
    pub fn for_target(o: &Oracle) -> Self {
        match o.target.id {
            TargetId::Logistic => Split::Logistic(logistic_data()),
            _ => {
                let b = o.target.bounds();
                Split::Broad {
                    c: [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])],
                    s: [0.5 * (b[1] - b[0]), 0.5 * (b[3] - b[2])],
                }
            }
        }
    }

    fn natural(&self) -> bool {
        !matches!(self, Split::Broad { .. })
    }

    fn n_obs(&self) -> usize {
        match self {
            Split::Logistic(d) => d.len(),
            _ => 1,
        }
    }

    /// Prior precision when the prior is the analytic part (diagonal).
    fn prior_prec(&self) -> Option<[f64; 2]> {
        match self {
            Split::Logistic(_) => Some([1.0 / 6.25; 2]),
            Split::Broad { s, .. } => Some([1.0 / (s[0] * s[0]), 1.0 / (s[1] * s[1])]),
        }
    }

    /// Analytic pointwise log-likelihoods and scores when the likelihood is the analytic part.
    fn lik_terms(&self, x: [f64; 2]) -> Option<(Vec<f64>, Vec<f64>, [[f64; 2]; 2])> {
        match self {
            Split::Logistic(d) => {
                let mut ll = Vec::with_capacity(d.len());
                let mut sc = Vec::with_capacity(2 * d.len());
                let mut h = [[0.0; 2]; 2];
                for &[a, b, y] in d {
                    let t = a * x[0] + b * x[1];
                    let s = sigmoid(t);
                    ll.push(if y > 0.5 { log_sigmoid(t) } else { log_sigmoid(-t) });
                    sc.extend_from_slice(&[(y - s) * a, (y - s) * b]);
                    let c = s * (1.0 - s);
                    h[0][0] += c * a * a;
                    h[0][1] += c * a * b;
                    h[1][1] += c * b * b;
                }
                h[1][0] = h[0][1];
                Some((ll, sc, h))
            }
            Split::Broad { .. } => None,
        }
    }

    /// Log prior and its gradient when the prior is the analytic part.
    fn prior(&self, x: [f64; 2]) -> Option<(f64, [f64; 2])> {
        match self {
            Split::Logistic(_) => Some((-0.5 * (x[0] * x[0] + x[1] * x[1]) / 6.25, [-x[0] / 6.25, -x[1] / 6.25])),
            Split::Broad { c, s } => {
                let u = [(x[0] - c[0]) / s[0], (x[1] - c[1]) / s[1]];
                Some((-0.5 * (u[0] * u[0] + u[1] * u[1]), [-u[0] / s[0], -u[1] / s[1]]))
            }
        }
    }

    /// Total log-likelihood ℓ(θ) and its gradient, given the full log-density and gradient.
    fn total_lik(&self, x: [f64; 2], lp: f64, g: [f64; 2]) -> (f64, [f64; 2]) {
        if let Some((ll, sc, _)) = self.lik_terms(x) {
            let n = ll.len();
            let mut gs = [0.0; 2];
            for i in 0..n {
                gs[0] += sc[2 * i];
                gs[1] += sc[2 * i + 1];
            }
            (ll.iter().sum(), gs)
        } else {
            let (p, gp) = self.prior(x).expect("one part is analytic");
            (lp - p, [g[0] - gp[0], g[1] - gp[1]])
        }
    }

    /// Whether ℓ can be computed without the density (no evaluation needed).
    fn lik_is_analytic(&self) -> bool {
        self.natural()
    }

    fn lik_only(&self, x: [f64; 2]) -> Option<f64> {
        self.lik_terms(x).map(|(ll, _, _)| ll.iter().sum())
    }
}

/// Tempered density log π(θ) + η ℓ(θ) = log p(θ) − (1 − η) ℓ(θ), one metered evaluation.
struct Tempered<'a> {
    o: &'a Oracle,
    split: &'a Split,
    eta: f64,
}

impl DensityEvaluator for Tempered<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut g = [0.0; 2];
        self.log_density_grad(theta, &mut g)
    }
}

impl GradEvaluator for Tempered<'_> {
    fn log_density_grad(&mut self, theta: &[f64], grad_out: &mut [f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let x = [theta[0], theta[1]];
        if !(x[0].is_finite() && x[1].is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let (lp, g) = self.o.lp_grad(x);
        let (l, gl) = self.split.total_lik(x, lp, g);
        let k = 1.0 - self.eta;
        let v = lp - k * l;
        grad_out[0] = g[0] - k * gl[0];
        grad_out[1] = g[1] - k * gl[1];
        if v.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(v))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

/// The prior / pointwise-likelihood view `run_genbayes` needs. Metered through the oracle.
struct Pointwise<'a> {
    o: &'a Oracle,
    split: &'a Split,
}

impl PointwiseLogLikOracle for Pointwise<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn n_obs(&self) -> usize {
        self.split.n_obs()
    }

    fn evaluate_at(&self, theta: &[f64]) -> Result<PointwiseEval, OracleError> {
        let x = [theta[0], theta[1]];
        let flat = |h: [[f64; 2]; 2]| vec![h[0][0], h[0][1], h[1][0], h[1][1]];
        match (self.split.lik_terms(x), self.split.prior_prec()) {
            // Both parts analytic (logistic): no density evaluation needed.
            (Some((ll, sc, h)), Some(pp)) => Ok(PointwiseEval {
                log_liks: ll,
                scores: sc,
                obs_neg_hessians: None,
                total_neg_hessian: flat(h),
                prior_precision: vec![pp[0], 0.0, 0.0, pp[1]],
            }),
            // Analytic likelihood, prior = the rest: P0 = −∇² log p − H_lik.
            (Some((ll, sc, h)), None) => {
                let hp = self.o.hessian(x);
                Ok(PointwiseEval {
                    log_liks: ll,
                    scores: sc,
                    obs_neg_hessians: None,
                    total_neg_hessian: flat(h),
                    prior_precision: flat([
                        [-hp[0][0] - h[0][0], -hp[0][1] - h[0][1]],
                        [-hp[1][0] - h[1][0], -hp[1][1] - h[1][1]],
                    ]),
                })
            }
            // Analytic prior, likelihood = the rest (one pseudo-observation).
            (None, Some(pp)) => {
                let (lp, g) = self.o.lp_grad(x);
                let (l, gl) = self.split.total_lik(x, lp, g);
                let hp = self.o.hessian(x);
                Ok(PointwiseEval {
                    log_liks: vec![l],
                    scores: vec![gl[0], gl[1]],
                    obs_neg_hessians: None,
                    total_neg_hessian: flat([[-hp[0][0] - pp[0], -hp[0][1]], [-hp[1][0], -hp[1][1] - pp[1]]]),
                    prior_precision: vec![pp[0], 0.0, 0.0, pp[1]],
                })
            }
            (None, None) => Err(OracleError::DomainError {
                message: "split has no analytic part".into(),
            }),
        }
    }
}

/// Free energies by the MBAR self-consistency iteration, then log-weights at η.
/// The engine solves the same equations inside `run_genbayes` but does not export them.
/// Uses a zero-allocation 2-pass scalar loop inside the convergence iterations.
pub fn mbar_log_weights(etas: &[f64], counts: &[usize], ll: &[f64], eta: f64) -> Option<Vec<f64>> {
    let m = etas.len();
    let log_n: Vec<f64> = counts.iter().map(|&c| (c as f64).ln()).collect();
    let mut f = vec![0.0; m];
    let mut next = vec![0.0; m];
    let mut denom = vec![0.0; ll.len()];

    for _ in 0..5000 {
        for (d, &l) in denom.iter_mut().zip(ll) {
            let mut mx = f64::NEG_INFINITY;
            for k in 0..m {
                let v = log_n[k] + etas[k] * l + f[k];
                if v > mx {
                    mx = v;
                }
            }
            *d = if mx.is_finite() {
                let mut sum = 0.0;
                for k in 0..m {
                    sum += (log_n[k] + etas[k] * l + f[k] - mx).exp();
                }
                mx + sum.ln()
            } else {
                mx
            };
        }
        for k in 0..m {
            let ek = etas[k];
            let mut mx = f64::NEG_INFINITY;
            for (&l, &d) in ll.iter().zip(&denom) {
                let v = ek * l - d;
                if v > mx {
                    mx = v;
                }
            }
            next[k] = if mx.is_finite() {
                let mut sum = 0.0;
                for (&l, &d) in ll.iter().zip(&denom) {
                    sum += (ek * l - d - mx).exp();
                }
                -(mx + sum.ln())
            } else {
                -mx
            };
        }
        let g = next[0];
        let mut change = 0.0_f64;
        for k in 0..m {
            next[k] -= g;
            let diff = (next[k] - f[k]).abs();
            if !diff.is_finite() {
                return None;
            }
            if diff > change {
                change = diff;
            }
            f[k] = next[k];
        }
        if change < 1e-10 {
            break;
        }
    }
    for (d, &l) in denom.iter_mut().zip(ll) {
        let mut mx = f64::NEG_INFINITY;
        for k in 0..m {
            let v = log_n[k] + etas[k] * l + f[k];
            if v > mx {
                mx = v;
            }
        }
        *d = if mx.is_finite() {
            let mut sum = 0.0;
            for k in 0..m {
                sum += (log_n[k] + etas[k] * l + f[k] - mx).exp();
            }
            mx + sum.ln()
        } else {
            mx
        };
    }
    Some(ll.iter().zip(&denom).map(|(&l, &d)| eta * l - d).collect())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Warmup,
    Ready,
    Pooled,
    Failed,
}

pub struct Mbar {
    split: Split,
    etas: Vec<f64>,
    nuts: NutsConfig,
    stage: Stage,
    rounds: u32,
    /// Chunked warmup segments per anchor so no micro-step stalls on 150-step NUTS warmup.
    warmup_segments: Vec<Vec<NutsSegment>>,
    warmup_step: usize,
    /// This round's chains, `[anchor][draw] -> [x, y]`, and their η = 1 weights (mean 1).
    chains: Vec<Vec<[f64; 2]>>,
    states: Vec<NutsChain>,
    weights: Vec<Vec<f64>>,
    next: usize,
    mbar_ok: bool,
    k_hat: Option<f64>,
    ess_frac: f64,
    status: Option<GenBayesStatus>,
    w_hat: Option<f64>,
    calibrated: Vec<f64>,
    draws: Draws,
    error: Option<String>,
}

impl Mbar {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let m = if params[0].is_finite() {
            params[0].clamp(2.0, 5.0) as usize
        } else {
            3
        };
        let lo = if params[1].is_finite() {
            params[1].clamp(0.1, 0.9)
        } else {
            0.3
        };
        // Geometric ladder from η₁ to 1.
        let etas = (0..m).map(|k| lo.powf(1.0 - k as f64 / (m - 1) as f64)).collect();
        Self {
            split: Split::for_target(o),
            etas,
            nuts: NutsConfig::default(),
            stage: Stage::Warmup,
            rounds: 0,
            warmup_segments: (0..m).map(|_| Vec::new()).collect(),
            warmup_step: 0,
            chains: vec![vec![]; m],
            states: (0..m).map(|_| NutsChain::default()).collect(),
            weights: Vec::new(),
            next: 0,
            mbar_ok: false,
            k_hat: None,
            ess_frac: f64::NAN,
            status: None,
            w_hat: None,
            calibrated: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            error: None,
        }
    }

    fn warmup_chunk(&mut self, o: &Oracle, rng: &mut Rng) {
        let m = self.etas.len();
        let k = self.warmup_step % m;
        let mut eval = Tempered {
            o,
            split: &self.split,
            eta: self.etas[k],
        };
        let (theta, metric, eps) = if let Some(prev) = self.warmup_segments[k].last() {
            let metric = NutsSegment::pooled_metric(2, &self.warmup_segments[k]);
            (prev.final_theta.clone(), metric, prev.chain.final_step_size)
        } else {
            let init = o.target.init_point();
            (vec![init[0], init[1]], LowRankDiagMetric::diagonal(&[1.0, 1.0]), 0.25)
        };
        match run_nuts_segment_until(
            &mut eval,
            &theta,
            metric,
            eps,
            WARMUP_CHUNK,
            0,
            &self.nuts,
            rng.next_u64(),
            0,
            || false,
        ) {
            Ok(seg) => {
                self.warmup_segments[k].push(seg);
                if self.warmup_segments[k].len() == WARMUP_CHUNKS {
                    let last = self.warmup_segments[k].last().unwrap();
                    let inv_mass = last.chain.inv_mass_diag.clone();
                    let final_eps = last.chain.final_step_size;
                    let final_theta = last.final_theta.clone();
                    self.states[k].state = Some(NutsChainOutput {
                        draws: final_theta,
                        energies: Vec::new(),
                        n_divergent: 0,
                        n_walnuts_reversibility_rejects: 0,
                        final_step_size: final_eps,
                        inv_mass_diag: inv_mass,
                    });
                    self.warmup_segments[k].clear();
                }
                self.warmup_step += 1;
                if self.warmup_step >= m * WARMUP_CHUNKS {
                    self.stage = Stage::Ready;
                }
            }
            Err(e) => {
                self.error = Some(e.to_string());
                self.stage = Stage::Failed;
            }
        }
    }

    fn pool(&mut self, o: &Oracle) -> Result<(), OracleError> {
        let m = self.etas.len();
        let chains = &self.chains;
        let mut pooled = Vec::with_capacity(2 * m * PER_ANCHOR);
        let mut ll = Vec::with_capacity(m * PER_ANCHOR);
        for pts in chains {
            for &x in pts {
                pooled.extend_from_slice(&x);
                // ℓ at each draw: analytic when the likelihood is, else one metered evaluation.
                ll.push(match self.split.lik_only(x) {
                    Some(l) if self.split.lik_is_analytic() => l,
                    _ => {
                        let (lp, g) = o.lp_grad(x);
                        self.split.total_lik(x, lp, g).0
                    }
                });
            }
        }
        let counts = vec![PER_ANCHOR; m];
        let reference = GenBayesReferenceData {
            dim: 2,
            anchor_weights: self.etas.clone(),
            anchor_counts: counts.clone(),
            draws: pooled,
            total_log_liks: ll.clone(),
        };
        let gb = run_genbayes(
            &reference,
            &Pointwise { o, split: &self.split },
            &GenBayesConfig::default(),
        )?;
        self.status = Some(gb.status);
        self.mbar_ok = gb.status != GenBayesStatus::MbarFailed;
        self.w_hat = gb.w_hat;
        self.calibrated.clear();
        if let Some(ResultPayload::WeightedParticles { data, .. }) =
            gb.calibrated_particles.as_ref().map(|r| r.payload())
        {
            let mx = data.log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (p, &lw) in data.particles.chunks_exact(2).zip(data.log_weights.iter()) {
                self.calibrated.extend_from_slice(&[p[0], p[1], (lw - mx).exp()]);
            }
        }
        // Weights at η = 1: MBAR across all anchors when the engine's MBAR audit passed,
        // otherwise only the η = 1 chain.
        let lw = if self.mbar_ok {
            mbar_log_weights(&self.etas, &counts, &ll, 1.0)
        } else {
            None
        };
        let flat: Vec<f64> = match lw {
            Some(lw) => {
                let hz = compute_hz_psis(&lw, TiedWeightsPolicy::Sentinel(-0.5));
                self.k_hat = hz.k_hat;
                hz.smoothed_log_weights
            }
            None => {
                self.mbar_ok = false;
                self.k_hat = None;
                (0..m * PER_ANCHOR)
                    .map(|i| {
                        if i / PER_ANCHOR == m - 1 {
                            0.0
                        } else {
                            f64::NEG_INFINITY
                        }
                    })
                    .collect()
            }
        };
        let mx = flat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = flat.iter().map(|&l| (l - mx).exp()).collect();
        let mean = w.iter().sum::<f64>() / w.len() as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err(OracleError::DomainError {
                message: "all MBAR weights vanished".into(),
            });
        }
        w.iter_mut().for_each(|v| *v /= mean);
        let xyw: Vec<f64> = chains
            .iter()
            .flatten()
            .zip(&w)
            .flat_map(|(x, &v)| [x[0], x[1], v])
            .collect();
        self.ess_frac = kish_ess(&xyw) / w.len() as f64;
        self.weights = w.chunks(PER_ANCHOR).map(|c| c.to_vec()).collect();

        self.rounds += 1;
        Ok(())
    }

    fn total(&self) -> usize {
        self.etas.len() * PER_ANCHOR
    }

    fn status_text(&self) -> String {
        match (self.status, self.w_hat) {
            (Some(GenBayesStatus::CalibratedInterior), Some(w)) => format!("η̂* = {w:.2}"),
            (Some(s), _) => format!("η̂* refused ({})", status_name(s)),
            (None, _) => "η̂* pending".into(),
        }
    }
}

fn status_name(s: GenBayesStatus) -> &'static str {
    match s {
        GenBayesStatus::CalibratedInterior => "calibrated",
        GenBayesStatus::BoundaryLow => "no root, below the search range",
        GenBayesStatus::BoundaryHigh => "no root, above the search range",
        GenBayesStatus::MbarFailed => "MBAR failed its audit",
        GenBayesStatus::PsisFailed => "PSIS k̂ too large",
        GenBayesStatus::SingularCovariance => "singular covariance",
        GenBayesStatus::UnconvergedRoot => "root did not converge",
    }
}

impl Sampler for Mbar {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.stage == Stage::Failed {
            return false;
        }
        if self.stage == Stage::Warmup {
            self.warmup_chunk(o, rng);
            return false;
        }
        if self.stage == Stage::Pooled {
            for c in &mut self.chains {
                c.clear();
            }
            self.next = 0;
            self.stage = Stage::Ready;
        }
        let k = self.next % self.etas.len();
        let mut eval = Tempered {
            o,
            split: &self.split,
            eta: self.etas[k],
        };
        match self.states[k].advance(o, &mut eval, &self.nuts, rng.next_u64(), WARMUP) {
            Ok(x) => self.chains[k].push(x),
            Err(e) => {
                self.error = Some(e.to_string());
                self.stage = Stage::Failed;
                return false;
            }
        }
        self.next += 1;
        if self.next < self.total() {
            return false;
        }
        if let Err(e) = self.pool(o) {
            self.error = Some(e.to_string());
            self.stage = Stage::Failed;
            return false;
        }
        for (c, weights) in self.chains.iter().zip(&self.weights) {
            for (&x, &w) in c.iter().zip(weights) {
                self.draws.push(x, w);
            }
        }
        self.stage = Stage::Pooled;
        true
    }
    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Failed => Phase::new(self.error.clone().unwrap_or_default(), Tone::Bad),
            Stage::Warmup => Phase::new(
                format!("Warming anchor chains {} / {}", self.warmup_step, self.etas.len() * WARMUP_CHUNKS),
                Tone::Secondary,
            ),
            Stage::Ready => Phase::new(
                format!("Anchor states {} / {}", self.next, self.total()),
                Tone::Secondary,
            ),
            Stage::Pooled => Phase::new(self.status_text(), Tone::Good),
        }
    }

    fn halted(&self) -> bool {
        matches!(self.stage, Stage::Failed)
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Failed => Narration::new("Run stopped", self.error.clone().unwrap_or_default(), "Either an anchor chain or the MBAR pooling solve failed."),
            Stage::Warmup if self.warmup_step == 0 => Narration::new(
                "Ready to run tempered chains",
                format!("{} NUTS chains will sample a ladder of inverse temperatures η up to η = 1.", self.etas.len()),
                "Lower-η targets flatten the likelihood so chains cross barriers easily; MBAR later combines every anchor.",
            ),
            Stage::Warmup => Narration::new(
                "Warming up tempered anchor chains",
                format!("Completed warmup chunk {} of {} across the {} temperature anchors.", self.warmup_step, self.etas.len() * WARMUP_CHUNKS, self.etas.len()),
                "Each anchor adapts its step size and metric to its tempered density before production draws are pooled.",
            ),
            Stage::Ready if self.next == 0 => Narration::new(
                "Warmed up tempered chains",
                format!("All {} NUTS chains are adapted and ready to collect anchor draws up to η = 1.", self.etas.len()),
                "Lower-η targets flatten the likelihood so chains cross barriers easily; MBAR later combines every anchor.",
            ),
            Stage::Ready => {
                let k = (self.next - 1) % self.etas.len();
                let x = *self.chains[k].last().unwrap_or(&[0.0; 2]);
                Narration::new(
                    format!("Stepped anchor chain at η = {:.2}", self.etas[k]),
                    format!("Moved to {}.", at(x)),
                    if k + 1 == self.etas.len() {
                        "At η = 1, this anchor targets the full posterior directly."
                    } else {
                        "Downweighting the likelihood lowers energy barriers so this anchor explores more broadly."
                    },
                )
                .fact("Anchor draws collected", format!("{} of {}", self.next, self.total()))
            }
            Stage::Pooled => Narration::new(
                "Pooled anchor chains with MBAR",
                format!("Solved the MBAR free energies and published all {} draws weighted for η = 1.", self.total()),
                "MBAR treats all anchors as a single mixture, letting broad draws from lower η contribute wherever they overlap the full posterior.",
            )
            .fact("Pooled ESS", format!("{:.0}%", 100.0 * self.ess_frac)),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new(
            "Anchors η",
            self.etas
                .iter()
                .map(|e| format!("{e:.2}"))
                .collect::<Vec<_>>()
                .join(" · "),
        ));
        out.push(Metric::new(
            "Prior / likelihood split",
            match &self.split {
                Split::Logistic(_) => "N(0, 2.5²) prior, 16 observations".to_string(),
                Split::Broad { .. } => "placeholder: broad prior, 1 pseudo-observation".to_string(),
            },
        ));
        if self.rounds > 0 {
            out.push(Metric::new(
                "Pooled ESS at η = 1",
                format!("{:.0}%", 100.0 * self.ess_frac),
            ));
            out.push(Metric::new(
                "PSIS k̂ at η = 1",
                self.k_hat.map_or("n/a".into(), |k| format!("{k:.2}")),
            ));
            out.push(Metric::new("Calibrated rate", self.status_text()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.chains.is_empty() || self.stage == Stage::Failed {
            return;
        }
        if !self.calibrated.is_empty() {
            s.weighted_dots(Ink::Focus, &self.calibrated, 1.6, 0.25);
        }
        let m = self.etas.len();
        for (k, chain) in self.chains.iter().enumerate() {
            // Positions computed so far from chain k: those r < next with r % m == k.
            let upto = if self.next > k { (self.next - 1 - k) / m + 1 } else { 0 };
            if upto == 0 {
                continue;
            }
            let from = upto.saturating_sub(TAIL);
            let pts: Vec<f64> = chain[from..upto].iter().flatten().copied().collect();
            let top = k + 1 == m;
            let ink = if top { Ink::Primary } else { Ink::Secondary };
            let alpha = 0.35 + 0.6 * self.etas[k];
            s.with_role(flag::LINK, |s| s.path(ink, &pts, if top { 1.8 } else { 1.2 }, alpha));
            let head = chain[upto - 1];
            s.marker(ink, head, if top { 5.0 } else { 4.0 });
            s.label(ink, head, format!("η = {:.2}", self.etas[k]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::Target;

    #[test]
    fn logistic_split_reproduces_the_target() {
        let o = Oracle::new(Target::new(TargetId::Logistic, 1));
        let split = Split::for_target(&o);
        for x in [[0.5, -0.5], [2.0, -1.5], [3.0, 0.2]] {
            let (p, _) = split.prior(x).unwrap();
            let l = split.lik_only(x).unwrap();
            assert!((p + l - o.target.log_prob(x)).abs() < 1e-9, "{x:?}");
        }
    }

    #[test]
    fn mbar_reweights_exact_tempered_draws_to_eta_one() {
        // Prior N(0, 1), ℓ(θ) = −θ²/2, so anchor η is N(0, 1/(1 + η)) and E_{η=1}[θ²] = 1/2.
        let etas = [0.2, 0.5, 1.0];
        let n = 4000;
        let mut rng = Rng::new(3);
        let mut th = Vec::new();
        for &e in &etas {
            let sd = (1.0 / (1.0 + e) as f64).sqrt();
            th.extend((0..n).map(|_| sd * rng.normal()));
        }
        let ll: Vec<f64> = th.iter().map(|t| -0.5 * t * t).collect();
        let lw = mbar_log_weights(&etas, &[n; 3], &ll, 1.0).unwrap();
        let mx = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lw.iter().map(|l| (l - mx).exp()).collect();
        let m2 = th.iter().zip(&w).map(|(t, w)| w * t * t).sum::<f64>() / w.iter().sum::<f64>();
        assert!((m2 - 0.5).abs() < 0.02, "E[θ²] = {m2}");
    }

    #[test]
    fn logistic_round_pools_and_calibrates() {
        let o = Oracle::new(Target::new(TargetId::Logistic, 1));
        let mut s = Mbar::new(&o, [f64::NAN, f64::NAN]);
        let mut rng = Rng::new(7);
        while !s.step(&o, &mut rng) {
            assert_ne!(s.stage, Stage::Failed, "{:?}", s.error);
        }
        assert_eq!(s.stage, Stage::Pooled, "{:?}", s.error);
        assert!(s.mbar_ok, "{:?}", s.status);
        assert!(s.ess_frac > 0.3, "pooled ESS fraction {}", s.ess_frac);
        // The η = 1 chain should dominate the weights.
        let top: f64 = s.weights[2].iter().sum();
        let low: f64 = s.weights[0].iter().sum();
        assert!(top > low, "top {top} low {low}");
    }
}
