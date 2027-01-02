//! Student-t importance sampling. Score one particle at a time and
//! periodically refit the Pareto tail to all weights.
use crate::core::{at, mat, modes, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::{DensityEvaluator, DensityOracle, EvalOutcome, LocalOracle, NmxTarget, OracleDescriptor, OracleError};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use numenomics_algo::importance::{run_importance_local, ImportanceConfig, ProposalDist};
use numenomics_core::oracle::CapabilitySet;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_diag::psis::{
    compute_hz_psis, compute_hz_psis_with_config, HzPsisConfig, HzPsisMode, TiedWeightsPolicy,
};

// ---------------------------------------------------------------------------
// Shared helpers for weighted samplers
// ---------------------------------------------------------------------------

/// Append a draw with log-weight `lw`, keeping the stored weights relative to a running
/// reference so they never overflow. Rescales earlier weights when the reference moves.
pub fn push_log_weighted(draws: &mut Draws, reference: &mut f64, x: [f64; 2], lw: f64) {
    let lw = if lw.is_nan() { f64::NEG_INFINITY } else { lw };
    if lw.is_finite() && (!reference.is_finite() || lw > *reference) {
        if reference.is_finite() {
            let f = (*reference - lw).exp();
            for c in draws.xyw.chunks_exact_mut(3) {
                c[2] *= f;
            }
            draws.touch();
        }
        *reference = lw;
    }
    let w = if lw.is_finite() { (lw - *reference).exp() } else { 0.0 };
    draws.push(x, w);
}

/// log-sum-exp of a slice (ignores -inf).
pub fn log_sum_exp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Kish ESS of raw log-weights.
pub fn kish_ess_log(lw: &[f64]) -> f64 {
    let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return 0.0;
    }
    let (s1, s2) = lw.iter().filter(|v| v.is_finite()).fold((0.0, 0.0), |(a, b), &v| {
        let w = (v - m).exp();
        (a + w, b + w * w)
    });
    if s2 > 0.0 {
        s1 * s1 / s2
    } else {
        0.0
    }
}

/// Particles and log-weights of an engine `WeightedParticles` result, as `(xy, lw)` with
/// `xy` row-major `n x 2`.
pub fn weighted_particles(res: &InferenceResult) -> Option<(&[f64], &[f64])> {
    match res.payload() {
        ResultPayload::WeightedParticles { data, .. } if data.n_params == 2 => {
            Some((&data.particles[..], &data.log_weights[..]))
        }
        _ => None,
    }
}

/// A 53-bit engine seed from the atlas generator.
pub fn engine_seed(rng: &mut Rng) -> u64 {
    rng.next_u64() >> 11
}

/// Engine Pareto k̂ (Paper 14 Zhang-Stephens fit) of a set of log-weights.
pub fn pareto_k(log_w: &[f64]) -> Option<f64> {
    compute_hz_psis(log_w, TiedWeightsPolicy::Undefined)
        .k_hat
        .filter(|k| k.is_finite())
}

/// Cached Pareto k̂ updated on a geometric cadence (`every max(64, N/16)` draws) so
/// `phase()` and `metrics()` stay O(1) instead of sorting all `N` draws at 65Hz.
#[derive(Clone, Debug, Default)]
pub struct CachedParetoK {
    value: Option<f64>,
    next_n: usize,
}

impl CachedParetoK {
    pub fn update(&mut self, log_w: &[f64]) {
        let n = log_w.len();
        if n < 64 || n < self.next_n {
            return;
        }
        self.value = pareto_k(log_w);
        self.next_n = n + (n / 16).max(64);
    }

    pub fn get(&self) -> Option<f64> {
        self.value
    }
}

/// Plain-language reading of k̂ (Vehtari et al. 2024 thresholds).
pub fn k_regime(k: f64) -> &'static str {
    if k < 0.5 {
        "reliable"
    } else if k < 0.7 {
        "usable, slow"
    } else {
        "unreliable"
    }
}

/// Phase tone for a k̂ value.
pub fn k_tone(k: f64) -> Tone {
    if k < 0.5 {
        Tone::Good
    } else if k < 0.7 {
        Tone::Warning
    } else {
        Tone::Bad
    }
}

/// The atlas target seen through an affine chart `x = mu + L z` (L lower-triangular).
/// The density includes `log |det L|`, so importance weights computed in `z` are exact
/// weights for the target in `x`. This lets the engine's diagonal proposals act as
/// full-covariance ones. Every evaluation is counted by the atlas oracle.
pub struct Chart<'a> {
    pub o: &'a Oracle,
    pub mu: [f64; 2],
    pub l: [f64; 3],
}

impl Chart<'_> {
    pub fn to_x(&self, z: &[f64]) -> [f64; 2] {
        let d = mat::lmul(self.l, [z[0], z[1]]);
        [self.mu[0] + d[0], self.mu[1] + d[1]]
    }
}

impl LocalOracle for Chart<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        let mut d = NmxTarget::new(self.o).descriptor();
        d.capabilities = CapabilitySet::LOG_DENSITY;
        d.param_names = vec!["z1".into(), "z2".into()];
        d
    }
}

impl DensityOracle for Chart<'_> {
    type Evaluator<'b>
        = ChartEval<'b>
    where
        Self: 'b;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ChartEval {
            o: self.o,
            mu: self.mu,
            l: self.l,
            log_det: mat::log_det_l(self.l),
        })
    }
}

pub struct ChartEval<'b> {
    o: &'b Oracle,
    mu: [f64; 2],
    l: [f64; 3],
    log_det: f64,
}

impl DensityEvaluator for ChartEval<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, z: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if z.len() != 2 {
            return Err(OracleError::DimensionMismatch {
                expected: 2,
                actual: z.len(),
            });
        }
        let d = mat::lmul(self.l, [z[0], z[1]]);
        let x = [self.mu[0] + d[0], self.mu[1] + d[1]];
        if !(x[0].is_finite() && x[1].is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let lp = self.o.lp(x);
        Ok(if lp.is_finite() {
            EvalOutcome::Finite(lp + self.log_det)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

/// Paper 14's smooth regime gate α(k̂, M): 0 below the gate, 1 well above it. The gate acts
/// on a lower confidence proxy k̂ − ½·SE with SE = (1 + k̂)/√M, centred at 0.68, width 0.12.
/// The engine smooths with either offset but does not gate between them, so this is atlas-side.
pub fn regime_gate(k_hat: f64, tail: usize) -> f64 {
    if !(k_hat > 0.0 && k_hat < 1.0) || tail == 0 {
        return 0.0;
    }
    let se = (1.0 + k_hat) / (tail as f64).sqrt();
    let k_lcb = k_hat - 0.5 * se;
    let (k_gate, w_gate) = (0.68, 0.12);
    if k_lcb <= k_gate {
        return 0.0;
    }
    let v = ((k_lcb - k_gate) / w_gate).min(1.0);
    3.0 * v * v - 2.0 * v * v * v
}

/// Engine smoothing in both modes plus the atlas gate.
#[derive(Clone, Debug, Default)]
pub struct Smoothed {
    /// Gated smoothed weights, relative to their maximum, in input order.
    pub weights: Vec<f64>,
    pub k_hat: Option<f64>,
    pub alpha: f64,
    pub tail: usize,
    pub delta: f64,
    pub quality: &'static str,
}

pub fn gated_hz_psis(log_w: &[f64]) -> Smoothed {
    let cfg = |mode| HzPsisConfig {
        policy: TiedWeightsPolicy::Undefined,
        mode,
        ..HzPsisConfig::default()
    };
    let mid = compute_hz_psis_with_config(log_w, &cfg(HzPsisMode::StandardMidpoint));
    let k_hat = mid.k_hat.filter(|k| k.is_finite());
    let alpha = k_hat.map_or(0.0, |k| regime_gate(k, mid.tail_len));
    let (lw, delta) = if alpha > 0.0 {
        let hz = compute_hz_psis_with_config(log_w, &cfg(HzPsisMode::SeReg));
        // Both `mid` and `hz` return normalized log-weights (divided by Z_mid and Z_hz),
        // while leaving non-tail body weights untouched before normalization. Recover
        // ln(Z_hz / Z_mid) from the smallest finite weight (guaranteed non-tail since M < S)
        // so the blend `(1 - alpha) * w_mid + alpha * w_hz` happens on the shared
        // pre-normalization scale (Paper 14 Algorithm 1).
        let body_idx = log_w
            .iter()
            .enumerate()
            .filter(|(_, w)| w.is_finite())
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i);
        let delta_log_z = body_idx
            .map(|i| mid.smoothed_log_weights[i] - hz.smoothed_log_weights[i])
            .filter(|d| d.is_finite())
            .unwrap_or(0.0);
        let a = mid.smoothed_log_weights.iter().map(|v| v.exp());
        let b = hz.smoothed_log_weights.iter().map(|v| (v + delta_log_z).exp());
        (
            a.zip(b)
                .map(|(a, b)| ((1.0 - alpha) * a + alpha * b).ln())
                .collect::<Vec<_>>(),
            hz.delta_used,
        )
    } else {
        (mid.smoothed_log_weights.clone(), mid.delta_used)
    };
    let m = lw
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let weights = lw
        .iter()
        .map(|&v| {
            if v.is_finite() && m.is_finite() {
                (v - m).exp()
            } else {
                0.0
            }
        })
        .collect();
    Smoothed {
        weights,
        k_hat,
        alpha,
        tail: mid.tail_len,
        delta,
        quality: k_hat.map_or("too few draws", k_regime),
    }
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

const CHUNK: usize = 32;
const N_STARTS: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Fitting,
    Drawing,
    Smoothing,
}

pub struct PsisIs {
    inflate: f64,
    nu: f64,
    starts: Vec<[f64; 2]>,
    start_paths: Vec<[f64; 4]>,
    best: Option<([f64; 2], f64)>,
    mu: [f64; 2],
    l: [f64; 3],
    stage: Stage,
    log_w: Vec<f64>,
    draws: Draws,
    smoothed: Smoothed,
    /// Cached top-M tail indices and top-3 `(raw_share, smoothed_share)` computed once per `refit()`.
    tail_rings: Vec<(usize, Option<(f64, f64)>)>,
    next_refit: usize,
    last: Option<([f64; 2], f64)>,
    reference: f64,
    engine_error: Option<String>,
}

impl PsisIs {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let b = o.target.bounds();
        Self {
            inflate: if params[0].is_finite() {
                params[0].clamp(0.3, 6.0)
            } else {
                1.6
            },
            nu: if params[1].is_finite() {
                params[1].clamp(1.0, 60.0)
            } else {
                5.0
            },
            starts: modes::grid_starts(b, 3),
            start_paths: Vec::new(),
            best: None,
            mu: [0.0; 2],
            l: [1.0, 0.0, 1.0],
            stage: Stage::Fitting,

            log_w: Vec::new(),
            draws: Draws::new(DrawKind::Weighted),
            smoothed: Smoothed::default(),
            tail_rings: Vec::new(),
            next_refit: CHUNK,
            last: None,
            reference: f64::NEG_INFINITY,
            engine_error: None,
        }
    }

    fn freeze_proposal(&mut self, o: &Oracle) {
        let (mu, _) = self.best.unwrap_or((o.target.init_point(), 0.0));
        let c = mat::cov_from_neg_hessian(o.hessian(mu), 1e-3);
        let l = mat::chol(c).unwrap_or([1.0, 0.0, 1.0]);
        // Cap the chart at the viewport size so flat directions stay sensible.
        let b = o.target.bounds();
        let cap = 0.5 * (b[1] - b[0]).max(b[3] - b[2]);
        let s = self.inflate;
        self.mu = mu;
        self.l = [(l[0] * s).min(cap), (l[1] * s).clamp(-cap, cap), (l[2] * s).min(cap)];
    }

    fn particle(&mut self, o: &Oracle, rng: &mut Rng) -> Option<([f64; 2], f64)> {
        let chart = Chart {
            o,
            mu: self.mu,
            l: self.l,
        };
        let proposal = ProposalDist::StudentT {
            mean: vec![0.0; 2],
            scale: vec![1.0; 2],
            df: self.nu,
        };
        let plan = InferencePlan::weighted_importance(1, engine_seed(rng));
        let res = plan
            .prepare(&chart, &ExecutionDevice::cpu())
            .map_err(|e| e.to_string())
            .and_then(|run| run_importance_local(run, &ImportanceConfig::new(proposal)).map_err(|e| e.to_string()));
        match res {
            Ok(res) => {
                if let Some((z, lw)) = weighted_particles(&res) {
                    return Some((chart.to_x(z), lw[0]));
                }
                self.engine_error = Some("Missing importance particle".into());
            }
            Err(e) => self.engine_error = Some(e),
        }
        None
    }

    fn refit(&mut self) {
        self.smoothed = gated_hz_psis(&self.log_w);
        self.reference = self
            .log_w
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        self.tail_rings.clear();
        if self.smoothed.k_hat.is_none() {
            return;
        }
        for (c, &w) in self.draws.xyw.chunks_exact_mut(3).zip(&self.smoothed.weights) {
            c[2] = w;
        }
        self.draws.touch();

        // Precompute the top-M tail draw indices and top-3 shares once per refit (O(N) selection)
        // instead of sorting all N draws on every 65Hz scene() call.
        let n = self.draws.len().min(self.smoothed.weights.len());
        let tail = self.smoothed.tail.min(n);
        if tail > 0 {
            let m = self.reference;
            let raw: Vec<f64> = self.log_w[..n]
                .iter()
                .map(|&v| if v.is_finite() && m.is_finite() { (v - m).exp() } else { 0.0 })
                .collect();
            let raw_sum: f64 = raw.iter().sum();
            let sm_sum: f64 = self.smoothed.weights[..n].iter().sum();
            let mut order: Vec<usize> = (0..n).collect();
            if tail < n {
                order.select_nth_unstable_by(tail - 1, |&a, &b| raw[b].total_cmp(&raw[a]));
                order.truncate(tail);
            }
            order.sort_by(|&a, &b| raw[b].total_cmp(&raw[a]));
            self.tail_rings.reserve(tail);
            for (rank, &i) in order.iter().enumerate() {
                let label_data = (rank < 3 && raw_sum > 0.0 && sm_sum > 0.0)
                    .then(|| (raw[i] / raw_sum, self.smoothed.weights[i] / sm_sum));
                self.tail_rings.push((i, label_data));
            }
        }
    }
}

impl Sampler for PsisIs {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Fitting => {
                let s = self.starts[self.start_paths.len()];
                let (m, f) = modes::ascend(o, s, 40);
                self.start_paths.push([s[0], s[1], m[0], m[1]]);
                if f.is_finite() && self.best.map_or(true, |(_, bf)| f > bf) {
                    self.best = Some((m, f));
                }
                if self.start_paths.len() == self.starts.len().min(N_STARTS) {
                    self.freeze_proposal(o);
                    self.stage = Stage::Drawing;
                }
                false
            }
            Stage::Smoothing => {
                self.refit();
                let n = self.log_w.len();
                self.next_refit = n + (n / 16).max(CHUNK);
                self.stage = Stage::Drawing;
                false
            }
            Stage::Drawing => {
                let Some((x, lw)) = self.particle(o, rng) else {
                    return false;
                };
                self.log_w.push(lw);
                // Between refits new draws carry raw weights on the refit's scale.
                push_log_weighted(&mut self.draws, &mut self.reference, x, lw);
                self.last = Some((x, lw));
                if self.log_w.len() >= self.next_refit {
                    self.stage = Stage::Smoothing;
                }
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Fitting => Phase::new(
                format!(
                    "Laplace fit, start {}/{}",
                    self.start_paths.len() + 1,
                    self.starts.len()
                ),
                Tone::Secondary,
            ),
            Stage::Smoothing => Phase::new("Engine Pareto-smooths the tail", Tone::Warning),
            Stage::Drawing => match self.smoothed.k_hat {
                None => Phase::new(format!("{} Student-t proposals", self.log_w.len()), Tone::Active),
                Some(k) => Phase::new(format!("k̂ = {:.2}, {}", k, k_regime(k)), k_tone(k)),
            },
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.engine_error {
            return Narration::new("Run stopped", e.clone(), "The engine could not complete this step.");
        }
        let mean = log_sum_exp(&self.log_w) - (self.log_w.len().max(1) as f64).ln();
        match (self.stage, self.last) {
            (Stage::Fitting, _) => match self.start_paths.last() {
                None => Narration::new(
                    "Ready to find the mode",
                    format!("{} grid starts will optimize to locate the highest-density mode.", self.starts.len()),
                    "The Student-t importance proposal is centered at that mode and shaped by its local Hessian.",
                ),
                Some(p) => Narration::new(
                    "Optimized a starting point",
                    format!("Climbed from {} to {}.", at([p[0], p[1]]), at([p[2], p[3]])),
                    "Only the highest mode is kept; a single Student-t proposal cannot closely fit distant secondary modes.",
                ),
            },
            (_, None) => Narration::new(
                "Fitted the Student-t proposal",
                format!("Centered a Student-t(ν = {:.0}) proposal at {} using the local negative Hessian.", self.nu, at(self.mu)),
                "Using heavy Student-t tails instead of a Gaussian helps cover regions where the posterior decays slower than a quadratic approximation.",
            ),
            (stage, Some((x, lw))) => {
                let mut said = Narration::new(
                    "Sampled and weighted a proposal",
                    format!("Drew {} and computed its importance weight π(x) / q(x).", at(x)),
                    if stage == Stage::Smoothing {
                        "A full batch of draws is ready; the next step refits a generalized Pareto distribution to smooth the largest tail weights."
                    } else {
                        "Points in under-covered regions receive large importance weights; PSIS replaces the extreme tail with fitted quantiles to reduce variance."
                    },
                )
                .fact("Weight", format!("{:.2}× mean", (lw - mean).exp()))
                .fact("Raw ESS", format!("{:.0} of {}", kish_ess_log(&self.log_w), self.log_w.len()));
                if let Some(k) = self.smoothed.k_hat {
                    said = said.fact("Pareto k̂", format!("{k:.2} ({})", k_regime(k)));
                }
                said
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        match self.smoothed.k_hat {
            Some(k) => {
                out.push(Metric::new("Pareto k̂", format!("{:.2} ({})", k, self.smoothed.quality)));
                let gate = if self.smoothed.alpha <= 0.0 {
                    "off, midpoint PSIS".to_string()
                } else {
                    format!(
                        "{:.0}% Hurwitz, δ = {:.3}",
                        100.0 * self.smoothed.alpha,
                        self.smoothed.delta
                    )
                };
                out.push(Metric::new("Debias gate", gate));
                out.push(Metric::new("Tail M", format!("{}", self.smoothed.tail)));
            }
            None => out.push(Metric::new("Pareto k̂", "not fitted yet")),
        }
        out.push(Metric::new("Raw ESS", format!("{:.0}", kish_ess_log(&self.log_w))));
        if !self.log_w.is_empty() {
            let lz = log_sum_exp(&self.log_w) - (self.log_w.len() as f64).ln();
            out.push(Metric::new("log Ẑ (raw)", format!("{:.2}", lz)));
        }
        if let Some(e) = &self.engine_error {
            out.push(Metric::new("Engine", e.clone()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage == Stage::Fitting || self.draws.is_empty() {
            for p in &self.start_paths {
                s.segments(Ink::Ghost, p, 1.0, 0.6);
                s.ring(Ink::Ghost, [p[0], p[1]], 3.0, 0.6);
            }
            if let Some(&st) = self.starts.get(self.start_paths.len()) {
                s.ring(Ink::Focus, st, 6.0, 1.0);
            }
            if let Some((m, _)) = self.best {
                s.marker(Ink::Primary, m, 5.0);
            }
            if self.stage == Stage::Fitting {
                return;
            }
        }
        for (r, a) in [(1.0, 0.7), (2.0, 0.45), (3.0, 0.25)] {
            s.ellipse(
                Ink::Frame,
                self.mu,
                self.l,
                r,
                a,
                if r > 1.0 { flag::DASHED } else { 0 },
            );
        }
        s.label(
            Ink::Frame,
            [self.mu[0] + self.l[0] * 3.0, self.mu[1] + self.l[1] * 3.0],
            format!("t{:.0} proposal", self.nu),
        );
        // The Pareto tail: cached top-M largest raw weights and top-3 raw -> smoothed shares.
        if !self.tail_rings.is_empty() {
            for (rank, &(i, shares)) in self.tail_rings.iter().enumerate() {
                let x = [self.draws.xyw[3 * i], self.draws.xyw[3 * i + 1]];
                s.ring(Ink::Secondary, x, 3.5, 0.55);
                if let Some((raw_share, sm_share)) = shares {
                    s.ring(Ink::Focus, x, 7.0 + 3.0 * (2 - rank) as f64, 0.95);
                    s.label(
                        Ink::Focus,
                        x,
                        format!("{:.0}% → {:.0}%", 100.0 * raw_share, 100.0 * sm_share),
                    );
                }
            }
        }
        if let Some((x, lw)) = self.last {
            let ink = if lw.is_finite() { Ink::Primary } else { Ink::Reject };
            s.with_role(flag::LINK, |s| s.dashed(Ink::Primary, &[self.mu[0], self.mu[1], x[0], x[1]], 1.0, 0.5));
            s.marker(ink, x, 4.5);
        }
    }
    fn halted(&self) -> bool {
        self.engine_error.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn gate_is_off_for_light_tails_and_on_for_heavy() {
        let mut rng = Rng::new(3);
        let light: Vec<f64> = (0..3000).map(|_| -0.3 * rng.uniform().ln()).collect();
        assert_eq!(gated_hz_psis(&light).alpha, 0.0);
        let heavy: Vec<f64> = (0..3000).map(|_| -0.95 * rng.uniform().ln()).collect();
        let s = gated_hz_psis(&heavy);
        assert!(s.alpha > 0.5, "k̂ = {:?}, α = {}", s.k_hat, s.alpha);
        assert!(s.weights.iter().all(|w| w.is_finite() && *w >= 0.0));
        assert_eq!(regime_gate(0.3, 50), 0.0);
        assert!(regime_gate(0.95, 400) > 0.99);
    }

    #[test]
    fn weights_rescale_consistently() {
        let mut d = Draws::new(DrawKind::Weighted);
        let mut r = f64::NEG_INFINITY;
        push_log_weighted(&mut d, &mut r, [0.0, 0.0], 1.0);
        push_log_weighted(&mut d, &mut r, [0.0, 0.0], 3.0);
        push_log_weighted(&mut d, &mut r, [0.0, 0.0], 2.0);
        let w: Vec<f64> = d.xyw.chunks_exact(3).map(|c| c[2]).collect();
        assert!((w[1] - 1.0).abs() < 1e-12);
        assert!((w[0] - (-2.0f64).exp()).abs() < 1e-12);
        assert!((w[2] - (-1.0f64).exp()).abs() < 1e-12);
    }

    /// The chart carries log|det L|, so engine weights estimate the target's evidence:
    /// for the stiff Gaussian, log Z = log(2π · 2.4 · 0.1).
    #[test]
    fn chart_weights_are_exact() {
        let o = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut s = PsisIs::new(&o, [1.0, 60.0]);
        let mut rng = Rng::new(9);
        while s.log_w.len() < 4 * CHUNK {
            s.step(&o, &mut rng);
        }
        assert!(
            o.evals() >= 4 * CHUNK as u64,
            "engine evaluations go through the atlas oracle"
        );
        let lz = log_sum_exp(&s.log_w) - (s.log_w.len() as f64).ln();
        let truth = (2.0 * std::f64::consts::PI * 2.4 * 0.1).ln();
        assert!((lz - truth).abs() < 0.1, "log Ẑ = {lz}, truth {truth}");
    }

    #[test]
    fn heavy_tailed_target_flags_a_light_proposal() {
        let o = Oracle::new(Target::new(TargetId::StudentT, 1));
        let mut rng = Rng::new(5);
        let mut s = PsisIs::new(&o, [0.7, 60.0]);
        while s.draws().len() < 1500 || s.stage != Stage::Drawing {
            s.step(&o, &mut rng);
        }
        let k = s.smoothed.k_hat.unwrap();
        assert!(k > 0.5, "k̂ = {k}");
        let o2 = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut s2 = PsisIs::new(&o2, [f64::NAN, f64::NAN]);
        while s2.draws().len() < 1500 || s2.stage != Stage::Drawing {
            s2.step(&o2, &mut rng);
        }
        let k2 = s2.smoothed.k_hat.unwrap();
        assert!(k2 < 0.5, "k̂ = {k2}");
    }
}
