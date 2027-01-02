//! Shared helpers for weighted and importance-sampled methods.

use crate::core::{Draws, Tone};
use crate::rng::Rng;
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_diag::psis::{compute_hz_psis, TiedWeightsPolicy};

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

/// Engine Pareto k̂ (Zhang–Stephens fit) of a set of log-weights.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::DrawKind;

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
}
