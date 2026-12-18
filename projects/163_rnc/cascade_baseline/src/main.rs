//! Cascade v0.5 baseline for the rnc benchmark (harlequin project 163; copied from 162 and
//! extended with the non-conjugate Poisson hierarchy).
//!
//! Reads a target specification written by `benchmark.py`, runs `run_cascade` with the
//! default `CascadeRunConfig` (overridable from the command line) and writes pooled draws
//! plus diagnostics as JSON.
//!
//! ```text
//! cargo run --release -- <spec.json> <seed> <out.json> [max_evals]
//! ```

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use numenomics_vnext::cascade::{CascadeRunConfig, run_cascade};
use numenomics_vnext::target::FnTarget;
use serde::{Deserialize, Serialize};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

#[derive(Deserialize, Clone)]
#[serde(tag = "family", rename_all = "snake_case")]
enum Spec {
    EightSchools,
    Funnel { dim: usize, v_scale: f64 },
    /// x = R z, z1 ~ N(0, a^2), z2 | z1 ~ N(b (z1^2 - a^2), sigma^2), z_k ~ N(0, sd_k^2) (k >= 2).
    /// `rot` is row-major D x D orthogonal.
    RotatedBanana { dim: usize, a: f64, b: f64, sigma: f64, sds: Vec<f64>, rot: Vec<f64> },
    /// Isotropic Gaussian mixture with per-component scale.
    Mixture { dim: usize, weights: Vec<f64>, means: Vec<Vec<f64>>, scales: Vec<f64> },
    /// theta = (mu, log_tau, z_1..z_J); mu ~ N(0, mu_sd^2), tau ~ HalfCauchy(0, 1),
    /// z_j ~ N(mu, tau^2), y_j ~ Poisson(exp(z_j)). Centered parameterisation.
    PoissonHier { y: Vec<f64>, mu_sd: f64 },
}

impl Spec {
    fn dim(&self) -> usize {
        match self {
            Spec::EightSchools => 10,
            Spec::PoissonHier { y, .. } => 2 + y.len(),
            Spec::Funnel { dim, .. } | Spec::RotatedBanana { dim, .. } | Spec::Mixture { dim, .. } => *dim,
        }
    }

    fn lp_grad(&self, th: &[f64], g: &mut [f64]) -> f64 {
        match self {
            Spec::EightSchools => {
                const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
                const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
                let (mu, log_tau) = (th[0], th[1]);
                if log_tau.abs() > 40.0 {
                    g.iter_mut().for_each(|x| *x = 0.0);
                    return f64::NEG_INFINITY;
                }
                let tau = log_tau.exp();
                let inv_tau2 = (-2.0 * log_tau).exp();
                let mut lp = -HALF_LN_2PI - 5.0_f64.ln() - 0.5 * mu * mu / 25.0;
                let mut g_mu = -mu / 25.0;
                let t5 = tau / 5.0;
                let denom = 1.0 + t5 * t5;
                lp += (2.0 / (std::f64::consts::PI * 5.0)).ln() - denom.ln() + log_tau;
                let mut g_lt = 1.0 - 2.0 * t5 * t5 / denom;
                for j in 0..8 {
                    let tj = th[2 + j];
                    let dm = tj - mu;
                    let dy = tj - Y[j];
                    let is2 = 1.0 / (SIGMA[j] * SIGMA[j]);
                    lp += -HALF_LN_2PI - log_tau - 0.5 * dm * dm * inv_tau2;
                    lp += -HALF_LN_2PI - SIGMA[j].ln() - 0.5 * dy * dy * is2;
                    g[2 + j] = -dm * inv_tau2 - dy * is2;
                    g_mu += dm * inv_tau2;
                    g_lt += -1.0 + dm * dm * inv_tau2;
                }
                g[0] = g_mu;
                g[1] = g_lt;
                lp
            }
            Spec::Funnel { dim, v_scale } => {
                let v = th[0];
                let inv_var = (-v).exp();
                let mut lp = -HALF_LN_2PI - v_scale.ln() - 0.5 * v * v / (v_scale * v_scale);
                let mut s = 0.0;
                for i in 1..*dim {
                    let x = th[i];
                    s += x * x;
                    lp += -HALF_LN_2PI - 0.5 * v - 0.5 * x * x * inv_var;
                    g[i] = -x * inv_var;
                }
                g[0] = -v / (v_scale * v_scale) - 0.5 * (*dim as f64 - 1.0) + 0.5 * s * inv_var;
                lp
            }
            Spec::RotatedBanana { dim, a, b, sigma, sds, rot } => {
                let d = *dim;
                // z = R^T x
                let mut z = vec![0.0; d];
                for i in 0..d {
                    for k in 0..d {
                        z[k] += rot[i * d + k] * th[i];
                    }
                }
                let mut gz = vec![0.0; d];
                let r = z[1] - b * (z[0] * z[0] - a * a);
                let mut lp = -2.0 * HALF_LN_2PI - a.ln() - sigma.ln() - 0.5 * z[0] * z[0] / (a * a)
                    - 0.5 * r * r / (sigma * sigma);
                gz[0] = -z[0] / (a * a) + r / (sigma * sigma) * 2.0 * b * z[0];
                gz[1] = -r / (sigma * sigma);
                for k in 2..d {
                    let s = sds[k - 2];
                    lp += -HALF_LN_2PI - s.ln() - 0.5 * z[k] * z[k] / (s * s);
                    gz[k] = -z[k] / (s * s);
                }
                for i in 0..d {
                    let mut acc = 0.0;
                    for k in 0..d {
                        acc += rot[i * d + k] * gz[k];
                    }
                    g[i] = acc;
                }
                lp
            }
            Spec::PoissonHier { y, mu_sd } => {
                let (mu, lt) = (th[0], th[1]);
                if lt.abs() > 40.0 {
                    g.iter_mut().for_each(|x| *x = 0.0);
                    return f64::NEG_INFINITY;
                }
                let tau = lt.exp();
                let inv_t2 = (-2.0 * lt).exp();
                let mut lp = -HALF_LN_2PI - mu_sd.ln() - 0.5 * mu * mu / (mu_sd * mu_sd);
                let mut g_mu = -mu / (mu_sd * mu_sd);
                lp += (2.0 / std::f64::consts::PI).ln() - (1.0 + tau * tau).ln() + lt;
                let mut g_lt = 1.0 - 2.0 * tau * tau / (1.0 + tau * tau);
                for (j, &yj) in y.iter().enumerate() {
                    let z = th[2 + j];
                    let dm = z - mu;
                    let ez = z.exp();
                    lp += -HALF_LN_2PI - lt - 0.5 * dm * dm * inv_t2 + yj * z - ez - ln_factorial(yj);
                    g[2 + j] = -dm * inv_t2 + yj - ez;
                    g_mu += dm * inv_t2;
                    g_lt += -1.0 + dm * dm * inv_t2;
                }
                g[0] = g_mu;
                g[1] = g_lt;
                lp
            }
            Spec::Mixture { dim, weights, means, scales } => {
                let d = *dim;
                let k = weights.len();
                let mut lps = vec![0.0; k];
                for c in 0..k {
                    let s = scales[c];
                    let mut q = 0.0;
                    for i in 0..d {
                        let e = th[i] - means[c][i];
                        q += e * e;
                    }
                    lps[c] = weights[c].ln() - d as f64 * (HALF_LN_2PI + s.ln()) - 0.5 * q / (s * s);
                }
                let m = lps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let tot = m + lps.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
                g.iter_mut().for_each(|x| *x = 0.0);
                for c in 0..k {
                    let r = (lps[c] - tot).exp();
                    let s2 = scales[c] * scales[c];
                    for i in 0..d {
                        g[i] -= r * (th[i] - means[c][i]) / s2;
                    }
                }
                tot
            }
        }
    }
}

fn ln_factorial(y: f64) -> f64 {
    (1..=(y as u64)).map(|k| (k as f64).ln()).sum()
}

#[derive(Serialize)]
struct Out {
    seed: u64,
    max_evals: usize,
    abstained: bool,
    abstain_reason: Option<String>,
    n_chains: usize,
    draws_per_chain: usize,
    /// Chain-major pooled draws `(C * N, D)`.
    draws: Vec<Vec<f64>>,
    log_weights: Option<Vec<f64>>,
    counted_values: u64,
    counted_grads: u64,
    wall_seconds: f64,
    diagnostics: serde_json::Value,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: {} <spec.json> <seed> <out.json> [max_evals]", args[0]);
        std::process::exit(2);
    }
    let spec: Spec = serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("read spec"))
        .expect("parse spec");
    let seed: u64 = args[2].parse().expect("seed");
    let mut cfg = CascadeRunConfig { seed, ..CascadeRunConfig::default() };
    if let Some(m) = args.get(4) {
        cfg.max_evals = m.parse().expect("max_evals");
    }
    let d = spec.dim();
    let n_val = AtomicU64::new(0);
    let n_grad = AtomicU64::new(0);
    let s1 = spec.clone();
    let s2 = spec.clone();
    let target = FnTarget::new(
        d,
        |x: &[f64]| {
            n_val.fetch_add(1, Ordering::Relaxed);
            let mut g = vec![0.0; x.len()];
            s1.lp_grad(x, &mut g)
        },
        |x: &[f64], g: &mut [f64]| {
            n_grad.fetch_add(1, Ordering::Relaxed);
            s2.lp_grad(x, g)
        },
    );
    let t0 = Instant::now();
    let out = run_cascade(&target, &cfg);
    let wall = t0.elapsed().as_secs_f64();
    let res = Out {
        seed,
        max_evals: cfg.max_evals,
        abstained: out.abstained,
        abstain_reason: out.abstain_reason.clone(),
        n_chains: out.n_chains(),
        draws_per_chain: out.draws_per_chain(),
        draws: out.pooled(),
        log_weights: out.log_weights.clone(),
        counted_values: n_val.load(Ordering::Relaxed),
        counted_grads: n_grad.load(Ordering::Relaxed),
        wall_seconds: wall,
        diagnostics: serde_json::to_value(&out.diagnostics).expect("diag json"),
    };
    std::fs::write(&args[3], serde_json::to_string(&res).expect("json")).expect("write out");
}
