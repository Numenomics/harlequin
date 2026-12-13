//! Deterministic fast PRNG and probability distribution helpers for WASM.

use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn uniform(&mut self) -> f64 {
        // Map to (0, 1) strictly open to avoid log(0)
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    #[inline]
    pub fn exp1(&mut self) -> f64 {
        -self.uniform().ln()
    }

    /// Chambers-Mallows-Stuck positive (alpha/2)-stable subordinator draw tau > 0.
    /// Matches Paper 04 (Eq. cms): rho = alpha / 2 in (0.5, 1.0).
    pub fn cms_subordinator(&mut self, alpha: f64) -> f64 {
        if alpha >= 1.995 {
            return 1.0;
        }
        let rho = (0.5 * alpha).clamp(0.505, 0.9995);
        let u = self.uniform() * (PI - 2e-5) + 1e-5;
        let e = self.exp1() + 1e-12;
        let num = (rho * u).sin();
        let den = u.sin().powf(1.0 / rho);
        let ratio = (((1.0 - rho) * u).sin() / e).max(1e-18);
        let tau = (num / den) * ratio.powf((1.0 - rho) / rho);
        tau.clamp(1e-4, 40.0)
    }

    /// Student-t(nu) draw via normal / sqrt(gamma(nu/2) / (nu/2)).
    pub fn student_t(&mut self, nu: f64) -> f64 {
        let z = self.normal();
        let chi2 = self.gamma(0.5 * nu) * 2.0;
        z / (chi2 / nu).sqrt().max(1e-8)
    }

    /// Marsaglia-Tsang Gamma(shape, scale=1).
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.uniform();
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v3;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }
}

/// Standard normal PDF.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal CDF via Abramowitz & Stegun / erf approximation.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
}

/// Inverse standard normal CDF (Acklam's rational approximation).
pub fn norm_ppf(p: f64) -> f64 {
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    let a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    let b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    let c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    let d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= phigh {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }
}

#[inline]
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

/// Laplace's continued fraction for the Mills ratio R(x) = (1 - Phi(x)) / phi(x) for x > 0.
#[inline]
fn mills_ratio(x: f64) -> f64 {
    let mut cf = 0.0;
    for k in (1..=16).rev() {
        cf = (k as f64) / (x + cf);
    }
    1.0 / (x + cf)
}

/// Log standard normal CDF ln(Phi(x)) accurate in deep tails without underflow.
#[inline]
pub fn log_norm_cdf(x: f64) -> f64 {
    if x < -4.0 {
        -0.5 * x * x - 0.5 * (2.0 * PI).ln() + mills_ratio(-x).ln()
    } else if x <= 4.0 {
        norm_cdf(x).ln()
    } else {
        let log_tail = -0.5 * x * x - 0.5 * (2.0 * PI).ln() + mills_ratio(x).ln();
        (-log_tail.exp()).ln_1p()
    }
}

/// Log of Gaussian interval mass ln(Phi(b) - Phi(a)) for a < b, accurate in deep tails
/// without underflow or artificial probability floors.
#[inline]
pub fn log_norm_cdf_diff(a: f64, b: f64) -> f64 {
    if a >= b {
        return f64::NEG_INFINITY;
    }
    if a >= 0.0 {
        let la = log_norm_cdf(-a);
        let lb = log_norm_cdf(-b);
        la + (-(lb - la).exp_m1()).ln()
    } else if b <= 0.0 {
        let la = log_norm_cdf(a);
        let lb = log_norm_cdf(b);
        lb + (-(la - lb).exp_m1()).ln()
    } else {
        (norm_cdf(b) - norm_cdf(a)).ln()
    }
}

/// Exact zero-clamp 1D truncated standard normal sampler on [a, b] using:
/// - Standard normal rejection when [a, b] spans 0 and has width >= 1,
/// - Uniform rejection with exact ratio exp(-0.5 * (z^2 - z_min^2)) on narrow intervals,
/// - Robert (1995) truncated-exponential rejection on one-sided tails (reflected when b <= 0).
fn sample_std_trunc_normal(rng: &mut Rng, a: f64, b: f64) -> f64 {
    if a >= b {
        return 0.5 * (a + b);
    }
    if b <= 0.0 {
        return -sample_std_trunc_normal(rng, -b, -a);
    }
    let w = b - a;
    if a < 0.0 {
        // Interval spans the mode z = 0.
        if w >= 1.0 {
            loop {
                let z = rng.normal();
                if z >= a && z <= b {
                    return z;
                }
            }
        } else {
            loop {
                let z = a + rng.uniform() * w;
                if rng.uniform().ln() <= -0.5 * z * z {
                    return z;
                }
            }
        }
    }
    // Now 0 <= a < b.
    // Use Robert (1995) truncated-exponential rejection when the tail is non-trivial,
    // or uniform rejection when the log-density variation across [a, b] is modest.
    if 0.5 * (b * b - a * a) <= 1.0 {
        let a2 = a * a;
        loop {
            let z = a + rng.uniform() * w;
            if rng.uniform().ln() <= -0.5 * (z * z - a2) {
                return z;
            }
        }
    }
    let alpha = 0.5 * (a + (a * a + 4.0).sqrt());
    let neg_exp_m1 = -(-alpha * w).exp_m1();
    loop {
        let u = rng.uniform();
        let e = -(-u * neg_exp_m1).ln_1p() / alpha;
        let z = a + e;
        if z <= b && rng.uniform().ln() <= -0.5 * (z - alpha) * (z - alpha) {
            return z;
        }
    }
}

/// Sample 1D truncated normal N(mu, sigma^2) on [lo, hi] via exact rejection sampling
/// with zero inverse-CDF mismatch and zero endpoint clamping.
pub fn sample_trunc_normal(rng: &mut Rng, mu: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
    let a = (lo - mu) / sigma;
    let b = (hi - mu) / sigma;
    let z = sample_std_trunc_normal(rng, a, b);
    mu + sigma * z
}
