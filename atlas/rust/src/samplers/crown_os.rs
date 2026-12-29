//! Paper 05: CROWN-OS*, certified evidence bounds and exact rejection draws, run on the
//! numenomics engine.
//!
//! Engine work: `numenomics_algo::crown_os::run_crown_os` splits the box into cells (always
//! the cell with the largest gap between its mass bounds, at the midpoint of its widest
//! slope-weighted side), puts an exponential envelope exp(aᵀx + c) over each cell (tilted by a
//! finite-difference slope a, or flat), has the independent `CrownOsVerifier` check every
//! envelope and sum the masses into a certified interval for Z. The atlas then
//! samples the verified exponential envelopes one rejection proposal at a time.
//!
//! Atlas work: the verifier-trusted target. `AtlasBox` gives sound outward-rounded interval
//! enclosures of each atlas log-density on any box. Each density is written once, generic over
//! `Num`; evaluated on intervals it gives the natural enclosure, evaluated on interval duals it
//! also gives an enclosure of the gradient, and the mean-value form log π(m) + ∇log π(B)·(x − m)
//! tightens both the enclosure and the bound on log π − aᵀx that tilted envelopes need. The
//! target is the posterior truncated to `Target::support`, so the mass outside the box is zero by
//! definition: the draws are exact for the truncated posterior, and the Z bounds are bounds on
//! the mass inside the box. The box covers the whole 3D surface and leaves out only about 1e-6 of
//! the posterior, so the truncation is far below what any number of draws on the page can show.

use crate::core::{at, chance, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;

use crate::scene::{flag, Ink, Scene};
use crate::targets::{
    Target, TargetId, BOD_DAYS, BOD_DEMAND, BOD_SIGMA, COMB_SIGMA, COMB_T, COMB_Y, FAITHFUL_MIN, MIXTURE_SIGMA,
    SPIKE_SLAB,
};
use numenomics_algo::crown_os::{run_crown_os, CrownOsConfig, CrownOsRunOutput};
use numenomics_core::cert::{
    CrownOsCell, CrownOsTargetSpec, GuaranteeLevel, Interval, IntervalBoundTarget, ProofInputs,
};

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Interval helpers (sound, outward-rounded). Basic arithmetic is the engine's `Interval`.
// ---------------------------------------------------------------------------

type Iv = Interval;

const ALL: Iv = Iv {
    lo: f64::NEG_INFINITY,
    hi: f64::INFINITY,
};

fn pt(x: f64) -> Iv {
    Interval::point(x)
}

/// Relative outward margin for compositions of libm functions without a ULP guarantee.
fn dn(x: f64) -> f64 {
    if x.is_finite() {
        x - 1e-13 * (1.0 + x.abs())
    } else {
        x
    }
}

fn up(x: f64) -> f64 {
    if x.is_finite() {
        x + 1e-13 * (1.0 + x.abs())
    } else {
        x
    }
}

/// A constant known only to within one rounding (e.g. `1 / 1.6` or `ln 0.6`).
fn near(c: f64) -> Iv {
    Iv { lo: dn(c), hi: up(c) }
}

/// Interval product that treats 0 · ∞ as 0 (an unbounded factor times an exact zero).
fn mul(a: Iv, b: Iv) -> Iv {
    let z = |v: Iv| v.lo == 0.0 && v.hi == 0.0;
    if z(a) || z(b) {
        return pt(0.0);
    }
    let r = a.mul(b);
    if r.lo.is_nan() || r.hi.is_nan() {
        ALL
    } else {
        r
    }
}

fn neg_iv(a: Iv) -> Iv {
    Iv { lo: -a.hi, hi: -a.lo }
}

fn hull_iv(a: Iv, b: Iv) -> Iv {
    Iv {
        lo: a.lo.min(b.lo),
        hi: a.hi.max(b.hi),
    }
}

fn meet(a: Iv, b: Iv) -> Iv {
    Iv {
        lo: a.lo.max(b.lo),
        hi: a.hi.min(b.hi),
    }
}

fn inc(a: Iv, f: impl Fn(f64) -> f64) -> Iv {
    Iv {
        lo: dn(f(a.lo)),
        hi: up(f(a.hi)),
    }
}

fn exp_iv(a: Iv) -> Iv {
    Iv {
        lo: Interval::exp_lower(a.lo),
        hi: Interval::exp_upper(a.hi),
    }
}

fn ln_iv(a: Iv) -> Iv {
    Iv {
        lo: Interval::ln_lower(a.lo),
        hi: Interval::ln_upper(a.hi),
    }
}

fn sqrt_iv(a: Iv) -> Iv {
    Iv {
        lo: a.lo.max(0.0).sqrt().next_down().max(0.0),
        hi: a.hi.max(0.0).sqrt().next_up(),
    }
}

/// 1 / a for a > 0 (unbounded otherwise).
fn recip_iv(a: Iv) -> Iv {
    if a.lo > 0.0 {
        Iv {
            lo: (1.0 / a.hi).next_down(),
            hi: (1.0 / a.lo).next_up(),
        }
    } else {
        ALL
    }
}

fn sin_iv(a: Iv) -> Iv {
    if !(a.hi - a.lo < 2.0 * PI) {
        return Iv { lo: -1.0, hi: 1.0 };
    }
    let (s1, s2) = (a.lo.sin(), a.hi.sin());
    let (mut lo, mut hi) = (dn(s1.min(s2)), up(s1.max(s2)));
    let contains = |c: f64| {
        let k = ((a.lo - c) / (2.0 * PI)).ceil();
        c + 2.0 * PI * k <= a.hi + 1e-12
    };
    if contains(0.5 * PI) {
        hi = 1.0;
    }
    if contains(-0.5 * PI) {
        lo = -1.0;
    }
    Iv {
        lo: lo.max(-1.0),
        hi: hi.min(1.0),
    }
}

fn cos_iv(a: Iv) -> Iv {
    sin_iv(a.add(near(0.5 * PI)))
}

fn cosh_iv(a: Iv) -> Iv {
    if a.lo >= 0.0 {
        inc(a, f64::cosh)
    } else if a.hi <= 0.0 {
        inc(neg_iv(a), f64::cosh)
    } else {
        Iv {
            lo: 1.0,
            hi: up(a.lo.cosh().max(a.hi.cosh())),
        }
    }
}

fn log_add_exp_f(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_sigmoid_f(t: f64) -> f64 {
    if t >= 0.0 {
        -(-t).exp().ln_1p()
    } else {
        t - t.exp().ln_1p()
    }
}

/// σ(t) = 1/(1 + e^{-t}) on an interval (increasing).
fn sigmoid_iv(t: Iv) -> Iv {
    let s = |v: f64| 1.0 / (1.0 + (-v).exp());
    let r = inc(t, s);
    Iv {
        lo: r.lo.max(0.0),
        hi: r.hi.min(1.0),
    }
}

// ---------------------------------------------------------------------------
// One density formula, two evaluations: intervals, and interval duals (value + gradient).
// ---------------------------------------------------------------------------

trait Num: Copy {
    fn c(v: f64) -> Self;
    fn civ(v: Iv) -> Self;
    fn val(self) -> Iv;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn sq(self) -> Self;
    fn neg(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn sinh(self) -> Self;
    fn cosh(self) -> Self;
    fn asinh(self) -> Self;
    fn log_sigmoid(self) -> Self;
    fn lae(self, b: Self) -> Self;
    fn abs(self) -> Self;
    fn min(self, b: Self) -> Self;
    /// Join of two branches of a function that is continuous where they meet.
    fn hull(self, b: Self) -> Self;

    /// Times a constant that is only known to within rounding.
    fn k(self, c: f64) -> Self {
        self.mul(Self::civ(near(c)))
    }
    /// −½ (a / s)².
    fn half_sq(self, s: f64) -> Self {
        self.sq().k(-0.5 / (s * s))
    }
}

impl Num for Iv {
    fn c(v: f64) -> Self {
        pt(v)
    }
    fn civ(v: Iv) -> Self {
        v
    }
    fn val(self) -> Iv {
        self
    }
    fn add(self, b: Self) -> Self {
        Interval::add(self, b)
    }
    fn sub(self, b: Self) -> Self {
        Interval::sub(self, b)
    }
    fn mul(self, b: Self) -> Self {
        mul(self, b)
    }
    fn sq(self) -> Self {
        Interval::sq(self)
    }
    fn neg(self) -> Self {
        neg_iv(self)
    }
    fn exp(self) -> Self {
        exp_iv(self)
    }
    fn ln(self) -> Self {
        ln_iv(self)
    }
    fn sqrt(self) -> Self {
        sqrt_iv(self)
    }
    fn sin(self) -> Self {
        sin_iv(self)
    }
    fn sinh(self) -> Self {
        inc(self, f64::sinh)
    }
    fn cosh(self) -> Self {
        cosh_iv(self)
    }
    fn asinh(self) -> Self {
        inc(self, f64::asinh)
    }
    fn log_sigmoid(self) -> Self {
        inc(self, log_sigmoid_f)
    }
    fn lae(self, b: Self) -> Self {
        Iv {
            lo: dn(log_add_exp_f(self.lo, b.lo)),
            hi: up(log_add_exp_f(self.hi, b.hi)),
        }
    }
    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            neg_iv(self)
        } else {
            Iv {
                lo: 0.0,
                hi: (-self.lo).max(self.hi),
            }
        }
    }
    fn min(self, b: Self) -> Self {
        Iv {
            lo: self.lo.min(b.lo),
            hi: self.hi.min(b.hi),
        }
    }
    fn hull(self, b: Self) -> Self {
        hull_iv(self, b)
    }
}

/// Interval dual number: an enclosure of the value and of the gradient over a box.
#[derive(Clone, Copy, Debug)]
struct D {
    v: Iv,
    g: [Iv; 2],
}

impl D {
    fn var(v: Iv, j: usize) -> Self {
        let mut g = [pt(0.0); 2];
        g[j] = pt(1.0);
        D { v, g }
    }
    /// Value `v` with gradient `d · self.g` (chain rule with derivative enclosure `d`).
    fn chain(self, v: Iv, d: Iv) -> Self {
        D {
            v,
            g: [mul(d, self.g[0]), mul(d, self.g[1])],
        }
    }
}

impl Num for D {
    fn c(v: f64) -> Self {
        D {
            v: pt(v),
            g: [pt(0.0); 2],
        }
    }
    fn civ(v: Iv) -> Self {
        D { v, g: [pt(0.0); 2] }
    }
    fn val(self) -> Iv {
        self.v
    }
    fn add(self, b: Self) -> Self {
        D {
            v: self.v.add(b.v),
            g: [self.g[0].add(b.g[0]), self.g[1].add(b.g[1])],
        }
    }
    fn sub(self, b: Self) -> Self {
        D {
            v: self.v.sub(b.v),
            g: [self.g[0].sub(b.g[0]), self.g[1].sub(b.g[1])],
        }
    }
    fn mul(self, b: Self) -> Self {
        let g = |j: usize| mul(self.g[j], b.v).add(mul(self.v, b.g[j]));
        D {
            v: mul(self.v, b.v),
            g: [g(0), g(1)],
        }
    }
    fn sq(self) -> Self {
        self.chain(self.v.sq(), self.v.add(self.v))
    }
    fn neg(self) -> Self {
        D {
            v: neg_iv(self.v),
            g: [neg_iv(self.g[0]), neg_iv(self.g[1])],
        }
    }
    fn exp(self) -> Self {
        let e = exp_iv(self.v);
        self.chain(e, e)
    }
    fn ln(self) -> Self {
        self.chain(ln_iv(self.v), recip_iv(self.v))
    }
    fn sqrt(self) -> Self {
        let s = sqrt_iv(self.v);
        self.chain(s, mul(pt(0.5), recip_iv(s)))
    }
    fn sin(self) -> Self {
        self.chain(sin_iv(self.v), cos_iv(self.v))
    }
    fn sinh(self) -> Self {
        self.chain(inc(self.v, f64::sinh), cosh_iv(self.v))
    }
    fn cosh(self) -> Self {
        self.chain(cosh_iv(self.v), inc(self.v, f64::sinh))
    }
    fn asinh(self) -> Self {
        self.chain(inc(self.v, f64::asinh), recip_iv(sqrt_iv(pt(1.0).add(self.v.sq()))))
    }
    fn log_sigmoid(self) -> Self {
        // d/dt log σ(t) = σ(−t).
        self.chain(inc(self.v, log_sigmoid_f), sigmoid_iv(neg_iv(self.v)))
    }
    fn lae(self, b: Self) -> Self {
        // ∂/∂a = σ(a − b), ∂/∂b = σ(b − a).
        let wa = sigmoid_iv(self.v.sub(b.v));
        let wb = sigmoid_iv(b.v.sub(self.v));
        let g = |j: usize| mul(wa, self.g[j]).add(mul(wb, b.g[j]));
        D {
            v: Num::lae(self.v, b.v),
            g: [g(0), g(1)],
        }
    }
    fn abs(self) -> Self {
        if self.v.lo >= 0.0 {
            self
        } else if self.v.hi <= 0.0 {
            self.neg()
        } else {
            let n = self.neg();
            D {
                v: Num::abs(self.v),
                g: [hull_iv(self.g[0], n.g[0]), hull_iv(self.g[1], n.g[1])],
            }
        }
    }
    fn min(self, b: Self) -> Self {
        if self.v.hi <= b.v.lo {
            self
        } else if b.v.hi <= self.v.lo {
            b
        } else {
            D {
                v: Num::min(self.v, b.v),
                g: [hull_iv(self.g[0], b.g[0]), hull_iv(self.g[1], b.g[1])],
            }
        }
    }
    fn hull(self, b: Self) -> Self {
        D {
            v: hull_iv(self.v, b.v),
            g: [hull_iv(self.g[0], b.g[0]), hull_iv(self.g[1], b.g[1])],
        }
    }
}

fn rotate<N: Num>(v: [N; 2], ang: f64) -> [N; 2] {
    let (s, c) = ang.sin_cos();
    [
        v[0].mul(N::c(c)).sub(v[1].mul(N::c(s))),
        v[0].mul(N::c(s)).add(v[1].mul(N::c(c))),
    ]
}

/// Distance from `p` (relative to the arc centre) to a half circle of radius `r`.
fn arc_distance<N: Num>(p: [N; 2], r: f64, upper: bool) -> N {
    let on = || p[0].sq().add(p[1].sq()).sqrt().sub(N::c(r)).abs();
    let off = || {
        let d1 = p[0].sub(N::c(r)).sq().add(p[1].sq()).sqrt();
        let d2 = p[0].add(N::c(r)).sq().add(p[1].sq()).sqrt();
        d1.min(d2)
    };
    let y = p[1].val();
    let (all_on, all_off) = if upper {
        (y.lo >= 0.0, y.hi < 0.0)
    } else {
        (y.hi <= 0.0, y.lo > 0.0)
    };
    if all_on {
        on()
    } else if all_off {
        off()
    } else {
        on().hull(off())
    }
}

fn mixture<N: Num>(comps: impl Iterator<Item = N>) -> N {
    let mut it = comps;
    let first = it.next().expect("at least one component");
    it.fold(first, |acc, l| acc.lae(l))
}

// ---------------------------------------------------------------------------
// Data the atlas targets keep private, rebuilt the same way (checked by `self_check`).
// ---------------------------------------------------------------------------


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

#[derive(Clone, Copy, Debug)]
struct FlowParams {
    rot1: f64,
    shear_a: f64,
    shear_b: f64,
    shear_c: f64,
    bend: f64,
    eps: [f64; 2],
    delta: [f64; 2],
    rot2: f64,
    scale: f64,
}

fn flow_params(seed: u32) -> FlowParams {
    let mut r = Rng::new(0xAF1 ^ ((seed as u64) << 17) ^ seed as u64);
    let mut u = |lo: f64, hi: f64| lo + (hi - lo) * r.uniform();
    FlowParams {
        rot1: u(-1.6, 1.6),
        shear_a: u(0.5, 1.4) * if u(0.0, 1.0) < 0.5 { -1.0 } else { 1.0 },
        shear_b: u(0.9, 2.2),
        shear_c: u(-1.0, 1.0),
        bend: u(-0.35, 0.35),
        eps: [u(-0.5, 0.5), u(-0.5, 0.5)],
        delta: [u(0.62, 1.25), u(0.62, 1.25)],
        rot2: u(-1.6, 1.6),
        scale: u(1.0, 1.5),
    }
}

// ---------------------------------------------------------------------------
// The verifier-trusted target
// ---------------------------------------------------------------------------

/// An atlas posterior truncated to its support box, shifted by a constant so Z is O(1), with
/// sound interval enclosures. Counts the engine's point and interval evaluations.
#[derive(Debug)]
pub struct AtlasBox {
    target: Target,
    lo: [f64; 2],
    hi: [f64; 2],
    shift: f64,
    logistic: Vec<[f64; 3]>,
    flow: FlowParams,
    points: AtomicU64,
    intervals: AtomicU64,
}

impl AtlasBox {
    pub fn new(target: Target) -> Self {
        let b = target.support();
        let shift = 0.0;
        Self {
            lo: [b[0], b[2]],
            hi: [b[1], b[3]],
            shift,
            logistic: logistic_data(),
            flow: flow_params(target.seed),
            target,
            points: AtomicU64::new(0),
            intervals: AtomicU64::new(0),
        }
    }

    fn inside(&self, x: &[f64]) -> bool {
        x.len() == 2 && (0..2).all(|j| x[j] >= self.lo[j] && x[j] <= self.hi[j])
    }

    /// The (unshifted) log-density, written once for intervals and interval duals. Each arm
    /// mirrors `Target::log_prob`; some use an algebraically equal form with fewer repeated
    /// variables, which gives tighter enclosures.
    fn logp<N: Num>(&self, x: N, y: N) -> N {
        match self.target.id {
            TargetId::Banana => {
                let u = y.sub(x.sq().sub(N::c(1.0)).k(0.45));
                x.half_sq(1.6).add(u.half_sq(0.35))
            }
            TargetId::Funnel => y.half_sq(1.35).sub(y.k(0.5)).sub(x.sq().mul(y.neg().exp()).k(0.5)),
            TargetId::FourModes => {
                const MODES: [(f64, f64, f64, f64); 4] = [
                    (-2.5, -2.2, 0.42, 0.30),
                    (2.5, -2.0, 0.42, 0.25),
                    (2.4, 2.3, 0.42, 0.25),
                    (-2.2, 2.5, 0.45, 0.20),
                ];
                mixture(MODES.iter().map(|&(mx, my, s, w)| {
                    N::civ(near((w / (s * s)).ln()))
                        .add(x.sub(N::c(mx)).half_sq(s))
                        .add(y.sub(N::c(my)).half_sq(s))
                }))
            }
            TargetId::StudentT => {
                let (nu, rho) = (1.8, 0.72);
                // quad = (x − ρy)²/(1 − ρ²) + y².
                let quad = x.sub(y.k(rho)).sq().k(1.0 / (1.0 - rho * rho)).add(y.sq());
                N::c(1.0).add(quad.k(1.0 / nu)).ln().k(-0.5 * (nu + 2.0))
            }
            TargetId::Donut => x.sq().add(y.sq()).sqrt().sub(N::c(2.5)).half_sq(0.30),
            TargetId::TwoMoons => {
                let d1 = arc_distance([x.add(N::c(1.0)), y.add(N::c(0.5))], 2.0, true);
                let d2 = arc_distance([x.sub(N::c(1.0)), y.sub(N::c(0.5))], 2.0, false);
                d1.half_sq(0.2)
                    .lae(d2.half_sq(0.2))
                    .sub(x.sq().add(y.sq()).k(0.5 / 36.0))
            }
            TargetId::StiffGaussian => {
                let (s, c) = (0.5236f64).sin_cos();
                let u = x.mul(N::c(c)).add(y.mul(N::c(s)));
                let v = x.mul(N::c(-s)).add(y.mul(N::c(c)));
                u.half_sq(2.4).add(v.half_sq(0.1))
            }
            TargetId::Logistic => {
                let mut lp = x.sq().add(y.sq()).k(-0.5 / (2.5 * 2.5));
                for &[a, b, label] in &self.logistic {
                    let t = x.mul(N::c(a)).add(y.mul(N::c(b)));
                    lp = lp.add(if label > 0.5 { t } else { t.neg() }.log_sigmoid());
                }
                lp
            }
            TargetId::Squiggle => {
                let u = y.sub(x.k(1.5).sin().k(1.4));
                x.half_sq(2.2).add(u.half_sq(0.32))
            }
            TargetId::Bod => {
                let (t1, t2) = (x.exp(), y.exp());
                let mut ss = N::c(0.0);
                for (&t, &d) in BOD_DAYS.iter().zip(&BOD_DEMAND) {
                    ss = ss.add(N::c(d).sub(t1.mul(N::c(1.0).sub(t2.k(-t).exp()))).sq());
                }
                ss.k(-0.5 / (BOD_SIGMA * BOD_SIGMA))
                    .add(x.sub(N::civ(near(20.0f64.ln()))).half_sq(1.0))
                    .add(y.sub(N::civ(near(0.5f64.ln()))).half_sq(1.5))
            }
            TargetId::Mixture => {
                let mut lp = x.sub(N::c(3.5)).half_sq(1.5).add(y.sub(N::c(3.5)).half_sq(1.5));
                for &d in &FAITHFUL_MIN {
                    lp = lp.add(
                        N::c(d)
                            .sub(x)
                            .half_sq(MIXTURE_SIGMA)
                            .lae(N::c(d).sub(y).half_sq(MIXTURE_SIGMA)),
                    );
                }
                lp
            }
            TargetId::SpikeSlab => mixture(SPIKE_SLAB.iter().map(|&(w, mx, my, s)| {
                N::civ(near((w / (s * s)).ln()))
                    .add(x.sub(N::c(mx)).half_sq(s))
                    .add(y.sub(N::c(my)).half_sq(s))
            })),
            TargetId::MoireLattice => {
                let hp = N::civ(near(0.5 * PI));
                let a1 = x.k(2.90).add(y.k(1.05)).add(N::civ(near(0.30))).add(hp);
                let a2 = x.k(-1.10).add(y.k(2.85)).sub(N::civ(near(0.50))).add(hp);
                x.half_sq(1.40)
                    .add(y.half_sq(1.40))
                    .add(a1.sin().k(1.45))
                    .add(a2.sin().k(1.35))
            }
            TargetId::InducedFit => {
                let (s, c) = (0.26f64).sin_cos();
                let dx0 = x.add(N::civ(near(2.35)));
                let dy0 = y.add(N::c(0.75));
                let u0 = dx0.mul(N::c(c)).add(dy0.mul(N::c(s)));
                let v0 = dx0.mul(N::c(-s)).add(dy0.mul(N::c(c)));
                let l0 = N::civ(near((0.36f64 / (0.15 * 1.05)).ln()))
                    .add(u0.half_sq(0.15))
                    .add(v0.half_sq(1.05));

                let dx1 = x.sub(N::civ(near(2.35)));
                let dy1 = y.add(N::c(0.75));
                let u1 = dx1.mul(N::c(c)).add(dy1.mul(N::c(s)));
                let v1 = dx1.mul(N::c(-s)).add(dy1.mul(N::c(c)));
                let l1 = N::civ(near((0.34f64 / (1.05 * 0.15)).ln()))
                    .add(u1.half_sq(1.05))
                    .add(v1.half_sq(0.15));

                let bx2 = x.sq().k(1.0 / (0.95 * 0.95));
                let shift_y = bx2.sub(N::c(1.0)).k(0.42);
                let l2 = N::civ(near((0.30f64 / (0.95 * 0.19)).ln()))
                    .add(x.half_sq(0.95))
                    .add(y.sub(N::civ(near(2.05))).add(shift_y).half_sq(0.19));
                l0.lae(l1).lae(l2)
            }
            TargetId::CrossingTraces | TargetId::PhaseAliases => {
                let (u, v) = (x.log_sigmoid().exp(), y.log_sigmoid().exp());
                let jac = x
                    .log_sigmoid()
                    .add(x.neg().log_sigmoid())
                    .add(y.log_sigmoid())
                    .add(y.neg().log_sigmoid());
                if self.target.id == TargetId::CrossingTraces {
                    let wave = u.add(N::c(0.08)).k(2.0 * PI).sin().k(0.28);
                    let offset = v.sub(N::c(0.5));
                    let a = offset.sub(wave).half_sq(0.029).add(N::civ(near(0.7_f64.ln())));
                    let b = offset.add(wave).half_sq(0.029).add(N::civ(near(0.3_f64.ln())));
                    jac.add(a.lae(b))
                } else {
                    let phase = u.k(3.0).add(v).k(2.0 * PI);
                    let cosine = phase.add(N::civ(near(PI / 2.0))).sin();
                    jac.add(cosine.k(3.0)).add(v.sub(u.sq()).sub(N::c(0.1)).half_sq(0.09))
                }
            }
            TargetId::Comb => {
                let mut ss = N::c(0.0);
                for (&t, &d) in COMB_T.iter().zip(&COMB_Y) {
                    ss = ss.add(N::c(d).sub(y.mul(x.k(std::f64::consts::TAU * t).sin())).sq());
                }
                ss.k(-0.5 / (COMB_SIGMA * COMB_SIGMA))
                    .add(x.sub(N::c(0.75)).half_sq(0.35))
                    .add(y.half_sq(1.0))
            }
            // The periodic GP needs a Cholesky factor. There is no interval enclosure for it
            // here, so `self_check` fails and the sheet stops.
            TargetId::GpPeriodic => N::c(f64::NAN),
            TargetId::Fuzzed => self.fuzzed(x, y),
        }
    }

    fn fuzzed<N: Num>(&self, x: N, y: N) -> N {
        let f = &self.flow;
        let mut log_det = N::civ(near(-2.0 * f.scale.ln()));
        let mut v = rotate([x.k(1.0 / f.scale), y.k(1.0 / f.scale)], -f.rot2);
        for j in 0..2 {
            let a = v[j].asinh().k(f.delta[j]).add(N::c(f.eps[j]));
            let ld = a
                .cosh()
                .ln()
                .add(N::civ(near(f.delta[j].ln())))
                .sub(N::c(1.0).add(v[j].sq()).ln().k(0.5));
            log_det = log_det.add(ld);
            v[j] = a.sinh();
        }
        v[0] = v[0].sub(v[1].sq().k(f.bend));
        v[1] = v[1].sub(v[0].k(f.shear_b).add(N::c(f.shear_c)).sin().k(f.shear_a));
        let z = rotate(v, -f.rot1);
        let s2 = 0.55 * 0.55;
        mixture([(0.6f64, -1.2, 0.0), (0.4f64, 1.2, 0.35)].iter().map(|&(w, mx, my)| {
            N::civ(near(w.ln())).sub(z[0].sub(N::c(mx)).sq().add(z[1].sub(N::c(my)).sq()).k(0.5 / s2))
        }))
        .add(log_det)
    }

    /// Margin for the rounding in the target's own f64 evaluation.
    fn pad(e: Iv) -> Iv {
        Iv {
            lo: e.lo - 1e-9 * (1.0 + e.lo.abs()),
            hi: e.hi + 1e-9 * (1.0 + e.hi.abs()),
        }
    }

    /// Sound enclosure of the shifted log-density on the box, and of g(x) = log π(x) − aᵀx − c.
    /// Natural interval form, intersected with the mean-value form around the box centre.
    fn bounds_on(&self, lo: &[f64], hi: &[f64], slope: [f64; 2], intercept: f64) -> Iv {
        let bx = [Iv { lo: lo[0], hi: hi[0] }, Iv { lo: lo[1], hi: hi[1] }];
        let m = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        let affine = |b: [Iv; 2]| pt(intercept).add(mul(pt(slope[0]), b[0])).add(mul(pt(slope[1]), b[1]));
        let natural = self.logp(bx[0], bx[1]).sub(pt(self.shift)).sub(affine(bx));
        let d = self.logp(D::var(bx[0], 0), D::var(bx[1], 1));
        let at_m = self
            .logp(pt(m[0]), pt(m[1]))
            .sub(pt(self.shift))
            .sub(affine([pt(m[0]), pt(m[1])]));
        let mut mv = at_m;
        for j in 0..2 {
            let gj = d.g[j].sub(pt(slope[j]));
            mv = mv.add(mul(gj, bx[j].sub(pt(m[j]))));
        }
        let e = if mv.lo.is_nan() || mv.hi.is_nan() {
            natural
        } else {
            meet(natural, mv)
        };
        Self::pad(e)
    }

    pub fn point_evals(&self) -> u64 {
        self.points.load(Ordering::Relaxed)
    }

    pub fn interval_evals(&self) -> u64 {
        self.intervals.load(Ordering::Relaxed)
    }

    /// Check the enclosure against the target at a grid of points. Guards the rebuilt private
    /// data (logistic set, flow) against drift in `targets.rs`.
    pub fn self_check(&self) -> bool {
        // In the viewport, where the density depends on the data most.
        let [l, r, b, t] = self.target.bounds();
        for i in 0..7 {
            for j in 0..7 {
                let x = [
                    l + (r - l) * (i as f64 + 0.37) / 7.0,
                    b + (t - b) * (j as f64 + 0.61) / 7.0,
                ];
                let v = self.target.log_prob(x);
                let e = Self::pad(self.logp(pt(x[0]), pt(x[1])));
                if v.is_finite() && !(e.lo <= v && v <= e.hi) {
                    return false;
                }
            }
        }
        true
    }
}

impl IntervalBoundTarget for AtlasBox {
    fn target_digest(&self) -> [u8; 32] {
        let mut d = [0u8; 32];
        let key = self.target.id.key().as_bytes();
        d[..key.len().min(28)].copy_from_slice(&key[..key.len().min(28)]);
        d[28..].copy_from_slice(&self.target.seed.to_le_bytes());
        d
    }

    fn dim(&self) -> usize {
        2
    }

    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64> {
        if !self.inside(x) {
            return None;
        }
        self.points.fetch_add(1, Ordering::Relaxed);
        let v = self.target.log_prob([x[0], x[1]]) - self.shift;
        v.is_finite().then_some(v)
    }

    fn log_target_interval(&self, lo: &[f64], hi: &[f64]) -> Option<Interval> {
        if lo.len() != 2 || hi.len() != 2 {
            return None;
        }
        self.intervals.fetch_add(1, Ordering::Relaxed);
        let e = self.bounds_on(lo, hi, [0.0; 2], 0.0);
        (e.lo <= e.hi && e.hi < f64::INFINITY).then_some(e)
    }

    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        // The target is truncated to the support box, so nothing lies outside it.
        Some(0.0)
    }

    /// Bound on sup(log π − aᵀx − c) from the mean-value form, which is what makes tilted
    /// envelopes pay off (the trait's default subtracts two separate bounds and loses Σ|aⱼ|wⱼ).
    /// When rounding leaves a tiny positive residue, the engine raises c by that residue plus
    /// two ulps of c, which cannot clear it when |aᵀx| ≫ |c|; after eight tries the verifier
    /// rejects the cell. Reporting a slack at the scale of the terms is still a sound upper
    /// bound, and one raise clears it.
    fn log_target_minus_affine_upper(&self, lo: &[f64], hi: &[f64], slope: &[f64], intercept: f64) -> Option<f64> {
        if lo.len() != 2 || hi.len() != 2 || slope.len() != 2 {
            return None;
        }
        self.intervals.fetch_add(1, Ordering::Relaxed);
        let d = self.bounds_on(lo, hi, [slope[0], slope[1]], intercept).hi;
        if !d.is_finite() {
            return None;
        }
        let scale = intercept.abs()
            + (0..2)
                .map(|j| (slope[j] * lo[j]).abs().max((slope[j] * hi[j]).abs()))
                .sum::<f64>();
        Some(if d > 0.0 { d.max(1e-12 * (1.0 + scale)) } else { d })
    }
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Survey,
    Refine,
    Sample,
    Failed,
}

pub struct CrownOs {
    max_cells: usize,
    tilted: bool,
    tilt_failed: bool,
    target: Arc<AtlasBox>,
    budgets: Vec<usize>,
    next_budget: usize,
    stage: Stage,
    cells: Vec<CrownOsCell>,
    new_cells: Vec<bool>,
    z: Option<(f64, f64)>,
    certificate: String,
    cdf: Vec<f64>,
    row: usize,
    acceptance: Option<f64>,
    proposals: usize,
    last: Option<[f64; 2]>,
    /// The last proposal, its log acceptance chance and the verdict.
    trial: Option<([f64; 2], f64, bool)>,
    draws: Draws,
    error: Option<String>,
}

impl CrownOs {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let max_cells = if params[0].is_finite() {
            params[0].round().clamp(16.0, 4096.0) as usize
        } else {
            1024
        };
        let target = Arc::new(AtlasBox::new(o.target.clone()));
        let supported = o.target.id != TargetId::GpPeriodic;

        let mut budgets = Vec::new();
        let mut b = 1;
        while b < max_cells {
            budgets.push(b);
            b *= 2;
        }
        Self {
            max_cells,
            tilted: params[1].is_finite() && params[1] >= 0.5,
            tilt_failed: false,
            target,
            budgets,
            next_budget: 0,
            stage: if supported { Stage::Survey } else { Stage::Failed },
            cells: Vec::new(),
            new_cells: Vec::new(),
            z: None,
            certificate: String::new(),
            cdf: vec![],
            row: 0,
            acceptance: None,
            proposals: 0,
            last: None,
            trial: None,
            draws: Draws::new(DrawKind::Exact),
            error: (!supported).then(|| "No interval bounds for this density.".into()),
        }
    }

    fn survey(&mut self, o: &Oracle) {
        let target = Arc::get_mut(&mut self.target).unwrap();
        if self.row == 0 {
            target.shift = f64::NEG_INFINITY;
        }
        let [l, r, b, t] = o.target.bounds();
        for j in 0..=32 {
            target.shift = target
                .shift
                .max(o.lp([l + (r - l) * self.row as f64 / 32.0, b + (t - b) * j as f64 / 32.0]));
        }
        self.row += 1;
        if self.row == 33 {
            if !target.shift.is_finite() {
                target.shift = 0.0;
            }
            o.tick(49);
            if target.self_check() {
                self.stage = Stage::Refine;
            } else {
                self.error = Some("Interval model differs from this density.".into());
                self.stage = Stage::Failed;
            }
        }
    }

    // Integrate exp(a x + c) over each cell in log space. The verifier's
    // outward-rounded mass bounds are unsuitable as sampling probabilities.
    fn freeze(&mut self) {
        let mut sum = 0.0;
        for cell in &self.cells {
            let mut log_mass = cell.linear_intercept;
            for j in 0..2 {
                let (l, r, a) = (cell.lower[j], cell.upper[j], cell.linear_slope[j]);
                log_mass += if a == 0.0 {
                    (r - l).ln()
                } else {
                    (a * l).max(a * r) + (-(-a.abs() * (r - l)).exp_m1()).ln() - a.abs().ln()
                };
            }
            sum += log_mass.exp();
            self.cdf.push(sum);
        }
        if self.certificate != "certified" || !sum.is_finite() || sum <= 0.0 {
            self.error = Some("No finite certified envelope.".into());
            self.stage = Stage::Failed;
        } else {
            for p in &mut self.cdf {
                *p /= sum;
            }
            self.stage = Stage::Sample;
        }
    }

    fn propose(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let u = rng.uniform();
        let cell = &self.cells[self.cdf.partition_point(|&p| p < u).min(self.cells.len() - 1)];
        let mut bound = cell.linear_intercept;
        let mut x = [0.0; 2];
        for j in 0..2 {
            let (l, r, a) = (cell.lower[j], cell.upper[j], cell.linear_slope[j]);
            let u = rng.uniform();
            x[j] = if a == 0.0 {
                l + (r - l) * u
            } else {
                let offset = (u * (-a.abs() * (r - l)).exp_m1()).ln_1p() / a;
                (if a > 0.0 { r + offset } else { l + offset }).clamp(l, r)
            };
            bound += a * x[j];
        }
        let log_accept = o.lp(x) - self.target.shift - bound;
        let ok = rng.uniform().ln() <= log_accept;
        self.trial = Some((x, log_accept, ok));
        if ok {
            self.draws.push(x, 1.0);
            self.last = Some(x);
        }
        self.proposals += 1;
        if !ok && self.proposals >= (self.draws.len() + 1) * 16_000 {
            self.error = Some("Envelope too loose to draw within the proposal budget.".into());
            self.stage = Stage::Failed;
        }
        self.acceptance = Some(self.draws.len() as f64 / self.proposals as f64);
        ok
    }

    fn run(&mut self, o: &Oracle, max_cells: usize, n_samples: usize, seed: u64) -> Option<CrownOsRunOutput> {
        let spec = CrownOsTargetSpec {
            domain_lower: self.target.lo.to_vec(),
            domain_upper: self.target.hi.to_vec(),
            target: self.target.clone(),
        };
        let config = CrownOsConfig {
            max_cells,
            n_exact_samples: n_samples,
            use_tilted_envelopes: self.tilted,
            seed,
            ..CrownOsConfig::default()
        };
        let before = self.target.point_evals();
        let mut res = run_crown_os(&spec, &config);
        if res.is_err() && self.tilted {
            // The engine's midpoint slope can make exp(c + max aᵀx) overflow on a large cell.
            self.tilted = false;
            self.tilt_failed = true;
            res = run_crown_os(
                &spec,
                &CrownOsConfig {
                    use_tilted_envelopes: false,
                    ..config
                },
            );
        }
        o.tick(self.target.point_evals() - before);
        let out = match res {
            Ok(out) => out,
            Err(e) => {
                self.error = Some(e.to_string());
                self.stage = Stage::Failed;
                return None;
            }
        };
        let old: Vec<[f64; 4]> = self
            .cells
            .iter()
            .map(|c| [c.lower[0], c.lower[1], c.upper[0], c.upper[1]])
            .collect();
        if let ProofInputs::CrownOs(p) = &out.proof_artifact.proof_inputs {
            self.cells = p.cells.clone();
        }
        self.new_cells = self
            .cells
            .iter()
            .map(|c| !old.contains(&[c.lower[0], c.lower[1], c.upper[0], c.upper[1]]))
            .collect();
        let shift = self.target.shift;
        let (lo, hi, cert) = match out.evidence_result.guarantee() {
            GuaranteeLevel::Certified(c) => (c.verified_lower(), c.verified_upper(), "certified".to_string()),
            GuaranteeLevel::Uncertified { reason } => (
                out.proof_artifact.claimed_lower,
                out.proof_artifact.claimed_upper,
                format!("not certified: {reason:?}"),
            ),
            other => (
                out.proof_artifact.claimed_lower,
                out.proof_artifact.claimed_upper,
                format!("{other:?}"),
            ),
        };
        self.z = Some((lo.ln() + shift, hi.ln() + shift));
        self.certificate = cert;
        Some(out)
    }
}

impl Sampler for CrownOs {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Failed => false,
            Stage::Survey => {
                self.survey(o);
                false
            }
            Stage::Refine => {
                let b = self.budgets.get(self.next_budget).copied().unwrap_or(self.max_cells);
                if self.run(o, b, 0, 0).is_some() && b == self.max_cells {
                    self.freeze();
                }
                self.next_budget += 1;
                false
            }
            Stage::Sample => self.propose(o, rng),
        }
    }

    fn halted(&self) -> bool {
        self.stage == Stage::Failed
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Failed => Phase::new(
                format!("Stopped: {}", self.error.as_deref().unwrap_or("engine error")),
                Tone::Bad,
            ),
            Stage::Survey => Phase::new("Checking the density scale", Tone::Secondary),
            Stage::Refine => Phase::new(
                format!("Splitting boxes: {} cells", self.cells.len().max(1)),
                Tone::Secondary,
            ),
            Stage::Sample => match self.acceptance {
                Some(a) => Phase::new(
                    format!("Exact draws, {:.0}% of proposals accepted", 100.0 * a),
                    Tone::Good,
                ),
                None => Phase::new(format!("Certifying {} cells", self.max_cells), Tone::Active),
            },
        }
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Failed => Narration::new(
                "Run stopped",
                self.error.clone().unwrap_or_else(|| "engine error".into()),
                "CROWN-OS* refuses to emit draws without a verified interval bound.",
            ),
            Stage::Survey if self.row == 0 => Narration::new(
                "Ready to normalize log-density scale",
                "The setup steps probe a coarse grid across the viewport to find a stable log-density offset.",
                "Shifting log π before exponentiating keeps interval mass bounds safely within floating-point range.",
            ),
            Stage::Survey => Narration::new(
                "Measuring log-density scale",
                format!("Evaluated {} of 33 pilot grid columns to estimate the peak log-density.", self.row),
                "The offset shifts log π without changing the normalized posterior; these pilot points are not draws.",
            ),
            Stage::Refine => {
                let mut said = Narration::new(
                    if self.cells.is_empty() { "Completed scale check".to_string() } else { format!("Partitioned the domain into {} cells", self.cells.len()) },
                    "Outward-rounded interval arithmetic proves upper and lower density bounds inside every box.",
                    "Splitting the boxes with the largest mass gap tightens both the evidence interval and rejection acceptance.",
                );
                if let Some((lo, hi)) = self.z {
                    said = said.fact("Certified log Z", format!("[{lo:.2}, {hi:.2}]"));
                }
                said
            }
            Stage::Sample => {
                let said = match self.trial {
                    None => Narration::new(
                        "Verified upper envelope",
                        format!("The certified upper bounds over {} cells form a piecewise envelope strictly above the posterior.", self.cells.len()),
                        "Drawing a cell proportional to its envelope mass and sampling inside it sets up exact rejection sampling.",
                    ),
                    Some((x, la, true)) => Narration::new(
                        "Accepted an exact draw",
                        format!("Proposed {} from the upper envelope and accepted with probability {}.", at(x), chance(la)),
                        "Because the envelope is proven never to fall below π(x), accepted draws are exact and independent.",
                    ),
                    Some((x, la, false)) => Narration::new(
                        "Rejected envelope proposal",
                        format!("Proposed {} fell between the upper envelope and the true density (acceptance probability {}).", at(x), chance(la)),
                        "Rejected proposals are discarded rather than repeating the previous draw; finer cells lower the rejection rate.",
                    ),
                };
                said.fact("Proposals evaluated", self.proposals.to_string())
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Cells", format!("{}", self.cells.len())));
        if let Some((lo, hi)) = self.z {
            out.push(Metric::new("log Z (box)", format!("[{:.3}, {:.3}]", lo, hi)));
            out.push(Metric::new("Z gap", format!("{:.1}%", 100.0 * (1.0 - (lo - hi).exp()))));
        }
        if !self.certificate.is_empty() {
            out.push(Metric::new("Verifier", self.certificate.clone()));
        }
        if let Some(a) = self.acceptance {
            out.push(Metric::new(
                "Acceptance",
                format!("{:.1}% of {}", 100.0 * a, self.proposals),
            ));
        }
        let env = match (self.tilted, self.tilt_failed) {
            (true, _) => "tilted",
            (false, true) => "flat (tilted overflowed)",
            (false, false) => "flat",
        };
        out.push(Metric::new("Envelopes", env.to_string()));
        out.push(Metric::new(
            "Interval bounds",
            format!("{}", self.target.interval_evals()),
        ));
        if let Some(e) = &self.error {
            out.push(Metric::new("Engine", e.clone()));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let total: f64 = self.cells.iter().map(|c| c.claimed_cell_mass_upper).sum();
        let n = self.cells.len().max(1) as f64;
        for (c, &fresh) in self.cells.iter().zip(&self.new_cells) {
            let r = [c.lower[0], c.lower[1], c.upper[0], c.upper[1]];
            let share = if total > 0.0 {
                c.claimed_cell_mass_upper / total
            } else {
                0.0
            };
            let a = 0.15 + 0.85 * (share * n / 4.0).sqrt().min(1.0);
            s.rect(Ink::Field, r, a, flag::FILLED);
            if fresh && self.stage == Stage::Refine {
                s.rect(Ink::Focus, r, 0.9, flag::DASHED);
            }
        }
        if let Some(x) = self.last {
            if let Some(c) = self
                .cells
                .iter()
                .find(|c| (0..2).all(|j| x[j] >= c.lower[j] && x[j] <= c.upper[j]))
            {
                s.rect(Ink::Focus, [c.lower[0], c.lower[1], c.upper[0], c.upper[1]], 0.9, 0);
            }
            s.ring(Ink::Accept, x, 6.0, 0.95);
        }
        if let Some((lo, hi)) = self.z {
            s.with_role(flag::SCREEN, |s| {
                let [left, _, _, top] = self.target.target.bounds();
                s.label(
                    Ink::Frame,
                    [left, top],
                    format!("log Z ∈ [{:.3}, {:.3}]", lo, hi),
                );
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::ALL_TARGETS;

    /// Every enclosure must contain the target at random points of random boxes.
    #[test]
    fn enclosures_are_sound_on_every_target() {
        let mut rng = Rng::new(17);
        for id in ALL_TARGETS {
            let t = AtlasBox::new(Target::new(id, 3));
            if id == TargetId::GpPeriodic {
                // No interval model: the sheet must refuse it rather than certify nonsense.
                assert!(!t.self_check());
                let o = Oracle::new(Target::new(id, 3));
                assert!(CrownOs::new(&o, [f64::NAN, f64::NAN]).halted());
                continue;
            }
            assert!(t.self_check(), "{}: rebuilt data drifted", id.key());
            for _ in 0..400 {
                let w = [rng.uniform().powi(3), rng.uniform().powi(3)];
                let lo: Vec<f64> = (0..2)
                    .map(|j| t.lo[j] + (t.hi[j] - t.lo[j]) * (1.0 - w[j]) * rng.uniform())
                    .collect();
                let hi: Vec<f64> = (0..2).map(|j| lo[j] + (t.hi[j] - t.lo[j]) * w[j]).collect();
                let e = t
                    .log_target_interval(&lo, &hi)
                    .unwrap_or_else(|| panic!("{}: no enclosure", id.key()));
                for _ in 0..20 {
                    let x = [
                        lo[0] + (hi[0] - lo[0]) * rng.uniform(),
                        lo[1] + (hi[1] - lo[1]) * rng.uniform(),
                    ];
                    let v = t.target.log_prob(x) - t.shift;
                    assert!(
                        e.lo <= v && v <= e.hi,
                        "{}: {v} outside [{}, {}] on {lo:?}..{hi:?}",
                        id.key(),
                        e.lo,
                        e.hi
                    );
                }
            }
        }
    }

    /// The bound on log π − aᵀx − c (mean-value form) must hold at random points too.
    #[test]
    fn affine_residual_bounds_are_sound() {
        let mut rng = Rng::new(23);
        for id in ALL_TARGETS {
            let t = AtlasBox::new(Target::new(id, 3));
            for _ in 0..300 {
                let w = [rng.uniform().powi(3), rng.uniform().powi(3)];
                let lo: Vec<f64> = (0..2)
                    .map(|j| t.lo[j] + (t.hi[j] - t.lo[j]) * (1.0 - w[j]) * rng.uniform())
                    .collect();
                let hi: Vec<f64> = (0..2).map(|j| lo[j] + (t.hi[j] - t.lo[j]) * w[j]).collect();
                let a = [20.0 * (rng.uniform() - 0.5), 20.0 * (rng.uniform() - 0.5)];
                let c = 5.0 * (rng.uniform() - 0.5);
                let Some(bound) = t.log_target_minus_affine_upper(&lo, &hi, &a, c) else {
                    continue;
                };
                for _ in 0..20 {
                    let x = [
                        lo[0] + (hi[0] - lo[0]) * rng.uniform(),
                        lo[1] + (hi[1] - lo[1]) * rng.uniform(),
                    ];
                    let v = t.target.log_prob(x) - t.shift - (a[0] * x[0] + a[1] * x[1] + c);
                    assert!(
                        v <= bound,
                        "{}: residual {v} above bound {bound} on {lo:?}..{hi:?}",
                        id.key()
                    );
                }
            }
        }
    }

    /// Tilted envelopes overflow on the funnel's wide first cell; the sampler falls back to
    /// flat envelopes and still draws.
    #[test]
    fn tilted_overflow_falls_back_to_flat() {
        let o = Oracle::new(Target::new(TargetId::Funnel, 1));
        let mut rng = Rng::new(5);
        let mut s = CrownOs::new(&o, [256.0, 1.0]);
        while s.draws().len() < 50 {
            s.step(&o, &mut rng);
            assert!(s.stage != Stage::Failed, "{:?}", s.error);
        }
        assert!(s.tilt_failed && !s.tilted);
    }

    /// The certified interval must contain the box mass (from a fine Riemann sum), and the
    /// exact draws must land in the four modes in proportion to their weights.
    #[test]
    fn certified_bounds_contain_z_and_draws_match_modes() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(2);
        let mut s = CrownOs::new(&o, [f64::NAN, f64::NAN]);
        while s.draws().len() < 2000 {
            s.step(&o, &mut rng);
            assert!(s.stage != Stage::Failed, "{:?}", s.error);
        }
        assert_eq!(s.certificate, "certified");
        let b = o.target.support();
        let n = 600;
        let (dx, dy) = ((b[1] - b[0]) / n as f64, (b[3] - b[2]) / n as f64);
        let mut z = 0.0;
        for i in 0..n {
            for j in 0..n {
                z += o
                    .target
                    .log_prob([b[0] + (i as f64 + 0.5) * dx, b[2] + (j as f64 + 0.5) * dy])
                    .exp()
                    * dx
                    * dy;
            }
        }
        let (lo, hi) = s.z.unwrap();
        assert!(
            lo <= z.ln() + 1e-3 && z.ln() <= hi + 1e-3,
            "log Z {} not in [{lo}, {hi}]",
            z.ln()
        );
        // Mode weights 0.30, 0.25, 0.25, 0.20 by quadrant.
        let mut q = [0.0f64; 4];
        for c in s.draws().xyw.chunks_exact(3) {
            let k = match (c[0] < 0.0, c[1] < 0.0) {
                (true, true) => 0,
                (false, true) => 1,
                (false, false) => 2,
                (true, false) => 3,
            };
            q[k] += 1.0 / 2000.0;
        }
        for (got, want) in q.iter().zip([0.30, 0.25, 0.25, 0.20]) {
            assert!((got - want).abs() < 0.04, "quadrant shares {q:?}");
        }
    }

    fn run_until(id: TargetId, draws: usize) -> CrownOs {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(11);
        let mut s = CrownOs::new(&o, [f64::NAN, f64::NAN]);
        while s.draws().len() < draws {
            s.step(&o, &mut rng);
            assert!(s.stage != Stage::Failed, "{}: {:?}", id.key(), s.error);
        }
        s
    }

    /// The cells must tile a box that contains the whole 3D surface, without gaps or overlaps.
    #[test]
    fn cells_tile_the_whole_surface() {
        for id in [TargetId::Funnel, TargetId::Banana, TargetId::StudentT, TargetId::FourModes, TargetId::CrossingTraces] {
            let s = run_until(id, 1);
            let d = Target::new(id, 1).domain();
            assert!((0..2).all(|j| s.target.lo[j] <= d[2 * j] && s.target.hi[j] >= d[2 * j + 1]), "{}", id.key());
            // Every point of an off-lattice grid over the surface lies in exactly one cell.
            for i in 0..90 {
                for j in 0..90 {
                    let u = [i, j].map(|k| (k as f64 + 0.503) / 90.0);
                    let x = [d[0] + (d[1] - d[0]) * u[0], d[2] + (d[3] - d[2]) * u[1]];
                    let n = s.cells.iter().filter(|c| (0..2).all(|k| x[k] >= c.lower[k] && x[k] < c.upper[k])).count();
                    assert_eq!(n, 1, "{} at {x:?}", id.key());
                }
            }
        }
    }

    /// With the box around the whole posterior, the certified interval holds the closed-form
    /// evidence of the untruncated density.
    #[test]
    fn certified_bounds_hold_the_evidence_of_the_whole_plane() {
        for (id, z) in [
            (TargetId::Funnel, 2.0 * PI * 1.35),
            (TargetId::Banana, 2.0 * PI * 1.6 * 0.35),
            (TargetId::StudentT, 2.0 * PI * (1.0f64 - 0.72 * 0.72).sqrt()),
            (TargetId::StiffGaussian, 2.0 * PI * 2.4 * 0.1),
        ] {
            let s = run_until(id, 1);
            let (lo, hi) = s.z.unwrap();
            assert_eq!(s.certificate, "certified");
            assert!(lo <= z.ln() && z.ln() <= hi, "{}: log Z {} not in [{lo}, {hi}]", id.key(), z.ln());
        }
    }

    /// Draws must follow the untruncated posterior, tails included. Each probability transform
    /// below is uniform under the exact target; the old viewport box cut 1.6% of the funnel and
    /// 4.7% of the Student-t.
    #[test]
    fn draws_follow_the_untruncated_posterior() {
        let n = 40_000;
        let normal_cdf = |z: f64| {
            // Midpoint rule on the density, accurate far beyond the test's tolerance.
            let m = 400;
            0.5 + (0..m).map(|i| (-0.5 * (z * (i as f64 + 0.5) / m as f64).powi(2)).exp()).sum::<f64>() * z
                / m as f64 / (2.0 * PI).sqrt()
        };
        let ks = |mut u: Vec<f64>| {
            u.sort_by(f64::total_cmp);
            u.iter().enumerate().map(|(i, v)| ((i as f64 + 0.5) / n as f64 - v).abs()).fold(0.0, f64::max)
        };
        let check = |name: &str, u: Vec<f64>| {
            let d = ks(u);
            // The 0.1% point of the Kolmogorov distribution.
            assert!(d < 1.95 / (n as f64).sqrt(), "{name}: KS distance {d:.4}");
        };
        let outside = |s: &CrownOs, id: TargetId| {
            let v = Target::new(id, 1).bounds();
            let out = |c: &&[f64]| c[0] < v[0] || c[0] > v[1] || c[1] < v[2] || c[1] > v[3];
            s.draws().xyw.chunks_exact(3).filter(out).count() as f64 / n as f64
        };

        let s = run_until(TargetId::Funnel, n);
        let xy = || s.draws().xyw.chunks_exact(3);
        check("funnel y", xy().map(|c| normal_cdf(c[1] / 1.35)).collect());
        check("funnel x | y", xy().map(|c| normal_cdf(c[0] * (-0.5 * c[1]).exp())).collect());
        let share = outside(&s, TargetId::Funnel);
        assert!((share - 0.0161).abs() < 0.0025, "funnel: {share} outside the view");

        let s = run_until(TargetId::StudentT, n);
        let xy = || s.draws().xyw.chunks_exact(3);
        let quad = |c: &[f64]| (c[0] * c[0] - 1.44 * c[0] * c[1] + c[1] * c[1]) / (1.0 - 0.72 * 0.72);
        check("student_t radius", xy().map(|c| (1.0 + quad(c) / 1.8).powf(-0.9)).collect());
        // Beyond radius 30 the exact share is (1 + 900 / 1.8)^-0.9 = 0.37%.
        let far = xy().filter(|c| quad(c) > 900.0).count() as f64 / n as f64;
        assert!((far - 0.00371).abs() < 0.0012, "student_t: {far} beyond radius 30");
    }
}
