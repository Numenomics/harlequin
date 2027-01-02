//! Off-axis illumination and self-aligned spacers, after harlequin project 180
//! (`projects/180_smo_sadp_spacers`).
//!
//! Two lithography tricks for printing finer than the lens allows build one proposal.
//! - **Pupil.** The power spectrum of the pilot cloud, minus that of one Gaussian with the same
//!   covariance, shows periodic structure. Strong poles along two axes mean separate modes. The
//!   pitch of each pole says how far apart they sit, and places the starting lobes.
//! - **Spacers.** Otherwise a smooth curve `γ(t)`, the mandrel, is fitted through the cloud, and
//!   spacers grow on both of its walls at a distance `δ`. A point is `Φ(t, r) = γ(t) + r n(t)`,
//!   with Jacobian `‖γ′(t)‖ · |1 − κ(t) r|`. The collar stays below the reach of the curve, so the
//!   map is one-to-one and `q(x) = p(t) p(r) / |det DΦ|` is exact.
//!
//! The proposal mixes spacers, lobes and a broad tail, with shares fitted to the frozen pilot.

use crate::core::{at, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::{norm_cdf, norm_pdf, Rng};
use crate::samplers::pilot::{
    categorical, itinerary, moments, refit, slider, spread_lobes, Lobe, Pilot, Tail, Weighted,
};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::PI;

const LOBES: usize = 6;
const TAIL: f64 = 0.05;
/// Pieces of the density along the mandrel.
const BINS: usize = 32;
/// Points of the lookup table along the mandrel.
const TABLE: usize = 128;
/// Excess spectral power from which a pole counts as strong.
const STRONG: f64 = 0.5;
const FIT_ROUNDS: usize = 10;
const STAGES: [&str; 5] = ["Pilot", "Steer the pupil", "Lay the mandrel", "Grow spacers", "Draw and weight"];

// ---------------------------------------------------------------------------
// Mandrels
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Curve {
    Circle { c: [f64; 2], r: f64 },
    /// `y = P(t)` in axes turned by an angle about `c`, lowest coefficient first.
    Graph { c: [f64; 2], turn: [f64; 2], p: Vec<f64> },
}

/// Position, first and second derivative.
type Jet = [[f64; 2]; 3];

impl Curve {
    fn jet(&self, t: f64) -> Jet {
        match self {
            Curve::Circle { c, r } => {
                let (s, k) = t.sin_cos();
                [[c[0] + r * k, c[1] + r * s], [-r * s, r * k], [-r * k, -r * s]]
            }
            Curve::Graph { c, turn: [k, s], p } => {
                let (mut y, mut d, mut dd) = (0.0, 0.0, 0.0);
                for a in p.iter().rev() {
                    dd = dd * t + 2.0 * d;
                    d = d * t + y;
                    y = y * t + a;
                }
                let world = |a: f64, b: f64| [k * a - s * b, s * a + k * b];
                let g = world(t, y);
                [[c[0] + g[0], c[1] + g[1]], world(1.0, d), world(0.0, dd)]
            }
        }
    }

    fn local(&self, u: [f64; 2]) -> [f64; 2] {
        let Curve::Graph { c, turn: [k, s], .. } = self else { return u };
        let d = [u[0] - c[0], u[1] - c[1]];
        [k * d[0] + s * d[1], -s * d[0] + k * d[1]]
    }
}

fn normal([_, d, _]: &Jet) -> [f64; 2] {
    let v = d[0].hypot(d[1]);
    [-d[1] / v, d[0] / v]
}

/// `‖γ′‖ (1 − κ r)`, which is positive below the reach.
fn jacobian([_, d, dd]: &Jet, r: f64) -> f64 {
    let v = d[0].hypot(d[1]);
    v - r * (d[0] * dd[1] - d[1] * dd[0]) / (v * v)
}

/// Bounds on a polynomial over `[m − h, m + h]`, from its expansion about `m`. They hold for every
/// point of the interval, not only for sampled ones.
fn enclose(p: &[f64], m: f64, h: f64) -> [f64; 2] {
    let n = p.len();
    let mut stack = [0.0; 8];
    let mut heap: Vec<f64>;
    let c: &mut [f64] = if n <= stack.len() {
        stack[..n].copy_from_slice(p);
        &mut stack[..n]
    } else {
        heap = p.to_vec();
        &mut heap
    };
    for k in 0..n {
        for i in (k..n - 1).rev() {
            c[i] += m * c[i + 1];
        }
    }
    let spread: f64 = c.iter().skip(1).rev().fold(0.0, |s, a| (s + a.abs()) * h);
    let mid = c.first().copied().unwrap_or(0.0);
    [mid - spread, mid + spread]
}

/// A distance `ρ` such that every point closer than `ρ` to the graph of `p` over `span` along a
/// normal has one foot there, and `Collar::foot` finds it.
///
/// Suppose the normals at `γ(s)` and `γ(t)` meet, the first at the larger distance `r`. With
/// `d = γ(t) − γ(s)` this needs `r ≥ ‖d‖² / (2 |d · n(s)|)`. By Taylor's theorem
/// `|d · n(s)| ≤ ½ M (t − s)² / v(s)` with `M = max |p″|` between them, and by the mean value theorem
/// `‖d‖² ≥ (t − s)² (1 + m²)` with `m = min |p′|`. So `r ≥ v(s) (1 + m²) / M`, and always
/// `r ≥ ½ ‖d‖`. The case `s = t` bounds the radius of curvature.
fn certified_reach(p: &[f64], span: [f64; 2]) -> f64 {
    let derive = |p: &[f64]| p.iter().enumerate().skip(1).map(|(k, a)| k as f64 * a).collect::<Vec<_>>();
    let (d, dd) = (derive(p), derive(&derive(p)));
    let step = (span[1] - span[0]) / TABLE as f64;
    let flattest = |[lo, hi]: [f64; 2]| if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
    let steepest = |[lo, hi]: [f64; 2]| lo.abs().max(hi.abs());
    let mut pieces = [([0.0; 2], 0.0); TABLE];
    for i in 0..TABLE {
        let m = span[0] + step * (i as f64 + 0.5);
        pieces[i] = (enclose(&d, m, 0.5 * step), steepest(enclose(&dd, m, 0.5 * step)));
    }
    let mut reach = f64::INFINITY;
    for (i, &(slope, bend)) in pieces.iter().enumerate() {
        let v = 1f64.hypot(flattest(slope));
        // Within a step of a foot the squared distance stays convex, so its slope changes sign once.
        reach = reach.min(v * v / bend - step * 1f64.hypot(steepest(slope)));
        let (mut hull, mut most) = (slope, bend);
        for j in i..TABLE {
            let (s, b) = pieces[j];
            hull = [hull[0].min(s[0]), hull[1].max(s[1])];
            most = most.max(b);
            let rise = 1.0 + flattest(hull).powi(2);
            let gap = step * j.saturating_sub(i + 1) as f64;
            reach = reach.min((v * rise / most).max(0.5 * gap * rise.sqrt()));
        }
        let (mut hull, mut most) = (slope, bend);
        for j in (0..=i).rev() {
            let (s, b) = pieces[j];
            hull = [hull[0].min(s[0]), hull[1].max(s[1])];
            most = most.max(b);
            let rise = 1.0 + flattest(hull).powi(2);
            let gap = step * i.saturating_sub(j + 1) as f64;
            reach = reach.min((v * rise / most).max(0.5 * gap * rise.sqrt()));
        }
    }
    reach
}

/// A precomputed candidate curve with its certified reach and jet lookup table.
#[derive(Clone, Debug)]
struct Candidate {
    curve: Curve,
    span: [f64; 2],
    reach: f64,
    table: Vec<Jet>,
}

/// The mandrel with its spacers: a normalized density on the collar around the curve.
#[derive(Clone, Debug)]
struct Collar {
    curve: Curve,
    span: [f64; 2],
    table: Vec<Jet>,
    /// Largest distance from the curve. It stays below the certified reach.
    wall: f64,
    /// Probability of each piece of `span`.
    along: Vec<f64>,
    /// Distance of each spacer from the mandrel, and its width.
    offset: f64,
    width: f64,
    /// Cached world-coordinate polylines `[wall_neg, wall_pos, mandrel, spacer_neg, spacer_pos]`.
    lines: Option<[Vec<f64>; 5]>,
}

impl Collar {
    fn from_parts(
        curve: Curve,
        span: [f64; 2],
        reach: f64,
        table: Vec<Jet>,
        points: &[[f64; 2]],
        w: &[f64],
        delta: f64,
        share: f64,
    ) -> Option<Self> {
        if reach.is_nan() || reach <= 0.0 {
            return None;
        }
        let along = vec![1.0 / BINS as f64; BINS];
        let mut c = Self {
            curve,
            span,
            table,
            wall: share * reach.min(4.0),
            along,
            offset: 0.0,
            width: 1.0,
            lines: None,
        };
        c.grow(points, w, delta).then_some(c)
    }

    #[cfg(test)]
    fn new(curve: Curve, span: [f64; 2], points: &[[f64; 2]], w: &[f64], delta: f64, share: f64) -> Option<Self> {
        let reach = match &curve {
            Curve::Circle { r, .. } => *r,
            Curve::Graph { p, .. } => certified_reach(p, span),
        };
        // Bends too tight for the table leave no collar. The lobes carry the mass then.
        if reach.is_nan() || reach <= 0.0 {
            return None;
        }
        let step = (span[1] - span[0]) / TABLE as f64;
        let table = (0..=TABLE).map(|i| curve.jet(span[0] + step * i as f64)).collect();
        Self::from_parts(curve, span, reach, table, points, w, delta, share)
    }

    fn cache_lines(&mut self, f: &crate::samplers::pilot::Frame) {
        self.lines = Some([
            f.flat(&self.parallel(-self.wall)),
            f.flat(&self.parallel(self.wall)),
            f.flat(&self.parallel(0.0)),
            f.flat(&self.parallel(-self.offset)),
            f.flat(&self.parallel(self.offset)),
        ]);
    }

    /// Fit the density along the curve and the spacers to the points inside the collar.
    fn grow(&mut self, points: &[[f64; 2]], w: &[f64], delta: f64) -> bool {
        let mut bins = vec![0.0; BINS];
        let mut across = Vec::new();
        for (u, w) in points.iter().zip(w) {
            if let Some((t, r)) = self.foot(*u) {
                bins[self.bin(t)] += w;
                across.push((r, *w));
            }
        }
        let total: f64 = bins.iter().sum();
        if total < 1e-3 * w.iter().sum::<f64>() || across.len() < 12 {
            return false;
        }
        let ring = matches!(self.curve, Curve::Circle { .. });
        let at = |i: i64| {
            let i = if ring { i.rem_euclid(BINS as i64) } else { i.clamp(0, BINS as i64 - 1) };
            bins[i as usize] / total
        };
        let smooth = |i: i64| 0.25 * at(i - 1) + 0.5 * at(i) + 0.25 * at(i + 1);
        let raw: Vec<f64> = (0..BINS as i64).map(|i| 0.96 * smooth(i) + 0.04 / BINS as f64).collect();
        let sum: f64 = raw.iter().sum();
        self.along = raw.iter().map(|v| v / sum).collect();
        // Spacers sit `delta` ridge widths off the mandrel. Expectation–maximization finds the
        // width with that distance held fixed.
        let sd = (across.iter().map(|(r, w)| w * r * r).sum::<f64>() / total).sqrt().max(1e-3);
        self.offset = (delta * sd).min(0.8 * self.wall);
        let mut var = sd * sd;
        for _ in 0..12 {
            let next = across.iter().map(|(r, w)| {
                let [a, b] = [r - self.offset, r + self.offset];
                let side = 1.0 / (1.0 + (-2.0 * r * self.offset / var).exp());
                w * (side * a * a + (1.0 - side) * b * b)
            });
            var = (next.sum::<f64>() / total).max((0.12 * sd).powi(2));
        }
        self.width = var.sqrt();
        true
    }

    fn bin(&self, t: f64) -> usize {
        (((t - self.span[0]) / (self.span[1] - self.span[0]) * BINS as f64) as usize).min(BINS - 1)
    }

    /// The curve coordinates `(t, r)` of a point, if it lies inside the collar.
    fn foot(&self, u: [f64; 2]) -> Option<(f64, f64)> {
        if let Curve::Circle { c, r } = self.curve {
            let d = [u[0] - c[0], u[1] - c[1]];
            // The normal of a circle that runs anticlockwise points to its centre.
            let off = r - d[0].hypot(d[1]);
            return (off.abs() < self.wall).then(|| (d[1].atan2(d[0]), off));
        }
        // The squared distance falls before a foot and rises after it. The certificate leaves one
        // such foot below the wall, so the others are discarded by their distance.
        let falls = |[g, d, _]: &Jet| (g[0] - u[0]) * d[0] + (g[1] - u[1]) * d[1] <= 0.0;
        (0..TABLE)
            .filter(|&i| falls(&self.table[i]) && !falls(&self.table[i + 1]))
            .map(|i| self.polish(u, i))
            .find(|(_, r)| r.abs() < self.wall)
    }

    /// The foot of `u` in piece `i` of the table, and its signed distance.
    fn polish(&self, u: [f64; 2], i: usize) -> (f64, f64) {
        let step = (self.span[1] - self.span[0]) / TABLE as f64;
        let [mut lo, mut hi] = [i, i + 1].map(|i| self.span[0] + step * i as f64);
        let mut t = 0.5 * (lo + hi);
        // Newton, kept inside a bracket that shrinks around the root.
        for _ in 0..60 {
            let [g, d, dd] = self.curve.jet(t);
            let e = [g[0] - u[0], g[1] - u[1]];
            let f = e[0] * d[0] + e[1] * d[1];
            if f > 0.0 {
                hi = t;
            } else {
                lo = t;
            }
            let newton = t - f / (d[0] * d[0] + d[1] * d[1] + e[0] * dd[0] + e[1] * dd[1]);
            let next = if newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
            if (next - t).abs() < 1e-14 * (1.0 + t.abs()) {
                break;
            }
            t = next;
        }
        let j = self.curve.jet(t);
        let n = normal(&j);
        (t, (u[0] - j[0][0]) * n[0] + (u[1] - j[0][1]) * n[1])
    }

    fn place(&self, t: f64, r: f64) -> [f64; 2] {
        let j = self.curve.jet(t);
        let n = normal(&j);
        [j[0][0] + r * n[0], j[0][1] + r * n[1]]
    }

    /// Density at `u`: zero outside the collar.
    fn pdf(&self, u: [f64; 2]) -> f64 {
        let Some((t, r)) = self.foot(u) else { return 0.0 };
        let along = self.along[self.bin(t)] * BINS as f64 / (self.span[1] - self.span[0]);
        let [a, b] = [(r - self.offset) / self.width, (r + self.offset) / self.width];
        // Both spacers lose the same share beyond the walls, by symmetry.
        let inside = norm_cdf((self.wall - self.offset) / self.width) - norm_cdf((-self.wall - self.offset) / self.width);
        let across = 0.5 * (norm_pdf(a) + norm_pdf(b)) / (self.width * inside);
        along * across / jacobian(&self.curve.jet(t), r)
    }

    fn sample(&self, rng: &mut Rng) -> [f64; 2] {
        let piece = categorical(self.along.iter().copied(), rng);
        let t = self.span[0] + (self.span[1] - self.span[0]) * (piece as f64 + rng.uniform()) / BINS as f64;
        let side = if rng.uniform() < 0.5 { 1.0 } else { -1.0 };
        loop {
            let r = side * self.offset + self.width * rng.normal();
            if r.abs() < self.wall {
                return self.place(t, r);
            }
        }
    }

    /// A curve at a fixed distance from the mandrel.
    fn parallel(&self, r: f64) -> Vec<[f64; 2]> {
        let step = (self.span[1] - self.span[0]) / 160.0;
        (0..=160).map(|i| self.place(self.span[0] + step * i as f64, r)).collect()
    }
}

/// Least squares for the coefficients of `basis · a = y`, with a slight pull toward zero.
fn least_squares(rows: impl Iterator<Item = (Vec<f64>, f64, f64)>, n: usize) -> Option<Vec<f64>> {
    let mut m = vec![vec![0.0; n + 1]; n];
    for (b, y, w) in rows {
        for i in 0..n {
            for j in 0..n {
                m[i][j] += w * b[i] * b[j];
            }
            m[i][n] += w * b[i] * y;
        }
    }
    for i in 0..n {
        m[i][i] *= 1.0 + 1e-6;
        m[i][i] += 1e-12;
    }
    for c in 0..n {
        let top = (c..n).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs()))?;
        m.swap(c, top);
        if m[c][c].abs() < 1e-14 {
            return None;
        }
        for i in 0..n {
            if i != c {
                let f = m[i][c] / m[c][c];
                for j in c..=n {
                    m[i][j] -= f * m[c][j];
                }
            }
        }
    }
    let a: Vec<f64> = (0..n).map(|i| m[i][n] / m[i][i]).collect();
    a.iter().all(|v| v.is_finite()).then_some(a)
}

/// Curves worth trying: a circle, and graphs of degree 2 and 5 over either principal axis.
fn curves(points: &[[f64; 2]], w: &[f64]) -> Vec<(Curve, [f64; 2])> {
    let mut out = Vec::new();
    let (m, c) = moments(points, w);
    let rows = points.iter().zip(w).map(|(p, w)| {
        let d = [p[0] - m[0], p[1] - m[1]];
        (vec![d[0], d[1], 1.0], d[0] * d[0] + d[1] * d[1], *w)
    });
    if let Some(a) = least_squares(rows, 3) {
        let centre = [0.5 * a[0], 0.5 * a[1]];
        let r = (a[2] + centre[0].powi(2) + centre[1].powi(2)).max(0.0).sqrt();
        if r > 0.3 && r < 12.0 {
            out.push((Curve::Circle { c: [m[0] + centre[0], m[1] + centre[1]], r }, [-PI, PI]));
        }
    }
    let angle = 0.5 * (2.0 * c[0][1]).atan2(c[0][0] - c[1][1]);
    for turn in [angle, angle + 0.5 * PI, 0.0, 0.5 * PI] {
        let turn = [turn.cos(), turn.sin()];
        let flat = Curve::Graph { c: m, turn, p: vec![0.0] };
        let mut local: Vec<([f64; 2], f64)> = points.iter().zip(w).map(|(p, w)| (flat.local(*p), *w)).collect();
        local.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
        let total: f64 = w.iter().sum();
        let quantile = |q: f64| {
            let mut left = q * total;
            local.iter().find(|(_, w)| {
                left -= w;
                left <= 0.0
            })
            .map_or(0.0, |p| p.0[0])
        };
        let (lo, hi) = (quantile(0.002), quantile(0.998));
        if hi - lo < 0.2 {
            continue;
        }
        let pad = 0.06 * (hi - lo);
        for degree in [2, 5] {
            let scale = 0.5 * (hi - lo);
            let rows = local.iter().filter(|(p, _)| p[0] >= lo && p[0] <= hi).map(|(p, w)| {
                ((0..=degree).map(|k| (p[0] / scale).powi(k)).collect(), p[1], *w)
            });
            if let Some(a) = least_squares(rows, degree as usize + 1) {
                let p = a.iter().enumerate().map(|(k, a)| a / scale.powi(k as i32)).collect();
                out.push((Curve::Graph { c: m, turn, p }, [lo - pad, hi + pad]));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pupil
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pupil {
    /// No strong pole: one connected piece of mass.
    OnAxis,
    Dipole,
    Quadrupole,
}

struct Light {
    pupil: Pupil,
    mean: [f64; 2],
    /// Wave vectors, strongest first, with their excess power.
    poles: Vec<([f64; 2], f64)>,
}

impl Light {
    /// Excess power of a weighted cloud over a Gaussian of the same covariance.
    fn read(points: &[[f64; 2]], w: &[f64]) -> Self {
        let (mean, c) = moments(points, w);
        let total: f64 = w.iter().sum();
        let n = 14;
        let top = 3.0;
        let short = 0.45 / (0.5 * (c[0][0] + c[1][1])).sqrt().max(0.5);
        let mut peaks = Vec::new();
        for i in -n..=n {
            for j in 0..=n {
                let k = [top * i as f64 / n as f64, top * j as f64 / n as f64];
                if k[0].hypot(k[1]) < short || (j == 0 && i < 0) {
                    continue;
                }
                let (mut re, mut im) = (0.0, 0.0);
                for (p, w) in points.iter().zip(w) {
                    let (s, c) = (k[0] * (p[0] - mean[0]) + k[1] * (p[1] - mean[1])).sin_cos();
                    re += w * c / total;
                    im += w * s / total;
                }
                let bend = k[0] * k[0] * c[0][0] + 2.0 * k[0] * k[1] * c[0][1] + k[1] * k[1] * c[1][1];
                peaks.push((k, re * re + im * im - (-bend).exp()));
            }
        }
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        // Keep the strongest pole per direction. Harmonics of one grating share a direction.
        let mut poles: Vec<([f64; 2], f64)> = Vec::new();
        for (k, power) in peaks {
            let cos = |p: &([f64; 2], f64)| {
                (p.0[0] * k[0] + p.0[1] * k[1]).abs() / (p.0[0].hypot(p.0[1]) * k[0].hypot(k[1]))
            };
            if poles.len() < 2 && poles.iter().all(|p| cos(p) < 0.82) {
                poles.push((k, power));
            }
        }
        let pupil = match poles.iter().filter(|p| p.1 > STRONG).count() {
            0 => Pupil::OnAxis,
            1 => Pupil::Dipole,
            _ => Pupil::Quadrupole,
        };
        Self { pupil, mean, poles }
    }

    /// Half a pitch along a pole.
    fn half_pitch(k: [f64; 2]) -> [f64; 2] {
        let s = PI / (k[0] * k[0] + k[1] * k[1]);
        [s * k[0], s * k[1]]
    }

    /// Where two gratings put four bright spots around the centre.
    fn spots(&self) -> Vec<[f64; 2]> {
        let [a, b] = [0, 1].map(|i| Self::half_pitch(self.poles[i].0));
        [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
            .map(|(s, t)| [0, 1].map(|i| self.mean[i] + 0.5 * (s * a[i] + t * b[i])))
            .to_vec()
    }
}

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------

/// The frozen proposal. `share` is the part of the spacers within the bright mass.
struct Print {
    collar: Option<Collar>,
    share: f64,
    lobes: Vec<Lobe>,
    tail: Tail,
}

impl Print {
    fn lobe(&self, l: &Lobe, u: [f64; 2]) -> f64 {
        (1.0 - self.share) * l.weight * l.log_pdf(u).exp()
    }

    /// The parts that the fit never changes: the unweighted spacers, and the tail.
    fn fixed(&self, u: [f64; 2]) -> [f64; 2] {
        [self.collar.as_ref().map_or(0.0, |c| c.pdf(u)), self.tail.pdf(u)]
    }

    fn pdf(&self, u: [f64; 2]) -> f64 {
        let [spacer, tail] = self.fixed(u);
        let lobes: f64 = self.lobes.iter().map(|l| self.lobe(l, u)).sum();
        (1.0 - TAIL) * (self.share * spacer + lobes) + TAIL * tail
    }

    /// One expectation–maximization step for the shares and the lobes.
    fn refine(&mut self, points: &[[f64; 2]], w: &[f64], fixed: &[[f64; 2]]) {
        let (mut spacer_mass, mut lobe_mass) = (0.0, 0.0);
        let mut resp = Vec::with_capacity(points.len() * self.lobes.len());
        for ((u, w), [spacer, tail]) in points.iter().zip(w).zip(fixed) {
            let spacer = self.share * spacer;
            let lobes: Vec<f64> = self.lobes.iter().map(|l| self.lobe(l, *u)).collect();
            let bright = spacer + lobes.iter().sum::<f64>();
            let r = w * (1.0 - TAIL) / ((1.0 - TAIL) * bright + TAIL * tail);
            spacer_mass += r * spacer;
            lobe_mass += r * bright - r * spacer;
            resp.extend(lobes.iter().map(|l| r * l));
        }
        refit(&mut self.lobes, points, &resp, 0.05);
        if self.collar.is_some() {
            self.share = (spacer_mass / (spacer_mass + lobe_mass)).clamp(0.02, 0.98);
        }
    }

    fn fit(&self, points: &[[f64; 2]], w: &[f64]) -> f64 {
        points.iter().zip(w).map(|(u, w)| w * self.pdf(*u).ln()).sum()
    }
}

/// Which part of the proposal the last draw came from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Spacer,
    Lobe,
    Tail,
}

pub struct SmoSadp {
    delta: f64,
    reach: f64,
    pilot: Pilot,
    cloud: (Vec<[f64; 2]>, Vec<f64>),
    light: Option<Light>,
    /// Cached candidate curves + precomputed reaches & jet tables (independent of δ / reach).
    candidates: Option<Vec<Candidate>>,
    seed_lobes: Vec<Lobe>,
    tail: Option<Tail>,
    print: Option<Print>,
    /// `Print::fixed` at every point of the cloud.
    fixed: Vec<[f64; 2]>,
    rounds: usize,
    source: Source,
    out: Weighted,
}

impl SmoSadp {
    /// `params[0]`: spacer distance in ridge widths; `params[1]`: collar as a share of the reach.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            delta: slider(params[0], 0.55, 0.0, 1.5),
            reach: slider(params[1], 0.7, 0.25, 0.85),
            pilot: Pilot::new(&o.target),
            cloud: (Vec::new(), Vec::new()),
            light: None,
            candidates: None,
            seed_lobes: Vec::new(),
            tail: None,
            print: None,
            fixed: Vec::new(),
            rounds: 0,
            source: Source::Tail,
            out: Weighted::new(),
        }
    }

    /// Separate modes get steered lobes. Connected mass gets the mandrel that fits it best.
    fn lay(&mut self) {
        let (points, w) = (&self.cloud.0, &self.cloud.1);
        let light = self.light.as_ref().unwrap();
        let tail = *self.tail.get_or_insert_with(|| Tail::fit(&self.pilot));
        let split = light.pupil == Pupil::Quadrupole;
        if self.seed_lobes.is_empty() {
            let seeds = if split { light.spots() } else { Vec::new() };
            self.seed_lobes = spread_lobes(points, w, LOBES, &seeds);
        }
        let lobes = &self.seed_lobes;
        let mut best = Print { collar: None, share: 0.0, lobes: lobes.clone(), tail };
        if !split {
            if self.candidates.is_none() {
                // Quick 64-pt subsample pre-screen before running full certified_reach + full grow().
                let stride = (points.len() / 64).max(1);
                let sub_pts: Vec<[f64; 2]> = points.iter().step_by(stride).copied().collect();
                let sub_w: Vec<f64> = w.iter().step_by(stride).copied().collect();
                let raw_curves = curves(points, w);
                let mut scored: Vec<(f64, Candidate)> = Vec::new();
                for (curve, span) in raw_curves {
                    let reach = match &curve {
                        Curve::Circle { r, .. } => *r,
                        Curve::Graph { p, .. } => certified_reach(p, span),
                    };
                    if reach.is_nan() || reach <= 0.0 {
                        continue;
                    }
                    let step = (span[1] - span[0]) / TABLE as f64;
                    let table: Vec<Jet> = (0..=TABLE).map(|i| curve.jet(span[0] + step * i as f64)).collect();
                    let collar = Collar::from_parts(
                        curve.clone(),
                        span,
                        reach,
                        table.clone(),
                        &sub_pts,
                        &sub_w,
                        self.delta,
                        self.reach,
                    );
                    let cand = Candidate { curve, span, reach, table };
                    if collar.is_some() {
                        let print = Print { share: 0.85, collar, lobes: lobes.clone(), tail };
                        let s = print.fit(&sub_pts, &sub_w);
                        scored.push((s, cand));
                    } else {
                        scored.push((f64::NEG_INFINITY, cand));
                    }
                }
                scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                // Keep top 3 candidates for full-cloud evaluation and future live-slider refits.
                scored.truncate(3);
                self.candidates = Some(scored.into_iter().map(|(_, c)| c).collect());
            }
            let mut score = f64::NEG_INFINITY;
            for cand in self.candidates.as_ref().unwrap() {
                let collar = Collar::from_parts(
                    cand.curve.clone(),
                    cand.span,
                    cand.reach,
                    cand.table.clone(),
                    points,
                    w,
                    self.delta,
                    self.reach,
                );
                let print = Print { share: 0.85, collar, lobes: lobes.clone(), tail };
                let fit = print.fit(points, w);
                if print.collar.is_some() && fit > score {
                    (score, best) = (fit, print);
                }
            }
        }
        if let Some(c) = &mut best.collar {
            c.cache_lines(&self.pilot.frame);
        }
        self.fixed = points.iter().map(|u| best.fixed(*u)).collect();
        self.print = Some(best);
    }

    fn draw(&mut self, o: &Oracle, rng: &mut Rng) {
        let p = self.print.as_ref().unwrap();
        let u = if rng.uniform() < TAIL {
            self.source = Source::Tail;
            p.tail.sample(rng)
        } else if let Some(c) = p.collar.as_ref().filter(|_| rng.uniform() < p.share) {
            self.source = Source::Spacer;
            c.sample(rng)
        } else {
            self.source = Source::Lobe;
            p.lobes[categorical(p.lobes.iter().map(|l| l.weight), rng)].sample(rng)
        };
        self.out.score(o, &self.pilot.frame, u, p.pdf(u).ln());
    }

    fn stage(&self) -> usize {
        if !self.pilot.done() {
            0
        } else if self.light.is_none() {
            1
        } else if self.print.is_none() {
            2
        } else if self.rounds < FIT_ROUNDS {
            3
        } else {
            4
        }
    }

    fn pupil(&self) -> &'static str {
        match self.light.as_ref().map(|l| l.pupil) {
            Some(Pupil::Quadrupole) => "quadrupole",
            Some(Pupil::Dipole) => "dipole",
            _ => "on-axis",
        }
    }
}

impl Sampler for SmoSadp {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                if self.pilot.step(o, rng) {
                    self.cloud = self.pilot.cloud();
                }
            }
            1 => {
                let (points, w) = self.pilot.condense(256, rng);
                self.light = Some(Light::read(&points, &w));
            }
            2 => self.lay(),
            3 => {
                let print = self.print.as_mut().unwrap();
                for _ in 0..4 {
                    print.refine(&self.cloud.0, &self.cloud.1, &self.fixed);
                }
                self.rounds += 1;
            }
            _ => {
                self.draw(o, rng);
                return true;
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage() {
            0 => Phase::new(self.pilot.progress(), Tone::Active),
            1 => Phase::new("Read the pupil", Tone::Secondary),
            2 => Phase::new(format!("Pupil: {}", self.pupil()), Tone::Secondary),
            3 => Phase::new(format!("Fit the pattern {}/{FIT_ROUNDS}", self.rounds), Tone::Secondary),
            _ if self.out.draws.is_empty() => Phase::new("Pattern frozen", Tone::Secondary),
            _ => Phase::new("Draw and weight", Tone::Good),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, self.stage())
    }

    fn narrate(&self) -> Narration {
        let collar = self.print.as_ref().and_then(|p| p.collar.as_ref());
        let said = match self.stage() {
            0 | 1 => Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The pattern is fitted to these readings and frozen before any draw.",
            ),
            2 => Narration::new(
                "Steered the pupil",
                format!("The pilot cloud diffracts like a {} source.", self.pupil()),
                "Strong poles along two directions mean separate modes, and their pitch says how far apart the modes sit. Otherwise one curve can carry the mass.",
            ),
            3 if collar.is_some() => Narration::new(
                "Grew the spacers",
                "Laid a mandrel through the cloud (dashed), grew a spacer on each side, and balanced their share against a few lobes.",
                "Spacers follow every bend of the mandrel at a constant distance, so two thin bands fit a curved ridge that no ellipse can.",
            ),
            3 => Narration::new(
                "Placed the steered lobes",
                "Set lobes at the spots where the two gratings add up, then refitted them to the cloud.",
                "Off-axis light resolves modes that a lens on the axis would blur into one.",
            ),
            _ if self.out.draws.is_empty() => Narration::new(
                "Froze the pattern",
                "Fixed the curve, the spacers, the lobes and their shares.",
                "The proposal now has one normalized density, which exact importance weights need.",
            ),
            _ => {
                let (x, w) = self.out.last().unwrap();
                let from = match self.source {
                    Source::Spacer => "one of the two spacers",
                    Source::Lobe => "a lobe",
                    Source::Tail => "the broad 5% tail",
                };
                Narration::new(
                    "Drew and weighted a point",
                    format!("Drew {} from {from}.", at(x)),
                    "The weight is π(x) / q(x). On the spacers, q includes how much the bend of the curve stretches or squeezes area.",
                )
                .fact("Relative weight (max = 1)", format!("{w:.3}"))
            }
        };
        let said = said.fact("Pupil", if self.light.is_some() { self.pupil() } else { "not read yet" });
        match collar {
            Some(c) => said
                .fact("Spacer distance", format!("{:.2} ridge widths", self.delta))
                .fact("Collar half-width", format!("{:.2} of the view", 0.1 * c.wall)),
            None => said,
        }
    }

    fn draws(&self) -> &Draws {
        &self.out.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot evaluations", self.pilot.points.len().to_string()));
        if self.light.is_some() {
            out.push(Metric::new("Pupil", self.pupil()));
        }
        if let Some(p) = self.print.as_ref().filter(|p| p.collar.is_some()) {
            out.push(Metric::new("Share on spacers", format!("{:.0}%", 100.0 * p.share)));
        }
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        let f = &self.pilot.frame;
        let Some(light) = &self.light else {
            return self.pilot.scene(s);
        };
        if self.out.draws.is_empty() {
            self.pilot.scene(s);
        }
        if light.pupil != Pupil::OnAxis {
            for (k, power) in light.poles.iter().filter(|p| p.1 > STRONG) {
                let h = Light::half_pitch(*k);
                for side in [-1.0, 1.0] {
                    let tip = [0, 1].map(|i| light.mean[i] + side * h[i]);
                    s.arrow(Ink::Focus, f.to_x(light.mean), f.to_x(tip), 1.0 + 2.0 * power, 0.95);
                }
            }
            s.dots(Ink::Focus, &f.to_x(light.mean), 3.0, 1.0);
        }
        let Some(p) = &self.print else { return };
        if let Some(c) = &p.collar {
            if let Some(lines) = &c.lines {
                s.path(Ink::Frame, &lines[0], 1.0, 0.45);
                s.path(Ink::Frame, &lines[1], 1.0, 0.45);
                s.dashed(Ink::Frame, &lines[2], 1.8, 1.0);
                s.path(Ink::Secondary, &lines[3], 2.4, 0.9);
                s.path(Ink::Secondary, &lines[4], 2.4, 0.9);
            } else {
                for r in [-c.wall, c.wall] {
                    s.path(Ink::Frame, &f.flat(&c.parallel(r)), 1.0, 0.45);
                }
                s.dashed(Ink::Frame, &f.flat(&c.parallel(0.0)), 1.8, 1.0);
                for r in [-c.offset, c.offset] {
                    s.path(Ink::Secondary, &f.flat(&c.parallel(r)), 2.4, 0.9);
                }
            }
        }
        for l in p.lobes.iter().filter(|l| l.weight * (1.0 - p.share) > 0.01) {
            let alpha = (0.35 + 1.5 * l.weight * (1.0 - p.share)).min(0.95);
            s.ellipse(Ink::Primary, f.to_x(l.mean), f.factor(l.l), 1.5, alpha, flag::DASHED);
        }
        if let Some((x, _)) = self.out.last() {
            s.marker(Ink::Accept, x, 4.5);
        }
    }

    fn refit_params(&mut self, params: [f64; 2], _o: &Oracle, rng: &mut Rng) -> bool {
        if !self.pilot.done() {
            return false;
        }
        self.delta = slider(params[0], 0.55, 0.0, 1.5);
        self.reach = slider(params[1], 0.7, 0.25, 0.85);
        self.out = Weighted::new();
        self.rounds = 0;
        if self.light.is_none() {
            let (points, w) = self.pilot.condense(256, rng);
            self.light = Some(Light::read(&points, &w));
        }
        self.lay();
        let print = self.print.as_mut().unwrap();
        for _ in 0..FIT_ROUNDS * 4 {
            print.refine(&self.cloud.0, &self.cloud.1, &self.fixed);
        }
        self.rounds = FIT_ROUNDS;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::pilot::{check, dist2};
    use crate::targets::{Target, TargetId, ALL_TARGETS};

    fn ready(id: TargetId, params: [f64; 2]) -> (Oracle, SmoSadp, Rng) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(2);
        let mut s = SmoSadp::new(&o, params);
        while s.stage() < 4 {
            s.step(&o, &mut rng);
        }
        (o, s, rng)
    }

    #[test]
    fn collar_coordinates_invert_and_have_the_stated_jacobian() {
        let mut collars = 0;
        for id in ALL_TARGETS {
            for params in [[0.0, 0.25], [0.55, 0.7], [1.5, 0.85]] {
                let (_, s, mut rng) = ready(id, params);
                let Some(c) = &s.print.as_ref().unwrap().collar else { continue };
                collars += 1;
                for _ in 0..200 {
                    let t = c.span[0] + (c.span[1] - c.span[0]) * rng.uniform();
                    let r = c.wall * 0.999 * (2.0 * rng.uniform() - 1.0);
                    let u = c.place(t, r);
                    let (t2, r2) = c.foot(u).unwrap_or_else(|| panic!("{id:?}: ({t}, {r}) left the collar"));
                    assert!((t - t2).abs() < 1e-7 && (r - r2).abs() < 1e-7, "{id:?}: ({t}, {r}) came back as ({t2}, {r2})");
                    let e = 1e-6;
                    let [a, b] = [e, -e].map(|e| c.place(t + e, r));
                    let [p, q] = [e, -e].map(|e| c.place(t, r + e));
                    let d = [a[0] - b[0], a[1] - b[1], p[0] - q[0], p[1] - q[1]].map(|v| v / (2.0 * e));
                    let det = d[0] * d[3] - d[1] * d[2];
                    let stated = jacobian(&c.curve.jet(t), r);
                    assert!(stated > 0.0 && (det - stated).abs() < 1e-5 * (1.0 + stated), "{id:?}: {det} against {stated}");
                }
            }
        }
        assert!(collars >= 15, "only {collars} collars were tried");
    }

    fn parabola(a: f64) -> Curve {
        Curve::Graph { c: [0.0; 2], turn: [1.0, 0.0], p: vec![0.0, 0.0, a] }
    }

    /// Feet of `u` closer than `wall`, by sign changes on a grid far finer than the table.
    fn feet(curve: &Curve, span: [f64; 2], u: [f64; 2], wall: f64) -> usize {
        let n = 40_000;
        let at = |i: usize| {
            let [g, d, _] = curve.jet(span[0] + (span[1] - span[0]) * i as f64 / n as f64);
            let e = [g[0] - u[0], g[1] - u[1]];
            (e[0] * d[0] + e[1] * d[1], e[0].hypot(e[1]))
        };
        (0..n).filter(|&i| (at(i).0 <= 0.0) != (at(i + 1).0 <= 0.0) && at(i).1 < wall).count()
    }

    #[test]
    fn a_bend_between_table_nodes_cannot_fold_the_collar() {
        // The vertex of `200 t²` has a radius of curvature of 0.0025 and lies between two nodes.
        let (curve, span) = (parabola(200.0), [-0.258, 0.254]);
        assert_eq!(feet(&curve, span, [0.0, 0.0026], 0.00446), 3);
        assert!(certified_reach(&[0.0, 0.0, 200.0], span) <= 0.0025);
        let points: Vec<_> = (0..400).map(|i| curve.jet(-0.2 + 0.001 * i as f64)[0]).collect();
        let w = vec![1.0; points.len()];
        // The table cannot resolve this bend, so the lobes take over.
        assert!(Collar::new(curve, span, &points, &w, 0.55, 0.85).is_none());

        // The same shape at a bend that the table resolves keeps a collar without folds.
        let curve = parabola(10.0);
        let points: Vec<_> = (0..400).map(|i| curve.jet(-0.2 + 0.001 * i as f64)[0]).collect();
        let c = Collar::new(curve.clone(), span, &points, &w, 0.55, 0.85).unwrap();
        assert!(c.wall < 0.05, "wall {}", c.wall);
        for i in 0..=60 {
            let t = span[0] + (span[1] - span[0]) * (i as f64 + 0.5) / 61.0;
            for r in [-0.99, -0.5, 0.5, 0.99].map(|s| s * c.wall) {
                let u = c.place(t, r);
                assert!(jacobian(&curve.jet(t), r) > 0.0);
                assert_eq!(feet(&curve, span, u, c.wall), 1, "({t}, {r})");
                let (t2, r2) = c.foot(u).unwrap();
                assert!((t - t2).abs() < 1e-9 && (r - r2).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn certified_reach_never_exceeds_the_sampled_one() {
        let mut rng = Rng::new(5);
        for _ in 0..200 {
            let p: Vec<f64> = (0..6).map(|k| rng.normal() * 0.6f64.powi(k)).collect();
            let span = [-1.0 - 2.0 * rng.uniform(), 1.0 + 2.0 * rng.uniform()];
            let reach = certified_reach(&p, span);
            let curve = Curve::Graph { c: [0.0; 2], turn: [1.0, 0.0], p: p.clone() };
            let jets: Vec<Jet> = (0..=700).map(|i| curve.jet(span[0] + (span[1] - span[0]) * i as f64 / 700.0)).collect();
            for a in &jets {
                assert!(a[1][1].hypot(1.0).powi(3) / a[2][1].abs() >= reach * (1.0 - 1e-9), "bend of {p:?}");
                let n = normal(a);
                for b in &jets {
                    let d = [b[0][0] - a[0][0], b[0][1] - a[0][1]];
                    let across = (d[0] * n[0] + d[1] * n[1]).abs();
                    assert!(across < 1e-9 || dist2(a[0], b[0]) / (2.0 * across) >= reach * (1.0 - 1e-5), "pass of {p:?}");
                }
            }
        }
    }

    #[test]
    fn density_is_normalized_for_every_slider_setting() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::TwoMoons, TargetId::FourModes] {
            for params in [[0.0, 0.25], [0.55, 0.7], [1.5, 0.85]] {
                let (_, s, _) = ready(id, params);
                let p = s.print.as_ref().unwrap();
                assert!((check::mass(|u| p.pdf(u)) - 1.0).abs() < 4e-3, "{id:?} {params:?}");
            }
        }
    }

    #[test]
    fn pupil_tells_separate_modes_from_curves() {
        assert_eq!(ready(TargetId::FourModes, [f64::NAN; 2]).1.pupil(), "quadrupole");
        for id in [TargetId::Banana, TargetId::Donut, TargetId::Funnel, TargetId::StiffGaussian] {
            assert!(ready(id, [f64::NAN; 2]).1.print.unwrap().collar.is_some(), "{id:?}");
        }
    }

    #[test]
    fn weights_average_to_the_evidence() {
        check::weights_average_to_the_evidence(|o| SmoSadp::new(o, [f64::NAN; 2]), |s| &s.out, 0.04);
    }
}
