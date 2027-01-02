//! Kelvin–Möbius kaleidoscope, after harlequin project 167 (`projects/167_kelvin_mobius_kaleidoscope`),
//! also subsuming flat-mirror mode teleportation (`projects/09_involutive_teleport`).
//!
//! A circular mirror with centre `c` and radius `R` performs spherical inversion:
//! `x′ = c + R² (x − c) / ‖x − c‖²`. The map is its own inverse. It scales every direction by
//! `(R / ‖x − c‖)²`, so in two dimensions its Jacobian is `(R / ‖x − c‖)⁴` and
//! `α = min(1, π(x′) / π(x) · (R / ‖x − c‖)⁴)`.
//!
//! In the large-radius limit (`R → ∞`, `‖x − c‖ ≈ R`), the circle flattens into the perpendicular
//! bisector between two modes, the magnification approaches `1×`, and spherical inversion reduces
//! directly to volume-preserving flat-mirror mode teleportation (`α = min(1, π(x′) / π(x))`). At
//! finite radius `R`, the curvature rescales volume so one jump can connect a narrow neck to a
//! wide mouth as well as hop between separated modes.
//!
//! The mirrors come from an audition before sampling. Candidate mirrors, each swapping two pilot
//! points at a range of radii (from tight inversions to near-flat reflections), are scored by how
//! far they carry pilot points and how often such a move would be accepted. The best few are
//! frozen. Plain random-walk moves fill in between the reflections.

use crate::core::{at, chance, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{dist2, itinerary, slider, Frame, Pilot};
use crate::scene::{flag, Ink, Scene};
use std::f64::consts::TAU;

const CANDIDATES: usize = 48;
const JURY: usize = 24;
const MIRRORS: usize = 5;
const RECENT: usize = 24;
const STAGES: [&str; 3] = ["Pilot", "Audition mirrors", "Sample"];

#[derive(Clone, Copy, Debug)]
struct Mirror {
    c: [f64; 2],
    r: f64,
}

impl Mirror {
    /// The mirror that swaps `a` and `b` and magnifies by `(γ + 1) / γ` at `a`.
    fn swapping(a: [f64; 2], b: [f64; 2], gamma: f64) -> Self {
        let c = [0, 1].map(|i| a[i] - gamma * (b[i] - a[i]));
        Self { c, r: (dist2(a, b) * gamma * (gamma + 1.0)).sqrt() }
    }

    /// The image and the log-Jacobian. `None` at the centre, which has no image, and so far out
    /// that the image is the centre. Both limits map to each other, so the rule is symmetric.
    fn reflect(&self, u: [f64; 2]) -> Option<([f64; 2], f64)> {
        let ratio = dist2(u, self.c) / (self.r * self.r);
        // The image has the reciprocal ratio, so an open interval with reciprocal ends treats both alike.
        if !(ratio > 1e-9 && ratio < 1e9) {
            return None;
        }
        Some(([0, 1].map(|i| self.c[i] + (u[i] - self.c[i]) / ratio), -2.0 * ratio.ln()))
    }

    fn outline(&self, f: &Frame) -> Vec<f64> {
        let point = |i: usize| {
            let (s, c) = (TAU * i as f64 / 120.0).sin_cos();
            f.to_x([self.c[0] + self.r * c, self.c[1] + self.r * s])
        };
        (0..120).flat_map(point).collect()
    }
}

enum Last {
    None,
    /// `(mirror, from, to, accepted, log ratio, log Jacobian)`
    Reflection(usize, [f64; 2], [f64; 2], bool, f64, f64),
    /// Reflection rejected symmetrically because `‖u − c‖² / R²` fell outside `(1e-9, 1e9)`.
    ReflectionBlocked(usize, [f64; 2]),
    Walk([f64; 2], [f64; 2], bool, f64),
}

pub struct KelvinMobius {
    share: f64,
    eps: f64,
    pilot: Pilot,
    /// Pilot points that judge the mirrors, with their log-densities.
    jury: Vec<([f64; 2], f64)>,
    pairs: Vec<[f64; 2]>,
    /// Each candidate with its expected squared jump from every jury point.
    auditions: Vec<(Mirror, Vec<f64>)>,
    mirrors: Vec<Mirror>,
    /// Cached world-coordinate outlines for the frozen mirrors (zero trig at 65Hz).
    mirror_outlines: Vec<Vec<f64>>,
    q: [f64; 2],
    lp: f64,
    last: Last,
    recent: Vec<f64>,
    reflections: (u64, u64),
    walks: (u64, u64),
    draws: Draws,
}

impl KelvinMobius {
    /// `params[0]`: share of reflections; `params[1]`: random-walk step in tenths of the view.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let pilot = Pilot::new(&o.target);
        let x = o.target.init_point();
        Self {
            share: slider(params[0], 0.5, 0.05, 0.8),
            eps: slider(params[1], 0.9, 0.1, 1.5),
            q: pilot.frame.to_u(x),
            lp: o.lp(x),
            pilot,
            jury: Vec::new(),
            pairs: Vec::new(),
            auditions: Vec::new(),
            mirrors: Vec::new(),
            mirror_outlines: Vec::new(),
            last: Last::None,
            recent: x.to_vec(),
            reflections: (0, 0),
            walks: (0, 0),
            draws: Draws::new(DrawKind::Markov),
        }
    }

    fn audition(&mut self, o: &Oracle, rng: &mut Rng) {
        let pick = |rng: &mut Rng, p: &[[f64; 2]]| p[(rng.uniform() * p.len() as f64) as usize % p.len()];
        let (a, mut b) = (pick(rng, &self.pairs), pick(rng, &self.pairs));
        // Two copies of one point have no mirror between them.
        for _ in 0..50 {
            if dist2(a, b) > 0.25 {
                break;
            }
            b = pick(rng, &self.pairs);
        }
        if dist2(a, b) < 1e-6 {
            b = [a[0] + 1.0, a[1]];
        }
        let mirror = Mirror::swapping(a, b, 0.12 * 100f64.powf(rng.uniform()));
        let scores = self
            .jury
            .iter()
            .map(|(u, lp)| {
                mirror.reflect(*u).map_or(0.0, |(v, log_jac)| {
                    let log_ratio = o.lp(self.pilot.frame.to_x(v)) - lp + log_jac;
                    log_ratio.min(0.0).exp() * dist2(*u, v)
                })
            })
            .collect();
        self.auditions.push((mirror, scores));
        if self.auditions.len() == CANDIDATES {
            self.choose();
        }
    }

    /// Greedy choice. The square root rewards a mirror for serving points the others serve badly.
    fn choose(&mut self) {
        let mut served = vec![0.0; self.jury.len()];
        let mut left = self.auditions.clone();
        while self.mirrors.len() < MIRRORS && !left.is_empty() {
            let gain = |s: &[f64]| served.iter().zip(s).map(|(a, b): (&f64, &f64)| (a + b).sqrt()).sum::<f64>();
            let best = (0..left.len()).max_by(|&a, &b| gain(&left[a].1).total_cmp(&gain(&left[b].1))).unwrap();
            let (m, s) = left.swap_remove(best);
            served.iter_mut().zip(s).for_each(|(a, b)| *a += b);
            self.mirrors.push(m);
        }
        let f = &self.pilot.frame;
        self.mirror_outlines = self.mirrors.iter().map(|m| m.outline(f)).collect();
    }

    fn reflect(&mut self, o: &Oracle, rng: &mut Rng) {
        let m = (rng.uniform() * self.mirrors.len() as f64) as usize % self.mirrors.len();
        self.reflections.0 += 1;
        let Some((v, log_jac)) = self.mirrors[m].reflect(self.q) else {
            self.last = Last::ReflectionBlocked(m, self.q);
            return;
        };
        let lp = o.lp(self.pilot.frame.to_x(v));
        let log_ratio = lp - self.lp + log_jac;
        let ok = lp.is_finite() && rng.uniform().ln() < log_ratio;
        self.last = Last::Reflection(m, self.q, v, ok, log_ratio, log_jac);
        if ok {
            self.reflections.1 += 1;
            (self.q, self.lp) = (v, lp);
        }
    }

    fn walk(&mut self, o: &Oracle, rng: &mut Rng) {
        let v = [self.q[0] + self.eps * rng.normal(), self.q[1] + self.eps * rng.normal()];
        let lp = o.lp(self.pilot.frame.to_x(v));
        let ok = lp.is_finite() && rng.uniform().ln() < lp - self.lp;
        self.walks.0 += 1;
        self.last = Last::Walk(self.q, v, ok, lp - self.lp);
        if ok {
            self.walks.1 += 1;
            (self.q, self.lp) = (v, lp);
        }
    }

    fn stage(&self) -> usize {
        if !self.pilot.done() { 0 } else if self.mirrors.is_empty() { 1 } else { 2 }
    }
}

impl Sampler for KelvinMobius {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                if self.pilot.step(o, rng) {
                    let p = &self.pilot;
                    let jury = p.resample(JURY, 0.0, rng);
                    self.jury = jury.into_iter().map(|i| (p.points[i], p.lp[i])).collect();
                    self.pairs = p.resample(128, 60.0, rng).into_iter().map(|i| p.points[i]).collect();
                }
                return false;
            }
            1 => {
                self.audition(o, rng);
                return false;
            }
            _ if rng.uniform() < self.share => self.reflect(o, rng),
            _ => self.walk(o, rng),
        }
        let x = self.pilot.frame.to_x(self.q);
        self.draws.push(x, 1.0);
        self.recent.extend(x);
        if self.recent.len() > 2 * RECENT {
            self.recent.drain(..2);
        }
        true
    }

    fn phase(&self) -> Phase {
        match (self.stage(), &self.last) {
            (0, _) => Phase::new(self.pilot.progress(), Tone::Active),
            (1, _) => Phase::new(format!("Audition mirror {}/{CANDIDATES}", self.auditions.len()), Tone::Secondary),
            (_, Last::None) => Phase::new("Mirrors frozen", Tone::Secondary),
            (_, Last::Reflection(_, _, _, true, ..)) => Phase::new("Reflection accepted", Tone::Good),
            (_, Last::Reflection(..)) => Phase::new("Reflection rejected", Tone::Bad),
            (_, Last::ReflectionBlocked(..)) => Phase::new("Reflection rejected (outside mirror domain)", Tone::Bad),
            (_, Last::Walk(_, _, true, _)) => Phase::new("Local step accepted", Tone::Active),
            (_, Last::Walk(..)) => Phase::new("Local step rejected", Tone::Bad),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, self.stage())
    }

    fn narrate(&self) -> Narration {
        let f = &self.pilot.frame;
        match (self.stage(), &self.last) {
            (0, _) => Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The pilot points decide which mirrors are worth keeping. Nothing about the mirrors changes once sampling starts.",
            )
            .fact("Pilot evaluations", self.pilot.points.len().to_string()),
            (1, _) => Narration::new(
                "Auditioned a mirror",
                format!("Tested {} of {CANDIDATES} circular mirrors on {JURY} pilot points.", self.auditions.len()),
                "Large-radius mirrors act like flat bisectors for mode teleportation; tighter mirrors rescale volume to link narrow necks with wide mouths.",
            )
            .fact("Mirrors to keep", MIRRORS.to_string()),
            (_, Last::None) => Narration::new(
                "Froze the mirrors",
                format!("Kept the {} mirrors that together serve the pilot points best.", self.mirrors.len()),
                "Every frozen circular inversion is its own exact inverse, so forward and return reflections are proposed symmetrically.",
            )
            .fact("Mirrors", self.mirrors.len().to_string()),
            (_, Last::Reflection(m, a, b, ok, log_ratio, log_jac)) => {
                let mag = (0.5 * log_jac).exp();
                let flat_like = (0.85..=1.18).contains(&mag);
                Narration::new(
                    if *ok { "Accepted a mirror reflection" } else { "Rejected a mirror reflection" },
                    format!(
                        "Mirror {} inverted {} to {} along its center ray (acceptance {}).",
                        m + 1,
                        at(f.to_x(*a)),
                        at(f.to_x(*b)),
                        chance(*log_ratio)
                    ),
                    if flat_like {
                        "Near unit magnification (R ≫ jump), this circle acts like a flat midplane mirror, teleporting across separated modes with nearly constant volume."
                    } else {
                        "Both points lie on one ray from the mirror center with distances multiplying to R². The conformal scale change (R / ‖x − c‖)⁴ links narrow necks to wide mouths."
                    },
                )
                .fact("Local magnification", format!("{mag:.2}×"))
                .fact("Mirror radius R", format!("{:.2}", self.mirrors[*m].r))
            }
            (_, Last::ReflectionBlocked(m, a)) => Narration::new(
                "Rejected reflection outside mirror domain",
                format!(
                    "Mirror {} could not invert {} because its squared distance ratio to the center fell outside the symmetric cutoff (1e−9, 1e9).",
                    m + 1,
                    at(f.to_x(*a))
                ),
                "Points arbitrarily close to a mirror center map to infinity and points at infinity map to the center; rejecting both reciprocal limits symmetrically preserves reversibility.",
            )
            .fact("Mirror radius R", format!("{:.2}", self.mirrors[*m].r)),
            (_, Last::Walk(a, b, ok, log_ratio)) => Narration::new(
                if *ok { "Accepted a local step" } else { "Rejected a local step" },
                format!("Proposed a random step from {} to {} with acceptance probability {}.", at(f.to_x(*a)), at(f.to_x(*b)), chance(*log_ratio)),
                "Mirrors alone only revisit images of one point. Random steps in between let the chain reach everywhere.",
            )
            .fact("Share of reflections", format!("{:.0}%", 100.0 * self.share)),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let pct = |(n, k): (u64, u64)| if n > 0 { format!("{:.0}%", 100.0 * k as f64 / n as f64) } else { "–".into() };
        out.push(Metric::new("Mirrors", self.mirrors.len().to_string()));
        out.push(Metric::new("Reflections accepted", pct(self.reflections)));
        out.push(Metric::new("Local steps accepted", pct(self.walks)));
    }

    fn scene(&self, s: &mut Scene) {
        let f = &self.pilot.frame;
        let circle = |s: &mut Scene, ink, m: &Mirror, width, alpha| {
            s.path_flags(ink, &m.outline(f), width, alpha, flag::CLOSED);
            s.dots(ink, &f.to_x(m.c), 2.4, alpha);
        };
        match self.stage() {
            0 => return self.pilot.scene(s),
            1 => {
                s.dots(Ink::Secondary, &f.flat(self.jury.iter().map(|j| &j.0)), 2.6, 0.7);
                for (m, _) in self.auditions.iter().rev().skip(1).take(5) {
                    circle(s, Ink::Frame, m, 1.0, 0.35);
                }
                if let Some((m, _)) = self.auditions.last() {
                    circle(s, Ink::Focus, m, 2.0, 0.9);
                }
                return;
            }
            _ => {}
        }
        for (m, outline) in self.mirrors.iter().zip(&self.mirror_outlines) {
            s.path_flags(Ink::Frame, outline, 1.2, 0.6, flag::CLOSED);
            s.dots(Ink::Frame, &f.to_x(m.c), 2.4, 0.6);
        }
        s.with_role(flag::LINK, |s| s.path(Ink::Ghost, &self.recent, 1.0, 0.35));
        match self.last {
            Last::Reflection(m, a, b, ok, ..) => {
                let mirror = &self.mirrors[m];
                s.path_flags(Ink::Focus, &self.mirror_outlines[m], 2.4, 0.95, flag::CLOSED);
                s.dots(Ink::Focus, &f.to_x(mirror.c), 2.4, 0.95);
                // The ray from the centre through both points. The jump itself is the thick part.
                let far = if dist2(a, mirror.c) > dist2(b, mirror.c) { a } else { b };
                let ray = f.flat(&[mirror.c, far]);
                s.with_role(flag::LINK, |s| {
                    s.dashed(Ink::Focus, &ray, 1.1, 0.8);
                    let ink = if ok { Ink::Accept } else { Ink::Reject };
                    s.arrow(ink, f.to_x(a), f.to_x(b), 2.2, 0.95);
                });
                if !ok {
                    s.ring(Ink::Reject, f.to_x(b), 5.0, 0.9);
                }
            }
            Last::ReflectionBlocked(m, a) => {
                let mirror = &self.mirrors[m];
                s.path_flags(Ink::Focus, &self.mirror_outlines[m], 2.4, 0.95, flag::CLOSED);
                s.dots(Ink::Focus, &f.to_x(mirror.c), 2.4, 0.95);
                s.ring(Ink::Reject, f.to_x(a), 6.0, 0.9);
            }
            Last::Walk(a, b, true, _) => s.path(Ink::Primary, &f.flat(&[a, b]), 1.8, 0.9),
            Last::Walk(a, b, ..) => s.dashed(Ink::Reject, &f.flat(&[a, b]), 1.4, 0.8),
            Last::None => {}
        }
        s.marker(Ink::Primary, f.to_x(self.q), 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::pilot::moments;
    use crate::targets::{Target, TargetId};

    fn run(id: TargetId, params: [f64; 2], n: usize) -> KelvinMobius {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(3);
        let mut s = KelvinMobius::new(&o, params);
        while s.draws.len() < n {
            s.step(&o, &mut rng);
        }
        s
    }

    #[test]
    fn mirrors_are_involutions_with_the_stated_jacobian() {
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let [a, b, u] = [0; 3].map(|_| [3.0 * rng.normal(), 3.0 * rng.normal()]);
            let gamma = 0.12 * 100f64.powf(rng.uniform());
            let m = Mirror::swapping(a, b, gamma);
            let (image, log_jac) = m.reflect(a).unwrap();
            assert!(dist2(image, b).sqrt() < 1e-9);
            assert!((log_jac - 2.0 * ((gamma + 1.0) / gamma).ln()).abs() < 1e-9);
            let (v, log_jac) = m.reflect(u).unwrap();
            let (back, inverse) = m.reflect(v).unwrap();
            assert!(dist2(back, u).sqrt() < 1e-8 && (log_jac + inverse).abs() < 1e-8);
            // (R / ‖u − c‖)⁴, and the same by finite differences of the map.
            let distance = dist2(u, m.c).sqrt();
            assert!((log_jac - 4.0 * (m.r / distance).ln()).abs() < 1e-9);
            let e = 1e-5 * distance;
            let column = |d: [f64; 2]| {
                let (p, _) = m.reflect([u[0] + d[0], u[1] + d[1]]).unwrap();
                let (q, _) = m.reflect([u[0] - d[0], u[1] - d[1]]).unwrap();
                [(p[0] - q[0]) / (2.0 * e), (p[1] - q[1]) / (2.0 * e)]
            };
            let (x, y) = (column([e, 0.0]), column([0.0, e]));
            assert!(((x[0] * y[1] - x[1] * y[0]).abs().ln() - log_jac).abs() < 1e-6);
        }
    }

    #[test]
    fn visits_the_four_modes_by_weight() {
        let s = run(TargetId::FourModes, [f64::NAN; 2], 120_000);
        let mut share = [0.0; 4];
        for d in s.draws.xyw.chunks_exact(3) {
            share[usize::from(d[0] > 0.0) + 2 * usize::from(d[1] > 0.0)] += 1.0 / 120_000.0;
        }
        for (got, want) in share.into_iter().zip([0.30_f64, 0.25, 0.20, 0.25]) {
            assert!((got - want).abs() < 0.04, "{share:?}");
        }
    }

    #[test]
    fn long_run_has_the_moments_of_the_funnel() {
        let s = run(TargetId::Funnel, [0.4, f64::NAN], 200_000);
        let points: Vec<_> = s.draws.xyw.chunks_exact(3).map(|d| [d[0], d[1]]).collect();
        let (m, c) = moments(&points, &vec![1.0; points.len()]);
        assert!(m[1].abs() < 0.1 && (c[1][1].sqrt() - 1.35).abs() < 0.1, "{m:?} {c:?}");
    }

    #[test]
    fn blocked_reflection_narrates_domain_cutoff_not_flat_mirror() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(7);
        let mut s = KelvinMobius::new(&o, [0.8, f64::NAN]);
        while s.stage() < 2 {
            s.step(&o, &mut rng);
        }
        // Place state exactly on mirror 0's center so Mirror::reflect returns None.
        let c = s.mirrors[0].c;
        s.q = c;
        s.last = Last::ReflectionBlocked(0, c);
        assert!(s.mirrors[0].reflect(c).is_none());
        let n = s.narrate();
        assert!(n.title.contains("outside mirror domain"), "title: {}", n.title);
        assert!(!n.why.contains("flat midplane"), "must not misreport blocked reflection as flat mirror: {}", n.why);
        assert!(!n.facts.iter().any(|m| m.label == "Local magnification"));
    }
}
