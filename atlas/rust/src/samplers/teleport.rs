//! Involutive mode teleportation, after harlequin project 09 (`projects/09_involutive_teleport`).
//!
//! This is the atlas's own 2D version of the project's kernel, not engine code. Mode centres are
//! found once, before sampling, and never change. Each transition is either a reflection across
//! the perpendicular bisector of a random pair of centres (an involution with unit Jacobian, so
//! the acceptance is the plain density ratio) or a short HMC move. One micro-step is one
//! transition.

use crate::core::{at, chance, modes, signed, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

const LEAPFROGS: usize = 6;
const MAX_MODES: usize = 8;
const RECENT: usize = 30;

enum Last {
    None,
    /// `(from, to, pair, accepted)`
    Jump([f64; 2], [f64; 2], (usize, usize), bool),
    /// `(path, accepted)`
    Hmc(Vec<f64>, bool),
}

pub struct Teleport {
    search: Option<modes::Search>,
    share: f64,
    eps: f64,
    centres: Vec<[f64; 2]>,
    q: [f64; 2],
    lp: f64,
    draws: Draws,
    last: Last,
    recent: Vec<f64>,
    /// The mirror line is drawn across this box.
    domain: [f64; 4],
    jumps: (u64, u64),
    hmc: (u64, u64),
    switches: u64,
    /// `log π` ratio of the last teleport, or `−ΔH` of the last local move.
    log_ratio: f64,
}

impl Teleport {
    /// `params[0]`: share of transitions that are teleports; `params[1]`: HMC step size.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let draws = Draws::new(DrawKind::Markov);
        Self {
            // Capped below 1: the mirror alone only ever revisits images of one point.
            share: if params[0].is_finite() {
                params[0].clamp(0.0, 0.9)
            } else {
                0.3
            },
            eps: if params[1].is_finite() {
                params[1].clamp(0.01, 1.0)
            } else {
                0.15
            },
            search: Some(modes::Search::new(modes::grid_starts(o.target.bounds(), 5), 2.0)),
            centres: vec![],
            q,
            lp: o.lp(q),
            draws,
            last: Last::None,
            recent: q.to_vec(),
            domain: o.target.domain(),
            jumps: (0, 0),
            hmc: (0, 0),
            switches: 0,
            log_ratio: 0.0,
        }
    }

    fn nearest(&self, x: [f64; 2]) -> usize {
        let d = |c: &[f64; 2]| (c[0] - x[0]).powi(2) + (c[1] - x[1]).powi(2);
        (0..self.centres.len())
            .min_by(|&a, &b| d(&self.centres[a]).total_cmp(&d(&self.centres[b])))
            .unwrap_or(0)
    }

    /// Mirror `x` in the perpendicular bisector of centres `i` and `j`. Its own inverse.
    fn reflect(&self, x: [f64; 2], i: usize, j: usize) -> [f64; 2] {
        let (a, b) = (self.centres[i], self.centres[j]);
        let n = [b[0] - a[0], b[1] - a[1]];
        let len2 = (n[0] * n[0] + n[1] * n[1]).max(1e-300);
        let m = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let t = 2.0 * (n[0] * (x[0] - m[0]) + n[1] * (x[1] - m[1])) / len2;
        [x[0] - t * n[0], x[1] - t * n[1]]
    }

    fn teleport(&mut self, o: &Oracle, rng: &mut Rng) {
        let k = self.centres.len();
        let i = (rng.uniform() * k as f64) as usize % k;
        let j = (i + 1 + (rng.uniform() * (k - 1) as f64) as usize % (k - 1)) % k;
        let y = self.reflect(self.q, i, j);
        let ly = o.lp(y);
        self.log_ratio = ly - self.lp;
        let ok = ly.is_finite() && rng.uniform().ln() < self.log_ratio;
        self.jumps.0 += 1;
        self.last = Last::Jump(self.q, y, (i, j), ok);
        if ok {
            self.jumps.1 += 1;
            if self.nearest(y) != self.nearest(self.q) {
                self.switches += 1;
            }
            self.q = y;
            self.lp = ly;
        }
    }

    fn hmc_move(&mut self, o: &Oracle, rng: &mut Rng) {
        let mut p = [rng.normal(), rng.normal()];
        let h0 = -self.lp + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        let mut q = self.q;
        let mut path = q.to_vec();
        let mut g = o.grad(q);
        let mut lp = self.lp;
        let mut fine = g[0].is_finite() && g[1].is_finite();
        for _ in 0..LEAPFROGS {
            if !fine {
                break;
            }
            p = [p[0] + 0.5 * self.eps * g[0], p[1] + 0.5 * self.eps * g[1]];
            q = [q[0] + self.eps * p[0], q[1] + self.eps * p[1]];
            let (l, gn) = o.lp_grad(q);
            lp = l;
            g = gn;
            fine = l.is_finite() && g[0].is_finite() && g[1].is_finite();
            if fine {
                p = [p[0] + 0.5 * self.eps * g[0], p[1] + 0.5 * self.eps * g[1]];
                path.extend_from_slice(&q);
            }
        }
        let h1 = -lp + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        self.log_ratio = if fine { h0 - h1 } else { f64::NEG_INFINITY };
        let ok = fine && rng.uniform().ln() < self.log_ratio;
        self.hmc.0 += 1;
        if ok {
            self.hmc.1 += 1;
            if self.centres.len() > 1 && self.nearest(q) != self.nearest(self.q) {
                self.switches += 1;
            }
            self.q = q;
            self.lp = lp;
        }
        self.last = Last::Hmc(path, ok);
    }
}

impl Sampler for Teleport {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if let Some(search) = &mut self.search {
            let Some(found) = search.step(o) else {
                return false;
            };
            self.search = None;
            let best = found.first().map_or(0.0, |m| m.1);
            self.centres = found
                .iter()
                .filter(|m| best - m.1 < 12.0)
                .take(MAX_MODES)
                .map(|m| m.0)
                .collect();
            return false;
        }
        if self.centres.len() >= 2 && rng.uniform() < self.share {
            self.teleport(o, rng);
        } else {
            self.hmc_move(o, rng);
        }
        self.draws.push(self.q, 1.0);
        self.recent.extend_from_slice(&self.q);
        if self.recent.len() > 2 * RECENT {
            self.recent.drain(..2);
        }
        true
    }

    fn phase(&self) -> Phase {
        if self.search.is_some() {
            return Phase::new("Locating modes", Tone::Secondary);
        }
        match &self.last {
            Last::None if self.centres.len() < 2 => {
                Phase::new("One mode found: nothing to teleport between", Tone::Warning)
            }
            Last::None => Phase::new(
                format!("{} mode centers found and frozen", self.centres.len()),
                Tone::Secondary,
            ),
            Last::Jump(_, _, (i, j), true) => Phase::new(
                format!("Teleported: mirrored between modes {} and {}", i + 1, j + 1),
                Tone::Good,
            ),
            Last::Jump(_, _, (i, j), false) => Phase::new(
                format!(
                    "Teleport rejected: mirror of modes {} and {} lands off the mass",
                    i + 1,
                    j + 1
                ),
                Tone::Bad,
            ),
            Last::Hmc(_, true) => Phase::new("Local HMC move accepted", Tone::Active),
            Last::Hmc(_, false) => Phase::new("Local HMC move rejected", Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        if self.search.as_ref().is_some_and(|s| !s.started()) {
            return Narration::new(
                "Ready to locate modes",
                "The setup steps optimize from a grid of starting points to find the posterior modes.",
                "Mode teleportation fixes these centers before sampling so every reflection between modes is reversible.",
            );
        }
        if self.search.is_some() {
            return Narration::new(
                "Searching for modes",
                "Ran one grid start uphill in density to locate a nearby mode.",
                "All mode centers are discovered and frozen before sampling starts so detailed balance holds.",
            );
        }
        match &self.last {
            Last::None => Narration::new(
                "Froze mode centers",
                format!("Located {} distinct mode centers.", self.centres.len()),
                "Keeping the centers fixed guarantees every mirror reflection across their midplane is its own exact inverse.",
            ),
            Last::Jump(from, to, (i, j), ok) => Narration::new(
                if *ok { "Accepted mode teleport" } else { "Rejected mode teleport" },
                format!(
                    "Reflected {} across the midplane between modes {} and {}, landing at {} with acceptance probability {}.",
                    at(*from), i + 1, j + 1, at(*to), chance(self.log_ratio)
                ),
                if *ok {
                    "Because reflection is involutive and volume-preserving, the density ratio alone gives an exact move across the barrier."
                } else {
                    "The reflected point landed in low density. Isometric reflections accept most readily when modes have similar shapes and orientations."
                },
            )
            .fact("Energy change ΔU", signed(-self.log_ratio)),
            Last::Hmc(path, ok) => Narration::new(
                if *ok { "Accepted local HMC move" } else { "Rejected local HMC move" },
                format!("Simulated a {}-step HMC path with acceptance probability {}.", path.len() / 2 - 1, chance(self.log_ratio)),
                "Local HMC moves explore within a mode while mirror teleports jump between separated modes.",
            )
            .fact("Energy error ΔH", signed(-self.log_ratio)),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let pct = |(n, k): (u64, u64)| {
            if n > 0 {
                format!("{:.0}%", 100.0 * k as f64 / n as f64)
            } else {
                "–".to_string()
            }
        };
        out.push(Metric::new("Mode centers found", self.centres.len().to_string()));
        out.push(Metric::new("Teleports accepted", pct(self.jumps)));
        out.push(Metric::new("HMC moves accepted", pct(self.hmc)));
        out.push(Metric::new("Mode switches", self.switches.to_string()));
    }

    fn scene(&self, s: &mut Scene) {
        if let Some(search) = &self.search {
            return search.scene(s);
        }
        for (k, c) in self.centres.iter().enumerate() {
            s.ring(Ink::Frame, *c, 7.0, 0.8);
            s.label(Ink::Frame, *c, (k + 1).to_string());
        }
        s.with_role(flag::LINK, |s| s.path(Ink::Ghost, &self.recent, 1.0, 0.35));
        match &self.last {
            Last::Jump(from, to, (i, j), ok) => {
                // The mirror line: through the midpoint of the two centres, across their axis.
                let (a, b) = (self.centres[*i], self.centres[*j]);
                let m = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                let n = [b[0] - a[0], b[1] - a[1]];
                let len = (n[0] * n[0] + n[1] * n[1]).sqrt().max(1e-12);
                let span = (self.domain[1] - self.domain[0]).hypot(self.domain[3] - self.domain[2]);
                let d = [-n[1] / len * span, n[0] / len * span];
                s.dashed(
                    Ink::Frame,
                    &[m[0] - d[0], m[1] - d[1], m[0] + d[0], m[1] + d[1]],
                    1.2,
                    0.7,
                );
                s.with_role(flag::LINK, |s| s.dashed(Ink::Focus, &[a[0], a[1], b[0], b[1]], 1.0, 0.6));
                s.with_role(flag::LINK, |s| {
                    s.arrow(if *ok { Ink::Accept } else { Ink::Reject }, *from, *to, 1.8, 0.95);
                });
                if !ok {
                    s.ring(Ink::Reject, *to, 5.0, 0.9);
                }
            }
            Last::Hmc(path, ok) => {
                if *ok {
                    s.path(Ink::Primary, path, 1.8, 0.9);
                } else {
                    s.dashed(Ink::Reject, path, 1.4, 0.8);
                }
            }
            Last::None => {}
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn reflection_is_an_involution_that_swaps_the_centres() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut t = Teleport::new(&o, [f64::NAN, f64::NAN]);
        while t.search.is_some() {
            t.step(&o, &mut Rng::new(1));
        }
        assert_eq!(t.centres.len(), 4, "four modes: found {}", t.centres.len());
        let x = [0.7, -1.3];
        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    continue;
                }
                let back = t.reflect(t.reflect(x, i, j), i, j);
                assert!((back[0] - x[0]).abs() < 1e-12 && (back[1] - x[1]).abs() < 1e-12);
                let c = t.reflect(t.centres[i], i, j);
                assert!((c[0] - t.centres[j][0]).abs() < 1e-9 && (c[1] - t.centres[j][1]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn visits_every_mode() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(3);
        let mut t = Teleport::new(&o, [f64::NAN, f64::NAN]);
        let mut seen = [0u32; 4];
        for _ in 0..4000 {
            t.step(&o, &mut rng);
            seen[t.nearest(t.q)] += 1;
        }
        // The mode weights run from 0.20 to 0.30, so 800 to 1,200 of 4,000 states.
        assert!(seen.iter().all(|&n| n > 500 && n < 1600), "{seen:?}");
    }
}
