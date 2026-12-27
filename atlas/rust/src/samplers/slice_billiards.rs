//! Slice billiards: uniform sampling under the density by reflecting inside a level set, after
//! harlequin project 21 (`projects/21_manifold_billiards`, elastic reflection at a hard wall).
//! The 2D atlas version has no manifold constraint. The wall is the edge of a slice, as in
//! reflective slice sampling (Neal 2003) and Galilean Monte Carlo (Skilling 2012).
//!
//! Each transition draws a level `log u = log π(q) − Exp(1)` and a fresh velocity, then takes L
//! steps inside the slice `{log π > log u}`:
//!
//! - fly to `q + v` if that is inside;
//! - else reflect `v` in the gradient at the outside point `w = q + v` and go to `w + v′` if
//!   that is inside;
//! - else stay at `q` and reverse `v`.
//!
//! The step map is a bijection that keeps volume, and reversing the velocity undoes it. The
//! chain therefore leaves the uniform law on the slice unchanged and needs no accept test.
//! Velocities are scaled per axis, and the reflection uses the matching metric.

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Did {
    Nothing,
    Level,
    Flew,
    /// Reflected at this point outside the slice.
    Bounced([f64; 2]),
    Reversed([f64; 2]),
}

pub struct SliceBilliards {
    /// Velocity scale per axis.
    scale: [f64; 2],
    steps: usize,
    q: [f64; 2],
    lp: f64,
    v: [f64; 2],
    level: f64,
    left: usize,
    did: Did,
    path: Vec<f64>,
    walls: Vec<f64>,
    tally: [u64; 3],
    draws: Draws,
}

impl SliceBilliards {
    /// `params[0]`: step length as a share of a tenth of the view; `params[1]`: steps per draw.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let b = o.target.bounds();
        let step = if params[0].is_finite() { params[0].clamp(0.05, 3.0) } else { 0.5 };
        let q = o.target.init_point();
        Self {
            scale: [0.1 * step * (b[1] - b[0]), 0.1 * step * (b[3] - b[2])],
            steps: if params[1].is_finite() {
                params[1].round().clamp(1.0, 60.0) as usize
            } else {
                12
            },
            q,
            lp: o.lp(q),
            v: [0.0; 2],
            level: f64::NEG_INFINITY,
            left: 0,
            did: Did::Nothing,
            path: q.to_vec(),
            walls: Vec::new(),
            tally: [0; 3],
            draws: Draws::new(DrawKind::Markov),
        }
    }

    /// Mirror `v` in the tangent of the level set at the outside point, in the axis metric.
    fn reflect(&self, g: [f64; 2]) -> Option<[f64; 2]> {
        let mg = [self.scale[0].powi(2) * g[0], self.scale[1].powi(2) * g[1]];
        let gg = g[0] * mg[0] + g[1] * mg[1];
        let c = 2.0 * (self.v[0] * g[0] + self.v[1] * g[1]) / gg;
        let v = [self.v[0] - c * mg[0], self.v[1] - c * mg[1]];
        (gg > 0.0 && v[0].is_finite() && v[1].is_finite()).then_some(v)
    }

    fn fly(&mut self, o: &Oracle) {
        let w = [self.q[0] + self.v[0], self.q[1] + self.v[1]];
        let lw = o.lp(w);
        if lw > self.level {
            self.q = w;
            self.lp = lw;
            self.path.extend_from_slice(&w);
            self.tally[0] += 1;
            self.did = Did::Flew;
            return;
        }
        self.walls.extend_from_slice(&w);
        if let Some(v) = self.reflect(o.grad(w)) {
            let y = [w[0] + v[0], w[1] + v[1]];
            let ly = o.lp(y);
            if ly > self.level {
                self.q = y;
                self.lp = ly;
                self.v = v;
                self.path.extend_from_slice(&[w[0], w[1], y[0], y[1]]);
                self.tally[1] += 1;
                self.did = Did::Bounced(w);
                return;
            }
        }
        self.v = [-self.v[0], -self.v[1]];
        self.tally[2] += 1;
        self.did = Did::Reversed(w);
    }
}

impl Sampler for SliceBilliards {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.left == 0 {
            self.level = self.lp - rng.exp1();
            self.v = [self.scale[0] * rng.normal(), self.scale[1] * rng.normal()];
            self.left = self.steps;
            self.path = self.q.to_vec();
            self.walls.clear();
            self.did = Did::Level;
            return false;
        }
        self.fly(o);
        self.left -= 1;
        if self.left > 0 {
            return false;
        }
        self.draws.push(self.q, 1.0);
        true
    }

    fn phase(&self) -> Phase {
        let k = self.steps - self.left;
        match self.did {
            Did::Nothing => Phase::new("Ready", Tone::Idle),
            Did::Level => Phase::new("New slice threshold", Tone::Secondary),
            Did::Flew => Phase::new(format!("Flight {k}/{}", self.steps), Tone::Active),
            Did::Bounced(_) => Phase::new(format!("Bounce {k}/{}", self.steps), Tone::Warning),
            Did::Reversed(_) => Phase::new(format!("Reversed {k}/{}", self.steps), Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        let room = self.lp - self.level;
        let said = match self.did {
            Did::Nothing => Narration::new(
                "Ready to draw a slice",
                format!("The particle starts at {}.", at(self.q)),
                "The next step draws a random log-density threshold below the current point, defining the slice region where the particle can bounce.",
            ),
            Did::Level => Narration::new(
                "Drew a slice threshold",
                format!("Set the slice boundary {room:.2} nats below the current log-density (an Exp(1) drop), traced by the outline."),
                "Averaged over random thresholds, sampling uniformly inside each slice reproduces the exact posterior.",
            ),
            Did::Flew => Narration::new(
                "Glided inside the slice",
                format!("Stepped straight to {}, which stays inside the slice boundary.", at(self.q)),
                "Inside the slice the target is uniform, so valid moves require no accept-reject check.",
            ),
            Did::Bounced(w) => Narration::new(
                "Bounced off the slice boundary",
                format!("Hit the boundary at {}, reflected off the local gradient, and landed back inside at {}.", at(w), at(self.q)),
                "Because the reflection uses the gradient at the impact point, reversing the velocity retraces the path exactly and preserves uniformity.",
            ),
            Did::Reversed(w) => Narration::new(
                "Reversed at a corner",
                format!("Hit the boundary at {} and the reflected step also landed outside, so the particle stayed put and reversed velocity.", at(w)),
                "Reversing preserves exact reversibility when a reflection fails. Shorter steps reduce reversals in narrow valleys.",
            ),
        };
        if self.did == Did::Nothing {
            return said;
        }
        said.fact("Margin above slice", format!("{room:.2} nats"))
            .fact("Flights remaining", self.left.to_string())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let n = self.tally.iter().sum::<u64>().max(1) as f64;
        for (label, k) in [("Straight flights", 0), ("Bounces", 1), ("Reversals", 2)] {
            out.push(Metric::new(label, format!("{:.0}%", 100.0 * self.tally[k] as f64 / n)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.did != Did::Nothing {
            s.level(Ink::Focus, self.level, 2.2, 0.95, 0);
        }
        s.path(Ink::Primary, &self.path, 1.8, 0.9);
        s.dots(Ink::Reject, &self.walls, 2.6, 0.9);
        match self.did {
            Did::Bounced(w) => s.ring(Ink::Focus, w, 6.0, 1.0),
            Did::Reversed(w) => {
                s.with_role(flag::LINK, |s| s.dashed(Ink::Reject, &[self.q[0], self.q[1], w[0], w[1]], 1.4, 0.9));
                s.ring(Ink::Reject, w, 6.0, 1.0);
            }
            _ => {}
        }
        if self.left > 0 {
            let to = [self.q[0] + self.v[0], self.q[1] + self.v[1]];
            s.arrow(Ink::Focus, self.q, to, 1.6, 0.9);
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn reversing_the_velocity_retraces_every_step() {
        for id in [TargetId::Banana, TargetId::Funnel, TargetId::Donut, TargetId::StiffGaussian] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(3);
            let mut s = SliceBilliards::new(&o, [f64::NAN; 2]);
            for _ in 0..4000 {
                s.step(&o, &mut rng);
                if s.left == 0 {
                    continue;
                }
                assert!(s.lp > s.level);
                let (q, v) = (s.q, s.v);
                s.fly(&o);
                s.v = s.v.map(|c| -c);
                s.fly(&o);
                let back = s.v.map(|c| -c);
                for i in 0..2 {
                    assert!((s.q[i] - q[i]).abs() < 1e-9 && (back[i] - v[i]).abs() < 1e-9, "{id:?}");
                }
                (s.q, s.v, s.lp) = (q, v, o.lp(q));
            }
        }
    }
}
