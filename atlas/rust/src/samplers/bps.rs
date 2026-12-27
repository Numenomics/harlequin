//! Bouncy particle sampler with self-built thinning bounds, after harlequin project 01
//! (`projects/01_auto_bounding_pdmp`).
//!
//! This is the atlas's own 2D version, not engine code. The particle moves in a straight line
//! and bounces off the gradient at the events of a Poisson process with rate
//! `λ(s) = max(0, −v · ∇log π(x + s v))`. Events are drawn by thinning against a bound that the
//! sampler builds itself: it probes the signed rate and its slope at both ends of a window, fits
//! the cubic Hermite interpolant, and takes the interpolant's peak plus a guard as a constant
//! bound for that window. The project fits a quintic from second-order probes and a linear
//! bound; the principle and the caveat are the same. The bound is a fit, not a proof, so every
//! candidate event checks `λ ≤ bound` and the sheet counts violations.
//!
//! One micro-step runs the particle to its next stop: a candidate event (bounce or thinned), a
//! velocity refresh, the end of the window, or a sampling tick. Draws are the position at
//! regular time intervals.

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{Ink, Scene};

/// Guard added to the interpolant's peak, as a fraction of the peak.
const GUARD: f64 = 0.25;
const MAX_CORNERS: usize = 60;
const MAX_MARKS: usize = 40;

struct Window {
    bound: f64,
    left: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    Start,
    Bounce,
    Thinned,
    Refresh,
    WindowEnd,
    Tick,
}

pub struct Bps {
    refresh: f64,
    tick: f64,
    x: [f64; 2],
    v: [f64; 2],
    to_tick: f64,
    window: Option<Window>,
    draws: Draws,
    last: Stop,
    /// Corners of the recent trajectory, then the current position.
    corners: Vec<f64>,
    bounces: Vec<f64>,
    refreshes: Vec<f64>,
    thinned: Vec<f64>,
    n_bounce: u64,
    n_candidates: u64,
    n_refresh: u64,
    n_violations: u64,
    time: f64,
    /// `(true rate, bound)` at the last candidate event.
    test: (f64, f64),
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn push_capped(v: &mut Vec<f64>, p: [f64; 2], cap: usize) {
    v.extend_from_slice(&p);
    if v.len() > 2 * cap {
        v.drain(..2);
    }
}

impl Bps {
    /// `params[0]`: velocity refresh rate; `params[1]`: time between draws.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let x = o.target.init_point();
        let tick = if params[1].is_finite() {
            params[1].clamp(0.05, 5.0)
        } else {
            0.5
        };
        let draws = Draws::new(DrawKind::Markov);
        Self {
            refresh: if params[0].is_finite() {
                params[0].clamp(0.0, 5.0)
            } else {
                1.0
            },
            tick,
            x,
            v: [rng.normal(), rng.normal()],
            to_tick: tick,
            window: None,
            draws,
            last: Stop::Start,
            corners: x.to_vec(),
            bounces: Vec::new(),
            refreshes: Vec::new(),
            thinned: Vec::new(),
            n_bounce: 0,
            n_candidates: 0,
            n_refresh: 0,
            n_violations: 0,
            time: 0.0,
            test: (0.0, 0.0),
        }
    }

    /// Signed rate `−v · ∇log π` and its slope along the ray at `x` (two gradient evaluations).
    fn probe(&self, o: &Oracle, x: [f64; 2]) -> (f64, f64) {
        let speed = dot(self.v, self.v).sqrt().max(1e-12);
        let d = 1e-4 / speed;
        let r0 = -dot(self.v, o.grad(x));
        let r1 = -dot(self.v, o.grad([x[0] + d * self.v[0], x[1] + d * self.v[1]]));
        (r0, (r1 - r0) / d)
    }

    /// Probe both ends of a window and bound the rate on it.
    fn open_window(&mut self, o: &Oracle) {
        let (r0, s0) = self.probe(o, self.x);
        if !(r0.is_finite() && s0.is_finite()) {
            self.window = Some(Window { bound: 0.0, left: 0.05 });
            return;
        }
        // Long windows where the rate is flat, short ones where it changes fast.
        let h = (0.7 / s0.abs().sqrt().max(1e-6)).clamp(0.03, 1.5);
        let (r1, s1) = self.probe(o, [self.x[0] + h * self.v[0], self.x[1] + h * self.v[1]]);
        let mut peak = r0.max(0.0);
        if r1.is_finite() && s1.is_finite() {
            for k in 1..=16 {
                let t = k as f64 / 16.0;
                let (t2, t3) = (t * t, t * t * t);
                let herm = (2.0 * t3 - 3.0 * t2 + 1.0) * r0
                    + (t3 - 2.0 * t2 + t) * h * s0
                    + (-2.0 * t3 + 3.0 * t2) * r1
                    + (t3 - t2) * h * s1;
                peak = peak.max(herm);
            }
        } else {
            peak = peak.max(r0 + s0.abs() * h);
        }
        self.window = Some(Window {
            bound: peak * (1.0 + GUARD),
            left: h,
        });
    }

    fn advance(&mut self, s: f64) {
        self.x = [self.x[0] + s * self.v[0], self.x[1] + s * self.v[1]];
        self.time += s;
        self.to_tick -= s;
        if let Some(w) = self.window.as_mut() {
            w.left -= s;
        }
    }
}

impl Sampler for Bps {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.window.is_none() {
            self.open_window(o);
        }
        let (bound, left) = self.window.as_ref().map_or((0.0, 0.05), |w| (w.bound, w.left));
        // The clocks are memoryless, so they can be redrawn after every stop.
        let to_event = if bound > 0.0 { rng.exp1() / bound } else { f64::INFINITY };
        let to_refresh = if self.refresh > 0.0 {
            rng.exp1() / self.refresh
        } else {
            f64::INFINITY
        };
        let s = to_event.min(to_refresh).min(left).min(self.to_tick);
        self.advance(s);
        if s == self.to_tick + s && self.to_tick <= 0.0 {
            // Sampling tick: record the position, keep flying.
            self.to_tick = self.tick;
            self.draws.push(self.x, 1.0);
            self.last = Stop::Tick;
            return true;
        }
        if s == to_event {
            let g = o.grad(self.x);
            let rate = (-dot(self.v, g)).max(0.0);
            self.n_candidates += 1;
            self.test = (rate, bound);
            if rate > bound {
                self.n_violations += 1;
            }
            if rng.uniform() * bound < rate {
                // Bounce: reflect the velocity in the gradient.
                let g2 = dot(g, g).max(1e-300);
                let c = 2.0 * dot(self.v, g) / g2;
                self.v = [self.v[0] - c * g[0], self.v[1] - c * g[1]];
                self.n_bounce += 1;
                push_capped(&mut self.corners, self.x, MAX_CORNERS);
                push_capped(&mut self.bounces, self.x, MAX_MARKS);
                self.window = None;
                self.last = Stop::Bounce;
            } else {
                push_capped(&mut self.thinned, self.x, MAX_MARKS);
                self.last = Stop::Thinned;
            }
        } else if s == to_refresh {
            self.v = [rng.normal(), rng.normal()];
            self.n_refresh += 1;
            push_capped(&mut self.corners, self.x, MAX_CORNERS);
            push_capped(&mut self.refreshes, self.x, MAX_MARKS);
            self.window = None;
            self.last = Stop::Refresh;
        } else {
            self.window = None;
            self.last = Stop::WindowEnd;
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.last {
            Stop::Start => Phase::new("Ready", Tone::Idle),
            Stop::Bounce => Phase::new("Bounced off the gradient", Tone::Warning),
            Stop::Thinned => Phase::new("Candidate event thinned away: keeps flying", Tone::Idle),
            Stop::Refresh => Phase::new("Velocity refreshed", Tone::Secondary),
            Stop::WindowEnd => Phase::new("Window ended with no event: probing the next one", Tone::Active),
            Stop::Tick => Phase::new(format!("Position recorded at t = {:.1}", self.time), Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        let speed = dot(self.v, self.v).sqrt();
        let (rate, bound) = self.test;
        let said = match self.last {
            Stop::Start => Narration::new(
                "Ready to fly",
                format!("The particle starts at {} with a random Gaussian velocity.", at(self.x)),
                "It flies in straight lines and turns only at Poisson bounce or refresh events, with no accept-reject proposals.",
            ),
            Stop::Bounce => Narration::new(
                "Bounced off the gradient",
                format!("At {}, the particle was moving into lower density when a bounce fired and reflected its velocity off the gradient.", at(self.x)),
                "The steeper the drop in log-density, the higher the bounce rate. Reflecting off the gradient preserves speed and steers the particle back toward the bulk.",
            )
            .fact("True bounce rate", format!("{rate:.2}"))
            .fact("Upper bound", format!("{bound:.2}")),
            Stop::Thinned => Narration::new(
                "Thinned a candidate event",
                format!("A candidate event fired at {}, but the true rate was below the window bound so the particle kept flying.", at(self.x)),
                "Poisson thinning proposes events from an upper bound and keeps each with probability rate / bound, yielding exact event times.",
            )
            .fact("Keep probability", format!("{:.0}%", 100.0 * rate / bound.max(1e-300))),
            Stop::Refresh => Narration::new(
                "Refreshed velocity",
                "The refresh clock fired and replaced the velocity with a fresh standard normal draw.",
                "Without occasional refreshes, pure reflections can trap the particle in periodic orbits that miss parts of the posterior.",
            ),
            Stop::WindowEnd => Narration::new(
                "Completed bound window",
                "Reached the end of the current thinning window without bouncing.",
                "Each upper bound is fitted only over a short lookahead segment; the next step probes the gradient ahead to fit a new bound.",
            ),
            Stop::Tick => Narration::new(
                "Recorded a draw",
                format!("At simulation time t = {:.1}, recorded the position {}.", self.time, at(self.x)),
                "Samples are taken at fixed time intervals rather than at bounce locations, which are biased toward the tails.",
            ),
        };
        said.fact("Speed", format!("{speed:.2}"))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Bounces", self.n_bounce.to_string()));
        out.push(Metric::new("Refreshes", self.n_refresh.to_string()));
        let eff = if self.n_candidates > 0 {
            format!("{:.0}%", 100.0 * self.n_bounce as f64 / self.n_candidates as f64)
        } else {
            "–".to_string()
        };
        out.push(Metric::new("Candidate events kept", eff));
        out.push(Metric::new("Bound violations", self.n_violations.to_string()));
        if let Some(w) = &self.window {
            out.push(Metric::new("Rate bound in window", format!("{:.2}", w.bound)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let mut path = self.corners.clone();
        path.extend_from_slice(&self.x);
        s.path(Ink::Primary, &path, 1.5, 0.8);
        s.dots(Ink::Ghost, &self.thinned, 2.0, 0.7);
        s.dots(Ink::Secondary, &self.refreshes, 3.0, 0.9);
        s.dots(Ink::Focus, &self.bounces, 3.0, 0.95);
        if let Some(w) = &self.window {
            // The rest of the window the current bound covers.
            let end = [self.x[0] + w.left * self.v[0], self.x[1] + w.left * self.v[1]];
            s.dashed(Ink::Frame, &[self.x[0], self.x[1], end[0], end[1]], 1.2, 0.7);
        }
        let speed = dot(self.v, self.v).sqrt().max(1e-12);
        let span = 0.07 * (path.iter().fold(0.0_f64, |m, v| m.max(v.abs())) + 1.0);
        s.arrow(
            Ink::Focus,
            self.x,
            [
                self.x[0] + span * self.v[0] / speed,
                self.x[1] + span * self.v[1] / speed,
            ],
            1.6,
            0.95,
        );
        s.marker(Ink::Primary, self.x, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn bound_holds_at_candidates_and_bounces_preserve_speed() {
        for id in [TargetId::Banana, TargetId::StiffGaussian, TargetId::Donut] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(8);
            let mut b = Bps::new(&o, [f64::NAN, f64::NAN], &mut rng);
            for _ in 0..40_000 {
                let before = dot(b.v, b.v);
                b.step(&o, &mut rng);
                if b.last == Stop::Bounce {
                    assert!(
                        (dot(b.v, b.v) - before).abs() < 1e-9 * (1.0 + before),
                        "{id:?}: a bounce changed the speed"
                    );
                }
            }
            assert!(b.n_bounce > 100, "{id:?}: {} bounces", b.n_bounce);
            let rate = b.n_violations as f64 / b.n_candidates as f64;
            assert!(
                rate < 0.002,
                "{id:?}: bound violated at {} of {} candidates",
                b.n_violations,
                b.n_candidates
            );
        }
    }
}
