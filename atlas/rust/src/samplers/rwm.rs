//! Random-walk Metropolis with a Gaussian proposal. One micro-step proposes; the next decides.

use crate::core::{DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

pub struct Rwm {
    scale: f64,
    q: [f64; 2],
    lp: f64,
    draws: Draws,
    proposal: Option<[f64; 2]>,
    last: Option<([f64; 2], bool)>,
    accepted: u64,
    proposed: u64,
    recent: Vec<f64>,
}

impl Rwm {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let draws = Draws::new(DrawKind::Markov);
        Self {
            scale: if params[0].is_finite() {
                params[0].clamp(0.02, 5.0)
            } else {
                0.6
            },
            q,
            lp: o.lp(q),
            draws,
            proposal: None,
            last: None,
            accepted: 0,
            proposed: 0,
            recent: q.to_vec(),
        }
    }
}

impl Sampler for Rwm {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.proposal.take() {
            None => {
                self.proposal = Some([
                    self.q[0] + self.scale * rng.normal(),
                    self.q[1] + self.scale * rng.normal(),
                ]);
                false
            }
            Some(y) => {
                let ly = o.lp(y);
                self.proposed += 1;
                let ok = ly.is_finite() && rng.uniform().ln() < ly - self.lp;
                if ok {
                    self.q = y;
                    self.lp = ly;
                    self.accepted += 1;
                }
                self.last = Some((y, ok));
                self.draws.push(self.q, 1.0);
                self.recent.extend_from_slice(&self.q);
                if self.recent.len() > 2 * 40 {
                    self.recent.drain(..2);
                }
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match (self.proposal, self.last) {
            (Some(_), _) => Phase::new("Proposed", Tone::Active),
            (None, Some((_, true))) => Phase::new("Accepted", Tone::Good),
            (None, Some((_, false))) => Phase::new("Rejected", Tone::Bad),
            _ => Phase::new("Ready", Tone::Idle),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let rate = if self.proposed > 0 {
            self.accepted as f64 / self.proposed as f64
        } else {
            0.0
        };
        out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * rate)));
    }

    fn scene(&self, s: &mut Scene) {
        s.with_role(flag::LINK, |s| s.path(Ink::Primary, &self.recent, 1.0, 0.45));
        s.ellipse(
            Ink::Frame,
            self.q,
            [self.scale, 0.0, self.scale],
            2.0,
            0.6,
            crate::scene::flag::DASHED,
        );
        if let Some(y) = self.proposal {
            s.with_role(flag::LINK, |s| s.dashed(Ink::Focus, &[self.q[0], self.q[1], y[0], y[1]], 1.4, 0.9));
            s.ring(Ink::Focus, y, 5.0, 1.0);
        } else if let Some((y, ok)) = self.last {
            let ink = if ok { Ink::Accept } else { Ink::Reject };
            s.ring(ink, y, 6.0, 0.9);
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}
