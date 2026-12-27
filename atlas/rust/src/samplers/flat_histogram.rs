//! Flat-histogram sampling in energy, after harlequin project 81 (`projects/81_continuous_wl`).
//!
//! A walker on `π` spends almost all its time at low energy `U = −log π` and rarely crosses a
//! barrier. Wang–Landau learns a bias `V(U)` that makes every energy band equally popular: each
//! visit lowers the bias of the visited band by `f`, so the walker is pushed out of places it
//! already knows. When the visits are level, `f` halves. Once `f` is small the bias freezes, and
//! an ordinary Metropolis chain samples `π(x) e^{V(U(x))}`. Weights `e^{−V}` undo the bias.
//!
//! The learning phase changes its own target, so its states are not kept. Above the last band
//! the bias is constant. The walker then feels the posterior's own walls, so nothing is cut off,
//! including the tails outside the view.

use crate::core::{at, chance, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::psis_is::kish_ess_log;
use crate::scene::{flag, Ink, Scene};

const BANDS: usize = 24;
/// Energy range covered by the bands, in nats above the lowest energy found.
const DEPTH: f64 = 7.0;
/// Learning moves per micro-step. Production takes one move at a time.
const BATCH: usize = 25;
const MIN_F: f64 = 0.02;
const MAX_BATCHES: usize = 400;
const RECENT: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    Nothing,
    Surveyed,
    Learned { halved: bool },
    Froze,
    Moved { accepted: bool },
}

pub struct FlatHistogram {
    bounds: [f64; 4],
    local: f64,
    q: [f64; 2],
    /// Energy of `q`.
    u: f64,
    floor: f64,
    /// Bias at the band centres.
    v: [f64; BANDS],
    visits: [f64; BANDS],
    f: f64,
    batches: usize,
    batch_accepts: usize,
    did: Did,
    last_y: [f64; 2],
    last_u: f64,
    last_ratio: f64,
    accepted: u64,
    recent: Vec<f64>,
    log_w: Vec<f64>,
    v_min: f64,
    draws: Draws,
}

impl FlatHistogram {
    /// `params[0]`: local step as a share of a tenth of the view.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        Self {
            bounds: o.target.bounds(),
            local: if params[0].is_finite() { params[0].clamp(0.05, 3.0) } else { 0.5 },
            q,
            u: f64::INFINITY,
            floor: f64::INFINITY,
            v: [0.0; BANDS],
            visits: [0.0; BANDS],
            f: 1.0,
            batches: 0,
            batch_accepts: 0,
            did: Did::Nothing,
            last_y: q,
            last_u: f64::INFINITY,
            last_ratio: 0.0,
            accepted: 0,
            recent: q.to_vec(),
            log_w: Vec::new(),
            v_min: 0.0,
            draws: Draws::new(DrawKind::Weighted),
        }
    }

    fn energy(o: &Oracle, x: [f64; 2]) -> f64 {
        -o.lp(x)
    }

    /// Find the lowest energy with a grid and a short greedy descent from its best points.
    fn survey(&mut self, o: &Oracle, rng: &mut Rng) {
        let b = self.bounds;
        let mut pts: Vec<([f64; 2], f64)> = (0..256)
            .map(|k| {
                let x = [
                    b[0] + (b[1] - b[0]) * ((k % 16) as f64 + rng.uniform()) / 16.0,
                    b[2] + (b[3] - b[2]) * ((k / 16) as f64 + rng.uniform()) / 16.0,
                ];
                (x, Self::energy(o, x))
            })
            .collect();
        pts.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (x, u) in pts.iter_mut().take(8) {
            let mut r = 0.03;
            for _ in 0..60 {
                let y = [x[0] + r * (b[1] - b[0]) * rng.normal(), x[1] + r * (b[3] - b[2]) * rng.normal()];
                let uy = Self::energy(o, y);
                if uy < *u {
                    (*x, *u) = (y, uy);
                } else {
                    r *= 0.93;
                }
            }
        }
        self.floor = pts.iter().take(8).map(|p| p.1).fold(f64::INFINITY, f64::min);
        self.u = Self::energy(o, self.q);
        if !self.u.is_finite() {
            (self.q, self.u) = pts[0];
        }
        self.did = Did::Surveyed;
    }

    fn band(&self, u: f64) -> usize {
        (((u - self.floor) / DEPTH * BANDS as f64).max(0.0) as usize).min(BANDS - 1)
    }

    /// The bias, linear between band centres and constant beyond the first and last.
    fn bias(&self, u: f64) -> f64 {
        let t = ((u - self.floor) / DEPTH * BANDS as f64 - 0.5).clamp(0.0, (BANDS - 1) as f64);
        let i = (t as usize).min(BANDS - 2);
        self.v[i] + (self.v[i + 1] - self.v[i]) * (t - i as f64)
    }

    fn metropolis(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let b = self.bounds;
        // Local steps explore a valley. Long ones cross to another. Both are symmetric.
        let s = match rng.uniform() {
            r if r < 0.45 => 0.1 * self.local,
            r if r < 0.75 => 0.03 * self.local,
            _ => 0.25,
        };
        let y = [
            self.q[0] + s * (b[1] - b[0]) * rng.normal(),
            self.q[1] + s * (b[3] - b[2]) * rng.normal(),
        ];
        let uy = Self::energy(o, y);
        let ratio = if uy.is_finite() {
            (self.bias(uy) - uy) - (self.bias(self.u) - self.u)
        } else {
            f64::NEG_INFINITY
        };
        let ok = rng.uniform().ln() < ratio;
        (self.last_y, self.last_u, self.last_ratio) = (y, uy, ratio);
        if ok {
            (self.q, self.u) = (y, uy);
        }
        self.recent.extend_from_slice(&self.q);
        if self.recent.len() > 2 * RECENT {
            self.recent.drain(..2);
        }
        ok
    }

    fn learn(&mut self, o: &Oracle, rng: &mut Rng) {
        self.batch_accepts = 0;
        for _ in 0..BATCH {
            self.batch_accepts += usize::from(self.metropolis(o, rng));
            // Above the last band the bias is flat by design, so those visits teach nothing.
            if self.u < self.floor + DEPTH {
                let k = self.band(self.u);
                self.v[k] -= self.f;
                self.visits[k] += 1.0;
            }
        }
        self.batches += 1;
        let mean = self.visits.iter().sum::<f64>() / BANDS as f64;
        // An unvisited band counts as zero, so the push cannot shrink before the walk covers all.
        let least = self.visits.iter().copied().fold(f64::INFINITY, f64::min);
        let halved = mean >= 12.0 && least >= 0.5 * mean;
        if halved {
            self.f *= 0.5;
            self.visits = [0.0; BANDS];
        }
        self.did = Did::Learned { halved };
    }

    fn freeze(&mut self) {
        self.visits = [0.0; BANDS];
        self.v_min = self.v.iter().copied().fold(f64::INFINITY, f64::min);
        self.did = Did::Froze;
    }

    fn stage(&self) -> usize {
        match self.did {
            Did::Nothing | Did::Surveyed => 0,
            Did::Learned { .. } => 1,
            Did::Froze => 2,
            Did::Moved { .. } => 3,
        }
    }
}

impl Sampler for FlatHistogram {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.did {
            Did::Nothing => self.survey(o, rng),
            Did::Learned { .. } if self.f < MIN_F || self.batches >= MAX_BATCHES => self.freeze(),
            Did::Surveyed | Did::Learned { .. } => self.learn(o, rng),
            Did::Froze | Did::Moved { .. } => {
                let accepted = self.metropolis(o, rng);
                self.accepted += u64::from(accepted);
                if self.u < self.floor + DEPTH {
                    self.visits[self.band(self.u)] += 1.0;
                }
                let lw = self.v_min - self.bias(self.u);
                self.log_w.push(lw);
                self.draws.push(self.q, lw.exp());
                self.did = Did::Moved { accepted };
                return true;
            }
        }
        false
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        self.did != Did::Nothing && index == self.stage()
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let now = self.stage();
        ["Survey energy floor", "Flatten histogram", "Freeze penalty", "Walk and reweight"]
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), if i < now { 2 } else { u8::from(i == now) }))
            .collect()
    }

    fn phase(&self) -> Phase {
        match self.did {
            Did::Nothing => Phase::new("Ready", Tone::Idle),
            Did::Surveyed => Phase::new("Located minimum energy", Tone::Secondary),
            Did::Learned { halved: true } => Phase::new(format!("Histogram flat, f = {:.3}", self.f), Tone::Good),
            Did::Learned { halved: false } => Phase::new(format!("Learning bias, f = {:.3}", self.f), Tone::Active),
            Did::Froze => Phase::new("Bias frozen", Tone::Secondary),
            Did::Moved { accepted: true } => Phase::new("Moved", Tone::Good),
            Did::Moved { accepted: false } => Phase::new("Stayed", Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        let above = |u: f64| format!("{:.2} nats", u - self.floor);
        let said = match self.did {
            Did::Nothing => {
                return Narration::new(
                    "Ready to survey energy range",
                    "The first step searches the viewport for the minimum potential energy U = −log π.",
                    "Wang–Landau divides potential energy into bands starting from that floor.",
                )
            }
            Did::Surveyed => {
                return Narration::new(
                    "Mapped energy bands",
                    format!("Placed {BANDS} energy bands spanning the first {DEPTH:.0} nats above the lowest energy found."),
                    "An ordinary chain lingers in the deepest bands; Wang–Landau learns a bias so the walker visits every band equally often.",
                )
                .fact("Starting energy above floor", above(self.u))
            }
            Did::Learned { halved } => Narration::new(
                if halved { "Histogram leveled out" } else { "Updated energy-band penalty" },
                if halved {
                    format!("Every energy band reached at least half the mean visit count, so the penalty step f halved to {:.3} and visit counts reset.", self.f)
                } else {
                    format!("Ran {BATCH} proposals ({} accepted), penalizing each visited energy band by {:.3}.", self.batch_accepts, self.f)
                },
                "Penalizing visited bands acts like filling valleys with sand until the walker climbs out and crosses barriers freely.",
            )
            .fact("Energy above floor", above(self.u)),
            Did::Froze => Narration::new(
                "Froze the energy bias",
                format!(
                    "{} after {} learning moves, locking the bias V(U). Learning states are discarded.",
                    if self.f < MIN_F { "The penalty step f reached the convergence threshold" } else { "The learning budget completed" },
                    self.batches * BATCH
                ),
                "Freezing V(U) makes the production run a valid Metropolis chain on the biased target π(x) exp(V(U)).",
            ),
            Did::Moved { accepted } => Narration::new(
                if accepted { "Accepted biased move" } else { "Rejected biased move" },
                format!(
                    "Proposed {} at energy {} above floor; the biased Metropolis test {} it.",
                    at(self.last_y),
                    if self.last_u.is_finite() { above(self.last_u) } else { "∞".into() },
                    if accepted { "accepted" } else { "rejected" }
                ),
                "The walker intentionally spends extra time in high-energy regions to cross barriers; importance weights exp(−V(U)) undo that bias.",
            )
            .fact("Acceptance probability", chance(self.last_ratio))
            .fact("Energy above floor", above(self.u))
            .fact("Draw log-weight", signed(self.log_w.last().copied().unwrap_or(0.0))),
        };
        let top = self.visits.iter().copied().fold(1.0, f64::max);
        said.chart(Chart::Bands(self.visits.iter().map(|v| v / top).collect()))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Push f", format!("{:.4}", self.f)));
        out.push(Metric::new("Learning moves", (self.batches * BATCH).to_string()));
        if !self.draws.is_empty() {
            let n = self.draws.len() as f64;
            out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * self.accepted as f64 / n)));
            // Kish only: it measures the weights, not the walker's autocorrelation.
            out.push(Metric::new("Weight ESS", format!("{:.0}", kish_ess_log(&self.log_w))));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.did == Did::Nothing {
            return s.marker(Ink::Primary, self.q, 5.0);
        }
        // The edges of the walker's energy band, and the rim where the bias ends.
        if self.u < self.floor + DEPTH {
            let k = self.band(self.u) as f64;
            for e in [k, k + 1.0] {
                s.level(Ink::Focus, -(self.floor + DEPTH * e / BANDS as f64), 1.6, 0.85, 0);
            }
        }
        s.level(Ink::Frame, -(self.floor + DEPTH), 1.4, 0.7, flag::DASHED);
        s.with_role(flag::LINK, |s| s.path(Ink::Primary, &self.recent, 1.1, 0.5));
        if self.did == (Did::Moved { accepted: false }) {
            let (q, y) = (self.q, self.last_y);
            s.with_role(flag::LINK, |s| s.dashed(Ink::Reject, &[q[0], q[1], y[0], y[1]], 1.3, 0.8));
            s.ring(Ink::Reject, y, 5.0, 0.9);
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn production_visits_are_much_flatter_than_the_posterior() {
        let o = Oracle::new(Target::new(TargetId::FourModes, 1));
        let mut rng = Rng::new(6);
        let mut s = FlatHistogram::new(&o, [f64::NAN; 2]);
        while s.draws.len() < 20_000 {
            s.step(&o, &mut rng);
        }
        // Plain sampling of a 2D Gaussian mode puts e^-5 = 0.7% of its time above 5 nats.
        let high: f64 = s.visits[BANDS * 5 / 7 + 1..].iter().sum();
        let share = high / s.visits.iter().sum::<f64>();
        assert!(share > 0.1, "only {share:.3} of visits above 5 nats");
    }

    #[test]
    fn weights_recover_the_mode_masses() {
        let mut e = crate::Engine::new("four_modes", 1, "flat_histogram", 5, f64::NAN, f64::NAN);
        assert_eq!(e.step_draws(30_000), 30_000);
        assert!(e.tv_to_truth() < 0.12, "TV {}", e.tv_to_truth());
    }
}
