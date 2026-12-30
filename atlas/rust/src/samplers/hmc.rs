//! Static HMC: fixed step size ε and fixed number of leapfrog steps L, then a
//! Metropolis correction on the energy error. One micro-step is one leapfrog step.

use crate::core::{at, chance, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

const MAX_GHOSTS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ready,
    Integrating,
    Accepted,
    Rejected,
    Diverged,
}

pub struct Hmc {
    eps: f64,
    n_steps: usize,
    q: [f64; 2],
    draws: Draws,
    stage: Stage,
    // Current trajectory.
    q0: [f64; 2],
    h0: f64,
    cur_lp: f64,
    /// `[U, K]` at every point of the trajectory.
    energy: Vec<f64>,
    cur_q: [f64; 2],
    cur_p: [f64; 2],
    cur_g: [f64; 2],
    done_steps: usize,
    traj: Vec<f64>,
    ghosts: Vec<Vec<f64>>,
    last_dh: f64,
    accepted: u64,
    proposed: u64,
}

impl Hmc {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let draws = Draws::new(DrawKind::Markov);
        Self {
            eps: if params[0].is_finite() {
                params[0].clamp(0.01, 1.0)
            } else {
                0.16
            },
            n_steps: if params[1].is_finite() {
                params[1].max(1.0) as usize
            } else {
                12
            },
            q,
            draws,
            stage: Stage::Ready,
            q0: q,
            h0: 0.0,
            cur_lp: 0.0,
            energy: Vec::new(),
            cur_q: q,
            cur_p: [0.0; 2],
            cur_g: [0.0; 2],
            done_steps: 0,
            traj: Vec::new(),
            ghosts: Vec::new(),
            last_dh: 0.0,
            accepted: 0,
            proposed: 0,
        }
    }

    fn begin(&mut self, o: &Oracle, rng: &mut Rng) {
        let p = [rng.normal(), rng.normal()];
        let (lp, g) = o.lp_grad(self.q);
        self.q0 = self.q;
        self.h0 = -lp + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        self.cur_lp = lp;
        self.energy = vec![-lp, 0.5 * (p[0] * p[0] + p[1] * p[1])];
        self.cur_q = self.q;
        self.cur_p = p;
        self.cur_g = g;
        self.done_steps = 0;
        self.traj.clear();
        self.traj.extend_from_slice(&self.q);
        self.stage = Stage::Integrating;
    }

    fn finish(&mut self, rng: &mut Rng, valid: bool) {
        let dh = if valid {
            -self.cur_lp + 0.5 * (self.cur_p[0].powi(2) + self.cur_p[1].powi(2)) - self.h0
        } else {
            f64::INFINITY
        };
        self.last_dh = dh;
        self.proposed += 1;
        if dh.is_finite() && rng.uniform().ln() < -dh {
            self.q = self.cur_q;
            self.accepted += 1;
            self.stage = Stage::Accepted;
        } else {
            if self.ghosts.len() == MAX_GHOSTS {
                self.ghosts.remove(0);
            }
            self.ghosts.push(self.traj.clone());
            self.stage = if valid { Stage::Rejected } else { Stage::Diverged };
        }
        self.draws.push(self.q, 1.0);
    }
}

impl Sampler for Hmc {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        if self.stage != Stage::Integrating {
            self.begin(o, rng);
            return false;
        }
        let e = self.eps;
        let p_half = [
            self.cur_p[0] + 0.5 * e * self.cur_g[0],
            self.cur_p[1] + 0.5 * e * self.cur_g[1],
        ];
        let q = [self.cur_q[0] + e * p_half[0], self.cur_q[1] + e * p_half[1]];
        self.traj.extend_from_slice(&q);
        self.cur_q = q;
        self.done_steps += 1;
        if !(q[0].is_finite() && q[1].is_finite()) || q[0].abs() > 1e3 || q[1].abs() > 1e3 {
            self.cur_p = p_half;
            self.finish(rng, false);
            return true;
        }
        let (lp, g) = o.lp_grad(q);
        self.cur_lp = lp;
        self.cur_g = g;
        self.cur_p = [p_half[0] + 0.5 * e * g[0], p_half[1] + 0.5 * e * g[1]];
        if lp.is_finite() {
            self.energy.extend_from_slice(&[-lp, 0.5 * (self.cur_p[0].powi(2) + self.cur_p[1].powi(2))]);
        }
        if self.done_steps >= self.n_steps {
            self.finish(rng, true);
            return true;
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Ready => Phase::new("Ready", Tone::Idle),
            Stage::Integrating => Phase::new(format!("Leapfrog {}/{}", self.done_steps, self.n_steps), Tone::Active),
            Stage::Accepted => Phase::new(format!("Accepted, ΔH = {:+.2}", self.last_dh), Tone::Good),
            Stage::Rejected => Phase::new(
                format!("Rejected, α = {:.0}%", 100.0 * (-self.last_dh).min(0.0).exp()),
                Tone::Bad,
            ),
            Stage::Diverged => Phase::new("Diverged", Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        let (u, k) = (-self.cur_lp, 0.5 * (self.cur_p[0].powi(2) + self.cur_p[1].powi(2)));
        let said = match self.stage {
            Stage::Ready => {
                return Narration::new(
                    "Ready to start a trajectory",
                    format!("The chain sits at {}.", at(self.q)),
                    "Each transition draws fresh Gaussian momentum and simulates Hamiltonian motion across the potential-energy surface U = −log π.",
                )
            }
            Stage::Integrating if self.done_steps == 0 => Narration::new(
                "Sampled fresh momentum",
                format!("Drew momentum p = {} from a standard normal.", at(self.cur_p)),
                "This sets total energy H = U + K. The dashed contour marks the highest potential energy the trajectory could reach under exact dynamics.",
            ),
            Stage::Integrating => {
                let n = self.energy.len();
                // The last two steps, as changes in U and K.
                let (du, dk) = if n >= 4 {
                    (self.energy[n - 2] - self.energy[n - 4], self.energy[n - 1] - self.energy[n - 3])
                } else {
                    (0.0, 0.0)
                };
                Narration::new(
                    format!("Leapfrog step {} of {}", self.done_steps, self.n_steps),
                    match (du <= 0.0, dk <= 0.0) {
                        (true, false) => "Moved into higher density (lower U), converting potential energy into kinetic energy.",
                        (false, true) => "Climbed into lower density (higher U), trading kinetic energy for potential energy.",
                        (false, false) => "Both potential and kinetic energy rose on this step because of discretization error from the finite step size ε.",
                        (true, true) => "Both potential and kinetic energy dropped on this step because of discretization error from the finite step size ε.",
                    },
                    "Each leapfrog step applies a half gradient kick, a drift in position, and a second half kick. Exact dynamics preserve H; finite steps introduce small drift.",
                )
            }
            Stage::Accepted | Stage::Rejected => {
                let ok = self.stage == Stage::Accepted;
                Narration::new(
                    if ok { "Accepted the trajectory endpoint" } else { "Rejected the trajectory endpoint" },
                    format!(
                        "Total energy drifted by ΔH = {}, giving an acceptance probability of {}. {}",
                        signed(self.last_dh),
                        chance(-self.last_dh),
                        if ok { "The endpoint becomes the new draw." } else { "The chain stays put and records its starting point again." }
                    ),
                    "The Metropolis step removes integrator discretization bias; under exact Hamiltonian dynamics, ΔH would be zero and every endpoint would be accepted.",
                )
            }
            Stage::Diverged => {
                return Narration::new(
                    "Trajectory diverged",
                    "The step size ε was too large for the local curvature, sending position and energy to infinity. The starting point is recorded again.",
                    "Leapfrog integration becomes unstable on steep walls; reducing ε restores stability.",
                )
            }
        };
        said.fact("Potential U", format!("{u:.2}"))
            .fact("Kinetic K", format!("{k:.2}"))
            .fact("Energy drift ΔH", signed(u + k - self.h0))
            .chart(Chart::Energy { start: self.h0, steps: self.energy.clone() })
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
        out.push(Metric::new("ε × L", format!("{:.2} × {}", self.eps, self.n_steps)));
    }

    fn scene(&self, s: &mut Scene) {
        for (i, g) in self.ghosts.iter().enumerate() {
            let a = 0.18 + 0.12 * i as f64;
            s.dashed(Ink::Ghost, g, 1.2, a);
        }
        if self.stage == Stage::Integrating {
            // The ball cannot climb past its total energy.
            s.level(Ink::Focus, -self.h0, 1.4, 0.7, flag::DASHED);
        }
        match self.stage {
            Stage::Integrating => {
                let tip = self.cur_q;
                let p = self.cur_p;
                s.rolling(|s| {
                    s.path(Ink::Primary, &self.traj, 2.0, 0.95);
                    s.dots(Ink::Primary, &self.traj, 1.8, 0.8);
                    s.arrow(Ink::Focus, tip, [tip[0] + 0.25 * p[0], tip[1] + 0.25 * p[1]], 1.6, 0.9);
                });
                s.ring(Ink::Secondary, self.q0, 6.0, 0.7);
            }
            Stage::Accepted => {
                s.rolling(|s| s.path(Ink::Accept, &self.traj, 2.0, 0.7));
                s.ring(Ink::Accept, self.q, 9.0, 0.9);
            }
            Stage::Rejected | Stage::Diverged => {
                s.dashed(Ink::Reject, &self.traj, 1.6, 0.8);
                if self.traj.len() >= 2 {
                    let n = self.traj.len();
                    s.ring(Ink::Reject, [self.traj[n - 2], self.traj[n - 1]], 6.0, 0.9);
                }
            }
            Stage::Ready => {}
        }
        match (self.stage, self.traj.last_chunk::<4>()) {
            (Stage::Integrating | Stage::Accepted, Some(step)) => s.head(Ink::Primary, step, 5.0),
            _ => s.marker(Ink::Primary, self.q, 5.0),
        }
    }
}
