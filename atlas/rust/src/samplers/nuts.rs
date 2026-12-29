//! The No-U-Turn Sampler (Hoffman & Gelman 2014, multinomial variant after Betancourt 2017).
//! Each doubling picks a random direction and adds 2^depth leapfrog steps to that end of
//! the trajectory. Building stops at a U-turn (checked on every dyadic sub-span and on the
//! whole tree), a divergence (|ΔH| > 1000) or the maximum depth. One micro-step is one
//! leapfrog step.

use crate::core::{at, signed, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use crate::targets::log_add_exp;

const MAX_GHOSTS: usize = 3;
/// Energy error beyond which a trajectory counts as divergent (Stan's threshold).
pub const MAX_DELTA_H: f64 = 1000.0;

/// Symmetric divergence check: |ΔH| is invariant under reversing the orbit.
pub fn is_divergent(dh: f64) -> bool {
    !dh.is_finite() || dh.abs() > MAX_DELTA_H
}

/// U-turn criterion between two states, with `dir = +1` if `qe` is forward of `qs`.
fn is_uturn(qs: [f64; 2], ps: [f64; 2], qe: [f64; 2], pe: [f64; 2], dir: f64) -> bool {
    let dq = [dir * (qe[0] - qs[0]), dir * (qe[1] - qs[1])];
    dq[0] * ps[0] + dq[1] * ps[1] < 0.0 || dq[0] * pe[0] + dq[1] * pe[1] < 0.0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Ready,
    Building,
    /// Building stopped (U-turn, divergence or max depth); the next micro-step emits the draw.
    Stopped(Stop),
    Moved,
    Stayed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    UTurn,
    Divergence,
    MaxDepth,
}

#[derive(Clone, Copy)]
struct End {
    q: [f64; 2],
    p: [f64; 2],
    g: [f64; 2],
}

pub struct Nuts {
    eps: f64,
    max_depth: usize,
    q: [f64; 2],
    lp: f64,
    g: [f64; 2],
    draws: Draws,
    stage: Stage,

    // Current trajectory.
    q0: [f64; 2],
    h0: f64,
    minus: End,
    plus: End,
    depth: usize,
    dir: f64,
    sub_target: usize,
    sub_states: Vec<([f64; 2], [f64; 2])>,
    sub_log_w: f64,
    sub_prop: Option<([f64; 2], f64, [f64; 2])>,
    tree_log_w: f64,
    prop: ([f64; 2], f64, [f64; 2]),
    alpha_sum: f64,
    n_alpha: u32,
    last_dh: f64,
    fwd: Vec<f64>,
    bwd: Vec<f64>,
    /// `[U, K]` at the start and along each end of the tree.
    e0: [f64; 2],
    e_fwd: Vec<f64>,
    e_bwd: Vec<f64>,
    /// The last completed doubling switched the candidate draw.
    switched: Option<bool>,
    uturn: Option<([f64; 2], [f64; 2])>,
    ghosts: Vec<Vec<f64>>,

    // Readouts.
    transitions: u64,
    accept_stat_sum: f64,
    uturns: u64,
    divergences: u64,
    leapfrogs_last: usize,
}

impl Nuts {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let (lp, g) = o.lp_grad(q);
        let draws = Draws::new(DrawKind::Markov);
        let end = End { q, p: [0.0; 2], g };
        Self {
            eps: if params[0].is_finite() {
                params[0].clamp(0.01, 1.0)
            } else {
                0.16
            },
            max_depth: if params[1].is_finite() {
                (params[1] as usize).clamp(1, 10)
            } else {
                5
            },
            q,
            lp,
            g,
            draws,
            stage: Stage::Ready,
            q0: q,
            h0: 0.0,
            minus: end,
            plus: end,
            depth: 0,
            dir: 1.0,
            sub_target: 0,
            sub_states: Vec::new(),
            sub_log_w: f64::NEG_INFINITY,
            sub_prop: None,
            tree_log_w: 0.0,
            prop: (q, lp, g),
            alpha_sum: 0.0,
            n_alpha: 0,
            last_dh: 0.0,
            fwd: Vec::new(),
            bwd: Vec::new(),
            e0: [0.0; 2],
            e_fwd: Vec::new(),
            e_bwd: Vec::new(),
            switched: None,
            uturn: None,
            ghosts: Vec::new(),
            transitions: 0,
            accept_stat_sum: 0.0,
            uturns: 0,
            divergences: 0,
            leapfrogs_last: 0,
        }
    }

    fn begin(&mut self, rng: &mut Rng) {
        let p = [rng.normal(), rng.normal()];
        self.q0 = self.q;
        self.h0 = -self.lp + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        let end = End {
            q: self.q,
            p,
            g: self.g,
        };
        self.minus = end;
        self.plus = end;
        self.depth = 0;
        self.sub_target = 0;
        self.sub_states.clear();
        self.tree_log_w = 0.0; // the initial point has weight e^0 relative to H0
        self.prop = (self.q, self.lp, self.g);
        self.alpha_sum = 0.0;
        self.n_alpha = 0;
        self.last_dh = 0.0;
        self.fwd.clear();
        self.fwd.extend_from_slice(&self.q);
        self.bwd.clear();
        self.bwd.extend_from_slice(&self.q);
        self.e0 = [-self.lp, 0.5 * (p[0] * p[0] + p[1] * p[1])];
        self.e_fwd.clear();
        self.e_bwd.clear();
        self.switched = None;
        self.uturn = None;
        self.stage = Stage::Building;
    }

    fn start_doubling(&mut self, rng: &mut Rng) {
        self.dir = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        self.sub_target = 1 << self.depth;
        self.sub_states.clear();
        self.sub_log_w = f64::NEG_INFINITY;
        self.sub_prop = None;
    }

    fn stop(&mut self, why: Stop) {
        match why {
            Stop::UTurn => self.uturns += 1,
            Stop::Divergence => self.divergences += 1,
            Stop::MaxDepth => {}
        }
        self.stage = Stage::Stopped(why);
    }

    fn finish(&mut self) {
        let moved = self.prop.0 != self.q0;
        self.transitions += 1;
        let mean_alpha = if self.n_alpha > 0 {
            self.alpha_sum / self.n_alpha as f64
        } else {
            0.0
        };
        self.accept_stat_sum += mean_alpha.clamp(0.0, 1.0);
        self.leapfrogs_last = self.fwd.len() / 2 + self.bwd.len() / 2 - 2;
        if moved {
            self.q = self.prop.0;
            self.lp = self.prop.1;
            self.g = self.prop.2;
            self.stage = Stage::Moved;
        } else {
            let mut poly: Vec<f64> = Vec::with_capacity(self.fwd.len() + self.bwd.len());
            for c in self.bwd.chunks_exact(2).skip(1).rev() {
                poly.extend_from_slice(c);
            }
            poly.extend_from_slice(&self.fwd);
            if poly.len() >= 4 {
                if self.ghosts.len() == MAX_GHOSTS {
                    self.ghosts.remove(0);
                }
                self.ghosts.push(poly);
            }
            self.stage = Stage::Stayed;
        }
        self.draws.push(self.q, 1.0);
    }

    fn energy_chart(&self) -> Chart {
        let mut e = Vec::with_capacity(2 + self.e_fwd.len() + self.e_bwd.len());
        for c in self.e_bwd.chunks_exact(2).rev() {
            e.extend_from_slice(c);
        }
        e.extend_from_slice(&self.e0);
        e.extend_from_slice(&self.e_fwd);
        Chart::Energy { start: self.h0, steps: e }
    }

    /// One leapfrog step from the active end. Returns the new state and its log-density.
    fn leapfrog(&mut self, o: &Oracle) -> (End, f64) {
        let e = self.eps * self.dir;
        let from = if self.dir > 0.0 { self.plus } else { self.minus };
        let ph = [from.p[0] + 0.5 * e * from.g[0], from.p[1] + 0.5 * e * from.g[1]];
        let q = [from.q[0] + e * ph[0], from.q[1] + e * ph[1]];
        if !(q[0].is_finite() && q[1].is_finite()) || q[0].abs() > 1e3 || q[1].abs() > 1e3 {
            return (End { q, p: ph, g: from.g }, f64::NEG_INFINITY);
        }
        let (lp, g) = o.lp_grad(q);
        let p = [ph[0] + 0.5 * e * g[0], ph[1] + 0.5 * e * g[1]];
        (End { q, p, g }, lp)
    }
}

impl Sampler for Nuts {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Ready | Stage::Moved | Stage::Stayed => {
                self.begin(rng);
                return false;
            }
            Stage::Stopped(_) => {
                self.finish();
                return true;
            }
            Stage::Building => {}
        }
        if self.sub_states.len() >= self.sub_target {
            self.start_doubling(rng);
        }

        let (new, lp) = self.leapfrog(o);
        if self.dir > 0.0 {
            self.plus = new;
            self.fwd.extend_from_slice(&new.q);
        } else {
            self.minus = new;
            self.bwd.extend_from_slice(&new.q);
        }

        self.switched = None;
        if lp.is_finite() {
            let e = if self.dir > 0.0 { &mut self.e_fwd } else { &mut self.e_bwd };
            e.extend_from_slice(&[-lp, 0.5 * (new.p[0] * new.p[0] + new.p[1] * new.p[1])]);
        }

        let dh = -lp + 0.5 * (new.p[0] * new.p[0] + new.p[1] * new.p[1]) - self.h0;
        self.last_dh = dh;
        self.n_alpha += 1;
        if is_divergent(dh) {
            self.stop(Stop::Divergence);
            return false;
        }
        self.alpha_sum += (-dh).min(0.0).exp();

        // Multinomial choice within the subtree.
        let log_w = -dh;
        let new_sub = log_add_exp(self.sub_log_w, log_w);
        if self.sub_prop.is_none() || rng.uniform() < (log_w - new_sub).exp() {
            self.sub_prop = Some((new.q, lp, new.g));
        }
        self.sub_log_w = new_sub;
        self.sub_states.push((new.q, new.p));

        // U-turn checks on every completed dyadic span ending here.
        let k = self.sub_states.len();
        let mut span = 2;
        while k % span == 0 {
            let (qs, ps) = self.sub_states[k - span];
            let (qe, pe) = self.sub_states[k - 1];
            if is_uturn(qs, ps, qe, pe, self.dir) {
                self.uturn = Some(if self.dir > 0.0 { (qs, qe) } else { (qe, qs) });
                self.stop(Stop::UTurn);
                return false;
            }
            span *= 2;
        }

        if k == self.sub_target {
            // Biased progressive sampling: favour the new subtree.
            let switch = rng.uniform() < (self.sub_log_w - self.tree_log_w).min(0.0).exp();
            if switch {
                self.prop = self.sub_prop.unwrap();
            }
            self.switched = Some(switch);
            self.tree_log_w = log_add_exp(self.tree_log_w, self.sub_log_w);
            if is_uturn(self.minus.q, self.minus.p, self.plus.q, self.plus.p, 1.0) {
                self.uturn = Some((self.minus.q, self.plus.q));
                self.stop(Stop::UTurn);
                return false;
            }
            self.depth += 1;
            if self.depth >= self.max_depth {
                self.stop(Stop::MaxDepth);
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Ready => Phase::new("Ready", Tone::Idle),
            Stage::Building if self.sub_states.is_empty() && self.depth == 0 => {
                Phase::new("Momentum drawn", Tone::Idle)
            }
            Stage::Building => {
                let (tone, word) = if self.dir > 0.0 {
                    (Tone::Active, "Forward")
                } else {
                    (Tone::Secondary, "Backward")
                };
                Phase::new(
                    format!(
                        "{word}, depth {} ({}/{})",
                        self.depth,
                        self.sub_states.len(),
                        self.sub_target
                    ),
                    tone,
                )
            }
            Stage::Stopped(Stop::UTurn) => Phase::new(format!("U-turn at depth {}", self.depth), Tone::Warning),
            Stage::Stopped(Stop::Divergence) => Phase::new("Divergence", Tone::Bad),
            Stage::Stopped(Stop::MaxDepth) => Phase::new(format!("Max depth {}", self.max_depth), Tone::Warning),
            Stage::Moved => Phase::new(format!("Moved, {} leapfrogs", self.leapfrogs_last), Tone::Good),
            Stage::Stayed => Phase::new("Stayed put", Tone::Bad),
        }
    }

    fn narrate(&self) -> Narration {
        let side = if self.dir > 0.0 { "forward" } else { "backward" };
        let points = self.fwd.len() / 2 + (self.bwd.len() / 2).saturating_sub(1);
        let said = match self.stage {
            Stage::Ready => {
                return Narration::new(
                    "Ready to build a trajectory",
                    format!("The chain starts at {}.", at(self.q)),
                    "Unlike static HMC, NUTS adjusts trajectory length automatically by growing a binary tree until the path begins to double back.",
                )
            }
            Stage::Building if self.n_alpha == 0 => Narration::new(
                "Sampled fresh momentum",
                "Drew standard normal momentum to seed a trajectory that will expand forward and backward.".to_string(),
                "Randomly choosing forward or backward at each doubling preserves reversibility. The dashed contour marks the energy ceiling H₀.",
            ),
            Stage::Building => match self.switched {
                Some(switched) => Narration::new(
                    format!("Completed tree doubling {}", self.depth),
                    format!(
                        "The tree now spans {points} states with no U-turn; the candidate draw {}.",
                        if switched { "switched into the new subtree" } else { "remained in the previous tree" }
                    ),
                    "Each doubling adds a subtree as large as the existing trajectory and adopts its candidate with probability proportional to subtree weight.",
                ),
                None => Narration::new(
                    format!("Stepped {side} ({} of {})", self.sub_states.len(), self.sub_target),
                    format!("Extended the {side} end by one leapfrog step inside doubling {}.", self.depth + 1),
                    "States receive Boltzmann weights exp(−ΔH), and every completed dyadic block is checked for a U-turn.",
                ),
            },
            Stage::Stopped(Stop::UTurn) => Narration::new(
                "Stopped at a U-turn",
                format!("The endpoints marked by rings started moving back toward each other after {} leapfrog steps.", self.n_alpha),
                "Continuing would retrace explored ground and waste gradient evaluations. Any unfinished subtree containing a U-turn is discarded.",
            ),
            Stage::Stopped(Stop::Divergence) => Narration::new(
                "Stopped on divergence",
                format!("Energy error hit {}, exceeding the {MAX_DELTA_H:.0} divergence threshold.", signed(self.last_dh)),
                "The step size ε is too large for the local curvature; divergences warn that the chain may fail to explore steep regions.",
            ),
            Stage::Stopped(Stop::MaxDepth) => Narration::new(
                "Reached maximum tree depth",
                format!("The trajectory doubled {} times without making a U-turn.", self.max_depth),
                "The depth cap bounds work per draw. Hitting it repeatedly usually means ε is small relative to the posterior width.",
            ),
            Stage::Moved => Narration::new(
                "Selected a draw from the tree",
                format!("Moved from {} to {} after {} leapfrog steps.", at(self.q0), at(self.q), self.leapfrogs_last),
                "Multinomial sampling chooses among all valid trajectory states by energy weight, replacing HMC's endpoint accept-reject test.",
            ),
            Stage::Stayed => Narration::new(
                "Remained at the starting point",
                format!("Multinomial sampling selected the starting state {} again.", at(self.q)),
                "Because the starting state stays in the candidate pool, it can be re-selected, especially when a trajectory stops early.",
            ),
        };
        said.fact("States in tree", points.to_string())
            .fact("Last energy error ΔH", signed(self.last_dh))
            .chart(self.energy_chart())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let n = self.transitions.max(1) as f64;
        out.push(Metric::new(
            "Mean accept stat",
            format!("{:.0}%", 100.0 * self.accept_stat_sum / n),
        ));
        out.push(Metric::new("U-turns", format!("{}", self.uturns)));
        out.push(Metric::new("Divergences", format!("{}", self.divergences)));
    }

    fn scene(&self, s: &mut Scene) {
        for (i, g) in self.ghosts.iter().enumerate() {
            s.dashed(Ink::Ghost, g, 1.2, 0.18 + 0.12 * i as f64);
        }
        match self.stage {
            Stage::Building | Stage::Stopped(_) => {
                s.level(Ink::Focus, -self.h0, 1.4, 0.55, flag::DASHED);
                for (side, ink, points) in [(1.0, Ink::Primary, &self.fwd), (-1.0, Ink::Secondary, &self.bwd)] {
                    s.with_role(if side == self.dir { flag::ROLL } else { 0 }, |s| {
                        s.path(ink, points, 2.0, 0.95);
                        s.dots(ink, points, 1.8, 0.8);
                    });
                }
                if let Some((a, b)) = self.uturn {
                    s.with_role(flag::LINK, |s| s.dashed(Ink::Focus, &[a[0], a[1], b[0], b[1]], 1.6, 0.95));
                    s.ring(Ink::Focus, a, 5.0, 0.9);
                    s.ring(Ink::Focus, b, 5.0, 0.9);
                }
                if let Stage::Stopped(Stop::Divergence) = self.stage {
                    let tip = if self.dir > 0.0 { self.plus.q } else { self.minus.q };
                    s.ring(Ink::Reject, tip, 8.0, 1.0);
                } else if self.stage == Stage::Building {
                    let end = if self.dir > 0.0 { self.plus } else { self.minus };
                    let v = [self.dir * end.p[0], self.dir * end.p[1]];
                    let to = [end.q[0] + 0.25 * v[0], end.q[1] + 0.25 * v[1]];
                    s.rolling(|s| s.arrow(Ink::Focus, end.q, to, 1.6, 0.9));
                }
                s.ring(Ink::Accept, self.prop.0, 6.0, 0.8);
                s.ring(Ink::Frame, self.q0, 4.0, 0.7);
            }
            Stage::Moved => {
                s.path(Ink::Ghost, &self.fwd, 1.2, 0.5);
                s.path(Ink::Ghost, &self.bwd, 1.2, 0.5);
                s.ring(Ink::Accept, self.q, 9.0, 0.9);
            }
            Stage::Stayed => {
                s.ring(Ink::Reject, self.q, 8.0, 0.9);
            }
            Stage::Ready => {}
        }
        let end = if self.dir > 0.0 { &self.fwd } else { &self.bwd };
        match (self.stage, end.last_chunk::<4>()) {
            (Stage::Building | Stage::Stopped(_), Some(step)) if self.n_alpha > 0 => {
                s.head(Ink::Primary, step, 5.0);
            }
            _ => s.marker(Ink::Primary, self.q, 5.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn divergence_check_is_symmetric() {
        assert_eq!(is_divergent(111.55), is_divergent(-111.55));
        assert!(!is_divergent(1000.0) && !is_divergent(-1000.0));
        assert!(is_divergent(1050.0) && is_divergent(-1050.0));
        assert!(is_divergent(f64::NAN) && is_divergent(f64::INFINITY));
    }

    #[test]
    fn builds_both_directions_and_uturns() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut rng = Rng::new(123);
        let mut s = Nuts::new(&o, [0.18, 5.0]);
        let (mut saw_fwd, mut saw_bwd, mut saw_both, mut saw_uturn) = (false, false, false, false);
        for _ in 0..600 {
            s.step(&o, &mut rng);
            if s.stage == Stage::Building && !s.sub_states.is_empty() {
                if s.dir > 0.0 {
                    saw_fwd = true
                } else {
                    saw_bwd = true
                }
            }
            if s.fwd.len() > 2 && s.bwd.len() > 2 {
                saw_both = true;
            }
            if s.stage == Stage::Stopped(Stop::UTurn) {
                saw_uturn = true;
            }
        }
        assert!(saw_fwd && saw_bwd && saw_both && saw_uturn);
    }

    #[test]
    fn standard_gaussian_moments() {
        // Stiff Gaussian has known covariance; check the chain mean is near zero.
        let o = Oracle::new(Target::new(TargetId::StiffGaussian, 1));
        let mut rng = Rng::new(9);
        let mut s = Nuts::new(&o, [0.08, 8.0]);
        let mut n = 0;
        while n < 3000 {
            if s.step(&o, &mut rng) {
                n += 1;
            }
        }
        let xyw = &s.draws().xyw;
        let m = xyw.len() / 3;
        let mean: [f64; 2] =
            [0, 1].map(|d| xyw.chunks_exact(3).skip(m / 5).map(|c| c[d]).sum::<f64>() / (m - m / 5) as f64);
        assert!(mean[0].abs() < 0.3 && mean[1].abs() < 0.3, "{mean:?}");
    }
}
