//! Windowed sticky Zig-Zag with conservative lookahead, after harlequin project 118
//! (`projects/118_windowed_sticky_zigzag`).
//!
//! This is the atlas's own 2D teaching version, not engine code. Each coordinate carries a
//! velocity `v_i` in {-1, +1} and flips it at the events of a Poisson process with rate
//! `[v_i ∂_i Ψ(x)]⁺`; nothing is ever rejected outright, candidates are only thinned away.
//! Time is cut into windows `[kΔ, (k+1)Δ)`. The speed never exceeds 1, so every position of the
//! window lies in the box `x(t_k) ± Δ`, and `sup_box |∂_i Ψ|` therefore dominates the reflection
//! rate of coordinate `i` for every possible event history in that window: thinning a rate-λ̄
//! process against it is exact. A coordinate whose straight-line path crosses 0 sticks there and
//! is released after an `Exp(κ)` spell, which is what puts the atom `κ⁻¹ δ_0` on its marginal;
//! with κ = 0 the sheet is plain windowed Zig-Zag, which is the default on every smooth
//! posterior and the only mode it uses unless the slider asks for stickiness.
//!
//! Two differences from the project, both forced by a black-box 2D density:
//! * the project certifies its box bound from local linearity (the exact corner supremum of a
//!   linear gradient); here the sheet probes a 5 × 5 grid over the same box, multiplies by a
//!   guard, and re-checks every candidate against the true rate, counting the misses. The bound
//!   is a fit, not a proof, exactly as on the BPS sheet;
//! * the project addresses its randomness by Philox counter, so event order cannot matter; one
//!   sequential stream is enough here, because the causal rounds below fix the order anyway.
//!
//! Phase 1 computes the window's bounds and every candidate, independently per coordinate.
//! Phase 2 resolves them in rounds: a coordinate whose earliest pending event precedes the
//! earliest pending event of every neighbour is causally safe. In 2D both coordinates are each
//! other's neighbour, so a round has at most one member and the rounds serialize; the project's
//! lattice has independent sets that could genuinely run in parallel.
//!
//! One micro-step is one of: bound the window's box, schedule its candidates, resolve one event
//! in a causal round, close the window, or record a draw at a sampling tick.

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{Ink, Scene};
use crate::targets::TargetId;

/// Multiplier on the probed box supremum. The probe is a fit, not a proof.
const GUARD: f64 = 2.0;
/// Never thin against a bound below this, so a box with an exactly flat gradient still moves.
const BOUND_FLOOR: f64 = 0.05;
/// Probe points per axis of the box, corners included: 25 gradient calls per window.
const PROBE: usize = 5;
/// Time between draws.
const TICK: f64 = 0.25;
const MAX_CORNERS: usize = 60;
const MAX_MARKS: usize = 40;
const MAX_SPELLS: usize = 40;
/// Safety valve: no window schedules more than this many candidates per coordinate.
const MAX_CANDIDATES: usize = 4_000;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Reflect,
    Stick,
    Unstick,
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Bound,
    Candidates,
    Rounds,
    Tick,
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    Start,
    Bound,
    Candidates,
    Reflect,
    Thinned,
    Stick,
    Unstick,
    WindowEnd,
    Tick,
}

struct Window {
    /// End of `[t_k, t1)`, the only bound the scheduler needs once the box is fixed.
    t1: f64,
    /// The box every position of the window is guaranteed to stay inside.
    lo: [f64; 2],
    hi: [f64; 2],
    bound: [f64; 2],
}

pub struct StickyZigZag {
    delta: f64,
    kappa: f64,
    /// Unit velocity per coordinate; frozen at a stick, unchanged until the next reflection.
    v: [f64; 2],
    /// Lazy position: `x_i(t) = ax_i + v_i (t − at_i)`, or `ax_i` while stuck.
    ax: [f64; 2],
    at: [f64; 2],
    stuck: [bool; 2],
    unstick_at: [f64; 2],
    spell_from: [[f64; 2]; 2],
    window: Option<Window>,
    stage: Stage,
    /// The window's reflection candidates per coordinate: `(time, thinning uniform)`.
    cand: [Vec<(f64, f64)>; 2],
    ptr: [usize; 2],
    pending: [Option<(f64, Kind)>; 2],
    time: f64,
    to_tick: f64,
    draws: Draws,
    corners: Vec<f64>,
    reflections: Vec<f64>,
    thinned: Vec<f64>,
    sticks: Vec<f64>,
    spells: Vec<f64>,
    n_reflect: u64,
    n_thinned: u64,
    n_candidates: u64,
    win_cands: u64,
    n_violations: u64,
    n_windows: u64,
    n_rounds: u64,
    n_sticks: u64,
    spell_sum: f64,
    spell_done: u64,
    last: Stop,
    last_coord: usize,
    /// `(true rate, bound)` at the last candidate flip.
    test: (f64, f64),
}

fn push_capped(v: &mut Vec<f64>, p: [f64; 2], cap: usize) {
    v.extend_from_slice(&p);
    if v.len() > 2 * cap {
        v.drain(..2);
    }
}

fn push_seg(v: &mut Vec<f64>, seg: [f64; 4], cap: usize) {
    v.extend_from_slice(&seg);
    if v.len() > 4 * cap {
        v.drain(..4);
    }
}

impl StickyZigZag {
    /// `params[0]`: window duration Δ; `params[1]`: stickiness κ. A non-finite value means
    /// "default": Δ = 0.1, and κ = 0.5 on the spike-and-slab (where showing the atom is the
    /// point) and 0 everywhere else, which is ordinary windowed Zig-Zag on a smooth posterior.
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let x = o.target.init_point();
        let delta = if params[0].is_finite() {
            params[0].clamp(0.02, 0.5)
        } else {
            0.1
        };
        let kappa = if params[1].is_finite() {
            params[1].clamp(0.0, 1.0)
        } else if o.target.id == TargetId::SpikeSlab {
            0.5
        } else {
            0.0
        };
        let draws = Draws::new(DrawKind::Markov);
        Self {
            delta,
            kappa,
            v: [
                if rng.uniform() < 0.5 { -1.0 } else { 1.0 },
                if rng.uniform() < 0.5 { -1.0 } else { 1.0 },
            ],
            ax: x,
            at: [0.0; 2],
            stuck: [false; 2],
            unstick_at: [f64::INFINITY; 2],
            spell_from: [[0.0; 2]; 2],
            window: None,
            stage: Stage::Bound,
            cand: [Vec::new(), Vec::new()],
            ptr: [0; 2],
            pending: [None; 2],
            time: 0.0,
            to_tick: TICK,
            draws,
            corners: x.to_vec(),
            reflections: Vec::new(),
            thinned: Vec::new(),
            sticks: Vec::new(),
            spells: Vec::new(),
            n_reflect: 0,
            n_thinned: 0,
            n_candidates: 0,
            win_cands: 0,
            n_violations: 0,
            n_windows: 0,
            n_rounds: 0,
            n_sticks: 0,
            spell_sum: 0.0,
            spell_done: 0,
            last: Stop::Start,
            last_coord: 0,
            test: (0.0, 0.0),
        }
    }

    /// Lazy position of coordinate `i` at time `t`: a stuck coordinate never leaves 0.
    fn pos(&self, i: usize, t: f64) -> f64 {
        if self.stuck[i] {
            self.ax[i]
        } else {
            self.ax[i] + self.v[i] * (t - self.at[i])
        }
    }

    fn x_at(&self, t: f64) -> [f64; 2] {
        [self.pos(0, t), self.pos(1, t)]
    }

    fn advance(&mut self, s: f64) {
        self.time += s;
        self.to_tick -= s;
    }

    /// Phase 1a: bound `|∂_i Ψ|` on the box the window can reach, by probing a grid over it.
    /// Unit speed keeps every path inside the box, so only the probe itself is uncertain.
    fn bound_box(&mut self, o: &Oracle) {
        let w = self.delta;
        let p = self.x_at(self.time);
        let lo = [p[0] - w, p[1] - w];
        let hi = [p[0] + w, p[1] + w];
        let mut sup = [0.0f64, 0.0];
        for a in 0..PROBE {
            for b in 0..PROBE {
                let q = [
                    lo[0] + (hi[0] - lo[0]) * a as f64 / (PROBE - 1) as f64,
                    lo[1] + (hi[1] - lo[1]) * b as f64 / (PROBE - 1) as f64,
                ];
                let g = o.grad(q);
                for j in 0..2 {
                    if g[j].is_finite() {
                        sup[j] = sup[j].max(g[j].abs());
                    }
                }
            }
        }
        self.window = Some(Window {
            t1: self.time + w,
            lo,
            hi,
            bound: [(GUARD * sup[0]).max(BOUND_FLOOR), (GUARD * sup[1]).max(BOUND_FLOOR)],
        });
        self.n_windows += 1;
        self.stage = Stage::Candidates;
        self.last = Stop::Bound;
    }

    /// Phase 1b: the window's candidates, one rate-λ̄ Poisson process per coordinate.
    fn draw_candidates(&mut self, rng: &mut Rng) {
        let Some(w) = self.window.as_ref() else { return };
        let (t1, bound) = (w.t1, w.bound);
        let t0 = self.time;
        self.win_cands = 0;
        for i in 0..2 {
            self.cand[i].clear();
            self.ptr[i] = 0;
            let mut t = t0;
            while self.cand[i].len() < MAX_CANDIDATES {
                t += rng.exp1() / bound[i];
                if t >= t1 {
                    break;
                }
                self.cand[i].push((t, rng.uniform()));
            }
            self.win_cands += self.cand[i].len() as u64;
        }
        self.n_candidates += self.win_cands;
        self.refresh(0);
        self.refresh(1);
        self.stage = Stage::Rounds;
        self.last = Stop::Candidates;
    }

    /// The earliest own event of coordinate `i` inside the open window, if it falls before the
    /// window ends. Candidates swallowed by a stuck spell are dropped here.
    fn refresh(&mut self, i: usize) {
        let Some(t1) = self.window.as_ref().map(|w| w.t1) else {
            self.pending[i] = None;
            return;
        };
        if self.stuck[i] {
            self.pending[i] = (self.unstick_at[i] < t1).then_some((self.unstick_at[i], Kind::Unstick));
            return;
        }
        let at = self.at[i];
        while self.ptr[i] < self.cand[i].len() && self.cand[i][self.ptr[i]].0 <= at {
            self.ptr[i] += 1;
        }
        let t_c = self.cand[i].get(self.ptr[i]).map_or(f64::INFINITY, |c| c.0);
        // Deterministic crossing time of the axis, and only while stickiness is switched on:
        // κ = 0 leaves the plain Zig-Zag, which never touches the atom.
        let t_s = if self.kappa > 0.0 && self.v[i] * self.ax[i] < 0.0 {
            at + self.ax[i].abs()
        } else {
            f64::INFINITY
        };
        let (t, kind) = if t_s <= t_c {
            (t_s, Kind::Stick)
        } else {
            (t_c, Kind::Reflect)
        };
        self.pending[i] = (t < t1).then_some((t, kind));
    }

    /// The causally safe coordinate of the next round: the strictly earliest pending event,
    /// ties broken by coordinate index, exactly as the project's neighbour test resolves them.
    fn earliest(&self) -> Option<(f64, usize, Kind)> {
        let mut best: Option<(f64, usize, Kind)> = None;
        for i in 0..2 {
            if let Some((t, kind)) = self.pending[i] {
                if best.is_none_or(|(bt, bi, _)| (t, i) < (bt, bi)) {
                    best = Some((t, i, kind));
                }
            }
        }
        best
    }

    fn fire(&mut self, o: &Oracle, rng: &mut Rng, i: usize, kind: Kind, tau: f64) {
        let x = self.x_at(tau);
        match kind {
            Kind::Reflect => {
                let u = self.cand[i].get(self.ptr[i]).map_or(0.5, |c| c.1);
                let bound = self.window.as_ref().map_or(0.0, |w| w.bound[i]);
                self.ptr[i] += 1;
                let g = o.grad(x);
                // Rate `[v_i ∂_i Ψ]⁺` with Ψ = −log π, so the oracle's ∇log π enters negated.
                let lam = if g[i].is_finite() {
                    (-self.v[i] * g[i]).max(0.0)
                } else {
                    0.0
                };
                self.test = (lam, bound);
                if lam > bound {
                    self.n_violations += 1;
                }
                if u * bound <= lam {
                    self.ax[i] = x[i];
                    self.at[i] = tau;
                    self.v[i] = -self.v[i];
                    self.n_reflect += 1;
                    push_capped(&mut self.corners, x, MAX_CORNERS);
                    push_capped(&mut self.reflections, x, MAX_MARKS);
                    self.last = Stop::Reflect;
                } else {
                    self.n_thinned += 1;
                    push_capped(&mut self.thinned, x, MAX_MARKS);
                    self.last = Stop::Thinned;
                }
            }
            Kind::Stick => {
                self.ax[i] = 0.0;
                self.at[i] = tau;
                self.stuck[i] = true;
                self.unstick_at[i] = tau + rng.exp1() / self.kappa;
                self.spell_from[i] = x;
                self.n_sticks += 1;
                push_capped(&mut self.corners, x, MAX_CORNERS);
                push_capped(&mut self.sticks, x, MAX_MARKS);
                self.last = Stop::Stick;
            }
            Kind::Unstick => {
                // `at[i]` is still the moment the spell began, so the difference is its length.
                let spell = tau - self.at[i];
                self.ax[i] = 0.0;
                self.at[i] = tau;
                self.stuck[i] = false;
                self.unstick_at[i] = f64::INFINITY;
                self.spell_sum += spell;
                self.spell_done += 1;
                push_capped(&mut self.corners, x, MAX_CORNERS);
                push_seg(
                    &mut self.spells,
                    [self.spell_from[i][0], self.spell_from[i][1], x[0], x[1]],
                    MAX_SPELLS,
                );
                self.last = Stop::Unstick;
            }
        }
        self.last_coord = i;
        self.refresh(i);
    }
}

impl Sampler for StickyZigZag {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Bound => {
                self.bound_box(o);
                return false;
            }
            Stage::Candidates => {
                self.draw_candidates(rng);
                return false;
            }
            Stage::Tick => self.stage = Stage::Rounds,
            Stage::Rounds => {}
        }
        let next_tick = self.time + self.to_tick;
        let t1 = self.window.as_ref().map_or(self.time, |w| w.t1);
        let ev = self.earliest();
        let t_ev = ev.map_or(f64::INFINITY, |e| e.0);
        // Advance to the next stop: a sampling tick, the round's event, or the window's end.
        let t_stop = next_tick.min(t_ev).min(t1);
        self.advance(t_stop - self.time);
        if t_stop == next_tick {
            self.draws.push(self.x_at(self.time), 1.0);
            self.to_tick = TICK;
            self.stage = Stage::Tick;
            self.last = Stop::Tick;
            return true;
        }
        if let Some((tau, i, kind)) = ev.filter(|e| e.0 == t_stop) {
            self.n_rounds += 1;
            self.fire(o, rng, i, kind, tau);
            return false;
        }
        // The window closed with no event left in it: re-bound the next box.
        self.window = None;
        self.stage = Stage::Bound;
        self.last = Stop::WindowEnd;
        false
    }

    fn phase(&self) -> Phase {
        let coord = self.last_coord + 1;
        match self.last {
            Stop::Start => Phase::new("Ready: unit velocities on both axes", Tone::Idle),
            Stop::Bound => Phase::new(
                format!("Window {}: probing |∂Ψ| on a {PROBE}×{PROBE} box", self.n_windows),
                Tone::Active,
            ),
            Stop::Candidates => Phase::new(
                format!("Window {}: {} candidates scheduled", self.n_windows, self.win_cands),
                Tone::Secondary,
            ),
            Stop::Reflect => Phase::new(
                format!("Round: x{coord} reflects at t = {:.2}", self.time),
                Tone::Warning,
            ),
            Stop::Thinned => Phase::new(
                format!("Round: x{coord} candidate thinned away: keeps flying"),
                Tone::Idle,
            ),
            Stop::Stick => Phase::new(
                format!("x{coord} sticks at 0; spell Exp({:.2})", self.kappa),
                Tone::Secondary,
            ),
            Stop::Unstick => Phase::new(format!("x{coord} released after its spell"), Tone::Good),
            Stop::WindowEnd => Phase::new(
                format!("Window {} closed: re-bounding the next box", self.n_windows),
                Tone::Active,
            ),
            Stop::Tick => Phase::new(format!("Position recorded at t = {:.1}", self.time), Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        let i = self.last_coord + 1;
        let here = self.x_at(self.time);
        let (rate, bound) = self.test;
        let said = match self.last {
            Stop::Start => Narration::new(
                "Ready to fly",
                format!("The particle starts at {} with unit velocity ±1 along each coordinate.", at(here)),
                "Zig-Zag moves along diagonals and changes direction by flipping the sign of one coordinate at a time.",
            ),
            Stop::Bound => Narration::new(
                "Bounded the lookahead box",
                "Probed the gradient across the dashed box enclosing every point reachable within window Δ.",
                "Because each coordinate moves at unit speed, the maximum partial derivative in this box bounds its flip rate for the entire window.",
            ),
            Stop::Candidates => Narration::new(
                "Scheduled candidate flips",
                format!("Drew {} candidate event times across the window from the constant box bounds.", self.win_cands),
                "Oversampling candidates from an upper bound lets the sampler thin each event against the exact partial derivative when its time arrives.",
            ),
            Stop::Reflect => Narration::new(
                format!("Flipped velocity of x{i}"),
                format!("At {}, moving along x{i} increased potential energy, so its velocity reversed sign.", at(here)),
                "Only a coordinate moving into lower density can flip, leaving the other coordinate unchanged and producing the zig-zag path.",
            )
            .fact("Keep probability", format!("{:.0}%", 100.0 * rate / bound.max(1e-300))),
            Stop::Thinned => Narration::new(
                "Thinned a candidate flip",
                format!("The candidate flip for x{i} did not pass thinning, so the particle kept moving straight."),
                "Accepting each candidate with probability rate / bound yields exact reflection times.",
            )
            .fact("Keep probability", format!("{:.0}%", 100.0 * rate / bound.max(1e-300))),
            Stop::Stick => Narration::new(
                format!("x{i} stuck at zero"),
                format!("Coordinate x{i} crossed 0 and paused there while the other coordinate kept moving."),
                "Holding a coordinate at zero puts positive probability mass on exact zeros, matching a spike-and-slab prior.",
            ),
            Stop::Unstick => Narration::new(
                format!("Released x{i} from zero"),
                format!("The exponential wait time expired, so x{i} resumed moving with its previous velocity."),
                "The pause duration follows Exp(κ) with mean 1/κ, controlling how much mass sits on the axis.",
            ),
            Stop::WindowEnd => Narration::new(
                "Closed the window",
                "No more events occurred before the end of window Δ.",
                "The next step probes a fresh bounding box around the new position.",
            ),
            Stop::Tick => Narration::new(
                "Recorded a draw",
                format!("At simulation time t = {:.1}, recorded the position {}.", self.time, at(here)),
                "Sampling at fixed time intervals gives unbiased posterior draws, whereas reflection corners concentrate on the walls.",
            ),
        };
        let sign = |v: f64| if v > 0.0 { "+1" } else { "−1" };
        said.fact("Velocity", [0, 1].map(|j| if self.stuck[j] { "0" } else { sign(self.v[j]) }).join(", "))
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Reflections", self.n_reflect.to_string()));
        out.push(Metric::new("Candidates drawn", self.n_candidates.to_string()));
        out.push(Metric::new("Thinned candidates", self.n_thinned.to_string()));
        let checked = self.n_reflect + self.n_thinned;
        let kept = if checked > 0 {
            format!("{:.0}%", 100.0 * self.n_reflect as f64 / checked as f64)
        } else {
            "–".to_string()
        };
        out.push(Metric::new("Candidates kept", kept));
        out.push(Metric::new("Window Δ", format!("{:.3}", self.delta)));
        out.push(Metric::new("Bound violations", self.n_violations.to_string()));
        out.push(Metric::new(
            "Stuck spells",
            format!("{} (κ = {:.2})", self.n_sticks, self.kappa),
        ));
        if self.kappa > 0.0 && self.spell_done > 0 {
            out.push(Metric::new(
                "Mean stuck spell",
                format!(
                    "{:.2} (1/κ = {:.2})",
                    self.spell_sum / self.spell_done as f64,
                    1.0 / self.kappa
                ),
            ));
        }
        let rounds = if self.n_windows > 0 {
            self.n_rounds as f64 / self.n_windows as f64
        } else {
            0.0
        };
        out.push(Metric::new("Rounds per window", format!("{rounds:.1}")));
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let s = self.stage;
        vec![
            (
                "Bound the window box".to_string(),
                if s == Stage::Bound { 1 } else { 2 },
            ),
            (
                "Draw thinned candidates".to_string(),
                match s {
                    Stage::Bound => 0,
                    Stage::Candidates => 1,
                    _ => 2,
                },
            ),
            (
                "Resolve events in causal rounds".to_string(),
                match s {
                    Stage::Bound | Stage::Candidates => 0,
                    Stage::Rounds => 1,
                    Stage::Tick => 2,
                },
            ),
            ("Record a draw".to_string(), if s == Stage::Tick { 1 } else { 0 }),
        ]
    }

    fn scene(&self, s: &mut Scene) {
        let here = self.x_at(self.time);
        if let Some(w) = &self.window {
            // The box the conservative bound was taken on: every path of this window stays in it.
            let [x0, y0, x1, y1] = [w.lo[0], w.lo[1], w.hi[0], w.hi[1]];
            s.dashed(Ink::Frame, &[x0, y0, x1, y0, x1, y1, x0, y1, x0, y0], 1.2, 0.7);
            s.label(
                Ink::Frame,
                [x0, y1],
                format!("box, λ̄ ≤ {:.1}", w.bound[0].max(w.bound[1])),
            );
            // Where the bound still has to cover before the window closes.
            let end = self.x_at(w.t1);
            s.dashed(Ink::Frame, &[here[0], here[1], end[0], end[1]], 1.2, 0.5);
        }
        let mut path = self.corners.clone();
        path.extend_from_slice(&here);
        s.path(Ink::Primary, &path, 1.5, 0.8);
        // Stuck spells: the segment each coordinate traced along its axis while frozen.
        s.segments(Ink::Accept, &self.spells, 3.0, 0.85);
        for i in 0..2 {
            if self.stuck[i] {
                let from = self.spell_from[i];
                s.segments(Ink::Accept, &[from[0], from[1], here[0], here[1]], 3.0, 0.85);
            }
        }
        s.dots(Ink::Ghost, &self.thinned, 2.0, 0.7);
        s.dots(Ink::Focus, &self.reflections, 3.0, 0.95);
        s.dots(Ink::Accept, &self.sticks, 3.5, 0.9);
        // One arrow per coordinate: the unit velocities that make the zig-zag.
        let span = 0.07 * (path.iter().fold(0.0_f64, |m, v| m.max(v.abs())) + 1.0);
        for i in 0..2 {
            if !self.stuck[i] {
                let mut to = here;
                to[i] += span * self.v[i];
                s.arrow(Ink::Focus, here, to, 1.6, 0.95);
            }
        }
        s.marker(Ink::Primary, here, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn run(id: TargetId, params: [f64; 2], seed: u64, steps: usize) -> StickyZigZag {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(seed);
        let mut z = StickyZigZag::new(&o, params, &mut rng);
        for _ in 0..steps {
            z.step(&o, &mut rng);
        }
        z
    }

    #[test]
    fn bounds_hold_at_candidates_and_unit_speed_is_kept() {
        for id in [
            TargetId::Banana,
            TargetId::StiffGaussian,
            TargetId::Funnel,
            TargetId::SpikeSlab,
        ] {
            let z = run(id, [f64::NAN, f64::NAN], 8, 60_000);
            assert!(
                z.v.iter().all(|&s| s == 1.0 || s == -1.0),
                "{id:?}: velocity left {{-1, +1}}: {:?}",
                z.v
            );
            assert!(z.n_reflect > 200, "{id:?}: {} reflections", z.n_reflect);
            assert!(z.n_windows > 100, "{id:?}: {} windows", z.n_windows);
            let checked = z.n_reflect + z.n_thinned;
            let rate = z.n_violations as f64 / checked.max(1) as f64;
            assert!(
                rate < 0.02,
                "{id:?}: the box bound was exceeded at {} of {} candidates",
                z.n_violations,
                checked
            );
        }
    }

    #[test]
    fn stickiness_defaults_on_for_the_spike_and_slab_and_off_elsewhere() {
        let spike = run(TargetId::SpikeSlab, [f64::NAN, f64::NAN], 3, 120_000);
        assert!(spike.n_sticks > 50, "spike and slab: {} sticks", spike.n_sticks);
        assert!(
            spike.spell_done > 50,
            "spike and slab: {} finished spells",
            spike.spell_done
        );
        // Spells are Exp(κ) with κ = 0.5, so their mean is 1/κ = 2.
        let mean = spike.spell_sum / spike.spell_done as f64;
        assert!((mean - 2.0).abs() < 0.4, "mean spell {mean:.2}, want 1/κ = 2");

        // A smooth posterior never sticks on its default settings...
        let plain = run(TargetId::Banana, [f64::NAN, f64::NAN], 3, 40_000);
        assert_eq!(plain.n_sticks, 0, "banana must not stick by default");
        assert!(plain.n_reflect > 200, "banana: {} reflections", plain.n_reflect);

        // ...and sticks as soon as the slider asks for it.
        let asked = run(TargetId::Banana, [f64::NAN, 0.5], 3, 40_000);
        assert!(asked.n_sticks > 20, "κ = 0.5 on banana: {} sticks", asked.n_sticks);
    }
}
