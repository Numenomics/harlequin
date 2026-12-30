//! Recover the trajectories behind a finished Hamiltonian run from the evaluations it made.
//!
//! The Cascade engine returns draws, not the leapfrog states between them. It does ask the
//! target for a gradient at every one of those states, in order. After warmup the step size `h`
//! and the metric `M` are frozen, so with `A = h² M⁻¹` and `v = h M⁻¹ p` each state fixes the next:
//!
//! ```text
//! v½ = v + (s/2) A ∇log π(q),   q' = q + s v½,   v' = v½ + (s/2) A ∇log π(q')
//! ```
//!
//! where `s = ±2⁻ᵏ` is the direction and the WALNUTS halving level. [`recover`] measures `A` once,
//! predicts every evaluation and keeps the result only if all of them match: no evaluation may
//! be left over and every draw must be a state of its own trajectory. The page therefore never
//! shows a state that the engine did not visit.
//!
//! With a funnel map, these are steps in the coordinates of the map. A drift is straight there
//! and bends in the plot, so each step also carries the curve that it follows on the page.

use numenomics_cascade::cascade::engine::SubspaceFunnel;

/// One gradient call: where, and what the target answered.
#[derive(Clone, Copy, Debug)]
pub struct Eval {
    pub x: [f64; 2],
    pub lp: f64,
    pub g: [f64; 2],
}

/// A visited state in target coordinates with its potential and kinetic energy in the
/// coordinates of the kernel.
#[derive(Clone, Copy, Debug)]
pub struct Visit {
    pub x: [f64; 2],
    pub u: f64,
    pub k: f64,
}

#[derive(Clone, Debug)]
pub enum Move {
    /// A leapfrog step of size `h / 2^level` that extends the trajectory at one end. `drift` is
    /// the curve to the new state: that state alone if the curve is a straight line.
    Step {
        forward: bool,
        level: u8,
        to: Visit,
        drift: Vec<[f64; 2]>,
    },
    /// A step tried at `level` whose energy error was too large, as a curve from its start.
    /// WALNUTS halves it and retries.
    Coarse { level: u8, path: Vec<[f64; 2]> },
}

/// Everything one transition did.
#[derive(Clone, Debug)]
pub struct Orbit {
    pub start: Visit,
    pub moves: Vec<Move>,
    /// The state that the transition selected, before a symmetry moves the draw to another copy.
    pub chosen: [f64; 2],
}

/// The orbits behind `draws`, or `None` if the evaluations are not exactly explained by leapfrog
/// steps in one of the `charts`. `warmup` holds the evaluations before production, among which the
/// chain's first state is found, and `max_halvings` is the WALNUTS cap.
pub fn recover(
    warmup: &[Eval],
    production: &[Eval],
    draws: &[[f64; 2]],
    max_halvings: u8,
    charts: &[Vec<SubspaceFunnel>],
) -> Option<Vec<Orbit>> {
    charts.iter().find_map(|chart| {
        let states: Vec<State> = production.iter().map(|e| State::pull(e, chart)).collect();
        metrics(&states).into_iter().find_map(|a| {
            let reader = Reader {
                a,
                chart,
                states: &states,
                max_halvings,
            };
            // Warmup ends in the state that production starts from, so look from the back.
            warmup
                .iter()
                .rev()
                .take(MAX_STARTS)
                .find_map(|e| reader.read(State::pull(e, chart), draws))
        })
    })
}

const MAX_STARTS: usize = 4000;
/// Largest relative error of a predicted step. Rounding stays far below it, and a step to any
/// other state is off by order one.
const MATCH: f64 = 1e-5;
/// Straight pieces in the curve of a mapped drift.
const BENDS: usize = 12;

/// An evaluation in the coordinates of the kernel.
#[derive(Clone, Copy)]
struct State {
    x: [f64; 2],
    q: [f64; 2],
    lp: f64,
    g: [f64; 2],
}

impl State {
    fn pull(e: &Eval, chart: &[SubspaceFunnel]) -> Self {
        let mut s = State {
            x: e.x,
            q: e.x,
            lp: e.lp,
            g: e.g,
        };
        for f in chart {
            let w = f.inverse(&s.q);
            let mut back = [0.0; 2];
            s.lp += f.forward_into(&w, &mut back);
            let mut g = [0.0; 2];
            f.pullback_grad_into(&w, &s.g, &mut g);
            s.q = [w[0], w[1]];
            s.g = g;
        }
        s
    }
}

/// A state with its velocity `h M⁻¹ p`.
#[derive(Clone, Copy)]
struct Node {
    at: State,
    v: [f64; 2],
}

/// The symmetric matrix `A = h² M⁻¹` as `[a00, a01, a11]`.
type Sym = [f64; 3];

fn mul(a: Sym, g: [f64; 2]) -> [f64; 2] {
    [a[0] * g[0] + a[1] * g[1], a[1] * g[0] + a[2] * g[1]]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

/// Candidates for `A`, largest first. Four evaluations in a row along one direction give two
/// equations `q₊ − 2q + q₋ = A g` in two components each, one more than `A` has unknowns, so a
/// window that spans a turn or a new trajectory betrays itself. Halved steps give `A / 4ᵏ`.
fn metrics(states: &[State]) -> Vec<Sym> {
    let mut found: Vec<(Sym, f64)> = Vec::new();
    for w in states.windows(4).take(6000) {
        if w.iter().any(|s| !s.lp.is_finite()) {
            continue;
        }
        let bend = |i: usize| {
            let (a, b, c) = (w[i - 1].q, w[i].q, w[i + 1].q);
            [a[0] - 2.0 * b[0] + c[0], a[1] - 2.0 * b[1] + c[1]]
        };
        let (g, k) = (w[1].g, w[2].g);
        let (r, s) = (bend(1), bend(2));
        let det = g[0] * k[1] - g[1] * k[0];
        let spread = det.abs() / (norm(g) * norm(k)).max(f64::MIN_POSITIVE);
        if spread < 1e-3 {
            continue;
        }
        // Rows of `A` from the two bends. They agree on the off-diagonal entry iff `A` is symmetric.
        let row = |j: usize| [(r[j] * k[1] - s[j] * g[1]) / det, (s[j] * g[0] - r[j] * k[0]) / det];
        let (p, q) = (row(0), row(1));
        let size = p[0].abs() + q[1].abs();
        if (p[1] - q[0]).abs() > 1e-6 * size || p[0] <= 0.0 || p[0] * q[1] <= p[1] * q[0] {
            continue;
        }
        let a = [p[0], 0.5 * (p[1] + q[0]), q[1]];
        let near = |b: &Sym| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4 * size);
        match found.iter_mut().find(|(b, _)| near(b)) {
            Some(known) if known.1 < spread => *known = (a, spread),
            Some(_) => {}
            None => found.push((a, spread)),
        }
    }
    found.sort_by(|a, b| (b.0[0] + b.0[2]).total_cmp(&(a.0[0] + a.0[2])));
    found.truncate(12);
    found.into_iter().map(|(a, _)| a).collect()
}

struct Reader<'a> {
    a: Sym,
    chart: &'a [SubspaceFunnel],
    states: &'a [State],
    max_halvings: u8,
}

/// The evaluations contradict the model.
struct Mismatch;

impl Reader<'_> {
    fn read(&self, first: State, draws: &[[f64; 2]]) -> Option<Vec<Orbit>> {
        let mut i = 0;
        let mut start = first;
        let mut orbits = Vec::with_capacity(draws.len());
        for draw in draws {
            let (orbit, chosen) = self.orbit(&mut i, start, *draw).ok()?;
            orbits.push(orbit);
            start = chosen;
        }
        (i == self.states.len()).then_some(orbits)
    }

    fn drift(&self, from: &Node, s: f64) -> [f64; 2] {
        let k = mul(self.a, from.at.g);
        let step = |j: usize| from.at.q[j] + s * (from.v[j] + 0.5 * s * k[j]);
        [step(0), step(1)]
    }

    /// Whether the evaluation at `i` is the step `s` from `from`.
    fn follows(&self, i: usize, from: &Node, s: f64) -> bool {
        self.states.get(i).is_some_and(|to| {
            let miss = norm(sub(self.drift(from, s), to.q));
            miss <= MATCH * norm(sub(to.q, from.at.q)) + 1e-11 * (1.0 + norm(to.q))
        })
    }

    /// The velocity at `to` from the measured displacement, so errors do not add up.
    fn land(&self, from: &Node, s: f64, to: State) -> Node {
        let k = mul(self.a, to.g);
        let v = |j: usize| (to.q[j] - from.at.q[j]) / s + 0.5 * s * k[j];
        Node {
            at: to,
            v: [v(0), v(1)],
        }
    }

    /// The curve that the plot shows for a drift between two states, without its first point.
    fn curve(&self, from: &State, to: &State) -> Vec<[f64; 2]> {
        if self.chart.is_empty() {
            return vec![to.x];
        }
        let between = |i: usize| {
            let t = i as f64 / BENDS as f64;
            let q = [0, 1].map(|j| from.q[j] + t * (to.q[j] - from.q[j]));
            self.chart.iter().rev().fold(q, |w, f| {
                let mut x = [0.0; 2];
                f.forward_into(&w, &mut x);
                x
            })
        };
        (1..BENDS).map(between).chain([to.x]).collect()
    }

    fn visit(&self, n: &Node) -> Visit {
        // K = ½ pᵀ M⁻¹ p = ½ vᵀ A⁻¹ v
        let [a, b, c] = self.a;
        let [x, y] = n.v;
        let k = 0.5 * (c * x * x - 2.0 * b * x * y + a * y * y) / (a * c - b * b);
        Visit {
            x: n.at.x,
            u: -n.at.lp,
            k,
        }
    }

    /// `2^level` steps of size `s / 2^level`. `None` if the density vanishes on the way.
    fn trial(&self, i: &mut usize, from: Node, s: f64, level: u8) -> Result<Option<Vec<Node>>, Mismatch> {
        let n = 1usize << level;
        let s = s / n as f64;
        let mut path = Vec::with_capacity(n);
        let mut at = from;
        for _ in 0..n {
            if !self.follows(*i, &at, s) {
                return Err(Mismatch);
            }
            let to = self.states[*i];
            *i += 1;
            if !to.lp.is_finite() {
                return Ok(None);
            }
            at = self.land(&at, s, to);
            path.push(at);
        }
        Ok(Some(path))
    }

    /// One orbit step: trials at finer and finer levels, then for a halved step the coarser
    /// trials back from its end, which give the probability of the reverse move.
    fn macro_step(&self, i: &mut usize, from: Node, s: f64, moves: &mut Vec<Move>) -> Result<Option<Node>, Mismatch> {
        let forward = s > 0.0;
        for level in 0..=self.max_halvings {
            let path = self.trial(i, from, s, level)?;
            let finer = level < self.max_halvings && self.follows(*i, &from, s / f64::from(2u32 << level));
            let Some(path) = path else { continue };
            if finer {
                let mut curve = vec![from.at.x];
                let mut at = &from;
                for to in &path {
                    curve.extend(self.curve(&at.at, &to.at));
                    at = to;
                }
                moves.push(Move::Coarse { level, path: curve });
                continue;
            }
            let end = path[path.len() - 1];
            for back in 0..level {
                self.trial(i, end, -s, back)?;
            }
            let mut at = &from;
            for to in &path {
                let drift = self.curve(&at.at, &to.at);
                moves.push(Move::Step {
                    forward,
                    level,
                    to: self.visit(to),
                    drift,
                });
                at = to;
            }
            return Ok(Some(end));
        }
        Ok(None)
    }

    fn orbit(&self, i: &mut usize, start: State, draw: [f64; 2]) -> Result<(Orbit, State), Mismatch> {
        // The first step is always tried whole, so it reveals the momentum. Which way it went
        // does not matter: an orbit is the same set of states run backwards.
        let first = self.states.get(*i).ok_or(Mismatch)?;
        let k = mul(self.a, start.g);
        let d = sub(first.q, start.q);
        let root = Node {
            at: start,
            v: [d[0] - 0.5 * k[0], d[1] - 0.5 * k[1]],
        };
        let (mut back, mut front) = (root, root);
        let mut seen = vec![start];
        let mut moves = Vec::new();
        'tree: for depth in 0..usize::BITS {
            let forward = self.follows(*i, &front, 1.0);
            if !forward && !self.follows(*i, &back, -1.0) {
                break;
            }
            let s = if forward { 1.0 } else { -1.0 };
            for _ in 0..1usize << depth {
                let end = if forward { &mut front } else { &mut back };
                // A turn inside the subtree stops it early.
                if !self.follows(*i, end, s) {
                    break 'tree;
                }
                match self.macro_step(i, *end, s, &mut moves)? {
                    Some(to) => *end = to,
                    None => break 'tree,
                }
                seen.push(end.at);
            }
        }
        let chosen = *seen
            .iter()
            .find(|s| s.x == draw)
            .or_else(|| seen.iter().find(|s| is_copy(s.x, draw)))
            .ok_or(Mismatch)?;
        Ok((
            Orbit {
                start: self.visit(&root),
                moves,
                chosen: chosen.x,
            },
            chosen,
        ))
    }
}

/// Whether a signed permutation of the coordinates maps `a` to `b`.
fn is_copy(a: [f64; 2], b: [f64; 2]) -> bool {
    let near = |x: f64, y: f64| (x.abs() - y.abs()).abs() <= 1e-12 * (1.0 + x.abs());
    (near(a[0], b[0]) && near(a[1], b[1])) || (near(a[0], b[1]) && near(a[1], b[0]))
}
