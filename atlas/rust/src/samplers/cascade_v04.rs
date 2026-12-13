//! Numenomics v0.4 · Frozen Transport, driven by the real engine
//! (`cascade_next::sample_guarded`).
//!
//! The atlas does not re-implement any part of the method. One engine call runs a pilot
//! that fits and freezes a transport proposal (Gaussian chart, conditional, radial or
//! grid), validates it away from the typical set, and then runs a Metropolis-corrected
//! production chain in which every draw is a fresh proposal from the frozen map. If no
//! proposal passes its checks the engine falls back to a local-quadratic control chain.
//! The page reveals the engine's trajectory one draw at a time; the readouts (proposal
//! kind, coordinates, accepted moves, refresh behaviour, evaluations) are the engine's
//! own `TransportRun` fields. This sheet is a 2D teaching illustration of the mechanism;
//! quantitative benchmarks live in `apin`, not here.

use crate::core::{DrawKind, Draws, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{Ink, Scene};
use cascade_next::{sample_guarded, Density, Transport, TransportRun};

/// Recent trajectory points kept on the sheet.
const RECENT: usize = 120;

// ============================================================================
// Target adapter
// ============================================================================

/// The atlas posterior as a `cascade-next` [`Density`]. Every call goes through the atlas
/// [`Oracle`], so density and gradient evaluations made inside the engine are counted
/// like any other (a combined density+gradient call costs one evaluation, matching
/// `Oracle::lp_grad`).
struct AtlasDensity<'a> {
    o: &'a Oracle,
}

impl Density for AtlasDensity<'_> {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        if x.len() != 2 || !(x[0].is_finite() && x[1].is_finite()) {
            return f64::NEG_INFINITY;
        }
        match gradient {
            Some(g) if g.len() == 2 => {
                let (lp, gr) = self.o.lp_grad([x[0], x[1]]);
                g[0] = gr[0];
                g[1] = gr[1];
                lp
            }
            _ => self.o.lp([x[0], x[1]]),
        }
    }
}

// ============================================================================
// Replay stages
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Plan,
    Readout,
    Done,
}

fn proposal_name(p: Transport) -> &'static str {
    match p {
        Transport::Gaussian => "Gaussian chart",
        Transport::Conditional => "Conditional",
        Transport::Radial => "Radial",
        Transport::Grid => "Grid",
        Transport::Fallback => "Fallback (local-quadratic control)",
    }
}

/// Coordinates the frozen proposal acts in, as far as the engine reports them: a Gaussian
/// chart proposal is the local-quadratic chart; the fallback is the local-quadratic
/// control chain; the other guarded proposals act directly in θ.
fn coordinates_name(p: Transport) -> &'static str {
    match p {
        Transport::Gaussian => "LocalQuadratic chart",
        Transport::Fallback => "LocalQuadratic control chain",
        _ => "θ (frozen transport)",
    }
}

/// How proposals are refreshed during production: guarded proposals draw a fresh
/// independence proposal for every step; the fallback control chain mixes independence
/// and random-walk moves.
fn refresh_name(p: Transport) -> &'static str {
    match p {
        Transport::Fallback => "mixed independence / random-walk (control chain)",
        _ => "fresh independence proposal every draw",
    }
}

// ============================================================================
// The sampler
// ============================================================================

pub struct CascadeV04 {
    stage: Stage,
    seed: u64,
    count: usize,
    budget: usize,
    run: Option<TransportRun>,
    note: String,
    cursor: usize,
    draws: Draws,
    bounds: [f64; 4],
    phase_label: String,
    phase_tone: Tone,
}

impl CascadeV04 {
    /// `params[0]`: draws to reveal, 50..=4000 (default 1000).
    /// `params[1]`: evaluation budget in thousands (default 45 → 45_000).
    pub fn new(o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Self {
        let count = match params[0].is_finite().then(|| params[0].round() as i64) {
            Some(n) => (n.clamp(50, 4000)) as usize,
            None => 1000,
        };
        let budget = match params[1].is_finite().then(|| params[1].round() as i64) {
            Some(k) => ((k.clamp(10, 60)) as usize) * 1000,
            None => 45_000,
        };
        Self {
            stage: Stage::Plan,
            seed: rng.next_u64(),
            count,
            budget,
            run: None,
            note: String::new(),
            cursor: 0,
            draws: Draws::new(DrawKind::Markov),
            bounds: o.target.bounds(),
            phase_label: "Ready".into(),
            phase_tone: Tone::Idle,
        }
    }

    fn frac(&self, fx: f64, fy: f64) -> [f64; 2] {
        let b = self.bounds;
        [b[0] + fx * (b[1] - b[0]), b[2] + fy * (b[3] - b[2])]
    }

    fn set_phase(&mut self, label: impl Into<String>, tone: Tone) {
        self.phase_label = label.into();
        self.phase_tone = tone;
    }

    fn do_plan(&mut self, o: &Oracle) -> bool {
        let t = AtlasDensity { o };
        match sample_guarded(&t, 2, self.count, self.budget, self.seed) {
            Ok(run) => {
                self.set_phase(
                    format!(
                        "Frozen transport fitted ({}); revealing {} trajectory draws",
                        proposal_name(run.proposal),
                        run.draws.len()
                    ),
                    Tone::Active,
                );
                self.run = Some(run);
                self.stage = Stage::Readout;
                self.cursor = 0;
            }
            Err(f) => {
                self.note = format!("Frozen transport failed ({f:?})");
                self.set_phase(self.note.clone(), Tone::Bad);
                self.stage = Stage::Done;
            }
        }
        false
    }

    fn do_readout(&mut self) -> bool {
        let total = self.run.as_ref().map_or(0, |r| r.draws.len());
        if self.cursor >= total {
            self.stage = Stage::Done;
            self.set_phase("Frozen transport: trajectory complete", Tone::Good);
            return false;
        }
        let p = self.run.as_ref().expect("run").draws[self.cursor].clone();
        self.cursor += 1;
        if p.len() >= 2 && p[0].is_finite() && p[1].is_finite() {
            self.draws.push([p[0], p[1]], 1.0);
        }
        self.set_phase(format!("Trajectory: draw {}/{}", self.cursor, total), Tone::Active);
        true
    }
}

impl Sampler for CascadeV04 {
    fn step(&mut self, o: &Oracle, _rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Plan => self.do_plan(o),
            Stage::Readout => self.do_readout(),
            Stage::Done => false,
        }
    }

    fn phase(&self) -> Phase {
        Phase::new(self.phase_label.clone(), self.phase_tone)
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn halted(&self) -> bool {
        self.stage == Stage::Done
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        match &self.run {
            Some(r) => {
                out.push(Metric::new("Proposal", proposal_name(r.proposal).to_string()));
                out.push(Metric::new("Coordinates", coordinates_name(r.proposal).to_string()));
                out.push(Metric::new("Accepted", format!("{} / {}", r.accepted, r.draws.len())));
                out.push(Metric::new("Evaluations", r.evaluations.to_string()));
                out.push(Metric::new("Refresh", refresh_name(r.proposal).to_string()));
            }
            None => {
                if !self.note.is_empty() {
                    out.push(Metric::new("Note", self.note.clone()));
                }
            }
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let names = ["Pilot fit", "Frozen transport", "Readout"];
        names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let s = match self.stage {
                    Stage::Plan => {
                        if i == 0 {
                            1
                        } else {
                            0
                        }
                    }
                    Stage::Readout => {
                        if i == 2 {
                            1
                        } else {
                            2
                        }
                    }
                    Stage::Done => {
                        if self.run.is_none() {
                            // The engine failed during the pilot fit.
                            if i == 0 {
                                2
                            } else {
                                3
                            }
                        } else {
                            2
                        }
                    }
                };
                (n.to_string(), s)
            })
            .collect()
    }

    fn scene(&self, s: &mut Scene) {
        // Recent trajectory as a path, running mean ringed.
        let n = self.draws.len();
        if n >= 2 {
            let start = n.saturating_sub(RECENT);
            let xy: Vec<f64> = self.draws.xyw.chunks_exact(3).skip(start).flat_map(|c| [c[0], c[1]]).collect();
            s.path(Ink::Secondary, &xy, 1.2, 0.7);
        }
        if n >= 1 {
            let mut mean = [0.0f64; 2];
            for c in self.draws.xyw.chunks_exact(3) {
                mean[0] += c[0];
                mean[1] += c[1];
            }
            mean[0] /= n as f64;
            mean[1] /= n as f64;
            if mean.iter().all(|v| v.is_finite()) {
                s.ring(Ink::Accept, mean, 5.0, 0.85);
            }
            if let Some(last) = self.draws.xyw.chunks_exact(3).last() {
                s.ring(Ink::Focus, [last[0], last[1]], 4.0, 0.8);
            }
            if let Some(r) = &self.run {
                s.label(
                    Ink::Frame,
                    self.frac(0.03, 0.95),
                    format!("Frozen transport · {}", proposal_name(r.proposal)),
                );
            }
        } else if !self.note.is_empty() {
            s.label(Ink::Reject, self.frac(0.03, 0.92), "Frozen transport failed — see Note");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn run_to_done(id: TargetId, params: [f64; 2]) -> (Oracle, CascadeV04) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(11);
        let mut s = CascadeV04::new(&o, params, &mut rng);
        let mut guard = 0;
        while s.stage != Stage::Done && guard < 200_000 {
            s.step(&o, &mut rng);
            guard += 1;
        }
        (o, s)
    }

    #[test]
    fn banana_reveals_the_trajectory() {
        let (_, s) = run_to_done(TargetId::Banana, [f64::NAN, f64::NAN]);
        let run = s.run.as_ref().unwrap_or_else(|| panic!("no trajectory ({})", s.note));
        assert_eq!(s.stage, Stage::Done);
        assert_eq!(s.draws.len(), run.draws.len());
        assert!(s.draws.xyw.iter().all(|v| v.is_finite()));
        println!(
            "banana v0.4: proposal={} accepted={}/{} evals={}",
            proposal_name(run.proposal),
            run.accepted,
            run.draws.len(),
            run.evaluations
        );
    }
}
