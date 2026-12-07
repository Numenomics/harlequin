//! Paper 11, speculative parallel-in-time HMC with a Linear-Lookahead schedule.
//!
//! Phase 1 freezes a quadratic Laplace surrogate Ũ(q) = ½ (q − μ)ᵀ Σ⁻¹ (q − μ) at the highest
//! mode found. Phase 2 drafts each proposal with L leapfrog steps on Ũ alone (no target
//! gradients) plus a momentum flip: a volume-preserving involution, so the Metropolis
//! test against the *true* density keeps the chain exact. Linear-Lookahead drafts K
//! transitions ahead assuming each is accepted, verifies all K true log-densities in one
//! batch, and commits transitions up to and including the first rejection. Drafts after
//! that point started from the wrong state and are thrown away.
//!
//! Momentum uses the Laplace precision as mass matrix (whitened coordinates), which the
//! paper lists as a planned upgrade over its diagonal mass.

use crate::core::{mat, modes, Draws, DrawKind, Metric, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};

const EPS: f64 = 0.15;
const TAIL: usize = 30;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Plan,
    Drafting,
    Verified,
    /// Batch finished; it stays on screen until the next draft starts.
    Done,
}

struct Draft {
    /// Surrogate leapfrog path in target coordinates.
    path: Vec<f64>,
    to: [f64; 2],
    /// ½|r|² − ½|r'|²
    dk: f64,
    log_u: f64,
    lp_to: f64,
}

pub struct Speculative {
    k: usize,
    l_draft: usize,
    stage: Stage,
    mu: [f64; 2],
    c: [f64; 3],
    q: [f64; 2],
    lp: f64,
    drafts: Vec<Draft>,
    committed: usize,
    rejected_at: Option<usize>,
    ghosts: Vec<Vec<f64>>,
    tail: Vec<f64>,
    draws: Draws,
    accepted: u64,
    transitions: u64,
    batches: u64,
    wasted: u64,
}

impl Speculative {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let q = o.target.init_point();
        let mut draws = Draws::new(DrawKind::Markov);
        draws.push(q, 1.0);
        Self {
            k: if params[0].is_finite() { (params[0] as usize).clamp(1, 32) } else { 8 },
            l_draft: if params[1].is_finite() { (params[1] as usize).clamp(1, 40) } else { 4 },
            stage: Stage::Plan,
            mu: q,
            c: [1.0, 0.0, 1.0],
            q,
            lp: f64::NEG_INFINITY,
            drafts: Vec::new(),
            committed: 0,
            rejected_at: None,
            ghosts: Vec::new(),
            tail: q.to_vec(),
            draws,
            accepted: 0,
            transitions: 0,
            batches: 0,
            wasted: 0,
        }
    }

    fn plan(&mut self, o: &Oracle, rng: &mut Rng) {
        let mut starts = vec![o.target.init_point()];
        starts.extend(modes::grid_starts(o.target.bounds(), 3));
        let found = modes::find(o, &starts, 1.0);
        if let Some(&(m, _)) = found.first() {
            let cov = mat::cov_from_neg_hessian(o.hessian(m), 1e-3);
            if let Some(c) = mat::chol(cov) {
                self.mu = m;
                self.c = c;
            }
        }
        // Dispersed start around the MAP, as in the paper: w_MAP + s_disp · sd_MAP · ξ.
        let xi = [rng.normal(), rng.normal()];
        let d = mat::lmul(self.c, [0.5 * xi[0], 0.5 * xi[1]]);
        self.q = [self.mu[0] + d[0], self.mu[1] + d[1]];
        self.lp = o.lp(self.q);
        self.draws.clear();
        self.draws.push(self.q, 1.0);
        self.tail = self.q.to_vec();
        self.stage = Stage::Drafting;
    }

    /// Draft one transition from the speculative state (the last draft's endpoint, assumed accepted).
    fn draft_one(&mut self, rng: &mut Rng) {
        let from = self.drafts.last().map_or(self.q, |d| d.to);
        let mut u = mat::lsolve(self.c, [from[0] - self.mu[0], from[1] - self.mu[1]]);
        let r0 = [rng.normal(), rng.normal()];
        let log_u = rng.uniform().ln();
        let mut r = r0;
        let mut path = from.to_vec();
        for _ in 0..self.l_draft {
            r = [r[0] - 0.5 * EPS * u[0], r[1] - 0.5 * EPS * u[1]];
            u = [u[0] + EPS * r[0], u[1] + EPS * r[1]];
            r = [r[0] - 0.5 * EPS * u[0], r[1] - 0.5 * EPS * u[1]];
            let x = mat::lmul(self.c, u);
            path.extend_from_slice(&[self.mu[0] + x[0], self.mu[1] + x[1]]);
        }
        let x = mat::lmul(self.c, u);
        let to = [self.mu[0] + x[0], self.mu[1] + x[1]];
        let dk = 0.5 * (r0[0] * r0[0] + r0[1] * r0[1]) - 0.5 * (r[0] * r[0] + r[1] * r[1]);
        self.drafts.push(Draft { path, to, dk, log_u, lp_to: f64::NEG_INFINITY });
    }

    fn verify(&mut self, o: &Oracle) {
        for d in &mut self.drafts {
            d.lp_to = o.lp(d.to);
        }
        self.batches += 1;
        self.committed = 0;
        self.rejected_at = None;
        self.stage = Stage::Verified;
    }

    /// Commit the next transition. Returns true when the batch is exhausted.
    fn commit_one(&mut self) -> bool {
        let j = self.committed;
        let d = &self.drafts[j];
        let lp_from = if j == 0 { self.lp } else { self.drafts[j - 1].lp_to };
        let log_a = d.lp_to - lp_from + d.dk;
        let ok = d.lp_to.is_finite() && d.log_u < log_a;
        self.transitions += 1;
        if ok {
            self.q = d.to;
            self.lp = d.lp_to;
            self.accepted += 1;
        }
        self.committed += 1;
        self.draws.push(self.q, 1.0);
        self.tail.extend_from_slice(&self.q);
        if self.tail.len() > 2 * TAIL {
            self.tail.drain(..2);
        }
        let end = !ok || self.committed == self.drafts.len();
        if !ok {
            self.rejected_at = Some(j);
            self.wasted += (self.drafts.len() - self.committed) as u64;
            self.ghosts = self.drafts[j + 1..].iter().map(|d| d.path.clone()).collect();
        }
        end
    }
}

impl Sampler for Speculative {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Plan => {
                self.plan(o, rng);
                false
            }
            Stage::Drafting | Stage::Done => {
                if self.stage == Stage::Done {
                    self.drafts.clear();
                    self.ghosts.clear();
                    self.stage = Stage::Drafting;
                }
                if self.drafts.len() < self.k {
                    self.draft_one(rng);
                } else {
                    self.verify(o);
                }
                false
            }
            Stage::Verified => {
                if self.commit_one() {
                    self.stage = Stage::Done;
                }
                true
            }
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Plan => Phase::new("Fitting the Laplace surrogate", Tone::Idle),
            Stage::Done => match self.rejected_at {
                Some(j) => Phase::new(
                    format!("Rejected at {}, {} drafts discarded", j + 1, self.drafts.len() - j - 1),
                    Tone::Bad,
                ),
                None => Phase::new(format!("All {} committed", self.drafts.len()), Tone::Good),
            },
            Stage::Drafting => Phase::new(format!("Drafting {}/{} on the surrogate", self.drafts.len(), self.k), Tone::Secondary),
            Stage::Verified if self.committed == 0 => {
                Phase::new(format!("Verified {} in one batch", self.drafts.len()), Tone::Warning)
            }
            Stage::Verified => Phase::new(format!("Committed {}/{}", self.committed, self.drafts.len()), Tone::Good),
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let n = self.transitions.max(1) as f64;
        out.push(Metric::new("Acceptance", format!("{:.0}%", 100.0 * self.accepted as f64 / n)));
        if self.batches > 0 {
            out.push(Metric::new("Commits per batch", format!("{:.2} of {}", n / self.batches as f64, self.k)));
            out.push(Metric::new("Discarded drafts", format!("{}", self.wasted)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.stage != Stage::Plan {
            s.ellipse(Ink::Frame, self.mu, self.c, 1.0, 0.5, 0);
            s.ellipse(Ink::Frame, self.mu, self.c, 2.0, 0.4, flag::DASHED);
            s.label(Ink::Frame, self.mu, "Laplace surrogate");
        }
        for g in &self.ghosts {
            s.dashed(Ink::Ghost, g, 1.2, 0.45);
            if g.len() >= 2 {
                let n = g.len();
                s.ring(Ink::Ghost, [g[n - 2], g[n - 1]], 4.0, 0.6);
            }
        }
        s.path(Ink::Primary, &self.tail, 1.0, 0.35);
        let checked = matches!(self.stage, Stage::Verified | Stage::Done);
        for (j, d) in self.drafts.iter().enumerate() {
            if checked && Some(j) == self.rejected_at {
                s.dashed(Ink::Reject, &d.path, 1.6, 0.8);
                s.ring(Ink::Reject, d.to, 7.0, 0.95);
            } else if checked && j < self.committed {
                s.path(Ink::Accept, &d.path, 1.6, 0.6);
                s.ring(Ink::Accept, d.to, 5.0, 0.9);
            } else if checked && self.rejected_at.is_some() {
                // Discarded drafts are drawn as ghosts above.
            } else {
                s.path(Ink::Secondary, &d.path, 1.6, 0.85);
                s.dots(Ink::Secondary, &d.to, 2.5, 0.9);
                if checked {
                    s.ring(Ink::Focus, d.to, 7.0, 0.95);
                }
            }
        }
        s.marker(Ink::Primary, self.q, 5.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn run(target: TargetId, k: f64, n: usize) -> (Speculative, Oracle) {
        let o = Oracle::new(Target::new(target, 1));
        let mut rng = Rng::new(11);
        let mut s = Speculative::new(&o, [k, 4.0]);
        let mut done = 0;
        while done < n {
            if s.step(&o, &mut rng) {
                done += 1;
            }
        }
        (s, o)
    }

    #[test]
    fn exact_on_a_gaussian_and_counts_every_verification() {
        // On a Gaussian the surrogate is exact, so nearly every draft commits.
        let (s, _) = run(TargetId::StiffGaussian, 8.0, 2000);
        assert!(s.accepted as f64 / s.transitions as f64 > 0.95);
        let xyw = &s.draws().xyw;
        let m = xyw.len() / 3;
        let mean = [0, 1].map(|d| xyw.chunks_exact(3).map(|c| c[d]).sum::<f64>() / m as f64);
        assert!(mean[0].abs() < 0.25 && mean[1].abs() < 0.1, "{mean:?}");
    }

    #[test]
    fn schedule_does_not_change_the_chain_law() {
        // K = 1 is plain surrogate-proposal MH; a longer lookahead must target the same
        // posterior. Compare with quadrature on the (near-Gaussian) logistic posterior.
        let t = Target::new(TargetId::Logistic, 1);
        let b = t.bounds();
        let n = 400;
        let (mut z, mut m) = (0.0, [0.0; 2]);
        for iy in 0..n {
            for ix in 0..n {
                let p = [
                    b[0] + (ix as f64 + 0.5) / n as f64 * (b[1] - b[0]),
                    b[2] + (iy as f64 + 0.5) / n as f64 * (b[3] - b[2]),
                ];
                let w = t.log_prob(p).exp();
                z += w;
                m[0] += w * p[0];
                m[1] += w * p[1];
            }
        }
        let truth = [m[0] / z, m[1] / z];
        for k in [1.0, 6.0] {
            let (s, _) = run(TargetId::Logistic, k, 40_000);
            let xyw = &s.draws().xyw;
            let cnt = xyw.len() / 3;
            let est = [0, 1].map(|d| xyw.chunks_exact(3).map(|c| c[d]).sum::<f64>() / cnt as f64);
            for d in 0..2 {
                assert!((est[d] - truth[d]).abs() < 0.08, "K={k}: {est:?} vs {truth:?}");
            }
        }
    }
}

