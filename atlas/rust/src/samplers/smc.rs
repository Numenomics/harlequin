//! Tempered sequential Monte Carlo (Del Moral, Doucet & Jasra 2006), the algorithm behind
//! BlackJAX's `adaptive_tempered_smc` in the Eval suite. This is the atlas's own 2D version.
//!
//! A cloud of N particles starts from a broad reference `q₀` and follows the geometric path
//! `π_β ∝ q₀^(1−β) π^β` from β = 0 to β = 1. Each temperature runs four moves:
//!
//! 1. **Temper.** Bisect for the largest β whose conditional ESS is still a set share of N.
//! 2. **Reweight.** Multiply each weight by `(π / q₀)^Δβ`. The mean multiplier estimates the
//!    ratio of normalising constants, so its log accumulates into `log Ẑ`.
//! 3. **Resample.** When the ESS falls below N / 2, systematic resampling copies heavy particles
//!    and drops light ones. Weights reset only when this happens.
//! 4. **Move.** Random-walk Metropolis sweeps that leave `π_β` invariant spread the copies out.
//!
//! The proposal covariance is the cloud's own, frozen for the temperature. That reuse, and
//! the adaptive temperatures, make a finite cloud slightly biased. At β = 1 the weighted cloud is
//! published and an independent run starts. Runs pool with weight `Ẑ`.
//!
//! `q₀` mixes a Gaussian with a Cauchy component. Without that heavy tail the weights
//! `π / q₀` would be unbounded on the Student-t target.

use crate::core::{at, mat, Chart, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::psis_is::{kish_ess_log, log_sum_exp, push_log_weighted};
use crate::scene::{flag, Ink, Scene};
use crate::targets::log_add_exp;
use std::f64::consts::TAU;

/// Resample when the ESS falls below this share of the particles.
const RESAMPLE_BELOW: f64 = 0.5;
/// Proposal scales of the sweeps, relative to `2.38 / √d` times the cloud's spread. The small
/// ones keep moving when the cloud covers several modes and its covariance is far too wide.
const SWEEPS: [f64; 3] = [1.0, 0.3, 0.1];
/// Share of the reference drawn from its Cauchy component.
const HEAVY: f64 = 0.1;

const STAGES: [&str; 5] = [
    "Draw the reference cloud",
    "Choose the next β",
    "Reweight",
    "Resample if needed",
    "Move the particles",
];

/// The move that just happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    Nothing,
    Reference,
    Temper,
    Reweight,
    Resampled,
    KeptWeights,
    Moved(usize),
    Published,
}

#[derive(Clone, Copy, Debug)]
struct Particle {
    x: [f64; 2],
    /// `log π(x)`, unnormalised.
    lp: f64,
    /// `log q₀(x)`, normalised.
    lq: f64,
    /// Normalised log-weight: `log Σ exp(lw) = 0`.
    lw: f64,
}

impl Particle {
    /// `log π_β` up to a constant.
    fn tempered(&self, beta: f64) -> f64 {
        if beta == 0.0 {
            self.lq
        } else {
            (1.0 - beta) * self.lq + beta * self.lp
        }
    }

    /// Log-weight multiplier for a step of size `db`.
    fn increment(&self, db: f64) -> f64 {
        let v = db * (self.lp - self.lq);
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v
        }
    }
}

/// Indices chosen by systematic resampling: one uniform `u ∈ [0, 1)` places N evenly spaced
/// pointers on the cumulative weights, so particle i gets ⌊N wᵢ⌋ or ⌈N wᵢ⌉ copies.
fn systematic(weights: &[f64], u: f64) -> Vec<usize> {
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    let mut out = Vec::with_capacity(n);
    let (mut i, mut acc) = (0, weights[0] / total);
    for k in 0..n {
        let pointer = (k as f64 + u) / n as f64;
        while pointer >= acc && i + 1 < n {
            i += 1;
            acc += weights[i] / total;
        }
        out.push(i);
    }
    out
}

pub struct Smc {
    n: usize,
    cess_share: f64,
    centre: [f64; 2],
    scale: [f64; 2],
    cloud: Vec<Particle>,
    did: Did,
    beta: f64,
    next_beta: f64,
    ess: f64,
    /// ESS just before the last resampling.
    ess_before: f64,
    chol: [f64; 3],
    mean: [f64; 2],
    // What the last move changed, for the picture.
    before: Vec<[f64; 2]>,
    copies: Vec<usize>,
    accepted: usize,
    ladder: Vec<f64>,
    log_z: f64,
    log_z_runs: Vec<f64>,
    resamplings: usize,
    draws: Draws,
    reference: f64,
    error: Option<String>,
}

impl Smc {
    /// `params[0]`: particles; `params[1]`: conditional ESS kept per temperature step.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let b = o.target.bounds();
        Self {
            n: if params[0].is_finite() {
                params[0].round().clamp(32.0, 1024.0) as usize
            } else {
                256
            },
            cess_share: if params[1].is_finite() {
                params[1].clamp(0.2, 0.95)
            } else {
                0.6
            },
            centre: [0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])],
            scale: [0.22 * (b[1] - b[0]), 0.22 * (b[3] - b[2])],
            cloud: Vec::new(),
            did: Did::Nothing,
            beta: 0.0,
            next_beta: 0.0,
            ess: 0.0,
            ess_before: 0.0,
            chol: [1.0, 0.0, 1.0],
            mean: [0.0; 2],
            before: Vec::new(),
            copies: Vec::new(),
            accepted: 0,
            ladder: Vec::new(),
            log_z: 0.0,
            log_z_runs: Vec::new(),
            resamplings: 0,
            draws: Draws::new(DrawKind::Weighted),
            reference: f64::NEG_INFINITY,
            error: None,
        }
    }

    fn log_q0(&self, x: [f64; 2]) -> f64 {
        let r2 = (0..2).map(|i| ((x[i] - self.centre[i]) / self.scale[i]).powi(2)).sum::<f64>();
        let norm = -(TAU * self.scale[0] * self.scale[1]).ln();
        norm + log_add_exp((1.0 - HEAVY).ln() - 0.5 * r2, HEAVY.ln() - 1.5 * r2.ln_1p())
    }

    fn sample_q0(&self, rng: &mut Rng) -> [f64; 2] {
        // A bivariate Cauchy is a Gaussian divided by an independent |N(0, 1)|.
        let stretch = if rng.uniform() < HEAVY {
            1.0 / rng.normal().abs().max(1e-12)
        } else {
            1.0
        };
        [0, 1].map(|i| self.centre[i] + self.scale[i] * stretch * rng.normal())
    }

    fn start_run(&mut self, o: &Oracle, rng: &mut Rng) {
        let lw = -(self.n as f64).ln();
        self.cloud = (0..self.n)
            .map(|_| {
                let x = self.sample_q0(rng);
                Particle { x, lp: o.lp(x), lq: self.log_q0(x), lw }
            })
            .collect();
        self.beta = 0.0;
        self.next_beta = 0.0;
        self.log_z = 0.0;
        self.resamplings = 0;
        self.ess = self.n as f64;
        self.ladder = vec![0.0, 1.0];
        self.before.clear();
        self.copies.clear();
        self.did = Did::Reference;
    }

    /// Conditional ESS of a step of size `db`, as a share of N (Zhou, Johansen & Aston 2016).
    /// Zero-allocation 2-pass scalar computation.
    fn cess(&self, db: f64) -> f64 {
        let mut m1 = f64::NEG_INFINITY;
        let mut m2 = f64::NEG_INFINITY;
        for p in &self.cloud {
            let inc = p.increment(db);
            let a = p.lw + inc;
            let b = p.lw + 2.0 * inc;
            if a > m1 {
                m1 = a;
            }
            if b > m2 {
                m2 = b;
            }
        }
        if !m1.is_finite() || !m2.is_finite() {
            return 0.0;
        }
        let (mut s1, mut s2) = (0.0, 0.0);
        for p in &self.cloud {
            let inc = p.increment(db);
            s1 += (p.lw + inc - m1).exp();
            s2 += (p.lw + 2.0 * inc - m2).exp();
        }
        let v = (2.0 * (m1 + s1.ln()) - (m2 + s2.ln())).exp();
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }

    fn temper(&mut self) {
        let left = 1.0 - self.beta;
        let mut db = left;
        if self.cess(left) < self.cess_share {
            let (mut lo, mut hi) = (0.0, left);
            for iter in 0..50 {
                let mid = 0.5 * (lo + hi);
                if self.cess(mid) >= self.cess_share {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if iter >= 15 && lo > 0.0 {
                    break;
                }
            }
            db = lo;
        }
        self.next_beta = if db == left { 1.0 } else { self.beta + db };
        self.did = Did::Temper;
        if !(self.next_beta > self.beta) {
            self.error = Some("No particle has finite density, so β cannot rise.".into());
        }
    }

    fn reweight(&mut self) {
        let db = self.next_beta - self.beta;
        for p in &mut self.cloud {
            p.lw += p.increment(db);
        }
        let lw: Vec<f64> = self.cloud.iter().map(|p| p.lw).collect();
        // Weights were normalised, so this sum is the ratio Z(β') / Z(β).
        let total = log_sum_exp(&lw);
        self.log_z += total;
        for p in &mut self.cloud {
            p.lw -= total;
        }
        self.ess = kish_ess_log(&lw);
        self.beta = self.next_beta;
        self.ladder.extend_from_slice(&[self.beta, self.ess / self.n as f64]);
        self.fit_proposal();
        self.did = Did::Reweight;
    }

    /// Weighted mean and proposal factor of the cloud at the new temperature.
    fn fit_proposal(&mut self) {
        let mut m = [0.0; 2];
        for p in &self.cloud {
            let w = p.lw.exp();
            m[0] += w * p.x[0];
            m[1] += w * p.x[1];
        }
        let mut c = [[0.0; 2]; 2];
        for p in &self.cloud {
            let (w, d) = (p.lw.exp(), [p.x[0] - m[0], p.x[1] - m[1]]);
            c[0][0] += w * d[0] * d[0];
            c[1][0] += w * d[0] * d[1];
            c[1][1] += w * d[1] * d[1];
        }
        let f = 2.38 * 2.38 / 2.0;
        let floor = [1e-6 * self.scale[0].powi(2), 1e-6 * self.scale[1].powi(2)];
        let cov = [[c[0][0] * f + floor[0], c[1][0] * f], [c[1][0] * f, c[1][1] * f + floor[1]]];
        self.mean = m;
        self.chol = mat::chol(cov).unwrap_or([cov[0][0].sqrt(), 0.0, cov[1][1].sqrt()]);
    }

    fn resample(&mut self, rng: &mut Rng) {
        self.before.clear();
        self.copies.clear();
        if self.ess >= RESAMPLE_BELOW * self.n as f64 {
            self.did = Did::KeptWeights;
            return;
        }
        let w: Vec<f64> = self.cloud.iter().map(|p| p.lw.exp()).collect();
        let chosen = systematic(&w, rng.uniform());
        self.before = self.cloud.iter().map(|p| p.x).collect();
        self.copies = vec![0; self.n];
        for &i in &chosen {
            self.copies[i] += 1;
        }
        let lw = -(self.n as f64).ln();
        self.ess_before = self.ess;
        self.ess = self.n as f64;
        self.cloud = chosen.iter().map(|&i| Particle { lw, ..self.cloud[i] }).collect();
        self.resamplings += 1;
        self.did = Did::Resampled;
    }

    fn sweep(&mut self, k: usize, o: &Oracle, rng: &mut Rng) {
        let l = self.chol.map(|v| v * SWEEPS[k]);
        self.before = self.cloud.iter().map(|p| p.x).collect();
        self.copies.clear();
        self.accepted = 0;
        for i in 0..self.cloud.len() {
            let p = self.cloud[i];
            let d = mat::lmul(l, [rng.normal(), rng.normal()]);
            let x = [p.x[0] + d[0], p.x[1] + d[1]];
            let y = Particle { x, lp: o.lp(x), lq: self.log_q0(x), lw: p.lw };
            if rng.uniform().ln() < y.tempered(self.beta) - p.tempered(self.beta) {
                self.cloud[i] = y;
                self.accepted += 1;
            }
        }
        self.did = Did::Moved(k);
    }

    fn publish(&mut self) {
        // The stored weights sum to one per run. Scaling by Ẑ makes the pooled estimate that of
        // one large weighted sample.
        for p in &self.cloud {
            push_log_weighted(&mut self.draws, &mut self.reference, p.x, self.log_z + p.lw);
        }
        self.log_z_runs.push(self.log_z);
        self.before.clear();
        self.did = Did::Published;
    }

    fn stage(&self) -> usize {
        match self.did {
            Did::Nothing | Did::Reference => 0,
            Did::Temper => 1,
            Did::Reweight => 2,
            Did::Resampled | Did::KeptWeights => 3,
            Did::Moved(_) | Did::Published => 4,
        }
    }

    fn log_z_hat(&self) -> Option<f64> {
        let r = &self.log_z_runs;
        (!r.is_empty()).then(|| log_sum_exp(r) - (r.len() as f64).ln())
    }
}

impl Sampler for Smc {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.did {
            Did::Nothing | Did::Published => self.start_run(o, rng),
            Did::Reference => self.temper(),
            Did::Temper => self.reweight(),
            Did::Reweight => self.resample(rng),
            Did::Resampled | Did::KeptWeights => self.sweep(0, o, rng),
            Did::Moved(k) if k + 1 < SWEEPS.len() => self.sweep(k + 1, o, rng),
            Did::Moved(_) if self.beta < 1.0 => self.temper(),
            Did::Moved(_) => {
                self.publish();
                return true;
            }
        }
        false
    }

    fn halted(&self) -> bool {
        self.error.is_some()
    }

    fn phase(&self) -> Phase {
        if let Some(e) = &self.error {
            return Phase::new(e.clone(), Tone::Bad);
        }
        let b = self.beta;
        match self.did {
            Did::Nothing => Phase::new("Ready", Tone::Idle),
            Did::Reference => Phase::new(format!("{} particles from the reference", self.n), Tone::Secondary),
            Did::Temper => Phase::new(format!("β: {b:.3} → {:.3}", self.next_beta), Tone::Active),
            Did::Reweight => Phase::new(format!("Reweighted at β = {b:.3}"), Tone::Active),
            Did::Resampled => Phase::new("Resampled", Tone::Warning),
            Did::KeptWeights => Phase::new("Weights kept, no resampling", Tone::Idle),
            Did::Moved(k) => Phase::new(format!("Move sweep {}/{}", k + 1, SWEEPS.len()), Tone::Secondary),
            Did::Published => Phase::new("Cloud published at β = 1", Tone::Good),
        }
    }

    fn narrate(&self) -> Narration {
        if let Some(e) = &self.error {
            return Narration::new("Run stopped", e.clone(), "Every particle received zero weight at any β > 0.");
        }
        let n = self.n;
        let ess = format!("{:.0} of {n}", self.ess);
        let beta = format!("{:.3}", self.beta);
        let said = match self.did {
            Did::Nothing => Narration::new(
                "Ready to initialize cloud",
                format!("The first step draws {n} particles from a broad reference distribution q₀."),
                "SMC transports an entire population from an easy reference to the posterior so no single chain has to cross every barrier alone.",
            ),
            Did::Reference => Narration::new(
                "Initialized the reference cloud",
                format!("Drew {n} equally weighted particles across the viewport at β = 0."),
                "The reference must cover all regions where the posterior has mass; any mode without nearby particles is hard to recover later.",
            ),
            Did::Temper => Narration::new(
                format!("Selected next temperature β = {:.3}", self.next_beta),
                if self.next_beta == 1.0 {
                    "Stepping all the way to β = 1 preserves enough effective sample size, so this is the final temperature.".to_string()
                } else {
                    format!(
                        "Chose the largest step Δβ that keeps conditional ESS at {:.0}% of the cloud.",
                        100.0 * self.cess_share
                    )
                },
                "Too large a jump concentrates all weight on a few particles; too small a jump wastes evaluations.",
            )
            .fact("Step Δβ", format!("{:.4}", self.next_beta - self.beta))
            .fact("Conditional ESS", format!("{:.0}%", 100.0 * self.cess(self.next_beta - self.beta))),
            Did::Reweight => {
                let top = self.cloud.iter().max_by(|a, b| a.lw.total_cmp(&b.lw));
                let mut said = Narration::new(
                    "Reweighted the particle cloud",
                    "Multiplied each particle's weight by (π / q₀)^Δβ so larger dots reflect higher tempered density.",
                    "No particle moved; updating weights alone shifts the cloud's target from the previous temperature to the new one.",
                )
                .fact("ESS", ess);
                if let Some(p) = top {
                    said = said
                        .fact("Heaviest particle", at(p.x))
                        .fact("Peak weight", format!("{:.1}× mean", n as f64 * p.lw.exp()));
                }
                said.fact("log Ẑ so far", format!("{:.2}", self.log_z))
            }
            Did::Resampled => {
                let dropped = self.copies.iter().filter(|&&c| c == 0).count();
                let most = self.copies.iter().copied().max().unwrap_or(0);
                Narration::new(
                    "Resampled the cloud",
                    format!("ESS dropped to {:.0} (below half of {n}), so systematic resampling dropped {dropped} low-weight particles and duplicated heavy ones.", self.ess_before),
                    "Resampling focuses particles on high-density regions and resets all weights to equal, though duplicated particles sit on the same spots until the move sweeps separate them.",
                )
                .fact("Dropped", dropped.to_string())
                .fact("Max duplicates", most.to_string())
            }
            Did::KeptWeights => Narration::new(
                "Skipped resampling",
                format!("ESS is {ess} (at least half the cloud), so the sampler kept the current weights."),
                "Resampling adds Monte Carlo variance, so SMC waits until weight imbalance actually warrants it.",
            )
            .fact("ESS", ess),
            Did::Moved(k) => Narration::new(
                format!("Random-walk sweep {} of {}", k + 1, SWEEPS.len()),
                format!(
                    "Proposed a random-walk move for every particle; {} of {n} were accepted under π_β at β = {beta}.",
                    self.accepted
                ),
                if k == 0 {
                    "Metropolis sweeps separate duplicated particles while leaving the tempered target π_β invariant."
                } else {
                    "Shorter step scales explore narrow valleys where the full cloud covariance proposes too wide."
                },
            )
            .fact("Accepted", format!("{:.0}%", 100.0 * self.accepted as f64 / n as f64))
            .fact("Step scale", format!("{:.1} × 2.38/√2 × cloud", SWEEPS[k])),
            Did::Published => Narration::new(
                "Published the posterior cloud",
                format!("Reached β = 1, publishing {n} weighted particles representing the full posterior."),
                "The accumulated normalizing ratios estimate the log evidence log Z. The next step starts a fresh independent cloud.",
            )
            .fact("Run log Ẑ", format!("{:.2}", self.log_z))
            .fact("Resamplings", self.resamplings.to_string())
            .fact("ESS", ess),
        };
        if self.did == Did::Nothing {
            said
        } else {
            said.chart(Chart::Ladder(self.ladder.clone()))
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Temperature β", format!("{:.3}", self.beta)));
        out.push(Metric::new("Cloud ESS", format!("{:.0} of {}", self.ess, self.n)));
        out.push(Metric::new("Runs finished", self.log_z_runs.len().to_string()));
        if let Some(z) = self.log_z_hat() {
            out.push(Metric::new("log Ẑ", format!("{z:.2}")));
        }
    }

    fn checkpoint(&mut self, index: usize) -> bool {
        self.did != Did::Nothing && index == self.stage()
    }

    fn stages(&self) -> Vec<(String, u8)> {
        let now = self.stage();
        STAGES
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), if i < now { 2 } else { u8::from(i == now) }))
            .collect()
    }

    fn scene(&self, s: &mut Scene) {
        if matches!(self.did, Did::Moved(_)) {
            let l = self.chol;
            s.ellipse(Ink::Frame, self.mean, l, 1.0 / 2.38 * 2f64.sqrt(), 0.8, flag::DASHED);
            let mut hops = Vec::new();
            for (a, p) in self.before.iter().zip(&self.cloud) {
                if *a != p.x {
                    hops.extend_from_slice(&[a[0], a[1], p.x[0], p.x[1]]);
                }
            }
            s.with_role(flag::LINK, |s| s.segments(Ink::Primary, &hops, 1.0, 0.45));
        }
        if self.did == Did::Resampled {
            let dropped: Vec<f64> = self
                .before
                .iter()
                .zip(&self.copies)
                .filter(|&(_, &c)| c == 0)
                .flat_map(|(x, _)| *x)
                .collect();
            s.dots(Ink::Ghost, &dropped, 1.8, 0.5);
            // Area shows the number of copies on one spot.
            let kept: Vec<f64> = self
                .before
                .iter()
                .zip(&self.copies)
                .filter(|&(_, &c)| c > 0)
                .flat_map(|(x, &c)| [x[0], x[1], c as f64])
                .collect();
            s.weighted_dots(Ink::Accept, &kept, 9.0, 0.95);
            return;
        }
        let ink = if self.did == Did::Published { Ink::Accept } else { Ink::Primary };
        let xyw: Vec<f64> = self.cloud.iter().flat_map(|p| [p.x[0], p.x[1], p.lw.exp()]).collect();
        // The renderer scales dots by the largest weight. Equal weights need no extra room.
        let top = self.cloud.iter().map(|p| p.lw).fold(f64::NEG_INFINITY, f64::max);
        let uneven = top > 0.05 - (self.n as f64).ln();
        s.weighted_dots(ink, &xyw, if uneven { 5.5 } else { 2.6 }, 0.8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn log_z_exact(t: &Target) -> f64 {
        let b = t.bounds();
        let (w, h) = (b[1] - b[0], b[3] - b[2]);
        let n = 900;
        let mut v = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                v.push(t.log_prob([
                    b[0] - 0.5 * w + 2.0 * w * (i as f64 + 0.5) / n as f64,
                    b[2] - 0.5 * h + 2.0 * h * (j as f64 + 0.5) / n as f64,
                ]));
            }
        }
        log_sum_exp(&v) + (4.0 * w * h / (n * n) as f64).ln()
    }

    #[test]
    fn systematic_resampling_keeps_expected_counts() {
        let w = [0.05, 0.45, 0.0, 0.3, 0.2];
        for k in 0..50 {
            let picks = systematic(&w, k as f64 / 50.0);
            assert_eq!(picks.len(), w.len());
            for (i, &wi) in w.iter().enumerate() {
                let c = picks.iter().filter(|&&j| j == i).count() as f64;
                assert!((c - 5.0 * wi).abs() < 1.0 + 1e-9, "particle {i}: {c} copies of {wi}");
            }
        }
    }

    #[test]
    fn ladder_rises_to_one_and_weights_stay_normalised() {
        for id in [TargetId::Banana, TargetId::FourModes, TargetId::StudentT, TargetId::SpikeSlab] {
            let o = Oracle::new(Target::new(id, 1));
            let mut rng = Rng::new(4);
            let mut s = Smc::new(&o, [f64::NAN; 2]);
            let mut last = 0.0;
            loop {
                let ended = s.step(&o, &mut rng);
                let total = log_sum_exp(&s.cloud.iter().map(|p| p.lw).collect::<Vec<_>>());
                assert!(total.abs() < 1e-9, "{id:?}: weights sum to e^{total}");
                assert_eq!(s.cloud.len(), s.n);
                let ess = kish_ess_log(&s.cloud.iter().map(|p| p.lw).collect::<Vec<_>>());
                assert!((s.ess - ess).abs() < 1e-6 * ess, "{id:?}: reports ESS {}, weights give {ess}", s.ess);
                match s.did {
                    Did::Temper => {
                        assert!(s.next_beta > s.beta && s.next_beta <= 1.0);
                        let kept = s.cess(s.next_beta - s.beta);
                        assert!(kept >= s.cess_share - 1e-6, "{id:?}: step keeps {kept}");
                    }
                    Did::Reweight => {
                        assert!(s.beta > last);
                        last = s.beta;
                    }
                    Did::Resampled => assert!(s.ess_before < RESAMPLE_BELOW * s.n as f64),
                    _ => {}
                }
                if ended {
                    break;
                }
            }
            assert_eq!(s.beta, 1.0);
            assert_eq!(s.draws.len(), s.n);
        }
    }

    #[test]
    fn evidence_matches_a_riemann_sum() {
        for id in [TargetId::Banana, TargetId::FourModes, TargetId::Donut] {
            let t = Target::new(id, 1);
            let exact = log_z_exact(&t);
            let o = Oracle::new(t);
            let mut rng = Rng::new(11);
            let mut s = Smc::new(&o, [512.0, f64::NAN]);
            while s.log_z_runs.len() < 40 {
                s.step(&o, &mut rng);
            }
            let got = s.log_z_hat().unwrap();
            assert!((got - exact).abs() < 0.1, "{id:?}: log Z {got:.3}, exact {exact:.3}");
        }
    }

    #[test]
    fn finds_every_mode_with_the_right_mass() {
        let mut e = crate::Engine::new("four_modes", 1, "smc", 5, f64::NAN, f64::NAN);
        assert_eq!(e.step_draws(40), 40);
        assert!(e.tv_to_truth() < 0.1, "TV {}", e.tv_to_truth());
    }
}
