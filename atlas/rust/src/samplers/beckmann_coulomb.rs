//! Coulomb flow, after harlequin project 174 (`projects/174_beckmann_coulomb_flow`).
//!
//! A pilot places charges on the plane. Particles start on a plane at height `z₀` and fall along
//! the electric field lines. The field has no divergence above the charges, so it carries its own
//! flux: a particle launched from the flux through the upper plane lands with the flux through
//! the ground.
//!
//! The atlas version buries each charge at a depth `ε`, instead of the project's softened
//! denominator. That keeps the field exactly free of divergence, so the density at height `z` is
//! the mixture `Σ wₖ P_{z+ε}(x − yₖ)` with the Poisson kernel `P_h(r) = h / 2π(r² + h²)^{3/2}`.
//!
//! In `s = log(z + ε)` a field line obeys `dx/ds = x − m(x, s)`, where `m` is the average charge
//! position under weights `wₖ rₖ⁻³`. RK4 integrates it, and the tangent of the *discrete* RK4 map
//! is carried along. The weight of a landed particle uses that determinant, so it is exact for the
//! map that moved the particle and has no time-discretization error.

use crate::core::{at, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{categorical, dist2, itinerary, slider, Pilot, Weighted, PILOT_STEPS};
use crate::scene::{Ink, Scene};
use std::f64::consts::TAU;

/// Particles that fall together.
const FLOCK: usize = 16;
const CHARGES: usize = 320;
/// RK4 steps from the upper plane to the ground, and how many one micro-step takes.
const STEPS: usize = 32;
const STRIDE: usize = 4;
const STAGES: [&str; 3] = ["Pilot", "Place charges", "Fall and weight"];

type Mat = [[f64; 2]; 2];

fn mul(a: Mat, b: Mat) -> Mat {
    let f = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
    [[f(0, 0), f(0, 1)], [f(1, 0), f(1, 1)]]
}

/// `I + h K`.
fn shifted(h: f64, k: Mat) -> Mat {
    [[1.0 + h * k[0][0], h * k[0][1]], [h * k[1][0], 1.0 + h * k[1][1]]]
}

/// Frozen charges on the plane.
struct Charges {
    at: Vec<[f64; 2]>,
    w: Vec<f64>,
}

impl Charges {
    /// `dx/ds` and its Jacobian in `x`, at height `h` above the buried charges.
    fn slope(&self, u: [f64; 2], h: f64) -> ([f64; 2], Mat) {
        let (mut sum, mut m, mut g, mut mixed) = (0.0, [0.0; 2], [0.0; 2], [[0.0; 2]; 2]);
        for (y, w) in self.at.iter().zip(&self.w) {
            let d = [u[0] - y[0], u[1] - y[1]];
            let r2 = d[0] * d[0] + d[1] * d[1] + h * h;
            let c = w / (r2 * r2.sqrt());
            let e = -3.0 * c / r2;
            sum += c;
            for i in 0..2 {
                m[i] += c * d[i];
                g[i] += e * d[i];
                for j in 0..2 {
                    mixed[i][j] += e * d[i] * d[j];
                }
            }
        }
        // x − m is the average of d. Differentiate the ratio Σ c d / Σ c.
        let v = [m[0] / sum, m[1] / sum];
        let j = |a: usize, b: usize| f64::from(a == b) + (mixed[a][b] - v[a] * g[b]) / sum;
        (v, [[j(0, 0), j(0, 1)], [j(1, 0), j(1, 1)]])
    }

    /// Log-density of the flux at height `h`.
    fn log_flux(&self, u: [f64; 2], h: f64) -> f64 {
        let kernel = |y: &[f64; 2]| h / (TAU * (dist2(*y, u) + h * h).powf(1.5));
        self.at.iter().zip(&self.w).map(|(y, w)| w * kernel(y)).sum::<f64>().ln()
    }

    fn launch(&self, h: f64, rng: &mut Rng) -> [f64; 2] {
        let y = self.at[categorical(self.w.iter().copied(), rng)];
        let v = rng.uniform();
        let r = h * (1.0 / (v * v) - 1.0).sqrt();
        let (s, c) = (TAU * rng.uniform()).sin_cos();
        [y[0] + r * c, y[1] + r * s]
    }

    /// One RK4 step from height `a` to `b`: the new place and `log |det|` of the step map.
    fn descend(&self, u: [f64; 2], a: f64, b: f64) -> ([f64; 2], f64) {
        let h = (b / a).ln();
        let mid = (a * b).sqrt();
        let go = |k: [f64; 2], t: f64| [u[0] + t * k[0], u[1] + t * k[1]];
        let (k1, d1) = self.slope(u, a);
        let (k2, d2) = self.slope(go(k1, 0.5 * h), mid);
        let t2 = mul(d2, shifted(0.5 * h, d1));
        let (k3, d3) = self.slope(go(k2, 0.5 * h), mid);
        let t3 = mul(d3, shifted(0.5 * h, t2));
        let (k4, d4) = self.slope(go(k3, h), b);
        let t4 = mul(d4, shifted(h, t3));
        let mean = |a: f64, b: f64, c: f64, d: f64| (a + 2.0 * (b + c) + d) / 6.0;
        let k = [0, 1].map(|i| mean(k1[i], k2[i], k3[i], k4[i]));
        let t = shifted(h, [0, 1].map(|i| [0, 1].map(|j| mean(d1[i][j], t2[i][j], t3[i][j], t4[i][j]))));
        (go(k, h), (t[0][0] * t[1][1] - t[0][1] * t[1][0]).abs().ln())
    }
}

struct Particle {
    u: [f64; 2],
    log_q: f64,
    /// `[x, y, height]*` in world units, with the height as a share of `z₀`.
    path: Vec<f64>,
}

pub struct BeckmannCoulomb {
    z0: f64,
    eps: f64,
    pilot: Pilot,
    charges: Option<Charges>,
    /// RNG snapshot right after `place_charges` completes, for bit-exact replay after refit.
    post_setup_rng: Option<Rng>,
    /// The field direction on a coarse lattice as batched `[x0, y0, x1, y1]*` segments (shaft + barbs).
    compass_segs: Vec<f64>,
    ground: [f64; 4],
    flock: Vec<Particle>,
    fallen: usize,
    before: Vec<Vec<f64>>,
    out: Weighted,
}

impl BeckmannCoulomb {
    /// `params[0]`: launch height; `params[1]`: depth of the charges. Both in tenths of the view.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        Self {
            z0: slider(params[0], 3.0, 1.0, 6.0),
            eps: slider(params[1], 0.15, 0.02, 0.5),
            pilot: Pilot::new(&o.target),
            charges: None,
            post_setup_rng: None,
            compass_segs: Vec::new(),
            ground: o.target.domain(),
            flock: Vec::new(),
            fallen: 0,
            before: Vec::new(),
            out: Weighted::new(),
        }
    }

    /// Height above the charges after `i` RK4 steps, evenly spaced in the logarithm.
    fn height(&self, i: usize) -> f64 {
        let top = self.z0 + self.eps;
        top * (self.eps / top).powf(i as f64 / STEPS as f64)
    }

    fn share(&self, i: usize) -> f64 {
        ((self.height(i) - self.eps) / self.z0).clamp(0.0, 1.0)
    }

    fn build_compass(&mut self) {
        let Some(charges) = &self.charges else { return };
        let f = self.pilot.frame;
        let [l, r, b, t] = f.box_u(self.ground);
        let n = 11;
        let (dx, dy) = ((r - l) / n as f64, (t - b) / n as f64);
        self.compass_segs.clear();
        self.compass_segs.reserve(n * n * 12);
        let head = 0.28 * dx.min(dy);
        for i in 0..n * n {
            let u = [l + dx * ((i % n) as f64 + 0.5), b + dy * ((i / n) as f64 + 0.5)];
            let (v, _) = charges.slope(u, 0.35 * self.z0);
            let long = v[0].hypot(v[1]);
            let k = 0.42 * dx.min(dy) / (long + 0.6);
            let tip = [u[0] - k * v[0], u[1] - k * v[1]];
            let (a, b_pt) = (f.to_x(u), f.to_x(tip));
            self.compass_segs.extend_from_slice(&[a[0], a[1], b_pt[0], b_pt[1]]);
            let du = [tip[0] - u[0], tip[1] - u[1]];
            let len = du[0].hypot(du[1]);
            if len > 1e-6 {
                let ang = du[1].atan2(du[0]);
                let barb = (head).min(0.45 * len);
                for s in [-0.5_f64, 0.5_f64] {
                    let (sa, ca) = (ang + s).sin_cos();
                    let p = f.to_x([tip[0] - barb * ca, tip[1] - barb * sa]);
                    self.compass_segs.extend_from_slice(&[b_pt[0], b_pt[1], p[0], p[1]]);
                }
            }
        }
    }

    fn place_charges(&mut self, rng: &mut Rng) {
        let (at, w) = self.pilot.condense(CHARGES, rng);
        self.post_setup_rng = Some(rng.clone());
        self.charges = Some(Charges { at, w });
        self.build_compass();
    }

    fn launch(&mut self, rng: &mut Rng) {
        let c = self.charges.as_ref().unwrap();
        self.before = self.flock.drain(..).map(|p| p.path).collect();
        let top = self.height(0);
        self.flock = (0..FLOCK)
            .map(|_| {
                let u = c.launch(top, rng);
                let [x, y] = self.pilot.frame.to_x(u);
                Particle { u, log_q: c.log_flux(u, top), path: vec![x, y, 1.0] }
            })
            .collect();
        self.fallen = 0;
    }

    fn descend(&mut self) {
        let rungs: Vec<_> = (self.fallen..self.fallen + STRIDE)
            .map(|i| (self.height(i), self.height(i + 1), self.share(i + 1)))
            .collect();
        let c = self.charges.as_ref().unwrap();
        for p in &mut self.flock {
            for &(a, b, share) in &rungs {
                let (u, log_det) = c.descend(p.u, a, b);
                p.u = u;
                p.log_q -= log_det;
                let [x, y] = self.pilot.frame.to_x(u);
                p.path.extend([x, y, share]);
            }
        }
        self.fallen += STRIDE;
    }

    fn stage(&self) -> usize {
        if !self.pilot.done() { 0 } else if self.charges.is_none() { 1 } else { 2 }
    }
}

impl Sampler for BeckmannCoulomb {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                self.pilot.step(o, rng);
            }
            1 => self.place_charges(rng),
            _ if self.flock.is_empty() || self.fallen == STEPS => self.launch(rng),
            _ => {
                self.descend();
                if self.fallen == STEPS {
                    for p in &self.flock {
                        self.out.score(o, &self.pilot.frame, p.u, p.log_q);
                    }
                    return true;
                }
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match self.stage() {
            0 => Phase::new(self.pilot.progress(), Tone::Active),
            1 => Phase::new("Place charges on the pilot cloud", Tone::Secondary),
            _ if self.flock.is_empty() => Phase::new("Charges frozen", Tone::Secondary),
            _ if self.fallen == 0 => Phase::new("Launch from the upper plane", Tone::Active),
            _ if self.fallen < STEPS => Phase::new("Fall along field lines", Tone::Active),
            _ => Phase::new("Landed and weighted", Tone::Good),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, self.stage())
    }

    fn narrate(&self) -> Narration {
        let charges = self.charges.as_ref().map_or(0, |c| c.at.len());
        let said = match self.stage() {
            0 | 1 => Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The weighted pilot points become electric charges. They are frozen before any draw, so later draws cannot bias the field.",
            ),
            _ if self.flock.is_empty() => Narration::new(
                "Placed the charges",
                format!("Put {charges} charges on the plane, each sized by the pilot mass it stands for."),
                "Their electric field pulls particles toward the posterior mass from every direction, so no mode has to be found by a moving chain.",
            ),
            _ if self.fallen == 0 => Narration::new(
                "Launched a flock",
                format!("Placed {FLOCK} particles on the plane at height {:.1}, drawn exactly from the field's flux through that plane.", self.z0),
                "Far above the charges the flux is one broad smooth hump, which is easy to sample exactly.",
            ),
            _ if self.fallen < STEPS => Narration::new(
                "Fell along the field lines",
                format!("Moved all {FLOCK} particles down to {:.0}% of the launch height.", 100.0 * self.share(self.fallen)),
                "Field lines never cross. The flow therefore has an exact change of density, tracked through every integration step.",
            ),
            _ => {
                let (x, w) = self.out.last().unwrap();
                Narration::new(
                    "Landed the flock",
                    format!("All {FLOCK} particles reached the ground. The last one landed at {}.", at(x)),
                    "Each draw is weighted by π(x) / q(x), where q follows from the launch density and the Jacobian of the steps actually taken.",
                )
                .fact("Last relative weight (max = 1)", format!("{w:.3}"))
            }
        };
        said.fact("Charges", charges.to_string())
    }

    fn draws(&self) -> &Draws {
        &self.out.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot evaluations", self.pilot.points.len().to_string()));
        self.out.metrics(out);
    }

    fn scene(&self, s: &mut Scene) {
        let Some(c) = &self.charges else {
            return self.pilot.scene(s);
        };
        s.segments(Ink::Field, &self.compass_segs, 1.0, 0.5);
        s.weighted_dots(Ink::Secondary, &self.pilot.frame.flat_weighted(&c.at, &c.w), 3.2, 0.45);
        // The upper plane. In 2D its outline coincides with the edge of the surface.
        let [l, r, b, t] = self.ground;
        let corners = [l, b, 1.0, r, b, 1.0, r, t, 1.0, l, t, 1.0, l, b, 1.0];
        s.fall(Ink::Frame, &corners, 1.0, 0.5);
        for p in &self.before {
            s.fall(Ink::Ghost, p, 0.9, 0.28);
        }
        for (i, p) in self.flock.iter().enumerate() {
            let (ink, width) = if i == 0 { (Ink::Primary, 2.2) } else { (Ink::Focus, 1.4) };
            s.fall(ink, &p.path, width, if i == 0 { 1.0 } else { 0.75 });
        }
        if self.fallen == STEPS {
            let xyw = &self.out.draws.xyw;
            s.weighted_dots(Ink::Accept, &xyw[xyw.len() - 3 * FLOCK..], 5.5, 0.95);
        }
    }

    fn refit_params(&mut self, params: [f64; 2], _o: &Oracle, rng: &mut Rng) -> Option<u64> {
        let saved_rng = self.post_setup_rng.as_ref()?.clone();
        if self.charges.is_none() {
            return None;
        }
        self.z0 = slider(params[0], 3.0, 1.0, 6.0);
        self.eps = slider(params[1], 0.15, 0.02, 0.5);
        self.build_compass();
        self.flock.clear();
        self.before.clear();
        self.fallen = 0;
        self.out = Weighted::new();
        *rng = saved_rng;
        Some(PILOT_STEPS + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samplers::pilot::check;
    use crate::targets::{Target, TargetId};

    fn ready(id: TargetId, params: [f64; 2]) -> (Oracle, BeckmannCoulomb, Rng) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(2);
        let mut s = BeckmannCoulomb::new(&o, params);
        while s.stage() < 2 {
            s.step(&o, &mut rng);
        }
        (o, s, rng)
    }

    /// The tangent carried by RK4 is the derivative of the discrete map, by finite differences.
    #[test]
    fn step_determinant_is_that_of_the_discrete_map() {
        let (_, s, mut rng) = ready(TargetId::FourModes, [f64::NAN; 2]);
        let c = s.charges.as_ref().unwrap();
        for i in (0..STEPS).step_by(5) {
            let (a, b) = (s.height(i), s.height(i + 1));
            let u = c.launch(a, &mut rng);
            let (_, log_det) = c.descend(u, a, b);
            let e = 1e-5 * (1.0 + u[0].abs().max(u[1].abs()));
            let d = [[e, 0.0], [0.0, e]].map(|d| {
                let (p, _) = c.descend([u[0] + d[0], u[1] + d[1]], a, b);
                let (m, _) = c.descend([u[0] - d[0], u[1] - d[1]], a, b);
                [(p[0] - m[0]) / (2.0 * e), (p[1] - m[1]) / (2.0 * e)]
            });
            // Positive: the step keeps orientation, as a one-to-one map near the identity must.
            let det = d[0][0] * d[1][1] - d[0][1] * d[1][0];
            assert!(det > 0.0 && (det.ln() - log_det).abs() < 1e-5, "step {i}: {det} against {}", log_det.exp());
        }
    }

    /// The field has no divergence, so the pushforward has a closed form. RK4 must agree with it.
    #[test]
    fn landing_density_matches_the_flux_at_the_ground() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes] {
            let (o, mut s, mut rng) = ready(id, [f64::NAN; 2]);
            let mut errors = Vec::new();
            while errors.len() < 800 {
                if s.step(&o, &mut rng) {
                    let c = s.charges.as_ref().unwrap();
                    errors.extend(s.flock.iter().map(|p| (p.log_q - c.log_flux(p.u, s.eps)).abs()));
                }
            }
            errors.sort_by(f64::total_cmp);
            assert!(errors[400] < 2e-3 && errors[760] < 0.05, "{id:?}: median {}, 95% {}", errors[400], errors[760]);
        }
    }

    #[test]
    fn weights_average_to_the_evidence() {
        check::weights_average_to_the_evidence(|o| BeckmannCoulomb::new(o, [f64::NAN; 2]), |s| &s.out, 0.06);
    }
}
