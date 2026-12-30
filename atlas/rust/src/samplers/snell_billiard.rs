//! Snell billiard, after harlequin project 166 (`projects/166_snell_fresnel_billiard`).
//!
//! The plane is split into Voronoi cells, and a frozen pilot gives each cell one flat potential
//! `Ûₖ`: minus the log of the average density it saw there, times the optical strength `β`. Inside
//! a cell a ray is straight and needs no gradient. At a facet with step `Δ` in the potential,
//! - if `½ pₙ² > Δ`, the ray refracts: `pₙ ← sign(pₙ) √(pₙ² − 2Δ)`, tangent unchanged;
//! - otherwise it reflects totally: `pₙ ← −pₙ`.
//!
//! This is the exact flow of `H = Û(q) + ½‖p‖²`. It keeps volume and `H`, and flipping the momentum
//! retraces it. One density reading at the end corrects the rest:
//! `α = min(1, exp(−[U − Û](q_T) + [U − Û](q₀)))`.

use crate::core::{at, chance, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::rng::Rng;
use crate::samplers::pilot::{dist2, itinerary, moments, slider, Pilot};
use crate::scene::{Ink, Scene};
use std::f64::consts::TAU;

/// Cells on the pilot cloud, and in the ring around it.
const PANES: usize = 26;
const RIM: usize = 10;
/// A ray that meets more facets than this is refused. The reverse ray meets as many, so the rule
/// treats both directions alike.
const MAX_FACETS: usize = 200;
const STAGES: [&str; 3] = ["Pilot", "Cut the glass", "Trace rays"];

/// Voronoi cells with one potential each.
struct Glass {
    sites: Vec<[f64; 2]>,
    potential: Vec<f64>,
}

/// A ray inside cell `cell`.
#[derive(Clone, Copy, Debug)]
struct Ray {
    q: [f64; 2],
    p: [f64; 2],
    cell: usize,
    left: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hit {
    Refracted,
    Reflected,
    Ended,
}

impl Glass {
    fn cell(&self, q: [f64; 2]) -> usize {
        let d = |k: &usize| dist2(self.sites[*k], q);
        (0..self.sites.len()).min_by(|a, b| d(a).total_cmp(&d(b))).unwrap()
    }

    /// Fly to the next facet, or to the end of the flight if that comes first.
    fn advance(&self, r: &mut Ray) -> Hit {
        let s = self.sites[r.cell];
        let mut next: Option<(f64, usize, [f64; 2], f64)> = None;
        for (j, t) in self.sites.iter().enumerate() {
            let d = [t[0] - s[0], t[1] - s[1]];
            let long = d[0].hypot(d[1]);
            if j == r.cell || long == 0.0 {
                continue;
            }
            let n = [d[0] / long, d[1] / long];
            let speed = r.p[0] * n[0] + r.p[1] * n[1];
            // Only facets ahead. The one just crossed or struck now lies behind the ray.
            if speed <= 0.0 {
                continue;
            }
            let gap = 0.5 * long - (r.q[0] - s[0]) * n[0] - (r.q[1] - s[1]) * n[1];
            let time = gap.max(0.0) / speed;
            if next.is_none_or(|b| time < b.0) {
                next = Some((time, j, n, speed));
            }
        }
        let time = next.map_or(r.left, |n| n.0.min(r.left));
        r.q = [r.q[0] + time * r.p[0], r.q[1] + time * r.p[1]];
        r.left -= time;
        let Some((_, j, n, speed)) = next.filter(|_| r.left > 0.0) else {
            r.left = 0.0;
            return Hit::Ended;
        };
        let room = speed * speed - 2.0 * (self.potential[j] - self.potential[r.cell]);
        let (change, hit) = if room > 0.0 {
            r.cell = j;
            (room.sqrt() - speed, Hit::Refracted)
        } else {
            (-2.0 * speed, Hit::Reflected)
        };
        r.p = [r.p[0] + change * n[0], r.p[1] + change * n[1]];
        hit
    }
}

/// Edges between cells inside a box, by cutting the box down to each cell.
fn leading(sites: &[[f64; 2]], [l, r, b, t]: [f64; 4]) -> Vec<[[f64; 2]; 2]> {
    let mut edges = Vec::new();
    for (k, s) in sites.iter().enumerate() {
        // Corners with the neighbour across the edge that starts there.
        let mut poly = vec![([l, b], None), ([r, b], None), ([r, t], None), ([l, t], None)];
        for (j, o) in sites.iter().enumerate() {
            if j == k {
                continue;
            }
            let outside = |p: [f64; 2]| dist2(p, *s) - dist2(p, *o);
            let mut cut = Vec::with_capacity(poly.len() + 1);
            for i in 0..poly.len() {
                let ((a, tag), (c, _)) = (poly[i], poly[(i + 1) % poly.len()]);
                let (fa, fc) = (outside(a), outside(c));
                let cross = || {
                    let h = fa / (fa - fc);
                    [a[0] + h * (c[0] - a[0]), a[1] + h * (c[1] - a[1])]
                };
                if fa <= 0.0 {
                    cut.push((a, tag));
                    if fc > 0.0 {
                        cut.push((cross(), Some(j)));
                    }
                } else if fc <= 0.0 {
                    cut.push((cross(), tag));
                }
            }
            poly = cut;
        }
        for i in 0..poly.len() {
            if poly[i].1.is_some_and(|j| j > k) {
                edges.push([poly[i].0, poly[(i + 1) % poly.len()].0]);
            }
        }
    }
    edges
}

pub struct SnellBilliard {
    time: f64,
    beta: f64,
    pilot: Pilot,
    glass: Option<Glass>,
    edges: Vec<f64>,
    panes: Vec<f64>,
    ground: [f64; 4],
    q: [f64; 2],
    lp: f64,
    home: usize,
    ray: Option<Ray>,
    hit: Hit,
    path: Vec<f64>,
    bends: Vec<f64>,
    sparks: Vec<[f64; 2]>,
    /// Outcome of the last finished ray: accepted, and the log acceptance ratio.
    verdict: Option<(bool, f64)>,
    rays: (u64, u64),
    facets: [u64; 2],
    draws: Draws,
}

impl SnellBilliard {
    /// `params[0]`: flight time; `params[1]`: optical strength `β`.
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let pilot = Pilot::new(&o.target);
        let x = o.target.init_point();
        Self {
            time: slider(params[0], 2.5, 0.5, 5.0),
            beta: slider(params[1], 0.35, 0.05, 1.0),
            q: pilot.frame.to_u(x),
            lp: o.lp(x),
            pilot,
            glass: None,
            edges: Vec::new(),
            panes: Vec::new(),
            ground: o.target.domain(),
            home: 0,
            ray: None,
            hit: Hit::Ended,
            path: Vec::new(),
            bends: Vec::new(),
            sparks: Vec::new(),
            verdict: None,
            rays: (0, 0),
            facets: [0; 2],
            draws: Draws::new(DrawKind::Markov),
        }
    }

    /// Sites by Lloyd's rule on a flattened pilot cloud, with a ring of dense glass around it.
    fn cut(&mut self, o: &Oracle, rng: &mut Rng) {
        let p = &self.pilot;
        let seeds: Vec<_> = p.resample(PANES * 12, 200.0, rng).into_iter().map(|i| p.points[i]).collect();
        let mut sites: Vec<[f64; 2]> = vec![seeds[0]];
        let near = |sites: &[[f64; 2]], u: [f64; 2]| {
            let d = |k: &usize| dist2(sites[*k], u);
            (0..sites.len()).min_by(|a, b| d(a).total_cmp(&d(b))).unwrap()
        };
        while sites.len() < PANES {
            let gap = |u: &[f64; 2]| dist2(sites[near(&sites, *u)], *u);
            let far = *seeds.iter().max_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap();
            if gap(&far) < 1e-10 {
                break;
            }
            sites.push(far);
        }
        for _ in 0..12 {
            let mut sums = vec![[0.0; 3]; sites.len()];
            for u in &seeds {
                let s = &mut sums[near(&sites, *u)];
                *s = [s[0] + u[0], s[1] + u[1], s[2] + 1.0];
            }
            for (site, s) in sites.iter_mut().zip(sums) {
                if s[2] > 0.0 {
                    *site = [s[0] / s[2], s[1] / s[2]];
                }
            }
        }
        let (m, _) = moments(&sites, &vec![1.0; sites.len()]);
        let reach = [0, 1].map(|i| sites.iter().map(|s| (s[i] - m[i]).abs()).fold(0.6, f64::max));
        for k in 0..RIM {
            let (s, c) = (TAU * (k as f64 + 0.5) / RIM as f64).sin_cos();
            sites.push([m[0] + 1.9 * reach[0] * c, m[1] + 1.9 * reach[1] * s]);
        }
        // Average density per cell. Every pilot reading stands for the area it covers.
        let peak = p.lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut seen = vec![[0.0; 2]; sites.len()];
        for (i, u) in p.points.iter().enumerate() {
            let area = p.area(i);
            let s = &mut seen[near(&sites, *u)];
            *s = [s[0] + area * (p.lp[i] - peak).exp(), s[1] + area];
        }
        let potential = sites
            .iter()
            .zip(&seen)
            .map(|(site, [mass, area])| {
                let log = if *area > 0.0 { (mass / area).ln() } else { o.lp(p.frame.to_x(*site)) - peak };
                // An empty cell is very dark glass, not an infinite wall.
                -self.beta * log.max(-40.0)
            })
            .collect::<Vec<_>>();
        let f = &p.frame;
        self.edges = leading(&sites, f.box_u(self.ground)).iter().flat_map(|e| f.flat(e)).collect();
        let light: Vec<f64> = potential.iter().map(|v| (-0.6 * v / self.beta).exp()).collect();
        self.panes = f.flat_weighted(&sites, &light);
        let glass = Glass { sites, potential };
        self.home = glass.cell(self.q);
        self.glass = Some(glass);
    }

    fn fire(&mut self, rng: &mut Rng) {
        self.ray = Some(Ray { q: self.q, p: [rng.normal(), rng.normal()], cell: self.home, left: self.time });
        self.path = self.pilot.frame.to_x(self.q).to_vec();
        self.bends.clear();
        self.sparks.clear();
        self.verdict = None;
    }

    /// Move the ray to its next event. Returns `true` when the flight is over and judged.
    fn fly(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        let glass = self.glass.as_ref().unwrap();
        let mut ray = self.ray.unwrap();
        self.hit = glass.advance(&mut ray);
        let x = self.pilot.frame.to_x(ray.q);
        self.path.extend(x);
        match self.hit {
            Hit::Refracted => {
                self.facets[0] += 1;
                self.bends.extend(x);
            }
            Hit::Reflected => {
                self.facets[1] += 1;
                self.sparks.push(x);
            }
            Hit::Ended => {}
        }
        let trapped = self.bends.len() / 2 + self.sparks.len() > MAX_FACETS;
        if self.hit != Hit::Ended && !trapped {
            self.ray = Some(ray);
            return false;
        }
        let lp = if trapped { f64::NEG_INFINITY } else { o.lp(x) };
        // log π + Û at both ends. The surrogate energy itself is conserved exactly.
        let log_ratio = lp + glass.potential[ray.cell] - self.lp - glass.potential[self.home];
        let ok = lp.is_finite() && rng.uniform().ln() < log_ratio;
        self.rays.0 += 1;
        if ok {
            self.rays.1 += 1;
            (self.q, self.lp, self.home) = (ray.q, lp, ray.cell);
        }
        self.verdict = Some((ok, log_ratio));
        self.ray = None;
        self.draws.push(self.pilot.frame.to_x(self.q), 1.0);
        true
    }

    fn stage(&self) -> usize {
        if !self.pilot.done() { 0 } else if self.glass.is_none() { 1 } else { 2 }
    }
}

impl Sampler for SnellBilliard {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage() {
            0 => {
                self.pilot.step(o, rng);
            }
            1 => self.cut(o, rng),
            _ => {
                if self.ray.is_none() {
                    self.fire(rng);
                }
                return self.fly(o, rng);
            }
        }
        false
    }

    fn phase(&self) -> Phase {
        match (self.stage(), self.verdict) {
            (0, _) => Phase::new(self.pilot.progress(), Tone::Active),
            (1, _) => Phase::new("Cut the glass", Tone::Secondary),
            (_, Some((true, _))) => Phase::new("Ray accepted", Tone::Good),
            (_, Some((false, _))) => Phase::new("Ray rejected", Tone::Bad),
            _ if self.path.is_empty() => Phase::new("Glass frozen", Tone::Secondary),
            _ if self.hit == Hit::Reflected => Phase::new("Total internal reflection", Tone::Warning),
            _ => Phase::new("Refracted at a facet", Tone::Active),
        }
    }

    fn stages(&self) -> Vec<(String, u8)> {
        itinerary(&STAGES, self.stage())
    }

    fn narrate(&self) -> Narration {
        if self.stage() < 2 {
            return Narration::new(
                "Pilot survey",
                self.pilot.tell(),
                "The readings set how dense each pane of glass is. The glass is frozen before the first ray, so every ray can be retraced.",
            )
            .fact("Pilot evaluations", self.pilot.points.len().to_string());
        }
        let end = || at([self.path[self.path.len() - 2], self.path[self.path.len() - 1]]);
        let said = match (self.verdict, self.hit) {
            _ if self.path.is_empty() => {
                return Narration::new(
                    "Cut the glass",
                    format!("Split the plane into {} Voronoi panes, each with one flat potential.", self.panes.len() / 3),
                    "Inside a pane the potential is constant, so a ray flies straight and needs no gradient.",
                )
                .fact("Panes", (self.panes.len() / 3).to_string());
            }
            (Some((ok, log_ratio)), _) => Narration::new(
                if ok { "Accepted the ray" } else { "Rejected the ray" },
                format!("The flight ended at {} with acceptance probability {}.", end(), chance(log_ratio)),
                "The ray follows the glass exactly. One density reading at its end corrects for the gap between the glass and the true posterior.",
            ),
            (None, Hit::Reflected) => Narration::new(
                "Reflected totally",
                format!("At {} the ray was too shallow to climb into the darker pane, so it bounced off the facet.", end()),
                "A reflection keeps the speed and reverses only the part that points across the facet, as a light ray does inside glass.",
            ),
            _ => Narration::new(
                "Refracted at a facet",
                format!("Crossed into a new pane at {} and bent by Snell's law.", end()),
                "The speed across the facet changes to pay for the step in potential. The speed along it stays the same.",
            ),
        };
        said.fact("Refractions on this ray", (self.bends.len() / 2).to_string())
            .fact("Total reflections on this ray", self.sparks.len().to_string())
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        out.push(Metric::new("Pilot evaluations", self.pilot.points.len().to_string()));
        let n = self.rays.0 as f64;
        if n > 0.0 {
            out.push(Metric::new("Rays accepted", format!("{:.0}%", 100.0 * self.rays.1 as f64 / n)));
            out.push(Metric::new("Refractions per ray", format!("{:.1}", self.facets[0] as f64 / n)));
            out.push(Metric::new("Reflections per ray", format!("{:.1}", self.facets[1] as f64 / n)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        if self.glass.is_none() {
            return self.pilot.scene(s);
        }
        s.segments(Ink::Frame, &self.edges, 1.2, 0.75);
        s.weighted_dots(Ink::Frame, &self.panes, 4.0, 0.6);
        let start = self.pilot.frame.to_x(self.q);
        if self.path.len() < 4 {
            return s.marker(Ink::Primary, start, 5.0);
        }
        let ink = match self.verdict {
            None => Ink::Primary,
            Some((true, _)) => Ink::Accept,
            Some((false, _)) => Ink::Reject,
        };
        let step = &self.path[self.path.len() - 4..];
        s.rolling(|s| s.path(ink, &self.path, 2.4, 0.95));
        s.dots(Ink::Secondary, &self.bends, 2.2, 0.85);
        for spark in &self.sparks {
            s.marker(Ink::Focus, *spark, 4.2);
        }
        // A rejected ray leaves the chain where it was.
        if self.verdict.is_some_and(|v| !v.0) {
            s.ring(Ink::Reject, [step[2], step[3]], 6.0, 1.0);
            s.marker(Ink::Primary, start, 5.0);
        } else {
            s.head(Ink::Primary, step, 5.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    fn ready(id: TargetId) -> (Oracle, SnellBilliard, Rng) {
        let o = Oracle::new(Target::new(id, 1));
        let mut rng = Rng::new(2);
        let mut s = SnellBilliard::new(&o, [f64::NAN; 2]);
        while s.stage() < 2 {
            s.step(&o, &mut rng);
        }
        (o, s, rng)
    }

    fn flight(g: &Glass, q: [f64; 2], p: [f64; 2], left: f64) -> (Ray, [usize; 2]) {
        let mut r = Ray { q, p, cell: g.cell(q), left };
        let mut hits = [0; 2];
        loop {
            match g.advance(&mut r) {
                Hit::Refracted => hits[0] += 1,
                Hit::Reflected => hits[1] += 1,
                Hit::Ended => return (r, hits),
            }
        }
    }

    #[test]
    fn rays_retrace_keep_energy_and_keep_volume() {
        for id in [TargetId::Banana, TargetId::Donut, TargetId::FourModes, TargetId::Funnel] {
            let (_, s, mut rng) = ready(id);
            let g = s.glass.as_ref().unwrap();
            let (mut seen, mut smooth) = ([0; 2], 0);
            for _ in 0..300 {
                let q = s.pilot.points[(rng.uniform() * s.pilot.points.len() as f64) as usize];
                let p = [rng.normal(), rng.normal()];
                let (r, hits) = flight(g, q, p, 2.5);
                seen = [seen[0] + hits[0], seen[1] + hits[1]];
                let h = |cell: usize, p: [f64; 2]| g.potential[cell] + 0.5 * (p[0] * p[0] + p[1] * p[1]);
                assert!((h(r.cell, r.p) - h(g.cell(q), p)).abs() < 1e-9, "{id:?}: energy");
                let (back, again) = flight(g, r.q, [-r.p[0], -r.p[1]], 2.5);
                assert_eq!(hits, again);
                assert!(dist2(back.q, q).sqrt() < 1e-7 && (back.p[0] + p[0]).hypot(back.p[1] + p[1]) < 1e-7, "{id:?}");
                // The Jacobian in all four phase-space coordinates, where nearby rays hit the same facets.
                let e = 1e-6;
                let mut jac = [[0.0; 4]; 4];
                let mut same = true;
                for c in 0..4 {
                    let ends = [e, -e].map(|d| {
                        let mut z = [q[0], q[1], p[0], p[1]];
                        z[c] += d;
                        let (r2, h2) = flight(g, [z[0], z[1]], [z[2], z[3]], 2.5);
                        same &= h2 == hits && r2.cell == r.cell;
                        [r2.q[0], r2.q[1], r2.p[0], r2.p[1]]
                    });
                    for (i, row) in jac.iter_mut().enumerate() {
                        row[c] = (ends[0][i] - ends[1][i]) / (2.0 * e);
                    }
                }
                let rough = jac.iter().flatten().any(|v| v.abs() > 200.0);
                if same && !rough {
                    smooth += 1;
                    assert!((det(jac).abs() - 1.0).abs() < 1e-3, "{id:?}: |det| = {}", det(jac));
                }
            }
            assert!(seen[0] > 100 && seen[1] > 20 && smooth > 150, "{id:?}: {seen:?}, {smooth}");
        }
    }

    fn det(mut a: [[f64; 4]; 4]) -> f64 {
        let mut d = 1.0;
        for c in 0..4 {
            let top = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
            if top != c {
                a.swap(top, c);
                d = -d;
            }
            d *= a[c][c];
            for i in c + 1..4 {
                let f = a[i][c] / a[c][c];
                for j in c..4 {
                    a[i][j] -= f * a[c][j];
                }
            }
        }
        d
    }

    #[test]
    fn one_reading_per_ray_and_no_gradient() {
        let (o, mut s, mut rng) = ready(TargetId::Banana);
        let before = o.evals();
        while s.draws.len() < 500 {
            s.step(&o, &mut rng);
        }
        assert_eq!(o.evals() - before, 500);
    }

    #[test]
    fn long_run_has_the_moments_of_the_banana_and_the_funnel() {
        for (id, mean, var) in [(TargetId::Banana, [0.0, 0.702], [2.56, 2.777]), (TargetId::Funnel, [0.0, 0.0], [2.488, 1.8225])] {
            let (o, mut s, mut rng) = ready(id);
            while s.draws.len() < 150_000 {
                s.step(&o, &mut rng);
            }
            let points: Vec<_> = s.draws.xyw.chunks_exact(3).map(|d| [d[0], d[1]]).collect();
            let (m, c) = moments(&points, &vec![1.0; points.len()]);
            for i in 0..2 {
                assert!((m[i] - mean[i]).abs() < 0.1, "{id:?}: mean {m:?}");
                assert!((c[i][i] / var[i] - 1.0).abs() < 0.15, "{id:?}: variance {c:?}");
            }
        }
    }
}
