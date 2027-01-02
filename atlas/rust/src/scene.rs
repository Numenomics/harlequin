//! A flat draw list in world coordinates. Samplers describe what to show; the web
//! renderer owns colours, line styles and pixels. Every op has the same 6-float header
//! `[op, ink, alpha, size, flags, n]` followed by `n` payload floats.

/// Semantic ink. The renderer maps each to a colour from the panel's palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ink {
    /// The sampler's own colour: active trajectory, current state.
    Primary = 0,
    /// A second actor: backward branch, lagged chain, surrogate.
    Secondary = 1,
    /// Something discarded: rejected proposals, old trajectories.
    Ghost = 2,
    /// Accepted or final.
    Accept = 3,
    /// Rejected or diverged.
    Reject = 4,
    /// Points of attention: a U-turn, the box being split, the iterate.
    Focus = 5,
    /// Construction geometry: charts, boxes, grids, transport maps.
    Frame = 6,
    /// Faint vector fields.
    Field = 7,
}

pub mod op {
    pub const PATH: u32 = 1;
    pub const DOTS: u32 = 2;
    pub const WDOTS: u32 = 3;
    pub const ELLIPSE: u32 = 4;
    pub const RECT: u32 = 5;
    pub const ARROW: u32 = 6;
    pub const SEGS: u32 = 7;
    pub const RING: u32 = 8;
    pub const MARKER: u32 = 9;
    pub const LABEL: u32 = 10;
    /// The level set of the target at an absolute log-density. The page traces it.
    pub const LEVEL: u32 = 11;
    /// The marble: the polyline of the last step, from the state before it to the current one.
    pub const HEAD: u32 = 12;
    /// A falling particle: a path of `[x, y, h]` triples with a disc at its end. `h` is 1 on a
    /// plane above the surface and 0 on the ground. The planar plot shows its shadow.
    pub const FALL: u32 = 13;
    /// A compact regular-grid scalar field `[xmin, xmax, ymin, ymax, nx, ny, v_0, ..., v_{nx*ny-1}]`,
    /// row-major from `ymin` (row 0) up to `ymax` (row `ny - 1`). Rendered as a smooth texture in 2D.
    pub const RASTER: u32 = 14;
}

pub mod flag {
    pub const DASHED: u32 = 1;
    pub const CLOSED: u32 = 2;
    pub const FILLED: u32 = 4;
    // Spatial semantics. The planar renderer only reads the three style bits above.
    pub const LINK: u32 = 8; // endpoint pair, no intermediate states
    pub const SCREEN: u32 = 16; // chart or caption in the original viewport
    pub const LOCAL: u32 = 32; // fitted axes at the centre's elevation
    pub const PROFILE: u32 = 64; // sideways conditional curve in 2D only
    pub const GRID: u32 = 256; // full fitted transport
    pub const FUNNEL_GRID: u32 = 512; // non-centring before whitening
    pub const SLICE: u32 = 128; // fixed-coordinate cut through the posterior
    pub const ROLL: u32 = 1024; // ends where the marble is while it rolls through the last step
}

#[derive(Default, Debug)]
pub struct Scene {
    pub ops: Vec<f64>,
    pub labels: Vec<String>,
    role: u32,
    grid_request: Option<([f64; 4], usize)>,
    pub grid: Vec<f64>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn for_grid(bounds: [f64; 4], n: usize) -> Self {
        Self { grid_request: Some((bounds, n)), ..Self::default() }
    }

    /// The planar plot pushes a fixed lattice through the fitted map. For a
    /// surface, pull the entire visible viewport back into latent coordinates.
    /// Both views use exactly the transform active at this stage.
    pub fn transport(
        &mut self,
        kind: u32,
        inverse: impl Fn(&[f64; 2]) -> Option<Vec<f64>>,
        planar: impl FnOnce(&mut Self),
    ) {
        let Some(([l, r, b, t], n)) = self.grid_request else {
            return self.with_role(kind, planar);
        };
        self.grid.reserve(2 * n * n);
        for j in 0..n {
            let y = b + (t - b) * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = l + (r - l) * i as f64 / (n - 1) as f64;
                if let Some(z) = inverse(&[x, y]).filter(|z| Self::finite(z)) {
                    self.grid.extend_from_slice(&z[..2]);
                } else {
                    self.grid.extend_from_slice(&[f64::NAN; 2]);
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.ops.clear();
        self.labels.clear();
    }

    /// Attach spatial meaning without changing the planar primitives or payloads.
    pub fn with_role(&mut self, role: u32, draw: impl FnOnce(&mut Self)) {
        let previous = self.role;
        self.role |= role;
        draw(self);
        self.role = previous;
    }

    fn header(&mut self, op: u32, ink: Ink, alpha: f64, size: f64, flags: u32, n: usize) {
        self.ops.extend_from_slice(&[
            op as f64,
            ink as u32 as f64,
            alpha.clamp(0.0, 1.0),
            size,
            (flags | self.role) as f64,
            n as f64,
        ]);
    }

    fn finite(pts: &[f64]) -> bool {
        pts.iter().all(|v| v.is_finite())
    }

    /// Polyline through `xy` pairs. `width` in CSS pixels.
    pub fn path(&mut self, ink: Ink, xy: &[f64], width: f64, alpha: f64) {
        self.path_flags(ink, xy, width, alpha, 0);
    }

    pub fn dashed(&mut self, ink: Ink, xy: &[f64], width: f64, alpha: f64) {
        self.path_flags(ink, xy, width, alpha, flag::DASHED);
    }

    pub fn path_flags(&mut self, ink: Ink, xy: &[f64], width: f64, alpha: f64, flags: u32) {
        if xy.len() < 4 || !Self::finite(xy) {
            return;
        }
        self.header(op::PATH, ink, alpha, width, flags, xy.len() & !1);
        self.ops.extend_from_slice(&xy[..xy.len() & !1]);
    }

    /// Discs of `radius` px at `xy` pairs.
    pub fn dots(&mut self, ink: Ink, xy: &[f64], radius: f64, alpha: f64) {
        if xy.len() < 2 || !Self::finite(xy) {
            return;
        }
        self.header(op::DOTS, ink, alpha, radius, 0, xy.len() & !1);
        self.ops.extend_from_slice(&xy[..xy.len() & !1]);
    }

    /// Discs at `[x, y, w]` triples; the renderer scales opacity and size by `w / max w`.
    pub fn weighted_dots(&mut self, ink: Ink, xyw: &[f64], radius: f64, alpha: f64) {
        if xyw.len() < 3 || !Self::finite(xyw) {
            return;
        }
        let n = xyw.len() - xyw.len() % 3;
        self.header(op::WDOTS, ink, alpha, radius, 0, n);
        self.ops.extend_from_slice(&xyw[..n]);
    }

    /// Ellipse `{ c + scale * L u : |u| = 1 }` for a lower-triangular `L = [l00, l10, l11]`.
    pub fn ellipse(&mut self, ink: Ink, c: [f64; 2], l: [f64; 3], scale: f64, alpha: f64, flags: u32) {
        let p = [c[0], c[1], l[0] * scale, l[1] * scale, l[2] * scale];
        if !Self::finite(&p) {
            return;
        }
        self.header(op::ELLIPSE, ink, alpha, 1.0, flags, 5);
        self.ops.extend_from_slice(&p);
    }

    pub fn rect(&mut self, ink: Ink, r: [f64; 4], alpha: f64, flags: u32) {
        if !Self::finite(&r) {
            return;
        }
        self.header(op::RECT, ink, alpha, 1.0, flags, 4);
        self.ops.extend_from_slice(&r);
    }

    pub fn arrow(&mut self, ink: Ink, from: [f64; 2], to: [f64; 2], width: f64, alpha: f64) {
        let p = [from[0], from[1], to[0], to[1]];
        if !Self::finite(&p) {
            return;
        }
        self.header(op::ARROW, ink, alpha, width, 0, 4);
        self.ops.extend_from_slice(&p);
    }

    /// Independent segments `[x0, y0, x1, y1]*`.
    pub fn segments(&mut self, ink: Ink, segs: &[f64], width: f64, alpha: f64) {
        if segs.len() < 4 || !Self::finite(segs) {
            return;
        }
        let n = segs.len() - segs.len() % 4;
        self.header(op::SEGS, ink, alpha, width, 0, n);
        self.ops.extend_from_slice(&segs[..n]);
    }

    /// Circle of `radius_px` pixels around a world point.
    pub fn ring(&mut self, ink: Ink, at: [f64; 2], radius_px: f64, alpha: f64) {
        if !Self::finite(&at) {
            return;
        }
        self.header(op::RING, ink, alpha, radius_px, 0, 2);
        self.ops.extend_from_slice(&at);
    }

    /// The current state: a solid disc with a halo.
    pub fn marker(&mut self, ink: Ink, at: [f64; 2], size_px: f64) {
        if !Self::finite(&at) {
            return;
        }
        self.header(op::MARKER, ink, 1.0, size_px, 0, 2);
        self.ops.extend_from_slice(&at);
    }

    /// The current state in motion. The page rolls the marble along `step`, together with
    /// everything drawn by `rolling`, in the time that the step stays on screen. Only for steps
    /// that really cross the points in between, such as a leapfrog drift.
    pub fn head(&mut self, ink: Ink, step: &[f64], size_px: f64) {
        if step.len() < 4 || !Self::finite(step) {
            return;
        }
        self.header(op::HEAD, ink, 1.0, size_px, 0, step.len());
        self.ops.extend_from_slice(step);
    }

    /// A path through the air over parameter space, as `[x, y, h]` triples. See `op::FALL`.
    pub fn fall(&mut self, ink: Ink, xyh: &[f64], width: f64, alpha: f64) {
        if xyh.len() < 3 || !Self::finite(xyh) {
            return;
        }
        let n = xyh.len() - xyh.len() % 3;
        self.header(op::FALL, ink, alpha, width, 0, n);
        self.ops.extend_from_slice(&xyh[..n]);
    }

    /// Paths that end with the step of `head`, and dots and arrows whose last point is its end.
    pub fn rolling(&mut self, draw: impl FnOnce(&mut Self)) {
        self.with_role(flag::ROLL, draw);
    }

    /// The boundary of `{ x : log π(x) > log_density }`, traced by the renderer.
    pub fn level(&mut self, ink: Ink, log_density: f64, width: f64, alpha: f64, flags: u32) {
        if !log_density.is_finite() {
            return;
        }
        self.header(op::LEVEL, ink, alpha, width, flags, 1);
        self.ops.push(log_density);
    }

    /// A short annotation anchored at a world point.
    pub fn label(&mut self, ink: Ink, at: [f64; 2], text: impl Into<String>) {
        if !Self::finite(&at) {
            return;
        }
        let idx = self.labels.len();
        self.labels.push(text.into());
        self.header(op::LABEL, ink, 1.0, 1.0, 0, 3);
        self.ops.extend_from_slice(&[at[0], at[1], idx as f64]);
    }

    /// A regular-grid scalar field over `bounds = [xmin, xmax, ymin, ymax]` with `nx * ny`
    /// non-negative values in row-major order from `ymin` (row 0) up to `ymax` (row `ny - 1`).
    pub fn raster(&mut self, ink: Ink, bounds: [f64; 4], nx: usize, ny: usize, values: &[f64], alpha: f64) {
        if nx == 0 || ny == 0 || values.len() != nx * ny || !Self::finite(&bounds) || !Self::finite(values) {
            return;
        }
        self.header(op::RASTER, ink, alpha, 0.0, 0, 6 + values.len());
        self.ops.extend_from_slice(&[bounds[0], bounds[1], bounds[2], bounds[3], nx as f64, ny as f64]);
        self.ops.extend_from_slice(values);
    }
}
