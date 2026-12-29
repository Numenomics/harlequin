// Spatial role bits shared with rust/src/scene.rs. Style bits 1, 2 and 4
// remain independent so the original commands still render in the plane.
export const LINK = 8,
  SCREEN = 16,
  LOCAL = 32,
  PROFILE = 64,
  SLICE = 128,
  GRID = 256 | 512;

// Height of the rim on screen, relative to half the width of the ground.
export const RELIEF = 0.62;
// Energy that reaches the rim, in nats above the lowest point of the grid.
const DEPTH = 10;

// The surface is potential energy U = -log pi, so high density is low ground.
// `v` is log pi minus its peak. The height is U / DEPTH, exact for the first
// 7 nats. Above that it bends smoothly toward the rim at 1, because U has no
// upper limit. `density` turns the density itself upside down instead.
export function valley(v, density = false) {
  if (density) return 1 - Math.exp(v);
  const u = -v / DEPTH;
  return u < 0.7 ? u : 1 - 0.3 * Math.exp((0.7 - u) / 0.3);
}

export function decodeScene(ops, layers, spatial) {
  let grid = 0;
  const commands = [],
    overlays = [],
    cells = [];
  for (let a = 0; a < ops.length; ) {
    const [op, k, alpha, size, flags, n] = ops.subarray(a, a + 6);
    const v = ops.subarray(a + 6, a + 6 + n);
    a += 6 + n;
    if (!(k >= 6 ? layers.frame : layers.path)) continue;
    if (spatial && flags & GRID) {
      grid = flags & GRID;
      continue;
    }
    if (spatial && flags & PROFILE) continue;
    const cmd = { op, k, alpha, size, flags, v };
    if (spatial && flags & SCREEN) overlays.push(cmd);
    else if (spatial && op === 5 && flags & 4) cells.push(cmd);
    else commands.push(cmd);
  }
  return { commands, overlays, cells, grid };
}

// The part [t0, t1] of the segment from `a` to `b` inside the box, or null.
export function clip(a, b, [l, r, lo, hi]) {
  let t0 = 0,
    t1 = 1;
  for (const [from, to, min, max] of [
    [a[0], b[0], l, r],
    [a[1], b[1], lo, hi],
  ]) {
    const d = to - from;
    if (!d) {
      if (from < min || from > max) return null;
      continue;
    }
    const u = (min - from) / d,
      v = (max - from) / d;
    t0 = Math.max(t0, Math.min(u, v));
    t1 = Math.min(t1, Math.max(u, v));
  }
  return t0 <= t1 ? [t0, t1] : null;
}

// A link says only where a move started and ended. Give it a smooth arch
// clearing the terrain, without turning intermediate positions into draws.
export function trace(frame, points, flags) {
  if (!points.length) return [];
  const { project, elevation, spacing, bounds } = frame;
  const [l, r, lo, hi] = bounds;
  // Break the polyline where it leaves the finite grid. No fictitious
  // segments along the rim between a departing and returning scout.
  const result = [];
  if (frame.contains(points[0])) result.push(project(points[0], elevation(points[0])));
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1],
      b = points[i];
    const dx = b[0] - a[0],
      dy = b[1] - a[1];
    if (flags & LOCAL) {
      const z = elevation([a[0] + dx / 2, a[1] + dy / 2]);
      return [project(a, z), project(b, z)];
    }
    const length = Math.hypot(dx / spacing[0], dy / spacing[1]);
    if (!length) continue;
    // Follow only the part over the surface. A cell or a tail excursion can be
    // many times wider than the grid, and must not dilute the steps on it.
    const inside = clip(a, b, bounds);
    if (!inside) {
      if (result.length && result.at(-1)) result.push(null);
      continue;
    }
    const [t0, t1] = inside;
    const link = flags & LINK;
    const steps = Math.min(512, Math.max(link ? 12 : 1, Math.ceil(length * (t1 - t0))));
    const from = elevation(a),
      to = elevation(b);
    const lift = Math.min(0.35, 0.03 + length * 0.002);
    // A segment that starts inside continues from the last point.
    if (t0 > 0 && result.length && result.at(-1)) result.push(null);
    for (let j = t0 > 0 ? 0 : 1; j <= steps; j++) {
      const t = t0 + ((t1 - t0) * j) / steps;
      // Rounding must not push an entry or exit point off the grid.
      const p =
        t === 1
          ? b
          : [Math.min(r, Math.max(l, a[0] + dx * t)), Math.min(hi, Math.max(lo, a[1] + dy * t))];
      const z = elevation(p);
      const h = link ? Math.max(z, from + (to - from) * t) + 4 * t * (1 - t) * lift : z;
      result.push(project(p, h));
    }
    if (t1 < 1) result.push(null);
  }
  return result;
}

// Ellipses represent fitted scales in parameter space. A horizontal section
// through the centre preserves those scales even on an asymmetric ridge.
export function ellipse(frame, v) {
  const z = frame.elevation(v);
  return Array.from({ length: 97 }, (_, i) => {
    const a = (i * Math.PI) / 48;
    return frame.project([v[0] + v[2] * Math.cos(a), v[1] + v[3] * Math.cos(a) + v[4] * Math.sin(a)], z);
  });
}

// Trace a level set on an (n + 1)² grid. Stitch interpolated crossings by
// grid-edge number. A border of `outside` closes clipped regions. Returns
// loops of points `[u, v, closure]` with both axes from 0 to 1. `closure` marks a
// point that only closes a loop at the frame and is not on the level set.
export function isolines(values, n, level, outside = 0) {
  const k = n + 1,
    stride = k + 2,
    edges = new Map(),
    pos = new Map(),
    loops = [];
  const unit = (v) => Math.max(0, Math.min(1, (v + 0.5) / k));
  const at = (i, j) => (i < 0 || j < 0 || i > n || j > n ? outside : values[i + j * k]);
  function link(a, b) {
    if (!edges.has(a)) edges.set(a, []);
    edges.get(a).push(b);
  }
  for (let j = -1; j <= n; j++)
    for (let i = -1; i <= n; i++) {
      const a = at(i, j),
        b = at(i + 1, j),
        c = at(i + 1, j + 1),
        e = at(i, j + 1);
      if (Math.max(a, b, c, e) < level || Math.min(a, b, c, e) >= level) continue;
      const h = ((j + 1) * stride + i + 1) * 2,
        ids = [];
      const beyond = (x, y) => x < 0 || y < 0 || x > n || y > n;
      function cross(id, x, y) {
        ids.push(id);
        pos.set(id, [unit(x), unit(y), beyond(x, y)]);
      }
      if (a >= level !== b >= level) cross(h, i + (level - a) / (b - a), j);
      if (b >= level !== c >= level) cross(h + 3, i + 1, j + (level - b) / (c - b));
      if (e >= level !== c >= level) cross(h + 2 * stride, i + (level - e) / (c - e), j + 1);
      if (a >= level !== e >= level) cross(h + 1, i, j + (level - a) / (e - a));
      if (ids.length === 4 && (a + b + c + e) / 4 >= level !== a >= level) ids.push(ids.shift());
      for (let m = 0; m < ids.length; m += 2) {
        link(ids[m], ids[m + 1]);
        link(ids[m + 1], ids[m]);
      }
    }
  for (const first of edges.keys()) {
    let id = first;
    const loop = [pos.get(id)];
    while (edges.has(id)) {
      const links = edges.get(id);
      edges.delete(id);
      id = edges.has(links[0]) ? links[0] : links[1];
      if (!pos.has(id)) break;
      loop.push(pos.get(id));
    }
    loops.push(loop);
  }
  return loops;
}
