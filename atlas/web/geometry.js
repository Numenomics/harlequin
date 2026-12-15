// Spatial role bits shared with rust/src/scene.rs. Style bits 1, 2 and 4
// remain independent so the original commands still render in the plane.
export const LINK = 8,
  SCREEN = 16,
  LOCAL = 32,
  PROFILE = 64,
  SLICE = 128,
  GRID = 256 | 512;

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

// A link says only where a move started and ended. Give it a smooth arch
// clearing the terrain, without turning intermediate positions into draws.
export function trace(frame, points, flags) {
  if (!points.length) return [];
  const { project, elevation, spacing } = frame;
  // Break the polyline where it leaves the finite grid. No fictitious
  // zero-density segments between a departing and returning scout.
  const result = [];
  const append = (p, h) => {
    if (frame.contains(p)) result.push(project(p, h));
    else if (result.length && result.at(-1)) result.push(null);
  };
  append(points[0]);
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
    const link = flags & LINK;
    const steps = Math.min(512, Math.max(link ? 12 : 1, Math.ceil(length)));
    const from = elevation(a),
      to = elevation(b);
    const lift = Math.min(0.35, 0.03 + length * 0.002);
    for (let j = 1; j <= steps; j++) {
      const t = j / steps;
      const p = j === steps ? b : [a[0] + dx * t, a[1] + dy * t];
      const z = elevation(p);
      const h = link ? Math.max(z, from + (to - from) * t) + 4 * t * (1 - t) * lift : z;
      append(p, h);
    }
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
