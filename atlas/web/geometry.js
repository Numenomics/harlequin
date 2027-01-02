// Spatial role bits shared with rust/src/scene.rs. Style bits 1, 2 and 4
// remain independent so the original commands still render in the plane.
export const LINK = 8,
  SCREEN = 16,
  LOCAL = 32,
  PROFILE = 64,
  SLICE = 128,
  GRID = 256 | 512;
// The marble. Flagged commands move with it. See `roll`.
export const ROLL = 1024,
  HEAD = 12,
  FALL = 13,
  RASTER = 14;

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

// The marble covers its last step in the time that the step has on screen. The
// engine gives the curve of that step, so every place in between is on the true
// path. `t` runs from 0 to 1. A path ends at the marble, its newest dot waits
// for it, and an arrow travels with it.
export function roll(commands, t) {
  if (t >= 1) return commands;
  let head = null;
  for (let i = 0; i < commands.length; i++) {
    if (commands[i].op === HEAD) {
      head = commands[i];
      break;
    }
  }
  if (!head) return commands;
  const hv = head.v;
  const legs = (hv.length >> 1) - 1;
  const scaled = t * legs;
  const leg = Math.floor(scaled);
  const rest = scaled - leg;
  const off = leg << 1;
  const ax = hv[off],
    ay = hv[off + 1],
    cx = hv[off + 2],
    cy = hv[off + 3];
  const bx = hv[hv.length - 2],
    by = hv[hv.length - 1];
  const x = ax + (cx - ax) * rest,
    y = ay + (cy - ay) * rest;
  const doneLen = off + 4;
  const done = new Array(doneLen);
  for (let i = 0; i < off + 2; i++) done[i] = hv[i];
  done[off + 2] = x;
  done[off + 3] = y;
  const out = new Array(commands.length);
  const dx = x - bx,
    dy = y - by;
  for (let i = 0; i < commands.length; i++) {
    const command = commands[i];
    if (command === head) {
      out[i] = { op: command.op, k: command.k, alpha: command.alpha, size: command.size, flags: command.flags, v: done };
      continue;
    }
    const { op, flags, v } = command;
    if (!(flags & ROLL)) {
      out[i] = command;
      continue;
    }
    if (op === 1) {
      const keep = Math.max(0, v.length - hv.length);
      const nv = new Array(keep + doneLen);
      for (let j = 0; j < keep; j++) nv[j] = v[j];
      for (let j = 0; j < doneLen; j++) nv[keep + j] = done[j];
      out[i] = { op, k: command.k, alpha: command.alpha, size: command.size, flags, v: nv };
    } else if (op === 2) {
      out[i] = { op, k: command.k, alpha: command.alpha, size: command.size, flags, v: v.subarray(0, Math.max(0, v.length - 2)) };
    } else if (op === 6) {
      out[i] = { op, k: command.k, alpha: command.alpha, size: command.size, flags, v: [v[0] + dx, v[1] + dy, v[2] + dx, v[3] + dy] };
    } else {
      out[i] = command;
    }
  }
  return out;
}

// A particle falling onto the surface, from `[x, y, h]` triples. `h` is 1 on a
// plane above the rim and 0 on the ground, which the path meets where it lands.
const SKY = 1.15;
export function fall({ project, elevation }, v) {
  return Array.from({ length: Math.floor(v.length / 3) }, (_, i) => {
    const p = [v[3 * i], v[3 * i + 1]],
      h = v[3 * i + 2];
    return project(p, h * SKY + (1 - h) * elevation(p));
  });
}

// Reads `[op, ink, alpha, size, flags, n, ...n values]` records. It stops at a
// record that is cut short, because nothing after it can be trusted.
export function decodeScene(ops, layers, spatial) {
  let grid = 0;
  const commands = [],
    overlays = [],
    cells = [];
  for (let a = 0; a + 6 <= ops.length; ) {
    const op = ops[a],
      k = ops[a + 1],
      alpha = ops[a + 2],
      size = ops[a + 3],
      flags = ops[a + 4],
      n = ops[a + 5];
    if (!Number.isInteger(n) || n < 0 || a + 6 + n > ops.length) break;
    const v = ops.subarray(a + 6, a + 6 + n);
    a += 6 + n;
    if (op === FALL && (!n || n % 3)) continue;
    if (op === RASTER) {
      if (n < 6) continue;
      const nx = v[4],
        ny = v[5];
      if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx <= 0 || ny <= 0 || n !== 6 + nx * ny) continue;
    }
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

// Reusable flat typed-array scratch tables for `isolines` (zero Map/object churn).
let isoCap = 0;
let isoEdgeA = new Int32Array(0);
let isoEdgeB = new Int32Array(0);
let isoPosU = new Float64Array(0);
let isoPosV = new Float64Array(0);
let isoPosC = new Uint8Array(0);
let isoActive = new Int32Array(0);

function ensureIsoBuffers(maxEdges) {
  if (maxEdges <= isoCap) return;
  isoCap = maxEdges;
  isoEdgeA = new Int32Array(maxEdges).fill(-1);
  isoEdgeB = new Int32Array(maxEdges).fill(-1);
  isoPosU = new Float64Array(maxEdges);
  isoPosV = new Float64Array(maxEdges);
  isoPosC = new Uint8Array(maxEdges);
  isoActive = new Int32Array(maxEdges);
}

// Trace a level set on an (n + 1)² grid. Stitch interpolated crossings by
// grid-edge number using flat typed arrays (zero Map allocations). A border of
// `outside` closes clipped regions. Returns loops of points `[u, v, closure]`
// with both axes from 0 to 1. `closure` marks a point that only closes a loop
// at the frame and is not on the level set.
export function isolines(values, n, level, outside = 0) {
  const k = n + 1,
    stride = k + 2,
    invK = 1 / k;
  const maxEdges = ((n + 2) * stride + n + 2) * 2 + 4;
  ensureIsoBuffers(maxEdges);

  const edgeA = isoEdgeA,
    edgeB = isoEdgeB,
    posU = isoPosU,
    posV = isoPosV,
    posC = isoPosC,
    active = isoActive;
  let activeLen = 0;

  let id0 = 0,
    id1 = 0,
    id2 = 0,
    id3 = 0;

  const link = (p, q) => {
    if (edgeA[p] === -1) {
      edgeA[p] = q;
      active[activeLen++] = p;
    } else {
      edgeB[p] = q;
    }
    if (edgeA[q] === -1) {
      edgeA[q] = p;
      active[activeLen++] = q;
    } else {
      edgeB[q] = p;
    }
  };

  const emitCell = (i, j, a, b, c, e, h) => {
    const ab = a >= level;
    const bb = b >= level;
    const cb = c >= level;
    const eb = e >= level;
    let count = 0;

    if (ab !== bb) {
      const x = i + (level - a) / (b - a);
      const u = (x + 0.5) * invK;
      const v = (j + 0.5) * invK;
      posU[h] = u < 0 ? 0 : u > 1 ? 1 : u;
      posV[h] = v < 0 ? 0 : v > 1 ? 1 : v;
      posC[h] = x < 0 || j < 0 || x > n || j > n ? 1 : 0;
      id0 = h;
      count = 1;
    }
    if (bb !== cb) {
      const id = h + 3;
      const y = j + (level - b) / (c - b);
      const x = i + 1;
      const u = (x + 0.5) * invK;
      const v = (y + 0.5) * invK;
      posU[id] = u < 0 ? 0 : u > 1 ? 1 : u;
      posV[id] = v < 0 ? 0 : v > 1 ? 1 : v;
      posC[id] = x < 0 || y < 0 || x > n || y > n ? 1 : 0;
      if (count === 0) id0 = id;
      else id1 = id;
      count++;
    }
    if (eb !== cb) {
      const id = h + 2 * stride;
      const x = i + (level - e) / (c - e);
      const y = j + 1;
      const u = (x + 0.5) * invK;
      const v = (y + 0.5) * invK;
      posU[id] = u < 0 ? 0 : u > 1 ? 1 : u;
      posV[id] = v < 0 ? 0 : v > 1 ? 1 : v;
      posC[id] = x < 0 || y < 0 || x > n || y > n ? 1 : 0;
      if (count === 0) id0 = id;
      else if (count === 1) id1 = id;
      else id2 = id;
      count++;
    }
    if (ab !== eb) {
      const id = h + 1;
      const y = j + (level - a) / (e - a);
      const u = (i + 0.5) * invK;
      const v = (y + 0.5) * invK;
      posU[id] = u < 0 ? 0 : u > 1 ? 1 : u;
      posV[id] = v < 0 ? 0 : v > 1 ? 1 : v;
      posC[id] = i < 0 || y < 0 || i > n || y > n ? 1 : 0;
      if (count === 1) id1 = id;
      else id3 = id;
      count++;
    }

    if (count === 2) {
      link(id0, id1);
    } else if (count === 4) {
      if (((a + b + c + e) * 0.25 >= level) !== ab) {
        link(id1, id2);
        link(id3, id0);
      } else {
        link(id0, id1);
        link(id2, id3);
      }
    }
  };

  // Top border row (j = -1)
  {
    let b = outside,
      c = outside;
    const outAbove = outside >= level;
    for (let i = -1; i <= n; i++) {
      const a = b,
        e = c;
      b = outside;
      c = i + 1 <= n ? values[i + 1] : outside;
      if ((a >= level) === outAbove && (c >= level) === outAbove && (e >= level) === outAbove) continue;
      emitCell(i, -1, a, b, c, e, (i + 1) * 2);
    }
  }

  // Interior rows (0 <= j < n): branch-free inner scan over [0..n-1]
  for (let j = 0; j < n; j++) {
    const row0 = j * k;
    const row1 = row0 + k;
    const hBase = (j + 1) * stride * 2;
    // Left border cell (i = -1)
    {
      const b = values[row0],
        c = values[row1];
      const ab = outside >= level;
      if (ab !== (b >= level) || ab !== (c >= level)) emitCell(-1, j, outside, b, c, outside, hBase);
    }
    // Tight interior cells (0 <= i < n)
    let a = values[row0],
      e = values[row1];
    let ab = a >= level,
      eb = e >= level;
    for (let i = 0; i < n; i++) {
      const b = values[row0 + i + 1];
      const c = values[row1 + i + 1];
      const bb = b >= level;
      const cb = c >= level;
      if (ab !== bb || ab !== cb || ab !== eb) {
        emitCell(i, j, a, b, c, e, hBase + (i + 1) * 2);
      }
      a = b;
      e = c;
      ab = bb;
      eb = cb;
    }
    // Right border cell (i = n)
    {
      const ob = outside >= level;
      if (ab !== ob || eb !== ob) emitCell(n, j, a, outside, outside, e, hBase + (n + 1) * 2);
    }
  }

  // Bottom border row (j = n)
  {
    let b = outside,
      c = outside;
    const row0 = n * k;
    const hBase = (n + 1) * stride * 2;
    const outAbove = outside >= level;
    for (let i = -1; i <= n; i++) {
      const a = b,
        e = c;
      b = i + 1 <= n ? values[row0 + i + 1] : outside;
      c = outside;
      if ((a >= level) === outAbove && (b >= level) === outAbove && (e >= level) === outAbove) continue;
      emitCell(i, n, a, b, c, e, hBase + (i + 1) * 2);
    }
  }

  const loops = [];
  for (let idx = 0; idx < activeLen; idx++) {
    const first = active[idx];
    if (edgeA[first] < 0) continue;
    let id = first;
    const loop = [[posU[id], posV[id], posC[id] !== 0]];
    while (edgeA[id] >= 0) {
      const n0 = edgeA[id],
        n1 = edgeB[id];
      edgeA[id] = -2;
      const next = n0 >= 0 && edgeA[n0] >= 0 ? n0 : n1;
      if (next < 0) break;
      id = next;
      loop.push([posU[id], posV[id], posC[id] !== 0]);
    }
    loops.push(loop);
  }

  // O(contour_length) cleanup of touched slots only.
  for (let idx = 0; idx < activeLen; idx++) {
    const id = active[idx];
    edgeA[id] = -1;
    edgeB[id] = -1;
  }

  return loops;
}
