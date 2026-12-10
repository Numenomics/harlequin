import init, { Engine, target_keys, target_info, method_keys, density_grid } from './pkg/atlas_core.js';
import { GROUPS, describe } from './methods.js';

// ---------------------------------------------------------------- constants

const SPEEDS = [
  { label: '0.1×', hz: 2.4 },
  { label: '0.25×', hz: 6 },
  { label: '0.5×', hz: 12 },
  { label: '1×', hz: 24 },
  { label: '2×', hz: 48 },
  { label: '5×', hz: 120 },
  { label: '10×', hz: 240 },
  { label: '10 draws/frame', draws: 10 },
  { label: '100 draws/frame', draws: 100 },
];
const HPD_LEVELS = [0.5, 0.8, 0.95, 0.99];
const TIER_WORDS = { T0: 'unbiased at any run length', T1: 'certified bounds', T2: 'exact in the long run', T3: 'approximate, tunable' };
const FONT = '"Alegreya", Georgia, serif';
const GRID = 150;
const THUMB_GRID = 64;
const STRIP = 30;
const MARGINAL_BINS = 44;
const MAX_SHOWN = 2500;
const READOUT_HZ = 5;
const FRAME_BUDGET_MS = 14;

const INK_NAMES = ['primary', 'secondary', 'ghost', 'accept', 'reject', 'focus', 'frame', 'field'];
const OP = { PATH: 1, DOTS: 2, WDOTS: 3, ELLIPSE: 4, RECT: 5, ARROW: 6, SEGS: 7, RING: 8, MARKER: 9, LABEL: 10 };
const FLAG = { DASHED: 1, CLOSED: 2, FILLED: 4 };

// ---------------------------------------------------------------- state

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = {
  target: 'banana',
  targetSeed: 1,
  method: 'cascade',
  params: {},
  compare: true,
  running: !reduceMotion,
  speed: 3,
  seed: 1,
};

let targets = [];
let methods = [];
let palette = {};
let densityCache = { key: '', lp: null, levels: null, info: null };
const thumbCache = new Map();

const panels = {
  ref: makePanel('ref', 'cobalt'),
  main: makePanel('main', 'cerise'),
};

function makePanel(id, inkVar) {
  const sheet = document.getElementById(`sheet-${id}`);
  return {
    id,
    inkVar,
    sheet,
    canvas: sheet.querySelector('canvas'),
    phase: sheet.querySelector('.phase'),
    tally: sheet.querySelector('.tally'),
    engine: null,
    bg: document.createElement('canvas'),
    bgKey: '',
    history: [],
    lastStep: -1,
    readout: null,
  };
}

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- colour

function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(`--${n}`).trim();
  palette = {
    paper: v('paper'), sheet: v('sheet'), ink: v('ink'), ink2: v('ink-2'), muted: v('muted'),
    rule: v('rule'), contour: v('contour'), cobalt: v('cobalt'), cerise: v('cerise'),
    violet: v('violet'), amber: v('amber'), green: v('green'), red: v('red'),
    tints: [v('tint-1'), v('tint-2'), v('tint-3'), v('tint-4')],
  };
}

function inkColor(panel, ink) {
  switch (INK_NAMES[ink]) {
    case 'primary': return palette[panel.inkVar];
    case 'secondary': return palette.violet;
    case 'ghost': return palette.muted;
    case 'accept': return palette.green;
    case 'reject': return palette.red;
    case 'focus': return palette.amber;
    case 'frame': return palette.ink2;
    case 'field': return palette.contour;
    default: return palette.ink;
  }
}

function legendColor(ink) {
  return inkColor(panels.main, INK_NAMES.indexOf(ink));
}

function hexToRgb(hex) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// ---------------------------------------------------------------- targets and density

function parseInfo(key, seed) {
  const [name, blurb, xl, yl, eq, x0, x1, y0, y1] = target_info(key, seed).split('\u001f');
  return { key, name, blurb, xLabel: xl, yLabel: yl, equal: eq === '1', bounds: [x0, x1, y0, y1].map(Number) };
}

/** HPD thresholds in log-density for a grid of log-densities (max 0). */
function hpdLevels(lp) {
  const p = Array.from(lp, (v) => Math.exp(v)).sort((a, b) => b - a);
  const total = p.reduce((s, v) => s + v, 0);
  const out = [];
  let acc = 0;
  let i = 0;
  for (const level of HPD_LEVELS) {
    while (i < p.length && acc < level * total) acc += p[i++];
    out.push(Math.log(Math.max(p[Math.max(0, i - 1)], 1e-300)));
  }
  return out;
}

/** Credible mass above each cell's density: 0 at the mode, 1 in the far tails. */
function massAbove(lp) {
  const idx = Array.from(lp.keys()).sort((a, b) => lp[b] - lp[a]);
  const total = idx.reduce((s, k) => s + Math.exp(lp[k]), 0);
  const out = new Float64Array(lp.length);
  let acc = 0;
  for (const k of idx) {
    acc += Math.exp(lp[k]);
    out[k] = acc / total;
  }
  return out;
}

/** Exact marginal densities on the grid, each scaled so its cells sum to 1. */
function marginals(lp, n) {
  const mx = new Float64Array(n);
  const my = new Float64Array(n);
  let total = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const p = Math.exp(lp[j * n + i]);
      mx[i] += p;
      my[j] += p;
      total += p;
    }
  }
  for (let i = 0; i < n; i++) {
    mx[i] /= total;
    my[i] /= total;
  }
  return { mx, my };
}

function makeDensity(target, seed, n) {
  const lp = density_grid(target, seed, n, n);
  return { key: `${target}:${seed}`, n, lp, levels: hpdLevels(lp), mass: massAbove(lp), info: parseInfo(target, seed), ...marginals(lp, n) };
}

function ensureDensity() {
  const key = `${state.target}:${state.targetSeed}`;
  if (densityCache.key !== key) densityCache = makeDensity(state.target, state.targetSeed, GRID);
  return densityCache;
}

/** Marching squares on a cell-centred grid; returns segments in world coordinates. */
function contourSegments(lp, nx, ny, level, bounds) {
  const segs = [];
  const [x0, x1, y0, y1] = bounds;
  const wx = (i) => x0 + ((i + 0.5) / nx) * (x1 - x0);
  const wy = (j) => y0 + ((j + 0.5) / ny) * (y1 - y0);
  const v = (i, j) => lp[j * nx + i];
  const lerp = (a, b) => (level - a) / (b - a);
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = v(i, j), b = v(i + 1, j), c = v(i + 1, j + 1), d = v(i, j + 1);
      const code = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (c > level ? 4 : 0) | (d > level ? 8 : 0);
      if (code === 0 || code === 15) continue;
      const bottom = () => [wx(i + lerp(a, b)), wy(j)];
      const right = () => [wx(i + 1), wy(j + lerp(b, c))];
      const top = () => [wx(i + lerp(d, c)), wy(j + 1)];
      const left = () => [wx(i), wy(j + lerp(a, d))];
      const push = (p, q) => segs.push(p[0], p[1], q[0], q[1]);
      switch (code) {
        case 1: case 14: push(left(), bottom()); break;
        case 2: case 13: push(bottom(), right()); break;
        case 3: case 12: push(left(), right()); break;
        case 4: case 11: push(right(), top()); break;
        case 6: case 9: push(bottom(), top()); break;
        case 7: case 8: push(left(), top()); break;
        case 5: push(left(), top()); push(bottom(), right()); break;
        case 10: push(left(), bottom()); push(right(), top()); break;
        default: break;
      }
    }
  }
  return segs;
}

// ---------------------------------------------------------------- geometry

/** Plot rectangle in CSS pixels and world→pixel transform for a canvas. */
function frame(w, h, info, margins = { l: 40, r: STRIP + 14, t: STRIP + 12, b: 30 }) {
  const [x0, x1, y0, y1] = info.bounds;
  let pw = w - margins.l - margins.r;
  let ph = h - margins.t - margins.b;
  let ox = margins.l;
  let oy = margins.t;
  if (info.equal) {
    const s = Math.min(pw / (x1 - x0), ph / (y1 - y0));
    const nw = s * (x1 - x0);
    const nh = s * (y1 - y0);
    ox += (pw - nw) / 2;
    oy += (ph - nh) / 2;
    pw = nw;
    ph = nh;
  }
  const sx = pw / (x1 - x0);
  const sy = ph / (y1 - y0);
  return {
    ox, oy, pw, ph, sx, sy,
    X: (x) => ox + (x - x0) * sx,
    Y: (y) => oy + ph - (y - y0) * sy,
  };
}

function niceStep(span, target) {
  const raw = span / target;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

function fmtTick(v, step) {
  const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return v.toFixed(d).replace('-', '−');
}

// ---------------------------------------------------------------- background (the map)

function drawMap(ctx, w, h, dens, compact = false) {
  const { lp, levels, mass, info, n: G } = dens;
  const f = compact ? frame(w, h, info, { l: 2, r: 2, t: 2, b: 2 }) : frame(w, h, info);
  ctx.fillStyle = palette.sheet;
  ctx.fillRect(0, 0, w, h);

  // Relief: one flat wash per highest-density region, deepest in the 50% core.
  const img = new ImageData(G, G);
  const tints = palette.tints.map(hexToRgb);
  for (let j = 0; j < G; j++) {
    for (let i = 0; i < G; i++) {
      const k = j * G + i;
      const band = HPD_LEVELS.findIndex((l) => mass[k] <= l);
      if (band < 0) continue;
      const o = ((G - 1 - j) * G + i) * 4;
      img.data.set([...tints[band], 255], o);
    }
  }
  const tmp = document.createElement('canvas');
  tmp.width = G;
  tmp.height = G;
  tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(tmp, f.ox, f.oy, f.pw, f.ph);
  ctx.restore();

  // Contours at the highest-density-region levels, heaviest at 50%.
  const widths = compact ? [0.9, 0.7, 0.6, 0.5] : [1.4, 1, 0.8, 0.7];
  const labelSpots = [];
  levels.forEach((lev, li) => {
    const segs = contourSegments(lp, G, G, lev, info.bounds);
    ctx.strokeStyle = palette.contour;
    ctx.globalAlpha = compact ? 0.85 : 0.9 - li * 0.1;
    ctx.lineWidth = widths[li];
    ctx.setLineDash(li === 3 ? [3, 3] : []);
    ctx.beginPath();
    let best = null;
    for (let s = 0; s < segs.length; s += 4) {
      const ax = f.X(segs[s]), ay = f.Y(segs[s + 1]), bx = f.X(segs[s + 2]), by = f.Y(segs[s + 3]);
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      const score = ax - 0.35 * ay;
      if (!best || score > best.score) best = { score, x: (ax + bx) / 2, y: (ay + by) / 2 };
    }
    ctx.stroke();
    if (best) labelSpots.push({ ...best, text: `${Math.round(HPD_LEVELS[li] * 100)}` });
  });
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  if (compact) return f;

  // Contour labels, cartographic style: set on the line with a paper halo.
  ctx.font = `italic 500 13px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const placed = [];
  for (const s of labelSpots) {
    if (placed.some((p) => Math.hypot(p.x - s.x, p.y - s.y) < 22)) continue;
    placed.push(s);
    ctx.lineWidth = 4;
    ctx.strokeStyle = palette.tints[3];
    ctx.strokeText(s.text, s.x, s.y);
    ctx.fillStyle = palette.ink2;
    ctx.fillText(s.text, s.x, s.y);
  }

  // Graticule: ticks on the plot edge, labels outside.
  const [x0, x1, y0, y1] = info.bounds;
  ctx.strokeStyle = palette.muted;
  ctx.lineWidth = 1;
  ctx.strokeRect(f.ox + 0.5, f.oy + 0.5, f.pw - 1, f.ph - 1);
  ctx.fillStyle = palette.muted;
  ctx.strokeStyle = palette.ink2;
  ctx.font = `13.5px ${FONT}`;
  const xs = niceStep(x1 - x0, Math.max(3, f.pw / 90));
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.beginPath();
  for (let v = Math.ceil(x0 / xs) * xs; v <= x1 + 1e-9; v += xs) {
    const px = Math.round(f.X(v)) + 0.5;
    ctx.moveTo(px, f.oy + f.ph);
    ctx.lineTo(px, f.oy + f.ph - 5);
    ctx.fillText(fmtTick(v, xs), px, f.oy + f.ph + 4);
  }
  const ys = niceStep(y1 - y0, Math.max(3, f.ph / 70));
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = Math.ceil(y0 / ys) * ys; v <= y1 + 1e-9; v += ys) {
    const py = Math.round(f.Y(v)) + 0.5;
    ctx.moveTo(f.ox, py);
    ctx.lineTo(f.ox + 5, py);
    ctx.fillText(fmtTick(v, ys), f.ox - 5, py);
  }
  ctx.stroke();

  ctx.fillStyle = palette.ink;
  ctx.font = `italic 16px ${FONT}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillText(info.xLabel, f.ox + f.pw - 6, f.oy + f.ph - 6);
  ctx.save();
  ctx.translate(f.ox + 8, f.oy + f.ph - 8);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(info.yLabel, 0, 0);
  ctx.restore();
  drawExactMarginals(ctx, f, dens);
  return f;
}

/** Height in pixels of one marginal cell, on the scale both the exact curve and the draws use. */
function stripScale(m, bins) {
  let peak = 0;
  for (const v of m) peak = Math.max(peak, v);
  // `m` has `m.length` cells summing to 1; a histogram with `bins` cells is that much taller.
  return peak > 0 ? (STRIP - 4) / (peak * (m.length / bins) * 1.3) : 0;
}

/** The exact marginals as shaded profiles above and to the right of the map. */
function drawExactMarginals(ctx, f, dens) {
  const { mx, my, n } = dens;
  const kx = stripScale(mx, MARGINAL_BINS) * (n / MARGINAL_BINS);
  const ky = stripScale(my, MARGINAL_BINS) * (n / MARGINAL_BINS);
  const base = f.oy - 4;
  const left = f.ox + f.pw + 4;
  ctx.fillStyle = palette.tints[1];
  const profile = (move, line) => {
    ctx.beginPath();
    move();
    line();
    ctx.closePath();
    ctx.fill();
  };
  profile(
    () => ctx.moveTo(f.ox, base),
    () => {
      for (let i = 0; i < n; i++) ctx.lineTo(f.ox + ((i + 0.5) / n) * f.pw, base - Math.min(STRIP, mx[i] * kx));
      ctx.lineTo(f.ox + f.pw, base);
    },
  );
  profile(
    () => ctx.moveTo(left, f.oy + f.ph),
    () => {
      for (let j = 0; j < n; j++) ctx.lineTo(left + Math.min(STRIP, my[j] * ky), f.oy + f.ph - ((j + 0.5) / n) * f.ph);
      ctx.lineTo(left, f.oy);
    },
  );
  ctx.globalAlpha = 1;
}

/** The draws' own marginals as stepped lines over the exact profiles. */
function drawSampleMarginals(ctx, f, panel) {
  // A histogram of a handful of draws is noise, not a marginal: wait for enough to read.
  if (panel.engine.sample_count() < 25) return;
  const dens = ensureDensity();
  // All draws, not only the points shown on the map: weighted methods spread their mass
  // over the whole run.
  const h = panel.engine.marginals(MARGINAL_BINS);
  const hx = h.subarray(0, MARGINAL_BINS);
  const hy = h.subarray(MARGINAL_BINS);
  let total = 0;
  for (const w of hx) total += w;
  if (!(total > 0)) return;
  const kx = stripScale(dens.mx, MARGINAL_BINS) / total;
  const ky = stripScale(dens.my, MARGINAL_BINS) / total;
  const base = f.oy - 4;
  const left = f.ox + f.pw + 4;
  ctx.strokeStyle = palette[panel.inkVar];
  ctx.lineWidth = 1.5;
  ctx.lineJoin = 'miter';
  ctx.beginPath();
  ctx.moveTo(f.ox, base);
  for (let i = 0; i < MARGINAL_BINS; i++) {
    const y = base - Math.min(STRIP + 2, hx[i] * kx);
    ctx.lineTo(f.ox + (i / MARGINAL_BINS) * f.pw, y);
    ctx.lineTo(f.ox + ((i + 1) / MARGINAL_BINS) * f.pw, y);
  }
  ctx.lineTo(f.ox + f.pw, base);
  ctx.moveTo(left, f.oy + f.ph);
  for (let j = 0; j < MARGINAL_BINS; j++) {
    const x = left + Math.min(STRIP + 2, hy[j] * ky);
    ctx.lineTo(x, f.oy + f.ph - (j / MARGINAL_BINS) * f.ph);
    ctx.lineTo(x, f.oy + f.ph - ((j + 1) / MARGINAL_BINS) * f.ph);
  }
  ctx.lineTo(left, f.oy);
  ctx.stroke();
}

// ---------------------------------------------------------------- sheet rendering

function sizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  return { w, h, dpr };
}

function renderPanel(panel) {
  if (!panel.engine || panel.sheet.offsetParent === null) return;
  const { w, h, dpr } = sizeCanvas(panel.canvas);
  if (w === 0 || h === 0) return;
  const dens = ensureDensity();
  const bgKey = `${dens.key}:${w}x${h}@${dpr}:${palette.sheet}`;
  if (panel.bgKey !== bgKey) {
    panel.bg.width = panel.canvas.width;
    panel.bg.height = panel.canvas.height;
    const bctx = panel.bg.getContext('2d');
    bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    panel.frame = drawMap(bctx, w, h, dens);
    panel.bgKey = bgKey;
  }
  const ctx = panel.canvas.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(panel.bg, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const f = panel.frame;

  const xyw = panel.engine.samples(MAX_SHOWN);
  const kind = panel.engine.draw_kind();
  ctx.save();
  ctx.beginPath();
  ctx.rect(f.ox, f.oy, f.pw, f.ph);
  ctx.clip();
  drawSamples(ctx, f, panel, xyw, kind);
  drawScene(ctx, f, panel);
  ctx.restore();
  drawSampleMarginals(ctx, f, panel);
}

function drawSamples(ctx, f, panel, xyw, kind) {
  const color = palette[panel.inkVar];
  ctx.fillStyle = color;
  let wmax = 0;
  if (kind === 1) for (let i = 2; i < xyw.length; i += 3) wmax = Math.max(wmax, xyw[i]);
  const n = xyw.length / 3;
  for (let k = 0; k < n; k++) {
    const x = f.X(xyw[3 * k]);
    const y = f.Y(xyw[3 * k + 1]);
    let r = 1.7;
    let a = 0.45;
    if (kind === 1) {
      const t = wmax > 0 ? xyw[3 * k + 2] / wmax : 0;
      if (t <= 0) continue;
      a = 0.12 + 0.7 * Math.sqrt(t);
      r = 1.1 + 2.2 * Math.sqrt(t);
    } else if (kind === 0) {
      a = 0.3 + 0.4 * (k / n);
    }
    ctx.globalAlpha = a;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

/** Bold solid lines are the current move: a paper halo lifts them off the draws beneath. */
function haloed(size, alpha, flags) {
  return size >= 1.4 && alpha >= 0.6 && !(flags & FLAG.DASHED);
}

/** Stroke the current path in paper colour, wider than the line that follows it. */
function halo(ctx, size) {
  const { strokeStyle, globalAlpha } = ctx;
  ctx.strokeStyle = palette.sheet;
  ctx.globalAlpha = Math.min(1, globalAlpha + 0.2);
  ctx.lineWidth = size + 3;
  ctx.stroke();
  ctx.strokeStyle = strokeStyle;
  ctx.globalAlpha = globalAlpha;
  ctx.lineWidth = size;
}

function drawScene(ctx, f, panel) {
  const ops = panel.engine.scene();
  const labels = panel.engine.scene_labels().split('\u001f');
  let i = 0;
  while (i + 6 <= ops.length) {
    const op = ops[i], ink = ops[i + 1], alpha = ops[i + 2], size = ops[i + 3], flags = ops[i + 4], n = ops[i + 5];
    const p = i + 6;
    i = p + n;
    const color = inkColor(panel, ink);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.setLineDash(flags & FLAG.DASHED ? [4, 4] : []);
    switch (op) {
      case OP.PATH: {
        ctx.lineWidth = size;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(f.X(ops[p]), f.Y(ops[p + 1]));
        for (let k = 2; k < n; k += 2) ctx.lineTo(f.X(ops[p + k]), f.Y(ops[p + k + 1]));
        if (flags & FLAG.CLOSED) ctx.closePath();
        if (flags & FLAG.FILLED) {
          ctx.globalAlpha = alpha * 0.25;
          ctx.fill();
          ctx.globalAlpha = alpha;
        }
        if (haloed(size, alpha, flags)) halo(ctx, size);
        ctx.stroke();
        break;
      }
      case OP.DOTS: {
        ctx.beginPath();
        for (let k = 0; k < n; k += 2) {
          const x = f.X(ops[p + k]), y = f.Y(ops[p + k + 1]);
          ctx.moveTo(x + size, y);
          ctx.arc(x, y, size, 0, Math.PI * 2);
        }
        ctx.fill();
        break;
      }
      case OP.WDOTS: {
        let wmax = 0;
        for (let k = 2; k < n; k += 3) wmax = Math.max(wmax, ops[p + k]);
        for (let k = 0; k < n; k += 3) {
          const t = wmax > 0 ? Math.max(0, ops[p + k + 2]) / wmax : 0;
          ctx.globalAlpha = alpha * (0.15 + 0.85 * Math.sqrt(t));
          ctx.beginPath();
          ctx.arc(f.X(ops[p + k]), f.Y(ops[p + k + 1]), size * (0.5 + Math.sqrt(t)), 0, Math.PI * 2);
          ctx.fill();
        }
        break;
      }
      case OP.ELLIPSE: {
        const [cx, cy, l00, l10, l11] = [ops[p], ops[p + 1], ops[p + 2], ops[p + 3], ops[p + 4]];
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (let k = 0; k <= 64; k++) {
          const t = (k / 64) * Math.PI * 2;
          const u = Math.cos(t), v = Math.sin(t);
          const x = f.X(cx + l00 * u), y = f.Y(cy + l10 * u + l11 * v);
          if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        if (flags & FLAG.FILLED) {
          ctx.globalAlpha = alpha * 0.18;
          ctx.fill();
          ctx.globalAlpha = alpha;
        }
        ctx.stroke();
        break;
      }
      case OP.RECT: {
        const x = f.X(ops[p]), y = f.Y(ops[p + 3]);
        const w = f.X(ops[p + 2]) - x, h = f.Y(ops[p + 1]) - y;
        if (flags & FLAG.FILLED) {
          ctx.globalAlpha = alpha * 0.3;
          ctx.fillRect(x, y, w, h);
          ctx.globalAlpha = alpha;
        }
        ctx.lineWidth = 0.8;
        ctx.strokeRect(x, y, w, h);
        break;
      }
      case OP.ARROW: {
        const x0 = f.X(ops[p]), y0 = f.Y(ops[p + 1]), x1 = f.X(ops[p + 2]), y1 = f.Y(ops[p + 3]);
        const len = Math.hypot(x1 - x0, y1 - y0);
        if (len < 0.5) break;
        ctx.lineWidth = size;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        if (haloed(size, alpha, flags)) halo(ctx, size);
        ctx.stroke();
        const ang = Math.atan2(y1 - y0, x1 - x0);
        const hl = Math.min(8, 0.45 * len + 3);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x1 - hl * Math.cos(ang - 0.42), y1 - hl * Math.sin(ang - 0.42));
        ctx.lineTo(x1 - hl * Math.cos(ang + 0.42), y1 - hl * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();
        break;
      }
      case OP.SEGS: {
        ctx.lineWidth = size;
        ctx.beginPath();
        for (let k = 0; k < n; k += 4) {
          ctx.moveTo(f.X(ops[p + k]), f.Y(ops[p + k + 1]));
          ctx.lineTo(f.X(ops[p + k + 2]), f.Y(ops[p + k + 3]));
        }
        ctx.stroke();
        break;
      }
      case OP.RING: {
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(f.X(ops[p]), f.Y(ops[p + 1]), size, 0, Math.PI * 2);
        ctx.stroke();
        break;
      }
      case OP.MARKER: {
        const x = f.X(ops[p]), y = f.Y(ops[p + 1]);
        ctx.setLineDash([]);
        ctx.fillStyle = palette.sheet;
        ctx.beginPath();
        ctx.arc(x, y, size + 2.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      case OP.LABEL: {
        const text = labels[ops[p + 2]] ?? '';
        const x = f.X(ops[p]) + 7, y = f.Y(ops[p + 1]) - 7;
        ctx.font = `italic 500 14px ${FONT}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.setLineDash([]);
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = palette.sheet;
        ctx.strokeText(text, x, y);
        ctx.fillText(text, x, y);
        break;
      }
      default:
        break;
    }
  }
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}

// ---------------------------------------------------------------- engines

function paramValues(key) {
  const m = describe(key);
  const vals = state.params[key] ?? m.params.map((p) => p.def);
  return [vals[0] ?? NaN, vals[1] ?? NaN];
}

function refActive() {
  return state.compare && state.method !== 'nuts';
}

function buildEngines() {
  for (const p of Object.values(panels)) {
    if (p.engine) p.engine.free();
    p.engine = null;
    p.history = [];
    p.lastStep = -1;
    p.readout = null;
  }
  const [a, b] = paramValues(state.method);
  panels.main.engine = new Engine(state.target, state.targetSeed, state.method, state.seed, a, b);
  if (refActive()) {
    panels.ref.engine = new Engine(state.target, state.targetSeed, 'nuts', state.seed + 7919, NaN, NaN);
  }
  $('sheets').classList.toggle('compare', refActive());
  lastStage = stageSignature(readStages());
  sampleReadouts(true);
  renderAll();
}

function activePanels() {
  return Object.values(panels).filter((p) => p.engine);
}

// ---------------------------------------------------------------- readouts

const nf = new Intl.NumberFormat('en-GB');
const fmtInt = (v) => nf.format(Math.round(v));

function sampleReadouts(force = false) {
  for (const p of activePanels()) {
    const e = p.engine;
    // Key on micro-steps, not evaluations: replayed engine batches and PSIS reweighting change
    // the draws without spending evaluations.
    const step = e.micro_steps();
    if (!force && step === p.lastStep) continue;
    p.lastStep = step;
    const evals = e.evals();
    const ess = e.ess();
    const tv = e.tv_to_truth();
    const metrics = e.metrics().split('\u001e').filter(Boolean).map((r) => r.split('\u001f'));
    p.readout = { draws: e.sample_count(), ess, evals, tv, metrics, kind: e.draw_kind() };
    if (evals > 0 && e.sample_count() > 0) {
      const last = p.history[p.history.length - 1];
      if (last && last[0] === evals) last[1] = tv;
      else p.history.push([evals, tv]);
      if (p.history.length > 600) p.history = p.history.filter((_, k) => k % 2 === 0);
    }
  }
  updateReadouts();
  updateItinerary();
  drawConvergence();
}

/** Stages of the selected method as `[label, state]`; empty for methods without stages. */
function readStages() {
  const raw = panels.main.engine?.stages() ?? '';
  return raw ? raw.split('\u001e').map((r) => r.split('\u001f')) : [];
}

/** The label of the stage in progress, or of the last one finished: changes when a stage ends. */
function stageSignature(stages) {
  const now = stages.find((s) => s[1] === '1');
  return now ? now[0] : `after:${stages.filter((s) => s[1] === '2').length}`;
}

const STAGE_WORDS = { 0: 'ahead', 1: 'now', 2: 'done', 3: 'skipped' };

function updateItinerary() {
  const stages = readStages();
  const ol = $('itinerary');
  ol.hidden = stages.length === 0;
  $('stage-pause-wrap').hidden = stages.length === 0;
  const sig = stages.map((s) => s.join(':')).join('|');
  if (ol.dataset.sig === sig) return;
  ol.dataset.sig = sig;
  ol.innerHTML = stages
    .map(([label, st]) => `<li data-state="${st}"${st === '1' ? ' aria-current="step"' : ''}><span class="stop"></span><span class="label">${escapeHtml(label)}<span class="sr-only">, ${STAGE_WORDS[st] ?? ''}</span></span></li>`)
    .join('');
}

function updateReadouts() {
  const rows = [
    ['Draws', (r) => fmtInt(r.draws)],
    ['Effective sample size', (r) => (r.draws ? r.ess.toFixed(r.ess < 100 ? 1 : 0) : '–')],
    ['Evaluations', (r) => fmtInt(r.evals)],
    ['ESS per 1,000 evaluations', (r) => (r.evals ? ((1000 * r.ess) / r.evals).toFixed(2) : '–')],
    ['Distance to posterior in view', (r) => (r.draws ? r.tv.toFixed(3) : '–')],
  ];
  const ref = panels.ref.readout;
  const main = panels.main.readout;
  const extra = [];
  for (const r of [main, ref]) {
    for (const [label] of r?.metrics ?? []) if (!extra.includes(label)) extra.push(label);
  }
  const body = $('readout-body');
  const html = [];
  const cell = (r, fn) => (r ? fn(r) : '');
  for (const [label, fn] of rows) {
    html.push(`<tr><th scope="row">${label}</th><td class="col-ref">${cell(refActive() ? ref : null, fn)}</td><td class="col-main">${cell(main, fn)}</td></tr>`);
  }
  for (const label of extra) {
    const get = (r) => r?.metrics.find((m) => m[0] === label)?.[1] ?? '';
    html.push(`<tr><th scope="row">${escapeHtml(label)}</th><td class="col-ref">${refActive() ? escapeHtml(get(ref)) : ''}</td><td class="col-main">${escapeHtml(get(main))}</td></tr>`);
  }
  body.innerHTML = html.join('');

  for (const p of activePanels()) {
    p.phase.textContent = p.engine.phase_label();
    p.phase.dataset.tone = String(p.engine.phase_tone());
    const r = p.readout;
    if (r) p.tally.textContent = `${plural(r.draws, 'draw')}, ${plural(r.evals, 'evaluation')}`;
  }
}

function plural(n, word) {
  return `${fmtInt(n)} ${word}${Math.round(n) === 1 ? '' : 's'}`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}

function drawConvergence() {
  const canvas = $('convergence');
  const { w, h, dpr } = sizeCanvas(canvas);
  if (!w) return;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const m = { l: 36, r: 14, t: 10, b: 22 };
  const series = activePanels().filter((p) => p.history.length > 0);
  let maxE = 100;
  for (const p of series) maxE = Math.max(maxE, p.history[p.history.length - 1][0]);
  const lx0 = 1;
  const lx1 = Math.max(2, Math.ceil(Math.log10(maxE)));
  const X = (e) => m.l + ((Math.log10(Math.max(e, 10)) - lx0) / (lx1 - lx0)) * (w - m.l - m.r);
  const Y = (tv) => m.t + (1 - tv) * (h - m.t - m.b);

  ctx.font = `13.5px ${FONT}`;
  ctx.fillStyle = palette.muted;
  ctx.strokeStyle = palette.rule;
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const tv of [0, 0.25, 0.5, 0.75, 1]) {
    const y = Math.round(Y(tv)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(m.l, y);
    ctx.lineTo(w - m.r, y);
    ctx.stroke();
    ctx.fillText(tv.toFixed(2), m.l - 6, y);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let d = lx0; d <= lx1; d++) {
    const x = X(Math.pow(10, d));
    ctx.fillText(d <= 3 ? fmtInt(Math.pow(10, d)) : `10${superscript(d)}`, x, h - m.b + 5);
  }
  const ends = [];
  for (const p of series) {
    ctx.strokeStyle = palette[p.inkVar];
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    p.history.forEach(([e, tv], k) => (k ? ctx.lineTo(X(e), Y(tv)) : ctx.moveTo(X(e), Y(tv))));
    ctx.stroke();
    const [e, tv] = p.history[p.history.length - 1];
    ctx.fillStyle = palette[p.inkVar];
    ctx.beginPath();
    ctx.arc(X(e), Y(tv), 3, 0, Math.PI * 2);
    ctx.fill();
    ends.push({ x: X(e), y: Y(tv), text: p.id === 'ref' ? 'NUTS' : describe(state.method).short, color: palette[p.inkVar] });
  }
  // Name each curve at its end; nudge the two labels apart when the curves finish together.
  if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 13) {
    const [hi, lo] = ends[0].y <= ends[1].y ? ends : [ends[1], ends[0]];
    const mid = (hi.y + lo.y) / 2;
    hi.y = mid - 6.5;
    lo.y = mid + 6.5;
  }
  ctx.font = `500 15px ${FONT}`;
  ctx.textBaseline = 'middle';
  for (const l of ends) {
    const right = l.x + 8 + ctx.measureText(l.text).width < w - 2;
    ctx.textAlign = right ? 'left' : 'right';
    const tx = right ? l.x + 7 : l.x - 7;
    const ty = Math.min(h - m.b - 7, Math.max(m.t + 7, l.y - (right ? 0 : 9)));
    ctx.lineWidth = 3;
    ctx.strokeStyle = palette.paper;
    ctx.strokeText(l.text, tx, ty);
    ctx.fillStyle = l.color;
    ctx.fillText(l.text, tx, ty);
  }
}

function superscript(n) {
  return String(n).split('').map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
}

// ---------------------------------------------------------------- page chrome

function buildPosteriorList() {
  const list = $('posterior-list');
  list.innerHTML = '';
  for (const key of targets) {
    const info = parseInfo(key, key === 'fuzzed' ? state.targetSeed : 1);
    const li = document.createElement('li');
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tile';
    btn.dataset.key = key;
    btn.setAttribute('aria-pressed', String(key === state.target));
    const c = document.createElement('canvas');
    c.setAttribute('aria-hidden', 'true');
    const label = document.createElement('span');
    label.textContent = info.name;
    btn.append(c, label);
    btn.addEventListener('click', () => selectTarget(key));
    li.append(btn);
    list.append(li);
  }
  drawThumbnails();
}

function drawThumbnails() {
  for (const btn of document.querySelectorAll('.tile')) {
    const key = btn.dataset.key;
    const seed = key === 'fuzzed' ? state.targetSeed : 1;
    const id = `${key}:${seed}`;
    if (!thumbCache.has(id)) thumbCache.set(id, makeDensity(key, seed, THUMB_GRID));
    const dens = thumbCache.get(id);
    const c = btn.querySelector('canvas');
    const { w, h, dpr } = sizeCanvas(c);
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawMap(ctx, w, h, dens, true);
  }
}

function buildMethodIndex() {
  const root = $('method-index');
  root.innerHTML = '';
  for (const g of GROUPS) {
    const entries = methods.map(describe).filter((m) => m.group === g.key);
    if (!entries.length) continue;
    entries.sort((a, b) => (a.num ?? '99').localeCompare(b.num ?? '99'));
    const sec = document.createElement('section');
    sec.className = 'group';
    sec.innerHTML = `<h2>${g.title}</h2>`;
    const ol = document.createElement('ol');
    for (const m of entries) {
      const li = document.createElement('li');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'mbtn';
      btn.dataset.key = m.key;
      btn.setAttribute('aria-pressed', String(m.key === state.method));
      btn.title = [m.name, m.source, TIER_WORDS[m.tier]].filter(Boolean).join(', ');
      btn.innerHTML = `<span class="num">${m.num ?? ''}</span><span class="name">${escapeHtml(m.short ?? m.name)}</span>`;
      btn.addEventListener('click', () => selectMethod(m.key));
      li.append(btn);
      ol.append(li);
    }
    sec.append(ol);
    root.append(sec);
  }
}

function showMethodNotes() {
  const m = describe(state.method);
  $('main-name').textContent = m.name;
  $('main-source').textContent = [m.source, TIER_WORDS[m.tier]].filter(Boolean).join(', ');
  $('method-h').textContent = m.name;
  $('col-main').textContent = m.short ?? m.name;
  $('method-summary').textContent = m.summary;
  $('method-body').innerHTML = m.body;
  $('method-formula').innerHTML = m.formula;
  $('method-formula').hidden = !m.formula;
  const eng = $('method-engine');
  eng.hidden = !m.engine;
  eng.innerHTML = m.engine ? `Computed by <code>${escapeHtml(m.engine)}</code> from the numenomics engine, compiled into this page.` : '';

  const params = $('params');
  params.innerHTML = '';
  $('settings').hidden = m.params.length === 0;
  $('settings-for').textContent = `${m.short ?? m.name}:`;
  const vals = state.params[m.key] ?? m.params.map((p) => p.def);
  const commit = (k, value) => {
    const cur = state.params[m.key] ?? m.params.map((q) => q.def);
    cur[k] = value;
    state.params[m.key] = cur;
    buildEngines();
  };
  m.params.forEach((p, k) => {
    const id = `param-${k}`;
    const wrap = document.createElement('label');
    wrap.htmlFor = id;
    if (p.type === 'choice') {
      wrap.className = 'param choice';
      const opts = p.options.map(([v, text]) => `<option value="${v}"${v === vals[k] ? ' selected' : ''}>${escapeHtml(text)}</option>`).join('');
      wrap.innerHTML = `<span>${escapeHtml(p.label)}</span><select id="${id}">${opts}</select>`;
      wrap.querySelector('select').addEventListener('change', (ev) => commit(k, Number(ev.target.value)));
    } else if (p.type === 'toggle') {
      wrap.className = 'param check';
      wrap.innerHTML = `<input id="${id}" type="checkbox"${vals[k] ? ' checked' : ''} /><span>${escapeHtml(p.label)}</span>`;
      wrap.querySelector('input').addEventListener('change', (ev) => commit(k, ev.target.checked ? 1 : 0));
    } else {
      wrap.className = 'param range';
      // A non-finite `def` means "the engine picks the default" — stickiness depends on the
      // posterior — so the readout says `auto` and the slider parks mid-range until moved.
      const auto = !Number.isFinite(vals[k]);
      const shown = auto ? (p.min + p.max) / 2 : vals[k];
      const readout = auto ? 'auto' : shown;
      wrap.innerHTML = `<span class="row"><span>${escapeHtml(p.label)}</span><output for="${id}">${readout}</output></span><input id="${id}" type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${shown}" />`;
      const input = wrap.querySelector('input');
      const out = wrap.querySelector('output');
      input.addEventListener('input', () => (out.textContent = input.value));
      input.addEventListener('change', () => commit(k, Number(input.value)));
    }
    params.append(wrap);
  });

  const legend = $('legend');
  legend.innerHTML = '';
  for (const item of m.legend) {
    const li = document.createElement('li');
    li.style.color = legendColor(item.ink);
    li.innerHTML = `<span class="swatch${item.dashed ? ' dashed' : ''}"></span><span style="color: var(--ink-2)">${escapeHtml(item.label)}</span>`;
    legend.append(li);
  }

  const cmp = $('compare');
  cmp.disabled = state.method === 'nuts';
  cmp.checked = refActive();
}

function showPosteriorNotes() {
  const info = ensureDensity().info;
  $('posterior-name').textContent = info.name;
  $('posterior-blurb').textContent = info.blurb;
  $('btn-reroll').hidden = state.target !== 'fuzzed';
  for (const b of document.querySelectorAll('.tile')) b.setAttribute('aria-pressed', String(b.dataset.key === state.target));
}

function selectTarget(key) {
  if (!targets.includes(key)) return;
  state.target = key;
  writeHash();
  showPosteriorNotes();
  buildEngines();
}

function selectMethod(key) {
  if (!methods.includes(key)) return;
  state.method = key;
  for (const b of document.querySelectorAll('.mbtn')) b.setAttribute('aria-pressed', String(b.dataset.key === key));
  writeHash();
  showMethodNotes();
  buildEngines();
}

function writeHash() {
  const h = new URLSearchParams({ posterior: state.target, method: state.method });
  if (state.target === 'fuzzed') h.set('fuzz', String(state.targetSeed));
  history.replaceState(null, '', `#${h}`);
}

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get('posterior') && targets.includes(h.get('posterior'))) state.target = h.get('posterior');
  if (h.get('method') && methods.includes(h.get('method'))) state.method = h.get('method');
  const speed = Number(h.get('speed'));
  if (h.has('speed') && Number.isInteger(speed) && speed >= 0 && speed < SPEEDS.length) state.speed = speed;
  const fuzz = Number(h.get('fuzz'));
  if (Number.isInteger(fuzz) && fuzz > 0 && fuzz <= 0xffffffff) state.targetSeed = fuzz;
}

// ---------------------------------------------------------------- loop

let lastTs = 0;
let acc = 0;
let lastReadout = 0;

function tick(ts) {
  const dt = Math.min(250, ts - (lastTs || ts));
  lastTs = ts;
  if (state.running) {
    const sp = SPEEDS[state.speed];
    const t0 = performance.now();
    if (sp.draws) {
      for (let k = 0; k < sp.draws && state.running && performance.now() - t0 < FRAME_BUDGET_MS; k++) {
        for (const p of activePanels()) nextDraw(p);
      }
    } else {
      acc += (dt / 1000) * sp.hz;
      while (acc >= 1 && state.running && performance.now() - t0 < FRAME_BUDGET_MS) {
        for (const p of activePanels()) p.engine.step_micro();
        acc -= 1;
        pauseAtStage();
      }
      if (acc > 4) acc = 0;
    }
  }
  if (ts - lastReadout > 1000 / READOUT_HZ) {
    lastReadout = ts;
    sampleReadouts();
  } else {
    for (const p of activePanels()) {
      p.phase.textContent = p.engine.phase_label();
      p.phase.dataset.tone = String(p.engine.phase_tone());
    }
  }
  renderAll();
  requestAnimationFrame(tick);
}

/**
 * Run a panel to its next draw. With "Pause at each stage" on, the main panel goes one move at
 * a time, so a stage that produces no draw (all of Cascade's planning) still gets its pause.
 */
function nextDraw(p) {
  if (p !== panels.main || !$('stage-pause').checked || !readStages().length) {
    p.engine.step_draws(1);
    return;
  }
  const before = p.engine.draws_done();
  for (let i = 0; i < 20000 && state.running && p.engine.draws_done() === before; i++) {
    p.engine.step_micro();
    pauseAtStage();
  }
}

/** With "Pause at each stage" on, stop as soon as the method moves to its next stage. */
let lastStage = '';
// Start from the stage showing when the box is ticked, not one remembered from earlier.
$('stage-pause').addEventListener('change', () => { lastStage = stageSignature(readStages()); });
function pauseAtStage() {
  if (!$('stage-pause').checked) return;
  const stages = readStages();
  // Between two stages nothing is in progress: wait for the next one to start, so each stage pauses once.
  if (!stages.some((st) => st[1] === '1')) return;
  const sig = stageSignature(stages);
  if (lastStage && sig !== lastStage) {
    setRunning(false);
    sampleReadouts(true);
  }
  lastStage = sig;
}

function renderAll() {
  for (const p of activePanels()) renderPanel(p);
}

function setRunning(on) {
  state.running = on;
  const b = $('btn-play');
  b.textContent = on ? 'Pause' : 'Play';
  b.setAttribute('aria-pressed', String(on));
}

function stepOnce(full) {
  setRunning(false);
  for (const p of activePanels()) {
    if (full) p.engine.step_draws(1);
    else p.engine.step_micro();
  }
  sampleReadouts(true);
  renderAll();
}

function bindControls() {
  $('btn-play').addEventListener('click', () => setRunning(!state.running));
  $('btn-step').addEventListener('click', () => stepOnce(false));
  $('btn-draw').addEventListener('click', () => stepOnce(true));
  $('btn-reset').addEventListener('click', () => {
    state.seed += 1;
    buildEngines();
  });
  const speed = $('speed');
  speed.value = String(state.speed);
  const showSpeed = () => ($('speed-out').textContent = SPEEDS[state.speed].label);
  showSpeed();
  speed.addEventListener('input', () => {
    state.speed = Number(speed.value);
    showSpeed();
  });
  $('compare').addEventListener('change', (ev) => {
    state.compare = ev.target.checked;
    buildEngines();
  });
  $('btn-reroll').addEventListener('click', () => {
    state.targetSeed = state.targetSeed >= 0xffffffff ? 1 : state.targetSeed + 1;
    writeHash();
    showPosteriorNotes();
    drawThumbnails();
    buildEngines();
  });

  window.addEventListener('keydown', (ev) => {
    if (ev.target.closest('input, select, textarea') || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    if (k === ' ' && !ev.target.closest('button')) {
      ev.preventDefault();
      setRunning(!state.running);
    } else if (k === 's') stepOnce(false);
    else if (k === 'd') stepOnce(true);
    else if (k === 'r') $('btn-reset').click();
    else if (k === 'c' && state.method !== 'nuts') {
      state.compare = !state.compare;
      $('compare').checked = state.compare;
      buildEngines();
    }
  });

  let resizeTimer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      drawThumbnails();
      renderAll();
      drawConvergence();
    }, 120);
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    readPalette();
    for (const p of Object.values(panels)) p.bgKey = '';
    drawThumbnails();
    drawConvergence();
    showMethodNotes();
  });
}

// ---------------------------------------------------------------- boot

async function main() {
  await init();
  if (document.fonts?.ready) await document.fonts.ready;
  readPalette();
  targets = target_keys().split(',');
  methods = method_keys().split(',');
  if (!methods.includes(state.method)) state.method = methods.includes('nuts') ? 'nuts' : methods[0];
  readHash();
  buildPosteriorList();
  buildMethodIndex();
  bindControls();
  setRunning(state.running);
  showPosteriorNotes();
  showMethodNotes();
  buildEngines();
  requestAnimationFrame(tick);
}

main().catch((err) => {
  console.error(err);
  const p = document.createElement('p');
  p.className = 'load-error';
  p.textContent = `The simulation core did not load (${err.message}). Reload the page; if it persists, your browser may block WebAssembly.`;
  document.querySelector('.plate').prepend(p);
});
