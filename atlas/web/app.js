import { terrainGL } from "./terrain-gl.js";
import { decodeScene, roll, fall, trace, ellipse, isolines, SLICE, LINK, FALL, RASTER } from "./geometry.js";
import init, { target_keys, target_info, density_grid, log_density, surface_grid } from "./pkg/atlas_core.js";
import { surface } from "./surface.js";
import { empiricalDensity, exactDensity, stripScale } from "./marginals.js";
import { METHODS as methods } from "./methods.js";
import { readPalette } from "./palette.js";
import { POSTERIORS, POSTERIOR_FAMILIES, METHOD_FAMILIES, indexOf } from "./catalog.js";
import { narrator } from "./narration.js";
const $ = (id) => document.getElementById(id);
$("status").textContent = "Loading…";
try {
  await init();
} catch (error) {
  $("status").textContent = "Load failed";
  $("event").textContent = "The sampler could not load. Reload the page to try again.";
  throw error;
}
let palette = readPalette();
const hash = new URLSearchParams(location.hash.slice(1));
let targetSeed = Number(hash.get("targetSeed")) >>> 0 || 1,
  seed = Number(hash.get("seed")) >>> 0 || 1710;
function describe(key) {
  const [name, blurb, xl, yl, eq, ...bounds] = target_info(key, targetSeed).split("\x1f");
  return { key, name, blurb, xl, yl, eq, bounds: bounds.map(Number) };
}
const targets = target_keys().split(",").map(describe);
// Families hold positions so the catalog and the arrows share one order.
const byIndex = (groups, items) =>
  groups.map(([name, keys]) => [name, keys.map((key) => items.findIndex((v) => v.key === key))]);
const tax = byIndex(POSTERIOR_FAMILIES, targets),
  families = byIndex(METHOD_FAMILIES, methods);
const meta = targets.map(({ key }) => POSTERIORS[key][0]);
let tid = indexOf(targets, hash.get("posterior") || hash.get("target"), "funnel"),
  mid = indexOf(methods, hash.get("method"), "cascade_v08");
let state,
  target,
  method,
  field,
  view,
  playing = false,
  params = [],
  menu = null,
  filter = -1;
const sqrt = Math.sqrt;
const icons = {
  down: "M4 8l6 6 6-6",
  play: "M5 3l11 7-11 7z",
  pause: "M6 4v12M14 4v12",
  step: "M3 4v12M8 5l8 5-8 5z",
  back: "M17 4v12M12 5l-8 5 8 5z",
  next: "M3 4l9 6-9 6zM16 4v12",
  reset: "M4 4v5h5M4 9a7 7 0 1 1 1 6",
  close: "M4 4l12 12M4 16 16 4",
  lens: "M14 14l4 4M15 9a6 6 0 1 1-12 0 6 6 0 1 1 12 0",
  tick: "M4 10l4 4 8-9",
  mesh: "M1 1q8 9 0 18M10 1v18M19 1q-8 9 0 18M1 5h18M4 10h12M1 15h18",
  chart: "M18 10a8 5 0 1 1-16 0 8 5 0 0 1 16 0",
};
function icon(k, size = 18) {
  return (
    '<svg aria-hidden="true" width="' +
    size +
    '" height="' +
    size +
    '" viewBox="0 0 20 20" fill="' +
    (k === "play" ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-width="' +
    (k === "pause" ? 3 : k === "mesh" ? 1.2 : 1.55) +
    '" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    icons[k] +
    '"/></svg>'
  );
}
for (let id of ["back", "step", "next", "reset", "close", "lens"]) $(id).insertAdjacentHTML("afterbegin", icon(id));
for (let id of ["posterior", "algorithm"])
  $(id).querySelector("small").insertAdjacentHTML("beforeend", icon("down"));
for (const el of document.querySelectorAll("[data-step]")) el.innerHTML = icon("down");
const pi = Math.PI,
  tau = 2 * pi,
  sin = Math.sin,
  cos = Math.cos,
  exp = Math.exp,
  round = Math.round;
const clamp = (x, l, h) => Math.max(l, Math.min(x, h)),
  seq = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const layers = { hpd: true, dots: true, path: true, frame: true, strips: true };
const cache = new Map(),
  previews = new Map();
const num = (x) => x.toLocaleString("en-US");
const text = (id, value) => {
  $(id).textContent = value;
};

const kernel = (m) => (m.engine ? "Cascade · WASM" : "2D kernel");
const mName = (m) => m.short;
$("frameKey").innerHTML = icon("mesh") + "Geometry";
// What `shoreline` needs to trace level sets on a grid whose rows run down.
// `values` are relative to their peak. `peak` is its absolute log-density.
function levels2D(values, side, bounds, target) {
  const [l, r, b, t] = bounds;
  const top = values.reduce((best, v, i) => (v > values[best] ? i : best), 0);
  const x = l + (((top % side) + 0.5) / side) * (r - l),
    y = t - ((Math.floor(top / side) + 0.5) / side) * (t - b);
  return { values, side, bounds, peak: log_density(target.key, targetSeed, x, y), shores: new Map() };
}
function grid(id, small = false) {
  const target = targets[id],
    key = target.key + ":" + small;
  if (cache.has(key)) return cache.get(key);
  const n = small ? 48 : 236,
    k = n + 1;
  const bounds = target.bounds,
    raw = density_grid(target.key, targetSeed, k, k),
    d = new Float64Array(raw.length);
  // WASM enumerates grid cells from the bottom. Canvas starts at the top.
  for (let i = 0; i < k; i++) d.set(raw.subarray(i * k, (i + 1) * k), (n - i) * k);
  // Log-density below the peak. Keep it finite for the tracer.
  const log = d.map((v) => Math.max(-1e6, v));
  const mx = new Float64Array(k),
    my = new Float64Array(k);
  let total = 0;
  for (let a = 0; a < d.length; a++) {
    let v = (d[a] = exp(d[a]) || 0);
    mx[a % k] += v;
    my[Math.floor(a / k)] += v;
    total += v;
  }
  const sorted = d.slice().sort(),
    levels = [];
  let s = 0,
    j = sorted.length - 1;
  for (let mass of [0.18, 0.34, 0.5, 0.61, 0.71, 0.8, 0.86, 0.91, 0.95, 0.975, 0.99]) {
    while (s < mass * total && j >= 0) s += sorted[j--];
    levels.unshift([mass, sorted[j + 1]]);
  }
  const g = { n, k, d, log, mx, my, levels, total, bounds, plane: levels2D(log, k, bounds, target) };
  cache.set(key, g);
  return g;
}
function contour(g, level) {
  const P = new Path2D();
  for (const loop of isolines(g.d, g.n, level)) {
    loop.forEach((p, i) => (i ? P.lineTo(...p) : P.moveTo(...p)));
    P.closePath();
  }
  return P;
}
function terrain(ctx, g, x, y, width, height, small = false) {
  g.lines ??= g.levels.filter(([mass]) => !small || palette.hpd[mass]).map(([m, v]) => [m, contour(g, v)]);
  const transform = new DOMMatrix([width, 0, 0, height, x, y]);
  for (let [m, line] of g.lines) {
    const p = new Path2D();
    p.addPath(line, transform);
    if (palette.hpd[m]) {
      ctx.fillStyle = palette.hpd[m];
      ctx.fill(p, "evenodd");
    }
    ctx.strokeStyle = palette.hpd[m] ? (small ? palette.contour : m === 0.5 ? palette.moss : palette.contour) : palette.contour + "65";
    ctx.lineWidth = small ? 1.85 : palette.hpd[m] ? 1.12 : 0.64;
    ctx.stroke(p);
  }
}
function thumb(canvas, id) {
  const k = id;
  if (!previews.has(k)) {
    const c = document.createElement("canvas");
    c.width = 170;
    c.height = 120;
    terrain(c.getContext("2d"), grid(id, true), 4, 4, 162, 112, true);
    previews.set(k, c);
  }
  const c = canvas.getContext("2d");
  c.clearRect(0, 0, 170, 120);
  c.drawImage(previews.get(k), 0, 0);
}

const captions = methods.map((m) => m.summary.split(/(?<=\.) /)[0]);
function glyph(canvas = $("glyph"), id = mid) {
  const c = canvas.getContext("2d");
  c.clearRect(0, 0, 170, 120);
  c.lineJoin = "round";
  c.lineCap = "round";
  const oval = (x, y, a, b, angle = 0, col = palette.contour) => {
    c.beginPath();
    c.ellipse(x, y, a, b, angle, 0, tau);
    c.lineWidth = 2.6;
    c.strokeStyle = col;
    c.stroke();
  };
  const stroke = (p, col = palette.moss, width = 3, dash = []) => line(c, p, col, width, dash);
  const path = (p, col = palette.clay) => {
    stroke(p, col, 3.8);
    p.forEach((q) => dot(c, ...q, 3.7, col, palette.paper, 0.8));
    dot(c, ...p.at(-1), 6, col, palette.paper, 1.3);
  };
  const curve = (f) => seq(51, (i) => f(i / 50)),
    ring = () => {
      for (let i = 1; i <= 3; i++) oval(84, 60, i * 23, i * 14, -0.38);
    };
  const key = methods[id].key;
  const type = {
    cascade_v08: "cascade08",
    mams: "orbit",
    nuts: "tree",
    hmc: "flight",
    rwm: "walk",
    jet_is: "jet",
    levy_curl: "curl",
    crown_os: "box",
    reparam_hmc: "map",
    inla: "nested",
    bps: "bounce",
    nested: "nested",
    laguerre_sdot: "cells",
    coalescence: "couple",
    fermi_sea: "points",
    sticky_zigzag: "zig",
    smc: "cloud",
    slice_billiards: "pool",
    svgd: "repel",
    pathfinder: "climb",
    flat_histogram: "bars",
    snell_billiard: "glass",
    kelvin_mobius: "mirror",
    beckmann_coulomb: "rain",
    att_psm: "waves",
    litho_ilt: "mask",
    smo_sadp: "spacers",
    bohmian_pilot_wave: "bohmian",
    physarum_slime_mold: "physarum",
    ring_polymer: "necklace",
    lorentz_magnetic_hmc: "magnetic",
    romanesco_phyllotaxis: "phyllotaxis",
    breathing_mass_barostat: "barostat",
    quark_chromodynamics: "quarks",
    zonotope_cftp: "zonotope",
    lifted_ecmc_wolff_cluster: "ecmc",
    ald_ale_conformal_shells: "shells",
  }[key];
  if (type === "cascade08") {
    for (let i = 1; i <= 2; i++) {
      oval(48, 74, i * 19, i * 12, -0.45);
      oval(122, 46, i * 19, i * 12, -0.45);
    }
    stroke(
      [
        [85, 10],
        [85, 110],
      ],
      palette.copper,
      2,
      [5, 5],
    );
    path([
      [34, 82],
      [48, 74],
      [62, 62],
      [108, 56],
      [122, 46],
      [136, 37],
    ]);
  } else if (type === "map") {
    const project = (x, y) => [85 + x * 69, 81 - 45 * x * x + (y - 0.5) * 53];
    for (let i = 0; i < 7; i++) {
      stroke(
        curve((t) => project(i / 3 - 1, t)),
        palette.contour,
        2.4,
      );
      stroke(
        curve((t) => project(t * 2 - 1, i / 6)),
        palette.contour,
        2.4,
      );
    }
    path(seq(8, (i) => project(0.74 * cos(i * 0.45), 0.12 + 0.093 * i)));
  } else if (type === "tree") {
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 2 ** i; j++) {
        const x = 12 + (146 * (j + 0.5)) / 2 ** i,
          y = 101 - 26 * i;
        for (const s of [-1, 1])
          stroke(
            [
              [x, y],
              [x + (s * 36) / 2 ** i, y - 26],
            ],
            j % 2 ? palette.plum : palette.moss,
          );
      }
    path([
      [85, 101],
      [121, 75],
      [139, 49],
      [148, 23],
      [142, 12],
      [127, 15],
    ]);
  } else if (type === "box" || type === "cells") {
    c.strokeStyle = palette.moss;
    c.lineWidth = 2.5;
    c.strokeRect(17, 11, 136, 98);
    if (type === "box") {
      for (let p of [
        [
          [17, 54],
          [153, 54],
        ],
        [
          [84, 11],
          [84, 109],
        ],
        [
          [52, 11],
          [52, 54],
        ],
        [
          [84, 81],
          [153, 81],
        ],
        [
          [120, 54],
          [120, 109],
        ],
        [
          [17, 31],
          [84, 31],
        ],
      ])
        stroke(p, palette.moss, 2);
      c.fillStyle = palette.hpd[0.8];
      c.fillRect(85, 55, 34, 25);
    } else
      for (let p of [
        [
          [17, 65],
          [68, 47],
          [96, 67],
          [153, 39],
        ],
        [
          [68, 47],
          [62, 11],
        ],
        [
          [96, 67],
          [90, 109],
        ],
      ])
        stroke(p);
    dot(c, 102, 67, 5, palette.clay);
    dot(c, 37, 42, 4, palette.plum);
  } else if (type === "couple") {
    path(
      [
        [11, 94],
        [34, 71],
        [60, 85],
        [90, 54],
        [117, 35],
        [152, 43],
      ],
      palette.plum,
    );
    path([
      [12, 32],
      [41, 19],
      [70, 32],
      [90, 54],
      [117, 35],
      [152, 43],
    ]);
  } else if (type === "cloud") {
    // Three temperatures: a wide even cloud that narrows onto two modes.
    for (let k = 0; k < 3; k++)
      for (let i = 0; i < 12; i++) {
        const side = i % 2 ? 1 : -1,
          spread = 1 - 0.36 * k;
        const x = 28 + 57 * k + (1 - spread) * side * 14 + spread * 20 * cos(i * 2.4) * sqrt((i + 1) / 12),
          y = 60 + (1 - spread) * side * 26 + spread * 46 * sin(i * 2.4) * sqrt((i + 1) / 12);
        dot(c, x, y, 2.6 + (k === 1 ? 2.6 * (i % 3 === 0) : 0), k === 2 ? palette.clay : palette.plum);
      }
    for (const x of [56, 113])
      stroke(
        [
          [x, 12],
          [x, 108],
        ],
        palette.copper,
        1.6,
        [4, 6],
      );
  } else if (type === "pool") {
    oval(85, 60, 72, 45, -0.2, palette.moss);
    path([
      [40, 84],
      [84, 20],
      [142, 60],
      [96, 98],
      [30, 46],
    ]);
  } else if (type === "repel") {
    for (let i = 1; i <= 2; i++) oval(85, 60, i * 33, i * 22, -0.3);
    for (let i = 0; i < 8; i++) {
      const a = (i * pi) / 4 + 0.2,
        p = [85 + 26 * cos(a), 60 + 18 * sin(a)],
        q = [85 + 62 * cos(a), 60 + 42 * sin(a)];
      stroke([p, q], palette.copper, 2.4);
      dot(c, ...q, 4.4, palette.clay);
    }
  } else if (type === "glass") {
    // A ray that bends at two facets and bounces off a third.
    const a = [58, 46],
      b = [112, 70];
    for (const p of [
      [[14, 12], a, [50, 112]],
      [a, b, [156, 40]],
      [b, [118, 112]],
      [a, [82, 8]],
    ])
      stroke(p, palette.contour, 2.4);
    path([
      [14, 88],
      [54, 78],
      [89, 60],
      [136, 53],
      [147, 98],
    ]);
  } else if (type === "mirror") {
    const o = [62, 62];
    oval(...o, 40, 40, 0, palette.copper);
    stroke([o, [154, 22]], palette.contour, 2.2, [4, 5]);
    dot(c, ...o, 3, palette.copper);
    // The distances to the centre multiply to the squared radius.
    const at = (r) => [o[0] + r * 0.917, o[1] - r * 0.399];
    stroke([at(18), at(89)], palette.clay, 3.6);
    dot(c, ...at(18), 4, palette.plum);
    dot(c, ...at(89), 7, palette.clay);
  } else if (type === "rain") {
    stroke(
      [
        [16, 14],
        [154, 14],
      ],
      palette.contour,
      2.4,
    );
    for (let i = 0; i < 8; i++) {
      const x = 22 + 18 * i,
        end = (i < 4 ? 50 : 122) + (i % 4) * 5 - 7;
      const p = curve((t) => [x + (end - x) * t ** 1.7, 14 + 84 * t]);
      stroke(p, i === 2 ? palette.clay : palette.copper, i === 2 ? 3.4 : 2);
      dot(c, ...p.at(-1), i === 2 ? 5.5 : 3.4, i === 2 ? palette.clay : palette.plum);
    }
    stroke(
      curve((t) => [12 + 146 * t, 84 + 24 * (exp(-((t - 0.28) ** 2) / 0.01) + exp(-((t - 0.77) ** 2) / 0.01))]),
      palette.moss,
    );
  } else if (type === "waves") {
    // Two amplitudes of opposite sign. Their sum is dark in between.
    const lobe = (t, m) => exp(-((t - m) ** 2) / 0.025);
    const wave = (t) => lobe(t, 0.33) - lobe(t, 0.67);
    stroke(
      curve((t) => [12 + 146 * t, 60 - 40 * lobe(t, 0.33)]),
      palette.contour,
      2.4,
    );
    stroke(
      curve((t) => [12 + 146 * t, 60 + 40 * lobe(t, 0.67)]),
      palette.contour,
      2.4,
      [5, 5],
    );
    stroke(
      curve((t) => [12 + 146 * t, 108 - 74 * wave(t) ** 2]),
      palette.clay,
      3.8,
    );
    dot(c, 85, 108, 5, palette.plum);
  } else if (type === "mask") {
    // The corrected mask is tighter than the blurred print around it.
    oval(85, 60, 70, 44, -0.3);
    oval(85, 60, 48, 29, -0.3);
    for (let i = 0; i < 9; i++) {
      const a = -0.3 + 0.7 * i,
        r = i ? 1 : 0,
        q = [85 + r * 30 * cos(a), 60 + r * 17 * sin(a)],
        p = [85 + r * 62 * cos(a), 60 + r * 38 * sin(a)];
      if (r) stroke([p, q], palette.copper, 1.8, [3, 4]);
      dot(c, ...q, i % 3 ? 4 : 6.5, i ? palette.plum : palette.clay);
    }
  } else if (type === "spacers") {
    const bend = (d) =>
      curve((t) => {
        const x = 2 * t - 1,
          slope = 1.5 * x,
          n = Math.hypot(1, slope);
        return [85 + 58 * x - (d * slope) / n, 28 + 43 * x * x + d / n + 8];
      });
    stroke(bend(0), palette.ink, 2, [5, 5]);
    for (const d of [-13, 13]) stroke(bend(d), palette.moss, 4.5);
    for (const [d, i] of [
      [-13, 9],
      [13, 20],
      [-13, 33],
      [13, 43],
    ])
      dot(c, ...bend(d)[i], 5, palette.clay, palette.paper, 1);
  } else if (type === "climb") {
    for (let i = 1; i <= 3; i++) oval(112, 66, i * 17, i * 12, -0.5);
    for (const [x, y] of [
      [14, 22],
      [22, 104],
      [92, 8],
    ])
      path(curve((t) => [x + (112 - x) * (1 - (1 - t) ** 2), y + (66 - y) * t * t]).filter((_, i) => i % 10 === 0));
  } else if (type === "bars") {
    for (let i = 0; i < 9; i++) {
      c.fillStyle = palette.hpd[0.8];
      c.fillRect(15 + 16 * i, 46, 12, 62);
      c.fillStyle = palette.plum;
      c.fillRect(15 + 16 * i, 108 - 62 * exp(-0.42 * i), 12, 62 * exp(-0.42 * i));
    }
    stroke(
      [
        [12, 44],
        [158, 44],
      ],
      palette.clay,
      3,
    );
  } else if (type === "bohmian") {
    // Non-crossing laminar streamlines fanning symmetrically from a central wavepacket.
    for (let i = -3; i <= 3; i++) {
      if (i === 0) continue;
      const s = Math.sign(i),
        k = Math.abs(i);
      const pts = curve((t) => [
        85 + s * (6 + 68 * t),
        60 + (k - 2) * (10 + 26 * t * t) + s * 10 * sin(t * pi),
      ]);
      stroke(pts, k === 2 ? palette.clay : palette.moss, k === 2 ? 2.8 : 2.1);
      dot(c, ...pts.at(-1), 3.4, palette.plum);
    }
    oval(85, 60, 12, 12, 0, palette.copper);
  } else if (type === "physarum") {
    // Adaptive vascular tube web with thick arteries and faint pruned chords.
    const pts = [
      [22, 60],
      [54, 28],
      [85, 22],
      [118, 30],
      [148, 60],
      [118, 92],
      [85, 98],
      [54, 90],
    ];
    stroke([pts[0], pts[4]], palette.contour, 1.4, [4, 5]);
    stroke([pts[2], pts[6]], palette.contour, 1.4, [4, 5]);
    stroke([pts[1], pts[5]], palette.contour, 1.4, [4, 5]);
    for (let i = 0; i < pts.length; i++) {
      stroke([pts[i], pts[(i + 1) % pts.length]], i % 2 ? palette.moss : palette.clay, 4.2);
    }
    pts.forEach((p) => dot(c, ...p, 4.2, palette.plum, palette.paper, 0.8));
  } else if (type === "necklace") {
    // Closed ring-polymer necklace of spring-coupled beads with cold bead highlighted.
    const beads = seq(8, (i) => {
      const a = (i * tau) / 8 - 0.3;
      const rx = i === 0 || i === 4 ? 54 : 44,
        ry = 36 + (i % 2 ? 6 : -4);
      return [85 + rx * cos(a), 60 + ry * sin(a)];
    });
    beads.forEach((p) => stroke([[85, 60], p], palette.contour, 1.3));
    stroke([...beads, beads[0]], palette.moss, 2.8);
    beads.forEach((p, i) => dot(c, ...p, i === 0 ? 6.5 : 4, i === 0 ? palette.clay : i < 4 ? palette.copper : palette.plum, palette.paper, 1));
    dot(c, 85, 60, 3.2, palette.ink);
  } else if (type === "magnetic") {
    // Sweeping clockwise & counterclockwise Lorentz cyclotron arcs.
    const arc1 = curve((t) => [85 + 56 * cos(pi * (0.95 - 0.9 * t)), 74 - 52 * sin(pi * (0.95 - 0.9 * t))]);
    const arc2 = curve((t) => [85 + 46 * cos(pi * (0.1 + 0.85 * t)), 48 + 46 * sin(pi * (0.1 + 0.85 * t))]);
    stroke(arc2, palette.plum, 3.0);
    stroke(arc1, palette.clay, 3.6);
    dot(c, ...arc1.at(-1), 6, palette.clay, palette.paper, 1.2);
    // Orthogonal Lorentz force tick at apex.
    stroke([[85, 22], [85, 44]], palette.copper, 2.6);
    dot(c, 85, 22, 4.2, palette.copper);
  } else if (type === "phyllotaxis") {
    // Self-similar golden-angle Fibonacci spiral florets.
    const g = pi * (3 - sqrt(5));
    const buds = seq(36, (i) => {
      const r = 8 * sqrt(i + 1),
        a = i * g;
      return [85 + r * cos(a) * 1.15, 60 + r * sin(a) * 0.85];
    });
    for (let i = 0; i < buds.length - 5; i++) stroke([buds[i], buds[i + 5]], palette.contour, 1.5);
    for (let i = 0; i < buds.length - 3; i++) stroke([buds[i], buds[i + 3]], palette.moss, 1.7);
    buds.forEach((p, i) => dot(c, ...p, i < 8 ? 4.4 : 3.0, i % 5 === 0 ? palette.clay : palette.plum));
  } else if (type === "barostat") {
    // Breathing metric ellipses compressing from wide mouth into a narrow throat.
    const spine = curve((t) => [20 + 130 * t, 88 - 54 * t * t]);
    stroke(spine, palette.clay, 3.4);
    const specs = [
      [34, 86, 22, 18, -0.2],
      [68, 80, 17, 11, -0.35],
      [104, 65, 13, 6.5, -0.55],
      [136, 42, 11, 3.5, -0.75],
    ];
    specs.forEach(([x, y, a, b, ang], i) =>
      oval(x, y, a, b, ang, i === 3 ? palette.copper : palette.moss),
    );
    dot(c, 136, 42, 5.5, palette.clay, palette.paper, 1.1);
  } else if (type === "quarks") {
    // RGB color-confined baryon triangles with glowing flux-tube chords.
    const tris = [
      [[24, 92], [58, 30], [74, 86]],
      [[96, 34], [148, 28], [134, 92]],
    ];
    for (const [r, g, b] of tris) {
      stroke([r, g, b, r], palette.contour, 2.2);
      stroke([g, b], palette.copper, 3.4);
      dot(c, ...r, 5.5, palette.clay, palette.paper, 1);
      dot(c, ...g, 5.5, palette.moss, palette.paper, 1);
      dot(c, ...b, 5.5, palette.plum, palette.paper, 1);
    }
  } else if (type === "zonotope") {
    // Nested shrinking zonotope polygons collapsing onto a single exact point.
    const scales = [1.0, 0.62, 0.32];
    const base = [[-56, -34], [48, -42], [58, 32], [-46, 40]];
    scales.forEach((s, idx) => {
      const poly = base.map(([dx, dy]) => [85 + s * (dx + 8 * (1 - s)), 60 + s * (dy - 4 * (1 - s))]);
      stroke([...poly, poly[0]], idx === 2 ? palette.clay : palette.moss, idx === 2 ? 3.2 : 2.1, idx === 0 ? [5, 4] : []);
    });
    dot(c, 85, 60, 6, palette.clay, palette.paper, 1.2);
  } else if (type === "ecmc") {
    // Orthogonal Manhattan event-chain rays with baton handoffs & mirror reflection jump.
    stroke([[85, 10], [85, 110]], palette.contour, 2, [4, 5]);
    const chain = [[20, 92], [68, 92], [68, 32], [116, 32], [116, 76], [150, 76]];
    stroke(chain, palette.clay, 3.4);
    chain.slice(1, -1).forEach((p) => dot(c, ...p, 4.5, palette.copper, palette.paper, 1));
    stroke([[52, 62], [118, 62]], palette.moss, 2.8, [3, 4]);
    dot(c, ...chain.at(-1), 6, palette.clay, palette.paper, 1.2);
  } else if (type === "shells") {
    // Concentric ALD/ALE conformal monolayer shells tightening asymmetrically around a throat.
    for (let i = 4; i >= 1; i--) {
      oval(76 + 5 * i, 60, 14 * i + 10, 9 * i + 4, -0.25, i <= 2 ? palette.clay : palette.moss);
    }
    dot(c, 81, 60, 5.2, palette.copper, palette.paper, 1);
  } else {
    ring();
    if (key === "inla") {
      oval(83, 60, 30, 18, 0.63, palette.copper);
      path([
        [29, 81],
        [65, 43],
        [85, 65],
        [110, 27],
        [145, 69],
      ]);
    } else if (key === "fermi_sea") {
      for (let i = 0; i < 9; i++) {
        let x = 26 + 55 * (i % 3),
          y = 20 + 38 * Math.floor(i / 3);
        oval(x, y, 13, 13, 0, palette.copper);
        dot(c, x, y, 4.2, palette.plum);
      }
    } else if (key === "levy_curl") {
      path(seq(12, (i) => [85 + cos(i * 0.6) * (10 + i * 5), 60 + sin(i * 0.6) * (8 + i * 3)]));
      stroke(
        [
          [42, 57],
          [134, 28],
        ],
        palette.plum,
        3,
        [4, 5],
      );
    } else if (type === "jet")
      for (let i = 0; i < 11; i++) {
        let p = [84 + cos(i * 2.4) * (30 + i * 4), 60 + sin(i * 2.4) * (19 + i * 3)];
        stroke([[84, 60], p], i === 8 ? palette.clay : palette.copper, 2.5);
        dot(c, ...p, 4, palette.plum);
      }
    else if (type === "nested" || type === "points") {
      for (let i = 0; i < 18; i++)
        dot(
          c,
          84 + cos(i * 2.4) * 14 * sqrt(i),
          60 + sin(i * 2.4) * 8 * sqrt(i) - cos(i * 2.4) * 4 * sqrt(i),
          i === 17 ? 6 : 3.5,
          i === 17 ? palette.clay : palette.plum,
        );
    } else if (type === "orbit" || type === "curl")
      path(seq(16, (i) => [85 + cos(i * 0.49) * (64 - i * 2), 60 + sin(i * 0.49) * (40 - i * 1.7)]));
    else if (type === "zig")
      path([
        [14, 91],
        [54, 38],
        [77, 65],
        [77, 100],
        [123, 39],
        [151, 77],
      ]);
    else if (type === "bounce")
      path([
        [12, 60],
        [58, 98],
        [110, 15],
        [149, 78],
      ]);
    else if (type === "walk")
      path([
        [21, 81],
        [60, 68],
        [45, 37],
        [98, 45],
        [117, 76],
        [141, 58],
      ]);
    else path(seq(11, (i) => [20 + i * 13, 74 - 34 * sin(i * 0.44)]));
  }
}
let previewToken = 0;
function list() {
  const post = menu === "posterior",
    groups = post ? tax : families,
    items = post ? targets : methods;
  const clean = (s) =>
    s
      .toLowerCase()
      .normalize("NFD")
      .replace(/[^a-z0-9]/g, "");
  const term = clean($("query").value),
    box = $("results");
  box.replaceChildren();
  box.classList.toggle("methods", !post);
  const token = ++previewToken,
    pending = [];
  groups.forEach(([name, ids], i) => {
    if (filter !== -1 && filter !== i) return;
    const found = ids.filter((id) =>
      clean(
        [
          name,
          items[id].key,
          items[id].name,
          post ? meta[id] : items[id].short,
          post ? "" : captions[id],
          post ? "" : items[id].num,
        ].join(" "),
      ).includes(term),
    );
    if (!found.length) return;
    const group = document.createElement("section");
    group.innerHTML = "<h3>" + name + "</h3>";
    found.forEach((id) => {
      const item = items[id],
        b = document.createElement("button");
      b.className = "option";
      b.dataset.key = item.key;
      b.setAttribute("aria-pressed", String((post ? tid : mid) === id));
      b.innerHTML =
        '<canvas width="170" height="120" aria-hidden="true"></canvas><span>' +
        (post ? item.name : mName(item)) +
        "<small>" +
        (post
          ? meta[id]
          : (item.name.split(" · ")[1] ?? (item.name === item.short ? captions[id] : item.name))) +
        "</small></span>";
      if (post) pending.push([b.firstChild, id]);
      else glyph(b.firstChild, id);
      b.onclick = () => {
        closeMenu();
        if (post) tid = id;
        else mid = id;
        choose();
      };
      group.append(b);
    });
    box.append(group);
  });
  if (!box.children.length) box.textContent = "No matches. Try another name or family.";
  box.scrollTop = 0;
  function thumbnails() {
    if (token !== previewToken) return;
    for (let i = 0; i < 5 && pending.length; i++) thumb(...pending.shift());
    if (pending.length) requestAnimationFrame(thumbnails);
  }
  thumbnails();
}
function closeMenu() {
  if (!menu) return;
  $(menu).setAttribute("aria-expanded", "false");
  $("catalog").hidden = true;
  $(menu).focus({ preventScroll: true });
  menu = null;
  syncPlayback();
  previewToken++;
}
function openMenu(id) {
  if (menu === id) {
    closeMenu();
    return;
  }
  closeMenu();
  menu = id;
  syncPlayback();
  filter = -1;
  const post = id === "posterior";
  $(id).setAttribute("aria-expanded", "true");
  $("catalog").hidden = false;
  text("menuTitle", post ? "Posterior index" : "Algorithm index");
  $("query").value = "";
  $("query").placeholder = post ? `Search ${targets.length} posteriors` : `Search ${methods.length} algorithms`;
  $("filters").replaceChildren();
  ["All", ...(post ? tax : families).map((g) => g[0])].forEach((label, i) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.setAttribute("aria-pressed", String(i === 0));
    b.onclick = () => {
      filter = i - 1;
      for (const el of $("filters").children) el.setAttribute("aria-pressed", String(b === el));
      list();
    };
    $("filters").append(b);
  });
  list();
  $("query").focus({ preventScroll: true });
}
for (let id of ["posterior", "algorithm"]) $(id).onclick = () => openMenu(id);
$("query").oninput = list;
$("close").onclick = closeMenu;
document.addEventListener("pointerdown", (e) => {
  if (menu && !e.target.closest("#catalog,.chooser")) closeMenu();
  if (!e.target.closest("#guide")) $("guide").open = false;
});
// The guide must not cover a focused control. Watch where focus lands: tabbing
// forward from the guide, the last control, leaves the page before it returns.
document.addEventListener("focusin", (e) => {
  if (!e.target.closest("#guide")) $("guide").open = false;
});
function dot(c, x, y, r, color, border, size = 1) {
  c.beginPath();
  c.arc(x, y, r, 0, tau);
  c.fillStyle = color;
  c.fill();
  if (border) {
    c.strokeStyle = border;
    c.lineWidth = size;
    c.stroke();
  }
}
function line(c, points, color, width = 1, dash = []) {
  if (points.length < 2) return;
  c.beginPath();
  let start = true;
  for (const p of points) {
    if (!p) {
      start = true;
      continue;
    }
    if (start) c.moveTo(p[0], p[1]);
    else c.lineTo(p[0], p[1]);
    start = false;
  }
  c.strokeStyle = color;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.stroke();
  c.setLineDash([]);
}
function label(c, value, x, y, align = "center", style = "15px Alegreya", color = palette.ink) {
  c.fillStyle = color;
  c.textAlign = align;
  c.textBaseline = "middle";
  c.font = style;
  c.fillText(value, x, y);
}
function resize() {
  const canvas = $("map"),
    W = canvas.clientWidth,
    H = canvas.clientHeight,
    dpr = window.devicePixelRatio || 1,
    // Supersample the fine lines of the still 2D plot. The 3D overlay redraws
    // with every turn of the camera, so it keeps to the pixels of the screen.
    scale = spatial ? dpr : Math.max(2, dpr);
  if (!W || !H) return;
  canvas.width = round(W * scale);
  canvas.height = round(H * scale);
  const small = W < 490,
    margin = small ? 36 : 55,
    strip = layers.strips ? (small ? 36 : round(clamp(H * 0.12, 50, 64))) : 10;
  const [l, r, b, t] = field.bounds,
    space = W - margin - strip - 19,
    avail = H - strip - (small ? 52 : 57);
  const width = target.eq === "1" ? Math.min(space, (avail * (r - l)) / (t - b)) : space;
  const height = target.eq === "1" ? Math.min(avail, (width * (t - b)) / (r - l)) : avail;
  const L = margin + (space - width) / 2,
    T = strip + 9 + (avail - height) / 2,
    B = T + height,
    R = L + width;
  const X = (x) => L + ((x - l) * width) / (r - l),
    Y = (y) => B - ((y - b) * height) / (t - b),
    xy = ([x, y]) => [X(x), Y(y)];
  const base = document.createElement("canvas");
  base.width = canvas.width;
  base.height = canvas.height;
  const g = base.getContext("2d");
  g.scale(scale, scale);
  view = {
    W,
    H,
    scale,
    small,
    L,
    R,
    B,
    T,
    width,
    height,
    strip,
    X,
    Y,
    xy,
    base,
    exact: [exactDensity(field.mx, field.total), exactDensity(field.my, field.total)],
  };
  g.fillStyle = palette.paper;
  g.fillRect(0, 0, W, H);
  if (layers.hpd) terrain(g, field, L, T, width, height);
  const ticks = (a, z, n) => {
    const raw = (z - a) / n,
      f = 10 ** Math.floor(Math.log10(raw)),
      delta = ([1, 2, 2.5, 5, 10].find((v) => v * f >= raw) || 10) * f;
    return seq(
      Math.floor(z / delta + 1e-8) - Math.ceil(a / delta) + 1,
      (i) => +((Math.ceil(a / delta) + i) * delta).toFixed(4),
    );
  };
  for (let x of ticks(l, r, small ? 5 : 10)) {
    line(
      g,
      [
        [X(x), T],
        [X(x), B],
      ],
      palette.dim + "38",
      0.8,
      [2, 4],
    );
    line(
      g,
      [
        [X(x), B],
        [X(x), B + 4],
      ],
      palette.contour,
    );
    label(g, String(x).replace("-", "−"), X(x), B + 15, "center", small ? "12px Alegreya" : "14px Alegreya", palette.dim);
  }
  for (let y of ticks(b, t, small ? 5 : 9)) {
    line(
      g,
      [
        [L, Y(y)],
        [R, Y(y)],
      ],
      palette.dim + "38",
      0.8,
      [2, 4],
    );
    line(
      g,
      [
        [L - 4, Y(y)],
        [L, Y(y)],
      ],
      palette.contour,
    );
    label(g, String(y).replace("-", "−"), L - 8, Y(y), "right", small ? "12px Alegreya" : "14px Alegreya", palette.dim);
  }
  g.strokeStyle = palette.contour;
  g.lineWidth = 0.85;
  g.strokeRect(L, T, width, height);
  const font = small ? "italic 14px Alegreya" : "italic 18px Alegreya";
  label(g, target.xl, (L + R) / 2, B + (small ? 30 : 36), "center", font);
  g.save();
  g.translate(L - (small ? 27 : 40), (T + B) / 2);
  g.rotate(-pi / 2);
  label(g, target.yl, 0, 0, "center", font);
  g.restore();

  render();
}
// Pick a point on the right edge of each actual level set. Stagger the labels
// even for very narrow funnels and isolated peaks.
function massMarks() {
  const { L, R, T, width, height } = view;
  const { d, k: side, n, levels } = field;
  const rows = (mass) => {
    const cutoff = levels.find(([m]) => m === mass)[1];
    return seq(side, (j) => {
      let k = n;
      while (k >= 0 && d[j * side + k] < cutoff) k--;
      return k < 0 ? null : [L + (width * (k + 0.5)) / side, T + (height * (j + 0.5)) / side];
    }).filter(Boolean);
  };
  const masses = [0.5, 0.8, 0.95, 0.99];
  const gap = Math.min(24, height * 0.074),
    top = T + height * 0.62;
  // Clear the outer contour beside the labels when the margin allows it.
  const beside = rows(0.99).filter(([, y]) => y > top - 12 && y < top + 3 * gap + 12);
  const edge = Math.max(L, ...beside.map(([x]) => x));
  const tx = Math.max(L + width * 0.84, Math.min(R - 32, edge + 22));
  return masses.flatMap((mass, i) => {
    const ty = top + i * gap;
    let best = Infinity,
      anchor;
    for (const [x, y] of rows(mass)) {
      const cost = Math.abs(y - ty) + 0.22 * Math.abs(x - tx);
      if (cost < best) {
        best = cost;
        anchor = [x, y];
      }
    }
    return anchor ? [{ text: round(mass * 100) + "%", anchor, tx, ty }] : [];
  });
}
// Drawn last, on opaque paper, so neither draws nor geometry can cover them.
function massLabels(c) {
  view.marks ??= massMarks();
  for (const { anchor, tx, ty } of view.marks) {
    line(c, [anchor, [tx - 18, ty], [tx - 4, ty]], palette.moss, 0.85);
    dot(c, ...anchor, 1.8, palette.moss);
  }
  for (const { text, tx, ty } of view.marks) {
    c.fillStyle = palette.paper;
    c.fillRect(tx - 4, ty - 9, 34, 18);
    label(c, text, tx, ty, "left", "italic 15px Alegreya", palette.moss);
  }
}
// Both curves use densities per unit viewport and a shared linear pixel scale
// accommodating both curves without clamping. Extend the first and last half-cells
// horizontally to preserve their area.
function stripPath(axis, density, scale) {
  const { L, R, T, width, height, strip } = view;
  const n = density.length;
  const s = (strip - 6) / scale;
  const P = new Path2D();
  if (axis) {
    P.moveTo(R + 5 + s * density[0], T);
    for (let i = 0; i < n; i++) P.lineTo(R + 5 + s * density[i], T + (height * (i + 0.5)) / n);
    P.lineTo(R + 5 + s * density[n - 1], T + height);
  } else {
    P.moveTo(L, T - 5 - s * density[0]);
    for (let i = 0; i < n; i++) P.lineTo(L + (width * (i + 0.5)) / n, T - 5 - s * density[i]);
    P.lineTo(L + width, T - 5 - s * density[n - 1]);
  }
  return P;
}

function stripFillPath(axis, density, scale) {
  const { L, R, T, B, width, height, strip } = view;
  const n = density.length;
  const s = (strip - 6) / scale;
  const P = new Path2D();
  if (axis) {
    P.moveTo(R + 5, T);
    P.lineTo(R + 5 + s * density[0], T);
    for (let i = 0; i < n; i++) P.lineTo(R + 5 + s * density[i], T + (height * (i + 0.5)) / n);
    P.lineTo(R + 5 + s * density[n - 1], T + height);
    P.lineTo(R + 5, B);
  } else {
    P.moveTo(L, T - 5);
    P.lineTo(L, T - 5 - s * density[0]);
    for (let i = 0; i < n; i++) P.lineTo(L + (width * (i + 0.5)) / n, T - 5 - s * density[i]);
    P.lineTo(L + width, T - 5 - s * density[n - 1]);
    P.lineTo(R, T - 5);
  }
  P.closePath();
  return P;
}

function strips(c) {
  const n = field.k,
    h = state.marginals,
    count = state.ess;
  let sc = view.stripCache;
  if (!sc || sc.h !== h || sc.count !== count) {
    const axes = [0, 1].map((a) => {
      const exact = view.exact[a];
      let emp;
      if (h) {
        let slice;
        if (a) {
          slice = new Float64Array(n);
          for (let i = 0; i < n; i++) slice[i] = h[2 * n - 1 - i];
        } else {
          slice = h.subarray(0, n);
        }
        emp = empiricalDensity(slice, count);
      }
      const scale = stripScale(exact, emp);
      return {
        fill: stripFillPath(a, exact, scale),
        exact: stripPath(a, exact, scale),
        emp: emp ? stripPath(a, emp, scale) : null,
      };
    });
    sc = view.stripCache = { h, count, axes };
  }
  c.fillStyle = palette.hpd[0.8];
  for (const ax of sc.axes) {
    c.fill(ax.fill);
    c.strokeStyle = palette.moss;
    c.lineWidth = 1.25;
    c.stroke(ax.exact);
    if (ax.emp) {
      c.strokeStyle = palette.plum;
      c.lineWidth = 1.7;
      c.stroke(ax.emp);
    }
  }
}
// Exact dual 32-bit FNV-1a/Murmur hash over every bit of a Float64Array payload
// (eliminates sampled-fingerprint cache-key collisions while costing <0.02 ms).
const hashF64 = new Float64Array(1);
const hashU32 = new Uint32Array(hashF64.buffer);
function hashFloat64s(v, h1 = 2166136261, h2 = 3735928559) {
  const u32 = new Uint32Array(v.buffer, v.byteOffset, v.byteLength >> 2);
  for (let i = 0; i < u32.length; i++) {
    const w = u32[i];
    h1 = Math.imul(h1 ^ w, 16777619);
    h2 = Math.imul(h2 ^ (w + i), 2246822519);
  }
  return [h1 >>> 0, h2 >>> 0];
}

// CROWN-OS cells sit under the draws, light enough that dense cells stay quiet.
// Cache the rasterized cell layer keyed by an exact full-payload hash so 1,024 static
// cells paint via one drawImage at 65Hz with zero risk of stale collisions.
const isCell = ({ op, flags }) => op === 5 && flags & 4;
function cells(c, commands) {
  let count = 0;
  let h1 = 2166136261,
    h2 = 3735928559;
  for (let i = 0; i < commands.length; i++) {
    const cmd = commands[i];
    if (cmd.op !== 5 || !(cmd.flags & 4)) continue;
    count++;
    hashF64[0] = cmd.alpha;
    h1 = Math.imul(h1 ^ hashU32[0], 16777619);
    h1 = Math.imul(h1 ^ hashU32[1], 16777619);
    h2 = Math.imul(h2 ^ (hashU32[0] + count), 2246822519);
    h2 = Math.imul(h2 ^ (hashU32[1] + count), 2246822519);
    const v = cmd.v;
    const u32 = new Uint32Array(v.buffer, v.byteOffset, v.byteLength >> 2);
    for (let j = 0; j < u32.length; j++) {
      const w = u32[j];
      h1 = Math.imul(h1 ^ w, 16777619);
      h2 = Math.imul(h2 ^ (w + j), 2246822519);
    }
  }
  if (!count) return;
  const mapW = $("map").width,
    mapH = $("map").height;
  const key =
    target.key +
    ":" +
    method.key +
    ":" +
    palette.copper +
    ":" +
    mapW +
    "x" +
    mapH +
    ":" +
    count +
    ":" +
    (h1 >>> 0) +
    ":" +
    (h2 >>> 0);
  let layer = view.cellsLayer;
  if (!layer || layer.width !== mapW || layer.height !== mapH || view.cellsKey !== key) {
    layer = view.cellsLayer ??= document.createElement("canvas");
    if (layer.width !== mapW || layer.height !== mapH) {
      layer.width = mapW;
      layer.height = mapH;
    }
    const g = layer.getContext("2d");
    g.setTransform(view.scale, 0, 0, view.scale, 0, 0);
    g.clearRect(0, 0, view.W, view.H);
    g.fillStyle = palette.copper;
    const { X, Y } = view;
    for (let i = 0; i < commands.length; i++) {
      const cmd = commands[i];
      if (cmd.op !== 5 || !(cmd.flags & 4)) continue;
      const v = cmd.v;
      const a = X(v[0]),
        b = Y(v[1]),
        u = X(v[2]),
        z = Y(v[3]);
      g.globalAlpha = 0.45 * cmd.alpha;
      g.fillRect(a, b, u - a, z - b);
    }
    g.globalAlpha = 1;
    view.cellsKey = key;
  }
  c.drawImage(layer, 0, 0, view.W, view.H);
}
// The level set of the density at an absolute log-density, in world
// coordinates. A sampler keeps one level for many moves, so cache the last 32 (LRU).
function shoreline({ values, side, bounds, peak, shores }, level) {
  if (shores.has(level)) {
    const hit = shores.get(level);
    shores.delete(level);
    shores.set(level, hit);
    return hit;
  }
  if (shores.size > 31) shores.delete(shores.keys().next().value);
  const [l, r, b, t] = bounds;
  const traced = isolines(values, side - 1, level - peak, -1e6).map((loop) =>
    [...loop, loop[0]].map(([u, v, closure]) => (closure ? null : [l + u * (r - l), t - v * (t - b)])),
  );
  shores.set(level, traced);
  return traced;
}
// Where the chain is now. On the surface it is a ball that rests on the ground.
function marble(c, [x, y], size, color, resting) {
  if (!resting) return dot(c, x, y, size, color, palette.paper, 1.75);
  const r = size * 1.25,
    cy = y - 0.75 * r;
  c.save();
  c.fillStyle = "#1a1a10";
  c.globalAlpha *= 0.3;
  c.beginPath();
  c.ellipse(x + 0.25 * r, y + 0.2 * r, 1.15 * r, 0.5 * r, 0, 0, tau);
  c.fill();
  c.restore();
  dot(c, x, cy, r, color, palette.paper, 1.25);
  const light = c.createRadialGradient(x - 0.35 * r, cy - 0.4 * r, 0, x, cy, r);
  light.addColorStop(0, "#ffffffb8");
  light.addColorStop(0.45, "#ffffff10");
  light.addColorStop(1, "#00000045");
  dot(c, x, cy, r, light);
}
// Scratch linked-list buckets for 16-level quantized WDOTS batching (zero GC churn).
const WDOTS_BUCKETS = 16;
const wdotsHead = new Int32Array(WDOTS_BUCKETS);
let wdotsNext = new Int32Array(0);
function ensureWdotsScratch(n) {
  if (n > wdotsNext.length) wdotsNext = new Int32Array(Math.max(n, wdotsNext.length * 2, 256));
}

// Parse `#rrggbb` into `[r, g, b]` for RASTER ImageData baking.
function hexRgb(hex) {
  const n = parseInt(hex.slice(1, 7), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// Cache tiny nx × ny offscreen canvases for op::RASTER keyed by exact full-payload
// 64-bit hash + color + dimensions so frozen fields paint via one smooth drawImage at 65Hz.
const rasterCache = new Map();
function getRasterCanvas(v, col) {
  const nx = v[4] | 0,
    ny = v[5] | 0,
    total = nx * ny;
  const [h1, h2] = hashFloat64s(v);
  const fp = target.key + ":" + method.key + ":" + col + ":" + nx + "x" + ny + ":" + v.length + ":" + h1 + ":" + h2;
  let entry = rasterCache.get(fp);
  if (entry) return entry;
  if (rasterCache.size > 12) rasterCache.delete(rasterCache.keys().next().value);
  const canvas = document.createElement("canvas");
  canvas.width = nx;
  canvas.height = ny;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(nx, ny);
  const px = img.data;
  const [r, g, b] = hexRgb(col);
  let max = 0;
  for (let i = 0; i < total; i++) {
    const val = v[6 + i];
    if (val > max) max = val;
  }
  const invMax = max > 0 ? 1 / max : 0;
  // Payload rows run ymin (iy=0) up to ymax (iy=ny-1); canvas rows run top to bottom.
  for (let iy = 0; iy < ny; iy++) {
    const srcRow = 6 + (ny - 1 - iy) * nx;
    const dstRow = iy * nx * 4;
    for (let ix = 0; ix < nx; ix++) {
      const val = v[srcRow + ix];
      const o = dstRow + ix * 4;
      px[o] = r;
      px[o + 1] = g;
      px[o + 2] = b;
      px[o + 3] = val > 0 ? Math.min(255, Math.round(255 * Math.sqrt(val * invMax))) : 0;
    }
  }
  ctx.putImageData(img, 0, 0);
  rasterCache.set(fp, canvas);
  return canvas;
}

function machinery(c, scene, frame) {
  const { W, L, T, width, height, X, Y } = view;
  const labels = scene.labels;
  const colors = palette.scene;
  const xy = frame ? frame.project : view.xy;
  const pairs = (v) => seq(Math.floor(v.length / 2), (i) => [v[i * 2], v[i * 2 + 1]]);
  const path = (p, flags) => (frame ? trace(frame, p, flags) : p.map(view.xy));
  const cmds = roll(scene.commands, progress());
  for (let ci = 0; ci < cmds.length; ci++) {
    const command = cmds[ci];
    if (isCell(command)) continue;
    const { op, k, alpha, size, flags, v } = command;
    const col = colors[k],
      dashed = (flags & 1) !== 0,
      dash = dashed ? [5, 4] : [];
    // Fitted geometry is soft ink. Its labels keep full strength.
    const baseAlpha = alpha * (k >= 6 && op !== 10 ? 0.6 : 1);
    c.globalAlpha = baseAlpha;
    const history = frame && flags & LINK && (op === 7 || (op === 1 && v.length > 4));
    if (history) c.globalAlpha *= 0.38;

    if (op === 1) {
      if (!frame) {
        if (v.length >= 4) {
          c.beginPath();
          c.moveTo(X(v[0]), Y(v[1]));
          for (let i = 2; i < v.length; i += 2) c.lineTo(X(v[i]), Y(v[i + 1]));
          if (flags & 2) c.closePath();
          if (dashed) c.setLineDash(dash);
          if (k < 2) {
            c.strokeStyle = palette.paper + "cc";
            c.lineWidth = size + 2;
            c.stroke();
          }
          c.strokeStyle = col;
          c.lineWidth = size;
          c.stroke();
          if (dashed) c.setLineDash([]);
        }
      } else {
        const world = pairs(v);
        if (flags & 2) world.push(world[0]);
        const points = path(world, flags);
        if (flags & SLICE) {
          const floor = world.map((p) => xy(p, 0));
          c.beginPath();
          for (const p of [...points, ...floor.slice().reverse()]) if (p) c.lineTo(...p);
          c.closePath();
          c.fillStyle = palette.copper + "50";
          c.fill();
          line(c, floor, palette.ink, 1, dash);
          c.globalAlpha = 1;
          line(c, points, palette.moss, 2.4);
        } else {
          if (k < 6 && !history) line(c, points, palette.paper + "cc", size + 2, dash);
          line(c, points, col, size, dash);
        }
      }
    } else if (op === 6) {
      if (!frame) {
        // Coalesce consecutive 2D arrows sharing ink/alpha/size/flags into a single batched stroke.
        let end = ci;
        while (
          end + 1 < cmds.length &&
          cmds[end + 1].op === 6 &&
          cmds[end + 1].k === k &&
          cmds[end + 1].alpha === alpha &&
          cmds[end + 1].size === size &&
          cmds[end + 1].flags === flags
        ) {
          end++;
        }
        if (dashed) c.setLineDash(dash);
        if (k < 2) {
          c.beginPath();
          for (let j = ci; j <= end; j++) {
            const av = cmds[j].v;
            if (av.length < 4) continue;
            c.moveTo(X(av[0]), Y(av[1]));
            c.lineTo(X(av[2]), Y(av[3]));
          }
          c.strokeStyle = palette.paper + "cc";
          c.lineWidth = size + 2;
          c.stroke();
        }
        c.beginPath();
        for (let j = ci; j <= end; j++) {
          const av = cmds[j].v;
          if (av.length < 4) continue;
          const x0 = X(av[0]),
            y0 = Y(av[1]),
            u = X(av[2]),
            z = Y(av[3]);
          c.moveTo(x0, y0);
          c.lineTo(u, z);
          const ang = Math.atan2(z - y0, u - x0);
          c.moveTo(u, z);
          c.lineTo(u - 7 * cos(ang - 0.5), z - 7 * sin(ang - 0.5));
          c.moveTo(u, z);
          c.lineTo(u - 7 * cos(ang + 0.5), z - 7 * sin(ang + 0.5));
        }
        c.strokeStyle = col;
        c.lineWidth = size;
        c.stroke();
        if (dashed) c.setLineDash([]);
        ci = end;
      } else {
        const world = pairs(v);
        if (flags & 2) world.push(world[0]);
        const points = path(world, flags);
        if (k < 6 && !history) line(c, points, palette.paper + "cc", size + 2, dash);
        // Single batched path for shaft + both arrowhead barbs.
        c.beginPath();
        let start = true;
        for (let i = 0; i < points.length; i++) {
          const p = points[i];
          if (!p) {
            start = true;
            continue;
          }
          if (start) c.moveTo(p[0], p[1]);
          else c.lineTo(p[0], p[1]);
          start = false;
        }
        if (points.length > 1 && points.at(-1) && points.at(-2)) {
          const [u, z] = points.at(-1);
          let i = points.length - 2;
          while (i > 0 && points[i - 1] && Math.hypot(u - points[i][0], z - points[i][1]) < 4) i--;
          const angle = Math.atan2(z - points[i][1], u - points[i][0]);
          c.moveTo(u, z);
          c.lineTo(u - 7 * cos(angle - 0.5), z - 7 * sin(angle - 0.5));
          c.moveTo(u, z);
          c.lineTo(u - 7 * cos(angle + 0.5), z - 7 * sin(angle + 0.5));
        }
        if (dashed) c.setLineDash(dash);
        c.strokeStyle = col;
        c.lineWidth = size;
        c.stroke();
        if (dashed) c.setLineDash([]);
      }
    } else if (op === 2) {
      // Batched DOTS: single beginPath() + fill().
      c.beginPath();
      if (!frame) {
        for (let i = 0; i + 1 < v.length; i += 2) {
          const px = X(v[i]),
            py = Y(v[i + 1]);
          c.moveTo(px + size, py);
          c.arc(px, py, size, 0, tau);
        }
      } else {
        for (let i = 0; i + 1 < v.length; i += 2) {
          const p = [v[i], v[i + 1]];
          if (!frame.contains(p)) continue;
          const [px, py] = xy(p);
          c.moveTo(px + size, py);
          c.arc(px, py, size, 0, tau);
        }
      }
      c.fillStyle = col;
      c.fill();
    } else if (op === 3) {
      // Quantized 16-bucket batched WDOTS: at most 15 fill() calls regardless of point count.
      const count = (v.length / 3) | 0;
      if (count > 0) {
        let max = 0;
        for (let i = 2; i < v.length; i += 3) if (v[i] > max) max = v[i];
        const invMax = max > 0 ? 1 / max : 0;
        ensureWdotsScratch(count);
        wdotsHead.fill(-1);
        for (let idx = 0; idx < count; idx++) {
          const w = v[idx * 3 + 2];
          if (!(w > 0)) continue;
          const weight = sqrt(w * invMax);
          const b = Math.min(WDOTS_BUCKETS - 1, Math.max(1, (weight * (WDOTS_BUCKETS - 1) + 0.5) | 0));
          wdotsNext[idx] = wdotsHead[b];
          wdotsHead[b] = idx;
        }
        c.fillStyle = col;
        for (let b = 1; b < WDOTS_BUCKETS; b++) {
          let idx = wdotsHead[b];
          if (idx === -1) continue;
          const bw = b / (WDOTS_BUCKETS - 1);
          const r = size * bw;
          c.globalAlpha = baseAlpha * bw;
          c.beginPath();
          if (!frame) {
            while (idx !== -1) {
              const px = X(v[idx * 3]),
                py = Y(v[idx * 3 + 1]);
              c.moveTo(px + r, py);
              c.arc(px, py, r, 0, tau);
              idx = wdotsNext[idx];
            }
          } else {
            while (idx !== -1) {
              const [px, py] = xy([v[idx * 3], v[idx * 3 + 1]]);
              c.moveTo(px + r, py);
              c.arc(px, py, r, 0, tau);
              idx = wdotsNext[idx];
            }
          }
          c.fill();
        }
      }
    } else if (op === RASTER) {
      const xmin = v[0],
        xmax = v[1],
        ymin = v[2],
        ymax = v[3],
        nx = v[4] | 0,
        ny = v[5] | 0;
      if (!frame) {
        const rc = getRasterCanvas(v, col);
        const x0 = X(xmin),
          x1 = X(xmax),
          y0 = Y(ymin),
          y1 = Y(ymax);
        c.imageSmoothingEnabled = true;
        c.drawImage(rc, x0, y1, x1 - x0, y0 - y1);
      } else {
        // 3D relief projection: subsample cleanly if grid is dense and batch into 16 buckets.
        const stepX = Math.max(1, Math.ceil(nx / 40)),
          stepY = Math.max(1, Math.ceil(ny / 40));
        const dx = (xmax - xmin) / nx,
          dy = (ymax - ymin) / ny;
        let max = 0;
        for (let i = 6; i < v.length; i++) if (v[i] > max) max = v[i];
        const invMax = max > 0 ? 1 / max : 0;
        const ptsX = [],
          ptsY = [],
          ptsB = [];
        for (let iy = 0; iy < ny; iy += stepY) {
          const wy = ymin + (iy + 0.5) * dy;
          const row = 6 + iy * nx;
          for (let ix = 0; ix < nx; ix += stepX) {
            const val = v[row + ix];
            if (!(val > 0)) continue;
            const wx = xmin + (ix + 0.5) * dx;
            const p = [wx, wy];
            if (!frame.contains(p)) continue;
            const b = Math.min(WDOTS_BUCKETS - 1, Math.max(1, (sqrt(val * invMax) * (WDOTS_BUCKETS - 1) + 0.5) | 0));
            const [px, py] = xy(p);
            ptsX.push(px);
            ptsY.push(py);
            ptsB.push(b);
          }
        }
        const m = ptsX.length;
        if (m > 0) {
          ensureWdotsScratch(m);
          wdotsHead.fill(-1);
          for (let i = 0; i < m; i++) {
            const b = ptsB[i];
            wdotsNext[i] = wdotsHead[b];
            wdotsHead[b] = i;
          }
          c.fillStyle = col;
          for (let b = 1; b < WDOTS_BUCKETS; b++) {
            let idx = wdotsHead[b];
            if (idx === -1) continue;
            const bw = b / (WDOTS_BUCKETS - 1);
            const r = 4.0 * bw;
            c.globalAlpha = baseAlpha * bw;
            c.beginPath();
            while (idx !== -1) {
              const px = ptsX[idx],
                py = ptsY[idx];
              c.moveTo(px + r, py);
              c.arc(px, py, r, 0, tau);
              idx = wdotsNext[idx];
            }
            c.fill();
          }
        }
      }
    } else if (op === 4) {
      if (!frame) {
        c.beginPath();
        for (let i = 0; i <= 60; i++) {
          const a = (i * pi) / 30,
            ca = cos(a),
            sa = sin(a);
          const px = X(v[0] + v[2] * ca),
            py = Y(v[1] + v[3] * ca + v[4] * sa);
          if (i === 0) c.moveTo(px, py);
          else c.lineTo(px, py);
        }
        c.closePath();
        if (dashed) c.setLineDash(dash);
        c.strokeStyle = col;
        c.lineWidth = 1.6;
        c.stroke();
        if (dashed) c.setLineDash([]);
      } else {
        const points = ellipse(frame, v);
        line(c, points, palette.paper + "a0", 3, dash);
        // A short set of ties makes the difference from a density contour visible.
        c.beginPath();
        for (const i of [0, 24, 48, 72]) {
          const a = (i * pi) / 48;
          const p = [v[0] + v[2] * cos(a), v[1] + v[3] * cos(a) + v[4] * sin(a)];
          const [qx, qy] = xy(p);
          c.moveTo(points[i][0], points[i][1]);
          c.lineTo(qx, qy);
        }
        c.strokeStyle = col + "80";
        c.lineWidth = 0.9;
        c.setLineDash([2, 3]);
        c.stroke();
        c.setLineDash([]);
        line(c, points, col, 1.6, dash);
      }
    } else if (op === 5) {
      const x = v[0],
        y = v[1],
        r = v[2],
        t = v[3];
      if (frame)
        line(
          c,
          path(
            [
              [x, y],
              [r, y],
              [r, t],
              [x, t],
              [x, y],
            ],
            flags,
          ),
          col,
          1.5,
          dash,
        );
      else {
        // A tail cell can be hundreds of plots wide. Cut it just outside the
        // plot, or stroking its dashes stalls the page.
        const a = Math.min(L + width + 9, Math.max(L - 9, X(x))),
          b = Math.min(T + height + 9, Math.max(T - 9, Y(y))),
          u = Math.min(L + width + 9, Math.max(L - 9, X(r))),
          z = Math.min(T + height + 9, Math.max(T - 9, Y(t)));
        c.strokeStyle = col;
        c.lineWidth = 1;
        if (dashed) c.setLineDash(dash);
        c.strokeRect(a, b, u - a, z - b);
        if (dashed) c.setLineDash([]);
      }
    } else if (op === FALL) {
      if (!frame) {
        // Coalesce consecutive 2D FALL commands sharing ink/alpha/size/flags into 1 stroke + 1 dot fill.
        let end = ci;
        while (
          end + 1 < cmds.length &&
          cmds[end + 1].op === FALL &&
          cmds[end + 1].k === k &&
          cmds[end + 1].alpha === alpha &&
          cmds[end + 1].size === size &&
          cmds[end + 1].flags === flags
        ) {
          end++;
        }
        c.beginPath();
        let hasPath = false;
        for (let j = ci; j <= end; j++) {
          const fv = cmds[j].v;
          if (fv.length < 6) continue;
          hasPath = true;
          c.moveTo(X(fv[0]), Y(fv[1]));
          for (let i = 3; i + 1 < fv.length; i += 3) c.lineTo(X(fv[i]), Y(fv[i + 1]));
        }
        if (hasPath) {
          if (dashed) c.setLineDash(dash);
          if (k < 2) {
            c.strokeStyle = palette.paper + "cc";
            c.lineWidth = size + 2;
            c.stroke();
          }
          c.strokeStyle = col;
          c.lineWidth = size;
          c.stroke();
          if (dashed) c.setLineDash([]);
        }
        if (k < 6) {
          const r = size + 1.2;
          c.beginPath();
          for (let j = ci; j <= end; j++) {
            const fv = cmds[j].v;
            if (fv.length < 3) continue;
            const px = X(fv[fv.length - 3]),
              py = Y(fv[fv.length - 2]);
            c.moveTo(px + r, py);
            c.arc(px, py, r, 0, tau);
          }
          c.fillStyle = col;
          c.fill();
        }
        ci = end;
      } else {
        const points = fall(frame, v);
        if (k < 2) line(c, points, palette.paper + "cc", size + 2, dash);
        line(c, points, col, size, dash);
        if (k < 6) dot(c, ...points.at(-1), size + 1.2, col);
      }
    } else if (op === 7) {
      // Batched SEGS: single beginPath() + stroke().
      c.beginPath();
      if (!frame) {
        for (let i = 0; i + 3 < v.length; i += 4) {
          c.moveTo(X(v[i]), Y(v[i + 1]));
          c.lineTo(X(v[i + 2]), Y(v[i + 3]));
        }
      } else {
        for (let i = 0; i + 3 < v.length; i += 4) {
          const pts = trace(
            frame,
            [
              [v[i], v[i + 1]],
              [v[i + 2], v[i + 3]],
            ],
            flags,
          );
          let start = true;
          for (let j = 0; j < pts.length; j++) {
            const p = pts[j];
            if (!p) {
              start = true;
              continue;
            }
            if (start) c.moveTo(p[0], p[1]);
            else c.lineTo(p[0], p[1]);
            start = false;
          }
        }
      }
      c.strokeStyle = col;
      c.lineWidth = size;
      c.stroke();
    } else if (op === 11) {
      const plane = frame ? field.relief : field.plane;
      const place = frame ? (p) => frame.project(p, frame.level(v[0] - plane.peak)) : view.xy;
      for (const shore of shoreline(plane, v[0])) {
        const points = shore.map((p) => p && place(p));
        line(c, points, palette.paper + "b0", size + 2, dash);
        line(c, points, col, size, dash);
      }
    } else if (op === 8) {
      // Coalesce consecutive RING commands sharing ink/alpha/size into one batched stroke (zero fill).
      let end = ci;
      while (
        end + 1 < cmds.length &&
        cmds[end + 1].op === 8 &&
        cmds[end + 1].k === k &&
        cmds[end + 1].alpha === alpha &&
        cmds[end + 1].size === size
      ) {
        end++;
      }
      c.beginPath();
      if (!frame) {
        for (let j = ci; j <= end; j++) {
          const rv = cmds[j].v;
          const px = X(rv[0]),
            py = Y(rv[1]);
          c.moveTo(px + size, py);
          c.arc(px, py, size, 0, tau);
        }
      } else {
        for (let j = ci; j <= end; j++) {
          const rv = cmds[j].v;
          if (!frame.contains(rv)) continue;
          const [px, py] = xy(rv);
          c.moveTo(px + size, py);
          c.arc(px, py, size, 0, tau);
        }
      }
      c.strokeStyle = col;
      c.lineWidth = 1.75;
      c.stroke();
      ci = end;
    } else if (op === 9 || op === 12) {
      const at = op === 12 ? [v[v.length - 2], v[v.length - 1]] : [v[0], v[1]];
      if (!frame || frame.contains(at)) marble(c, xy(at), size, col, !!frame);
    } else if (op === 10) {
      const [x, y] = xy(v);
      const txt = labels[v[2]];
      if (frame) {
        if (!frame.contains(v)) continue;
        c.font = "italic 14px Alegreya";
        const w = c.measureText(txt).width;
        const left = Math.max(4, Math.min(x + 7, W - w - 6));
        const top = Math.max(12, y - 10);
        c.fillStyle = palette.paper + "c9";
        c.fillRect(left - 2, top - 8, w + 4, 16);
        label(c, txt, left, top, "left", "italic 14px Alegreya", col);
      } else label(c, txt, x + 7, y - 10, "left", "italic 14px Alegreya", col);
    }
  }
  c.globalAlpha = 1;
}

// Captions and marginal ticks were authored in the unexpanded 2D viewport.
// Keep that coordinate system independent of the camera.
function diagnostics(c, ops, labels, colors, W, H) {
  const [l, r, b, t] = field.bounds;
  const sx = (x) => 12 + ((W - 24) * (x - l)) / (r - l);
  const sy = (y) => H - 8 - ((H - 16) * (y - b)) / (t - b);
  let row = 0;
  for (const { op, k, v, alpha, size } of ops) {
    const col = colors[k];
    c.globalAlpha = alpha;
    if (op === 10) {
      const txt = labels[v[2]];
      const caption = (v[1] - b) / (t - b) > 0.5;
      const x = caption ? 12 : sx(v[0]),
        y = caption ? 15 + row++ * 18 : sy(v[1]);
      c.font = "italic 14px Alegreya";
      const w = Math.min(W - 24, c.measureText(txt).width);
      const left = Math.max(12, Math.min(x, W - 12 - w));
      c.fillStyle = palette.paper + "eb";
      c.fillRect(left - 3, y - 9, w + 6, 18);
      c.fillStyle = col;
      c.textBaseline = "middle";
      c.textAlign = "left";
      c.fillText(txt, left, y, W - 24);
    } else if (op === 2) {
      c.beginPath();
      for (let i = 0; i + 1 < v.length; i += 2) {
        const px = sx(v[i]),
          py = sy(v[i + 1]);
        c.moveTo(px + size, py);
        c.arc(px, py, size, 0, tau);
      }
      c.fillStyle = col;
      c.fill();
    } else if (op === 7) {
      c.beginPath();
      for (let i = 0; i + 3 < v.length; i += 4) {
        c.moveTo(sx(v[i]), sy(v[i + 1]));
        c.lineTo(sx(v[i + 2]), sy(v[i + 3]));
      }
      c.strokeStyle = col;
      c.lineWidth = size;
      c.stroke();
    }
  }
  c.globalAlpha = 1;
}
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
// Steep enough to see over the near wall and into the valleys.
const TILT = 0.9;
let spatial = false,
  yaw = 0.55,
  tilt = TILT,
  drag,
  lastTurn = 0,
  cameraDirty = false;
let rotating = !reducedMotion.matches;
const zoom = { scale: 1, x: 0, y: 0 };
let destination = null,
  lastInputFrame = 0,
  plotHeight = 0;

function stopOrbit() {
  if (!rotating) return;
  rotating = false;
  rotation();
}
function moveCamera() {
  if (!destination) {
    destination = { yaw, tilt, ...zoom };
    lastInputFrame = performance.now() - 8;
  }
  cameraDirty = true;
  schedule();
  return destination;
}
// Smooth uneven pointer delivery using elapsed time, preserving the exact
// endpoint. Never continue spinning from momentum after release.
function followInput(now) {
  if (!destination) return;
  const dt = Math.max(4, now - lastInputFrame);
  lastInputFrame = now;
  const amount = reducedMotion.matches ? 1 : 1 - Math.exp(-dt / (drag ? 17 : 23));
  const next = destination;
  yaw += (next.yaw - yaw) * amount;
  tilt += (next.tilt - tilt) * amount;
  for (const key of ["scale", "x", "y"]) zoom[key] += (next[key] - zoom[key]) * amount;
  if (
    Math.max(
      Math.abs(next.yaw - yaw),
      Math.abs(next.tilt - tilt),
      Math.abs(next.scale - zoom.scale),
      Math.abs(next.x - zoom.x),
      Math.abs(next.y - zoom.y),
    ) < 0.00025
  ) {
    yaw = next.yaw;
    tilt = next.tilt;
    zoom.scale = next.scale;
    zoom.x = next.x;
    zoom.y = next.y;
    destination = null;
  }
}
function zoomBy(factor, x = 0, y = 0) {
  const current = destination ?? zoom;
  const scale = Math.min(5, Math.max(0.5, current.scale * factor));
  if (scale === current.scale) return false;
  stopOrbit();
  const next = moveCamera();
  const ratio = scale / next.scale;
  // Offsets are fractions of the viewport, measured from its center.
  const limit = Math.max(0, (scale - 1) / 2);
  const anchor = (offset, cursor) => Math.min(limit, Math.max(-limit, cursor + (offset - cursor) * ratio));
  next.x = anchor(next.x, x);
  next.y = anchor(next.y, y);
  next.scale = scale;
  return true;
}
function resetCamera() {
  stopOrbit();
  destination = null;
  yaw = 0.55;
  tilt = TILT;
  Object.assign(zoom, { scale: 1, x: 0, y: 0 });
  text("resetCamera", "100%");
  cameraDirty = true;
  schedule();
}

// Coalesce pointer events, auto-rotation and sampler steps into one paint.
function schedule() {
  if (frame == null && (stateDirty || cameraDirty || rolling || (spatial && rotating && !menu)))
    frame = requestAnimationFrame(tick);
}
function rotation() {
  $("orbit").setAttribute("aria-pressed", String(rotating));
  lastTurn = performance.now();
  cameraDirty = true;
  schedule();
}
function perspective(on) {
  spatial = on;
  destination = null;
  if (!on) $("terrain").hidden = true;
  if (on && gpu === undefined) {
    gpu = terrainGL($("terrain"), () => {
      gpu = null;
      cameraDirty = true;
      schedule();
    });
  }
  snapshot = null;
  $("plane").setAttribute("aria-pressed", String(!on));
  $("relief").setAttribute("aria-pressed", String(on));
  $("camera").hidden = $("heightNote").hidden = !on;
  $("probe").hidden = true;
  $("map").classList.toggle("spatial", on);
  $("map").tabIndex = on ? 0 : -1;
  for (const el of document.querySelectorAll('[data-layer="hpd"], [data-layer="strips"]')) el.hidden = on;
  rotation();
  cameraDirty = false;
  resize();
  permalink();
}
$("plane").onclick = () => perspective(false);
$("relief").onclick = () => perspective(true);
$("orbit").onclick = () => {
  destination = null;
  rotating = !rotating;
  rotation();
};
$("opacity").oninput = () => render(false);
$("wells").onchange = () => {
  text(
    "heightNote",
    $("wells").checked
      ? "Height is linear inverted density, 1 − π / π_max. Deep valleys are density peaks."
      : "Height is potential energy, U = −log π. Valleys are high-density regions; contours are 1 nat apart.",
  );
  render(false);
};
function turnBy(x, y) {
  stopOrbit();
  const next = moveCamera();
  next.yaw += x;
  next.tilt = Math.max(0.12, Math.min(1.48, next.tilt + y));
}
$("map").onpointerdown = (e) => {
  if (!spatial || !e.isPrimary || e.button !== 0) return;
  $("map").setPointerCapture(e.pointerId);
  drag = e;
  stopOrbit();
};
$("map").onlostpointercapture = () => {
  drag = null;
  cameraDirty = true;
  schedule();
};
$("map").addEventListener(
  "wheel",
  (e) => {
    if (!spatial || e.ctrlKey || e.metaKey || !e.deltaY || e.offsetY > plotHeight) return;
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? plotHeight : 1;
    const delta = Math.min(240, Math.max(-240, e.deltaY * unit));
    if (zoomBy(Math.exp(-delta * 0.0018), e.offsetX / view.W - 0.5, e.offsetY / plotHeight - 0.5)) e.preventDefault();
  },
  { passive: false },
);
$("zoomIn").onclick = () => zoomBy(1.25);
$("zoomOut").onclick = () => zoomBy(0.8);
$("resetCamera").onclick = resetCamera;
$("map").onkeydown = (e) => {
  if (!spatial || e.ctrlKey || e.metaKey) return;
  if (e.key === "+" || e.key === "=") zoomBy(1.25);
  else if (e.key === "-") zoomBy(0.8);
  else if (e.key === "0") resetCamera();
  else if (e.key.startsWith("Arrow"))
    turnBy(
      e.key === "ArrowLeft" ? 0.1 : e.key === "ArrowRight" ? -0.1 : 0,
      e.key === "ArrowUp" ? -0.1 : e.key === "ArrowDown" ? 0.1 : 0,
    );
  else return;
  e.preventDefault();
};
// Retain the numeric grids with the target cache, but only one raster.
let activeSurface, activeWells, camera, transport, requestedSurface, gpu;
function drawSurface(c, W, H, scene) {
  const wells = $("wells").checked;
  const n = Math.min(301, field.k + 32);
  if (!field.rawSurface) {
    const raw = (field.rawSurface = surface_grid(target.key, targetSeed, n));
    // The surface reaches past the 2D view, and its rows run up.
    const flipped = Float64Array.from({ length: n * n }, (_, i) =>
      Math.max(-1e6, raw[(n - 1 - Math.floor(i / n)) * n + (i % n)]),
    );
    field.relief = levels2D(flipped, n, raw.slice(n * n), target);
  }
  if (activeSurface !== field || activeWells !== wells) {
    camera = surface(field.rawSurface, n, target.eq === "1", wells);
    activeSurface = field;
    activeWells = wells;
  }
  if (scene.grid && !requestedSurface) {
    requestedSurface = true;
    worker.postMessage({ type: "surface", run, n, bounds: field.rawSurface.slice(n * n) });
  }
  const opacity = Number($("opacity").value) / 100;
  plotHeight = H;
  const percentage = Math.round(zoom.scale * 100) + "%";
  if ($("resetCamera").textContent !== percentage) $("resetCamera").textContent = percentage;
  const frame = camera(
    W,
    plotHeight,
    yaw,
    tilt,
    palette,
    scene.cells,
    scene.grid ? transport : null,
    rotating || !!drag || !!destination,
    gpu,
    opacity,
    layers.dots ? snapshot : null,
    zoom,
  );
  $("terrain").hidden = !!frame.plate;
  if (!frame.plate) {
    c.clearRect(0, 0, W, H);
    return frame;
  }
  c.fillStyle = palette.paper;
  c.fillRect(0, 0, W, H);
  c.globalAlpha = opacity;
  c.drawImage(frame.plate, 0, 0, W, H);
  c.globalAlpha = 1;
  if (frame.mesh) c.drawImage(frame.mesh, 0, 0, W, H);
  return frame;
}
const SCATTER_LEVELS = 16;
function sampleSheet(scale, radius, color) {
  const cellPx = 2 * Math.ceil((radius + 1) * scale);
  const sheet = document.createElement("canvas");
  sheet.width = cellPx * SCATTER_LEVELS;
  sheet.height = cellPx;
  const c = sheet.getContext("2d");
  c.scale(scale, scale);
  const side = cellPx / scale;
  const half = side / 2;
  for (let b = 0; b < SCATTER_LEVELS; b++) {
    const r = radius * (0.4 + 0.6 * (b / (SCATTER_LEVELS - 1)));
    dot(c, b * side + half, half, r, color, palette.paper + "ad", 0.65);
  }
  return { sheet, cellPx, side, half };
}
// Camera motion does not change the chain. Retain the last WASM snapshot
// until the sampler advances or the view or layer selection changes.
let snapshot;
function snapshotForView() {
  const scene = decodeScene(state.ops, layers, spatial);
  scene.labels = state.labels.split("\x1f");
  const samples = state.samples;
  let max = 0;
  if (samples) {
    for (let i = 2; i < samples.length; i += 3) if (samples[i] > max) max = samples[i];
  }
  return { scene, samples, max };
}
function scatterRange(c, samples, startIdx, max, frame) {
  const { scale, small, X, Y } = view;
  const radius = small ? 1.65 : 2.4;
  const color = palette.plum + (frame ? "b0" : "c9");
  // Pre-baked 16-level quantized sprite sheet eliminates per-draw beginPath/arc/stroke
  // for all Markov, Exact, and Weighted samplers (< 0.1 px radius quantization error).
  const { sheet, cellPx, side, half } = (view[frame ? "spatialSheet" : "planarSheet"] ??= sampleSheet(
    scale,
    radius,
    color,
  ));
  const invMax = 1 / max;
  const topBucket = SCATTER_LEVELS - 1;
  if (!frame) {
    for (let i = startIdx; i < samples.length; i += 3) {
      const w = samples[i + 2];
      if (!(w > 0)) continue;
      const x = X(samples[i]),
        y = Y(samples[i + 1]);
      const b = w === max ? topBucket : Math.min(topBucket, (sqrt(w * invMax) * topBucket + 0.5) | 0);
      c.drawImage(sheet, b * cellPx, 0, cellPx, cellPx, round(x * scale) / scale - half, round(y * scale) / scale - half, side, side);
    }
  } else {
    const { project, contains } = frame;
    for (let i = startIdx; i < samples.length; i += 3) {
      const w = samples[i + 2];
      if (!(w > 0)) continue;
      const p = [samples[i], samples[i + 1]];
      if (!contains(p)) continue;
      const [x, y] = project(p);
      const b = w === max ? topBucket : Math.min(topBucket, (sqrt(w * invMax) * topBucket + 0.5) | 0);
      c.drawImage(sheet, b * cellPx, 0, cellPx, cellPx, round(x * scale) / scale - half, round(y * scale) / scale - half, side, side);
    }
  }
}
function scatter(c, samples, max, frame) {
  scatterRange(c, samples, 0, max, frame);
}
// The plane does not move, so the draws need new pixels only when they change.
// Resize the backing store only when dimensions change, and incrementally stamp
// newly appended draws whenever `drawRewriteEpoch` proves the existing prefix is
// unchanged (works for Markov, Exact, AND all Weighted samplers!).
function planarDraws(samples, max) {
  if (view.drawn !== samples) {
    const mapW = $("map").width,
      mapH = $("map").height;
    const layer = (view.draws ??= document.createElement("canvas"));
    const resized = layer.width !== mapW || layer.height !== mapH;
    if (resized) {
      layer.width = mapW;
      layer.height = mapH;
    }
    const c = layer.getContext("2d");
    c.setTransform(view.scale, 0, 0, view.scale, 0, 0);
    const prevLen = view.drawnLen || 0;
    const canAppend =
      !resized &&
      prevLen > 0 &&
      samples.length > prevLen &&
      state.count <= 4000 &&
      view.drawnRun === state.run &&
      view.drawnRewrite === state.drawRewriteEpoch &&
      view.drawnMax === max;
    if (canAppend) {
      scatterRange(c, samples, prevLen, max, null);
    } else {
      c.clearRect(0, 0, view.W, view.H);
      scatterRange(c, samples, 0, max, null);
    }
    view.drawn = samples;
    view.drawnLen = samples.length;
    view.drawnRun = state.run;
    view.drawnRewrite = state.drawRewriteEpoch;
    view.drawnMax = max;
  }
  return view.draws;
}
function render(update = true) {
  if (!state) return;
  const { base, W, H, scale, L, T, width, height, small } = view,
    c = $("map").getContext("2d");
  c.setTransform(scale, 0, 0, scale, 0, 0);
  if (update || !snapshot) snapshot = snapshotForView();
  const { scene, samples, max } = snapshot;
  const frame = spatial ? drawSurface(c, W, H, scene) : null;
  if (!spatial) c.drawImage(base, 0, 0, W, H);
  c.save();
  c.beginPath();
  if (spatial) c.rect(0, 0, W, plotHeight);
  else c.rect(L, T, width, height);
  c.clip();
  c.lineJoin = "round";
  c.lineCap = "round";

  if (!frame) cells(c, scene.commands);
  if (layers.dots && !frame?.cloud && max > 0) {
    if (frame) scatter(c, samples, max, frame);
    else c.drawImage(planarDraws(samples, max), 0, 0, W, H);
  }
  if (layers.path || layers.frame) machinery(c, scene, frame);
  c.restore();
  if (!spatial && layers.hpd && !small) massLabels(c);
  if (scene.overlays.length) {
    c.save();
    diagnostics(c, scene.overlays, scene.labels, palette.scene, W, H);
    c.restore();
  }
  if (!spatial && layers.strips) {
    strips(c);
    if (!small) {
      const x = L > 100 ? L - 97 : L;
      const entries = [["Target", palette.moss, palette.contour, 5]];
      if (state.marginals) entries.push(["Draws", palette.plum, palette.plum, 1.8]);
      c.fillStyle = palette.paper + "ed";
      c.fillRect(x - 4, T - 56, 96, 2 + 20 * entries.length);
      entries.forEach(([name, color, swatch, size], i) => {
        const y = T - 45 + 20 * i;
        label(c, name, x + 25, y, "left", "italic 15px Alegreya", color);
        line(
          c,
          [
            [x + 3, y],
            [x + 19, y],
          ],
          swatch,
          size,
        );
      });
    }
  }
  if (update) readout();
}
$("map").onpointermove = (e) => {
  if (spatial) {
    if (drag && drag.pointerId === e.pointerId && plotHeight) {
      const sensitivity = 3.2 / (Math.min(view.W, plotHeight) * zoom.scale);
      turnBy((drag.clientX - e.clientX) * sensitivity, (e.clientY - drag.clientY) * sensitivity);
      drag = e;
    }
    return;
  }
  const { L, R, T, B, width, height } = view,
    {
      bounds: [l, r, b, t],
    } = field,
    x = e.offsetX,
    y = e.offsetY;
  const cell = (u) => clamp(Math.floor(u * field.k), 0, field.n);
  const up = -field.log[cell((y - T) / height) * field.k + cell((x - L) / width)];
  const out = $("probe");
  out.hidden = x < L || x > R || y < T || y > B;
  out.textContent =
    "(" + (l + ((x - L) / width) * (r - l)).toFixed(2) + ", " + (t - ((y - T) / height) * (t - b)).toFixed(2) + ")" + ` · U ${up < 100 ? up.toFixed(1) : "> 100"}`;
  out.style.left = (x > R - 165 ? x - 165 : x + 12) + "px";
  out.style.top = y - 32 + "px";
};
$("map").onpointerleave = () => ($("probe").hidden = true);
document.querySelectorAll(".key").forEach(
  (el) =>
    (el.onclick = () => {
      const k = el.dataset.layer;
      layers[k] = !layers[k];
      el.setAttribute("aria-pressed", String(layers[k]));
      resize();
    }),
);
const familyOf = (groups, id) => groups.find((g) => g[1].includes(id))[0];
const records = (s) => (s ? s.split("\x1e").map((row) => row.split("\x1f")) : []);
const speedSteps = [0.25, 0.5, 1, 2, 4, 5, 8, 16, 24, 40];
const speed = () => speedSteps[+$("rate").value];
const tickRate = speedSteps.indexOf(Number(hash.get("speed")));
if (tickRate >= 0) $("rate").value = tickRate;
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] || 1;
let stageCode, frame;

function permalink() {
  const options = new URLSearchParams({
    posterior: target.key,
    method: method.key,
    seed,
    targetSeed,
    speed: speed(),
  });
  if (spatial) options.set("view", "3d");
  history.replaceState(null, "", "#" + options);
  text("seed", "Seed " + seed);
  text("rateOut", speed() + "×");
}
function settings() {
  params = [NaN, NaN];
  const inputs = $("inputs");
  inputs.replaceChildren();
  method.params.forEach((p, i) => {
    const label = document.createElement("label");
    label.className = "setting";
    label.title = "Changing this setting restarts the run with the same seed.";
    const caption = document.createElement("span");
    caption.textContent = p.label;
    const input = document.createElement(p.options ? "select" : "input");
    label.append(caption, input);
    params[i] = p.def;
    if (p.options) {
      for (const [v, name] of p.options) input.add(new Option(name, v));
      input.value = p.def;
    } else if (p.type === "toggle") {
      input.type = "checkbox";
      input.checked = !!p.def;
    } else {
      Object.assign(input, {
        type: "range",
        min: p.min,
        max: p.max,
        step: p.step,
        value: Number.isFinite(p.def) ? p.def : p.min,
      });
      const out = document.createElement("output");
      out.value = Number.isFinite(p.def) ? p.def : "Auto";
      label.append(out);
      input.oninput = () => {
        out.value = input.value;
        if (!p.live) return;
        params[i] = Number(input.value);
        scrub();
      };
    }
    if (p.live) {
      input.onpointerdown = ({ pointerId }) => (sliding ??= pointerId);
      input.onkeydown = ({ key }) => {
        if (SLIDER_KEYS.test(key)) sliding ??= key;
      };
    }
    if (p.live) label.title = "Drag to refit at once from the same pilot.";
    else input.onchange = () => {
      params[i] = p.type === "toggle" ? Number(input.checked) : Number(input.value);
      restart();
    };
    inputs.append(label);
  });
}
function choose() {
  if (target !== targets[tid]) {
    destination = null;
    Object.assign(zoom, { scale: 1, x: 0, y: 0 });
  }
  target = targets[tid];
  method = methods[mid];
  field = grid(tid);
  text("targetName", target.name);
  text("methodName", mName(method));
  text("targetMeta", familyOf(tax, tid) + " · " + target.xl + " × " + target.yl);
  text("methodMeta", method.name.includes(" · ") ? method.name.split(" · ")[1] : familyOf(families, mid));
  $("reroll").hidden = target.key !== "fuzzed";
  text("targetHeading", target.name);
  text("blurb", target.blurb);
  text("equation", POSTERIORS[target.key][1]);
  text("methodHeading", method.name);
  text("summary", method.summary);
  $("formula").innerHTML = method.formula;
  thumb($("thumbnail"), tid);
  glyph();
  settings();
  restart();
}
const worker = new Worker(new URL("./sampler.worker.js", import.meta.url), { type: "module" });
let run = 0,
  revision = 0,
  stateDirty = false,
  held;
// The share of the latest step that the marble has covered. See `roll`.
let rollStart = 0,
  rollTime = 0,
  rolling = false;
function progress() {
  const t = (performance.now() - rollStart) / rollTime;
  return t >= 0 && t < 1 && !reducedMotion.matches ? t : 1;
}
function workerFailed() {
  playing = false;
  text("status", "Worker failed");
  text("event", "The sampler stopped. Reload the page to try again.");
}
worker.onerror = workerFailed;
worker.onmessage = ({ data }) => {
  if (data.error) {
    workerFailed();
    return;
  }
  if (data.run !== run) return;
  // The slider has moved on. Drop this fit and start the next, but while the drag
  // lasts still show one now and then, or the picture would freeze until release.
  if (refitting === run && refitAgain && !(sliding !== null && performance.now() - refitShown >= 120)) {
    refitting = 0;
    scrub();
    return;
  }
  if (data.grid) transport = data.grid;
  // The worker sends the draws only when draw_epoch changes.
  if (data.samples) held = { samples: data.samples, marginals: data.marginals };
  // A snapshot from before the last control is stale. Free the worker to send the next.
  if (data.revision !== revision) {
    worker.postMessage({ type: "ack", run, serial: data.serial });
    return;
  }
  if (state && data.step !== state.step) {
    // Going back shows a place, not a move.
    rollTime = data.step > state.step ? (data.running ? data.beat : 180) : 0;
    rollStart = performance.now();
  }
  const prevNarration = state?.narration,
    prevChart = state?.chart,
    prevMetrics = state?.metrics;
  state = {
    ...data,
    ...held,
    narration: data.narration ?? prevNarration,
    chart: data.chart ?? prevChart,
    metrics: data.metrics ?? prevMetrics,
  };
  snapshot = null;
  stateDirty = true;
  if (refitting === run) {
    refitting = 0;
    refitShown = performance.now();
    if (refitAgain) scrub();
  }
  if (playing && !data.running && !menu && !document.hidden) {
    setPlayback(false);
  }
  schedule();
};
function syncPlayback(type = "control", index) {
  worker.postMessage({
    type,
    run,
    revision: ++revision,
    index,
    rate: speed(),
    running: playing && !menu && !document.hidden,
    pauseStage: $("pauseStage").checked,
  });
  schedule();
}
function start(stage) {
  worker.postMessage({
    type: "start",
    run,
    args: [target.key, targetSeed, method.key, seed, ...params],
    bins: field.k,
    stage,
  });
}
function restart() {
  run++;
  revision = 0;
  state = null;
  held = null;
  snapshot = null;
  stateDirty = false;
  rollTime = 0;
  requestedSurface = false;
  transport = null;
  stageCode = null;
  $("pipeline").replaceChildren();
  text("draws", "0");
  text("evals", "0");
  text("event", "Preparing sampler…");
  start();
  permalink();
  resize();
  play(playing);
}
// Dragging a live setting refits from the same pilot and keeps the old picture
// until the new one is ready. One refit is in flight at a time.
let refitting = 0,
  refitShown = 0,
  refitAgain = false,
  sliding = null;
// What holds the slider: a pointer id (a number) or a key name (a string). The first to
// take it keeps it, and only its own release lets go.
const SLIDER_KEYS = /^(Arrow(Left|Right|Up|Down)|Page(Up|Down)|Home|End)$/;
const letGo = (by) => {
  if (sliding === by) sliding = null;
};
// The pointer can leave the slider before it is released, so listen on the window. Without
// capture, `blur` is that of the window only, not of what had the focus before the drag.
for (const end of ["pointerup", "pointercancel"]) addEventListener(end, ({ pointerId }) => letGo(pointerId));
addEventListener("keyup", ({ key }) => letGo(key));
addEventListener("blur", () => (sliding = null));
function scrub() {
  if (refitting === run && refitting) {
    refitAgain = true;
    return;
  }
  const rows = state?.stages ? records(state.stages) : [];
  if (!rows.length) return restart();
  refitAgain = false;
  refitting = run;
  rollTime = 0;
  if (view) view.drawnLen = 0;
  worker.postMessage({
    type: "refit",
    run,
    revision: ++revision,
    params: [...params],
    stage: rows.length - 1,
    rate: speed(),
    running: playing && !menu && !document.hidden,
    pauseStage: $("pauseStage").checked,
  });
  schedule();
}
function checkpoint(i) {
  if (view) view.drawnLen = 0;
  setPlayback(false);
  syncPlayback("checkpoint", i);
}
function stages() {
  const code = state.stages;
  if (code === stageCode) return;
  stageCode = code;
  const rows = code ? records(code) : [[method.short, "1"]];
  const ol = $("pipeline");
  while (ol.children.length > rows.length) ol.lastChild.remove();
  rows.forEach(([name, state], i) => {
    let li = ol.children[i];
    if (!li) {
      li = document.createElement("li");
      const b = document.createElement("button");
      b.innerHTML = "<b></b><span></span>" + icon("down", 15);
      b.onclick = () => checkpoint(i);
      li.append(b);
      ol.append(li);
    }
    li.className = ["", "current", "done", "skipped"][state];
    const b = li.firstChild;
    b.setAttribute("aria-current", state === "1" ? "step" : "false");
    b.disabled = state === "3";
    b.title = b.disabled ? "Skipped on this route" : "Pause at " + name;
    b.querySelector("b").textContent = i + 1;
    b.querySelector("span").textContent = name;
  });
}
const narrate = narrator($("move"));
// Words cannot keep up with a fast run. Where the rail has room for one panel,
// it shows the numbers then and the move otherwise, until the reader picks one.
let chosenView;
function showView(name) {
  const rail = $("move").closest("aside");
  if (rail.dataset.view === name) return;
  rail.dataset.view = name;
  for (const el of rail.querySelectorAll(".views button"))
    el.setAttribute("aria-pressed", String(el.dataset.view === name));
}
function explain() {
  const live = playing && speed() > 1;
  showView(chosenView ?? (live ? "readout" : "move"));
  if (state?.narration) narrate(state, live, palette);
}
let readAt = 0;
function readout() {
  // The marble needs every frame. Nobody reads numbers that fast.
  const now = performance.now();
  if (playing && now - readAt < 30 && state.stages === stageCode) return;
  readAt = now;
  stages();
  const phase = state.phase;
  text("event", phase);
  $("event").title = phase;
  explain();
  text("draws", num(state.count));
  text("evals", num(state.evals));
  const dl = $("metrics"),
    metrics = records(state.metrics)
      .filter(([k]) => k !== "Draws" && k !== "Oracle evaluations")
      .map(([k, v]) => [k === "Mean accept stat" ? "Mean acceptance" : k, v]);
  if (!metrics.some(([k]) => k === "Geometry"))
    metrics.push(["Geometry", method.geometry]);
  metrics.push(["Code", kernel(method)]);
  while (dl.children.length > metrics.length) dl.lastChild.remove();
  metrics.forEach(([k, v], i) => {
    let row = dl.children[i];
    if (!row) {
      row = document.createElement("div");
      row.className = "line";
      row.innerHTML = "<dt></dt><dd></dd>";
      dl.append(row);
    }
    row.firstChild.textContent = k;
    row.lastChild.textContent = v;
    row.lastChild.id = k === "Geometry" ? "geometry" : "";
  });
  if (state.skipped) text("event", "This route skips that stage.");
}
function setPlayback(on) {
  playing = on;
  $("play").innerHTML = playing ? icon("pause") + "Pause" : icon("play") + "Play";
  $("status").classList.toggle("on", playing);
  text("status", playing ? "Running" : state?.halted ? "Stopped" : "Paused");
  explain();
}
function play(on) {
  setPlayback(on);
  syncPlayback();
}
function tick(now) {
  frame = null;
  followInput(now);
  const orbit = spatial && rotating && !menu;
  if (orbit) {
    yaw += Math.min(100, Math.max(0, now - lastTurn)) * 0.00012;
    lastTurn = now;
  }
  // Ask before painting. A frame that starts in motion always gets a successor,
  // so the last one puts the marble on its mark.
  const underway = progress() < 1;
  if (stateDirty || orbit || cameraDirty || rolling) render(stateDirty);
  rolling = underway && !!snapshot?.scene.commands.some(({ op }) => op === 12);
  if (stateDirty) worker.postMessage({ type: "ack", run, serial: state.serial });
  stateDirty = false;
  cameraDirty = !!destination;
  schedule();
}
$("play").onclick = () => {
  if (state?.halted) restart();
  play(!playing);
};
for (const [id, type] of [
  ["back", "back"],
  ["step", "step"],
  ["next", "phase"],
])
  $(id).onclick = () => {
    setPlayback(false);
    syncPlayback(type);
  };
$("pauseStage").onchange = () => syncPlayback();
document.addEventListener("visibilitychange", () => syncPlayback());
$("reset").onclick = () => {
  seed = newSeed();
  restart();
};
$("rate").oninput = () => {
  permalink();
  explain();
  syncPlayback();
};
$("reroll").onclick = () => {
  targetSeed = newSeed();
  cache.delete("fuzzed:true");
  cache.delete("fuzzed:false");
  previews.delete(tid);
  targets[tid] = describe("fuzzed");
  choose();
};
for (const button of document.querySelectorAll(".views button"))
  button.onclick = () => {
    chosenView = button.dataset.view;
    showView(chosenView);
  };
for (const button of document.querySelectorAll("[data-step]"))
  button.onclick = () => {
    closeMenu();
    const delta = Number(button.dataset.step);
    if (button.closest(".target-card")) tid = (tid + delta + targets.length) % targets.length;
    else mid = (mid + delta + methods.length) % methods.length;
    choose();
  };
// theme.js fires this for the control, another tab and the system setting.
document.addEventListener("themechange", () => {
  palette = readPalette();
  previews.clear();
  rasterCache.clear();
  thumb($("thumbnail"), tid);
  glyph();
  resize();
  explain();
  if (menu) list();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeMenu();
    if ($("guide").open) {
      $("guide").open = false;
      $("guide").querySelector("summary").focus({ preventScroll: true });
    }
    return;
  }
  if (
    menu ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    e.target.closest("input,select,textarea") ||
    (e.key === " " && e.target.closest("button,summary"))
  )
    return;
  const control = { " ": "play", b: "back", s: "step", n: "next", d: "next", r: "reset" }[e.key.toLowerCase()];
  if (control) {
    e.preventDefault();
    $(control).click();
  }
});
choose();
new ResizeObserver(resize).observe($("map"));
document.fonts.ready.then(resize);
if (hash.get("view") === "3d") perspective(true);
play(true);
