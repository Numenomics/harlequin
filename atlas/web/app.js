import { terrainGL } from "./terrain-gl.js";
import { decodeScene, trace, ellipse, SLICE, LINK } from "./geometry.js";
import init, { target_keys, target_info, density_grid, surface_grid } from "./pkg/atlas_core.js";
import { surface } from "./surface.js";
import { empiricalDensity, exactDensity, stripScale } from "./marginals.js";
import { METHODS as methods } from "./methods.js";
import { readPalette } from "./palette.js";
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
const index = (items, key, fallback) => {
  const id = items.findIndex((v) => v.key === key);
  return id < 0 ? fallback : id;
};
let tid = index(targets, hash.get("posterior") || hash.get("target"), 1),
  mid = index(methods, hash.get("method"), 0);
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
for (let id of ["step", "next", "reset", "close", "lens"]) $(id).insertAdjacentHTML("afterbegin", icon(id));
for (let id of ["posterior", "algorithm"])
  $(id).querySelector("small").insertAdjacentHTML("beforeend", icon("down"));
for (const el of document.querySelectorAll("[data-step]")) el.innerHTML = icon("down");
const tax = [
  ["Curvature & funnels", [0, 1, 11, 26]],
  ["Multimodal & disconnected", [3, 4, 5, 20, 21, 13, 14, 15, 16]],
  ["Tails, ridges & multiscale", [7, 6, 8, 9, 12, 17]],
  ["Empirical & applied", [2, 10, 18, 22, 19, 23, 24, 25]],
];
const families = [
  ["Numenomics lineage", [0, 1, 2, 3, 4, 5]],
  ["Paper mechanisms", [9, 13, 10, 11, 14, 15, 21, 22, 16, 12]],
  ["Classical MCMC baselines", [6, 7, 8]],
  ["Harlequin exploratory ideas", [17, 18, 19, 24, 20, 25, 26, 23]],
];
const meta = [
  "x₂ ≈ 0.45(x₁² − 1)",
  "σ(x | y) = exp(y/2)",
  "θ₁ / 10, log τ",
  "Two arcs · σ = 0.2",
  "K = 4 · unequal weights",
  "K = 8 · r = 3",
  "σ = 0.07, 1.6",
  "ν = 1.8 · ρ = 0.72",
  "r ≈ 2.5",
  "κ = 576",
  "β₁, β₂ · n = 16",
  "x₂ ≈ 1.4 sin(1.5x₁)",
  "logit u, logit v · 7 : 3",
  "cos 2π(3u + v)",
  "Two cosine gratings",
  "K = 7 · central mass 0.30",
  "K = 3 · aspect 7 : 1",
  "Three folds",
  "log ρ, log λ",
  "BOD · log θ₁, log θ₂",
  "Mixture · μ₁, μ₂",
  "f, A · n = 5",
  "log p, log ℓ",
  "log M, log gap",
  "Crossed effects · β, log σ",
  "Two-moons BNN · w₁, w₂",
  "Invertible flow · K = 2",
];
// A defining relation for each model, in the engine's target order.
const equations = [
  "x₁ ∼ N(0, 1.6²),  x₂ | x₁ ∼ N(0.45(x₁² − 1), 0.35²)",
  "y ∼ N(0, 1.35²),  x | y ∼ N(0, exp y)",
  "θᵢ | μ, τ ∼ N(μ, τ²),  yᵢ | θᵢ ∼ N(θᵢ, σᵢ²)",
  "π(x) ∝ exp(−‖x‖²/72) ∑ᵢ exp(−dᵢ(x)²/0.08)",
  "π(x) = ∑ᵢ wᵢ N(x | μᵢ, σᵢ² I),  ∑ᵢ wᵢ = 1",
  "μₖ = 3(cos(kπ/4), sin(kπ/4)),  k = 0, …, 7",
  "π(x) = ½ N(x | 0, 1.6² I) + ½ N(x | (1, −0.8), 0.07² I)",
  "π(x) ∝ (1 + xᵀΣ⁻¹x / 1.8)^(−1.9),  ρ = 0.72",
  "log π(x) = −½((‖x‖ − 2.5) / 0.30)² + C",
  "σ₁ = 2.4,  σ₂ = 0.1,  κ = (σ₁/σ₂)² = 576",
  "logit P(yᵢ = 1) = β₁aᵢ + β₂bᵢ",
  "x₂ | x₁ ∼ N(1.4 sin(1.5x₁), 0.32²)",
  "v ≈ 0.5 ± 0.28 sin(2π(u + 0.08))",
  "log π(u,v) = 3 cos(2π(3u + v)) − ½((v − u² − 0.1)/0.09)² + C",
  "log π = −‖x‖²/(2 × 1.4²) + 1.45 cos a₁ + 1.35 cos a₂ + C",
  "π(x) = ∑ᵢ wᵢ N(x | μᵢ, σᵢ²),  w₀ = 0.30",
  "π = 0.36 π₁ + 0.34 π₂ + 0.30 π₃",
  "y ≈ 1.30 | |x| − 1.25 | − 0.85",
  "Kᵢⱼ = exp(−(tᵢ − tⱼ)²/(2ρ²)) + λ δᵢⱼ",
  "E[y(t)] = θ₁(1 − exp(−θ₂ t))",
  "p(y) = ½ N(y | μ₁, σ²) + ½ N(y | μ₂, σ²)",
  "E[y(t)] = A sin(2πft)",
  "K(t,s) = exp(−2 sin²(π(t − s)/p) / ℓ²)",
  "log M ∼ N(0, 0.25²),  log gap ∼ N(log 0.5, 0.25²)",
  "P(y ≤ k) = Φ(κₖ − βx − uₛ − vᵢ)",
  "h = tanh(w₁x₁ + w₂x₂ + b)",
  "π(x) = p(z) / |det J(z)|,  x = f(z)",
];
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
function grid(id, small = false) {
  const target = targets[id],
    key = target.key + ":" + small;
  if (cache.has(key)) return cache.get(key);
  const n = small ? (id === 18 ? 23 : 48) : [18, 24].includes(id) ? 92 : id === 25 ? 135 : 236,
    k = n + 1;
  const bounds = target.bounds,
    raw = density_grid(target.key, targetSeed, k, k),
    d = new Float64Array(raw.length);
  // WASM enumerates grid cells from the bottom. Canvas starts at the top.
  for (let i = 0; i < k; i++) d.set(raw.subarray(i * k, (i + 1) * k), (n - i) * k);
  let max = -Infinity;
  for (let v of d) if (v > max) max = v;
  const mx = new Float64Array(k),
    my = new Float64Array(k);
  let total = 0;
  for (let a = 0; a < d.length; a++) {
    let v = (d[a] = exp(d[a] - max) || 0);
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
  const g = { n, k, d, mx, my, levels, total, bounds };
  cache.set(key, g);
  return g;
}
// Stitch interpolated contour crossings by grid-edge number. A zero border closes clipped regions.
function contour(g, level) {
  const { d, n, k } = g,
    P = new Path2D(),
    stride = k + 2,
    edges = new Map(),
    pos = new Map();
  const at = (i, j) => (i < 0 || j < 0 || i > n || j > n ? 0 : d[i + j * k]);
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
      function cross(id, x, y) {
        ids.push(id);
        pos.set(id, [clamp((x + 0.5) / k, 0, 1), clamp((y + 0.5) / k, 0, 1)]);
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
    P.moveTo(...pos.get(id));
    while (edges.has(id)) {
      const links = edges.get(id);
      edges.delete(id);
      id = edges.has(links[0]) ? links[0] : links[1];
      if (!pos.has(id)) break;
      P.lineTo(...pos.get(id));
    }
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
    sota: "grid",
    cascade_v04: "map",
    cascade: "ladder",
    cascade_v02: "fork",
    mams: "orbit",
    nuts: "tree",
    hmc: "flight",
    rwm: "walk",
    jet_is: "jet",
    levy_curl: "curl",
    crown_os: "box",
    psis_is: "tail",
    krylov_magnus: "orbit",
    reparam_hmc: "map",
    inla: "nested",
    mbar: "ladder",
    bps: "bounce",
    teleport: "swap",
    nested: "nested",
    laguerre_sdot: "cells",
    coalescence: "couple",
    speculative: "draft",
    fermi_sea: "points",
    sheaf_atlas: "bridge",
    sticky_zigzag: "zig",
    enzyme_catalysis: "swap",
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
  } else if (type === "grid" || type === "map") {
    const project = (x, y) =>
      key === "cascade_v04"
        ? [85 + 62 * x + 14 * sin(5 * y), 15 + y * 88]
        : type === "grid"
          ? [85 + x * 65 * exp(-1.6 * y), 11 + 98 * y]
          : [85 + x * 69, 81 - 45 * x * x + (y - 0.5) * 53];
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
  } else if (type === "tree" || type === "fork") {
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
    path(
      type === "tree"
        ? [
            [85, 101],
            [121, 75],
            [139, 49],
            [148, 23],
            [142, 12],
            [127, 15],
          ]
        : [
            [85, 101],
            [49, 75],
            [67, 49],
            [58, 23],
          ],
    );
  } else if (["bridge", "swap", "ladder"].includes(type)) {
    for (let i = 1; i <= 2; i++) {
      oval(41, 77, i * 18, i * 12, -0.55);
      oval(129, 43, i * 17, i * 12, key === "enzyme_catalysis" ? 1.05 : -0.55);
    }
    if (key === "cascade")
      stroke(
        [
          [20, 27],
          [56, 20],
          [94, 12],
        ],
        palette.plum,
        2.7,
        [5, 6],
      );
    if (type === "ladder") for (let i = 1; i < 4; i++) oval(42 + 22 * i, 77 - 8 * i, 24, 14, -0.55, palette.copper);
    if (type === "swap")
      stroke(
        [
          [72, 10],
          [101, 109],
        ],
        palette.copper,
        2,
        [5, 6],
      );
    stroke(
      curve((t) => [41 + 88 * t, 77 - 34 * t - (type === "swap" ? 0 : 38 * sin(t * pi))]),
      palette.clay,
      3.6,
      [7, 5],
    );
    dot(c, 41, 77, 5, palette.plum);
    dot(c, 129, 43, 6, palette.clay);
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
  } else if (type === "couple" || type === "draft") {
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
    if (type === "draft")
      stroke(
        [
          [60, 85],
          [99, 96],
          [146, 76],
        ],
        palette.copper,
        3,
        [5, 5],
      );
  } else if (type === "tail") {
    stroke(
      curve((t) => [12 + 146 * t, 104 - 86 * exp(-((t - 0.35) ** 2) / 0.049)]),
      palette.moss,
    );
    for (let i = 1; i < 12; i++)
      stroke(
        [
          [13 + i * 12, 105],
          [13 + i * 12, 100 - 65 * exp(-((i - 4) ** 2) / 8) - i * 1.3],
        ],
        i > 7 ? palette.clay : palette.plum,
        5,
      );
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
    } else if (key === "krylov_magnus") {
      path(seq(12, (i) => [85 + 61 * cos(i * 0.49), 60 + 32 * sin(i * 0.49)]));
      stroke(
        [
          [85, 60],
          [146, 60],
        ],
        palette.copper,
      );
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
          : id < 4
            ? item.name.split(" · ")[1]
            : item.name === item.short
              ? captions[id]
              : item.name) +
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
    scale = Math.max(2, window.devicePixelRatio || 1);
  if (!W || !H) return;
  canvas.width = round(W * scale);
  canvas.height = round(H * scale);
  const small = W < 490,
    margin = small ? 36 : 55,
    strip = layers.strips ? (small ? 36 : 64) : 10;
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
function stripPoints(axis, density, scale) {
  const { L, R, T, width, height, strip } = view;
  const point = (t, d) => {
    const size = (strip - 6) * (d / scale);
    return axis ? [R + 5 + size, T + height * t] : [L + width * t, T - 5 - size];
  };
  const n = density.length;
  return [point(0, density[0]), ...seq(n, (i) => point((i + 0.5) / n, density[i])), point(1, density[n - 1])];
}

function strips(c) {
  const { L, R, T, B } = view,
    n = field.k,
    h = state.marginals,
    count = state.ess;
  for (const a of [0, 1]) {
    const exact = view.exact[a],
      emp = h ? empiricalDensity(a ? h.slice(n).reverse() : h.subarray(0, n), count) : undefined,
      scale = stripScale(exact, emp),
      p = stripPoints(a, exact, scale);
    c.beginPath();
    c.moveTo(...(a ? [R + 5, T] : [L, T - 5]));
    for (const q of p) c.lineTo(...q);
    c.lineTo(...(a ? [R + 5, B] : [R, T - 5]));
    c.closePath();
    c.fillStyle = palette.hpd[0.8];
    c.fill();
    line(c, p, palette.moss, 1.25);
    if (emp) line(c, stripPoints(a, emp, scale), palette.plum, 1.7);
  }
}
// CROWN-OS cells sit under the draws, light enough that dense cells stay quiet.
const isCell = ({ op, flags }) => op === 5 && flags & 4;
function cells(c, commands) {
  c.fillStyle = palette.copper;
  for (const { alpha, v } of commands.filter(isCell)) {
    const [a, b] = view.xy(v),
      [u, z] = view.xy([v[2], v[3]]);
    c.globalAlpha = 0.45 * alpha;
    c.fillRect(a, b, u - a, z - b);
  }
  c.globalAlpha = 1;
}
function machinery(c, scene, frame) {
  const { W } = view;
  const labels = scene.labels;
  const colors = palette.scene;
  const xy = frame ? frame.project : view.xy;
  const pairs = (v) => seq(Math.floor(v.length / 2), (i) => [v[i * 2], v[i * 2 + 1]]);
  const path = (p, flags) => (frame ? trace(frame, p, flags) : p.map(view.xy));
  for (const command of scene.commands) {
    if (isCell(command)) continue;
    const { op, k, alpha, size, flags, v } = command;
    const col = colors[k],
      dash = flags & 1 ? [5, 4] : [];
    // Fitted geometry is soft ink. Its labels keep full strength.
    c.globalAlpha = alpha * (k >= 6 && op !== 10 ? 0.6 : 1);
    const history = frame && flags & LINK && (op === 7 || (op === 1 && v.length > 4));
    if (history) c.globalAlpha *= 0.38;
    if (op === 1 || op === 6) {
      const world = pairs(v);
      if (flags & 2) world.push(world[0]);
      const points = path(world, flags);
      if (frame && flags & SLICE) {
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
        // The halo separates a path from the draws. In 2D only the active move needs it.
        if ((frame ? k < 6 : k < 2) && !history) line(c, points, palette.paper + "cc", size + 2, dash);
        line(c, points, col, size, dash);
      }
      if (op === 6 && points.length > 1 && points.at(-1) && points.at(-2)) {
        const [u, z] = points.at(-1);
        let i = points.length - 2;
        while (i > 0 && points[i - 1] && Math.hypot(u - points[i][0], z - points[i][1]) < 4) i--;
        const angle = Math.atan2(z - points[i][1], u - points[i][0]);
        for (const s of [-1, 1])
          line(
            c,
            [
              [u, z],
              [u - 7 * cos(angle + s * 0.5), z - 7 * sin(angle + s * 0.5)],
            ],
            col,
            size,
          );
      }
    }
    if (op === 2) for (const p of pairs(v)) if (!frame || frame.contains(p)) dot(c, ...xy(p), size, col);
    if (op === 3) {
      let max = 0;
      for (let i = 2; i < v.length; i += 3) max = Math.max(max, v[i]);
      for (let i = 0; i < v.length; i += 3) {
        const weight = sqrt(Math.max(0, v[i + 2]) / (max || 1));
        c.globalAlpha = alpha * weight;
        dot(c, ...xy([v[i], v[i + 1]]), size * weight, col);
      }
    }
    if (op === 4) {
      const points = frame
        ? ellipse(frame, v)
        : seq(61, (i) =>
            xy([v[0] + v[2] * cos((i * pi) / 30), v[1] + v[3] * cos((i * pi) / 30) + v[4] * sin((i * pi) / 30)]),
          );
      if (frame) {
        line(c, points, palette.paper + "a0", 3, dash);
        // A short set of ties makes the difference from a density contour visible.
        for (const i of [0, 24, 48, 72]) {
          const a = (i * pi) / 48;
          const p = [v[0] + v[2] * cos(a), v[1] + v[3] * cos(a) + v[4] * sin(a)];
          line(c, [points[i], xy(p)], col + "80", 0.9, [2, 3]);
        }
      }
      line(c, points, col, 1.6, dash);
    }
    if (op === 5) {
      const [x, y, r, t] = v;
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
        const [a, b] = xy([x, y]),
          [u, z] = xy([r, t]);
        c.strokeStyle = col;
        c.setLineDash(dash);
        c.strokeRect(a, b, u - a, z - b);
        c.setLineDash([]);
      }
    }
    if (op === 7) {
      for (let i = 0; i < v.length; i += 4)
        line(
          c,
          path(
            [
              [v[i], v[i + 1]],
              [v[i + 2], v[i + 3]],
            ],
            flags,
          ),
          col,
          size,
        );
    }
    if ((op === 8 || op === 9) && (!frame || frame.contains(v)))
      dot(c, ...xy(v), size, op === 9 ? col : "transparent", op === 9 ? palette.paper : col, 1.75);
    if (op === 10) {
      const [x, y] = xy(v);
      const text = labels[v[2]];
      if (frame) {
        if (!frame.contains(v)) continue;
        c.font = "italic 14px Alegreya";
        const width = c.measureText(text).width;
        const left = Math.max(4, Math.min(x + 7, W - width - 6));
        const top = Math.max(12, y - 10);
        c.fillStyle = palette.paper + "c9";
        c.fillRect(left - 2, top - 8, width + 4, 16);
        label(c, text, left, top, "left", "italic 14px Alegreya", col);
      } else label(c, text, x + 7, y - 10, "left", "italic 14px Alegreya", col);
    }
  }
  c.globalAlpha = 1;
}

// The ladder, evidence traces and marginal ticks were authored in the
// unexpanded 2D viewport. Keep that coordinate system independent of the camera.
function diagnostics(c, ops, labels, colors, W, H) {
  const [l, r, b, t] = field.bounds;
  const screen = ([x, y]) => [12 + ((W - 24) * (x - l)) / (r - l), H - 8 - ((H - 16) * (y - b)) / (t - b)];
  if (ops.some((o) => o.op === 1)) {
    const evidence = ops.some((o) => o.op === 1 && o.v[1] > b + 0.12 * (t - b));
    label(
      c,
      evidence
        ? "Temperature β · log Z above · ESS and acceptance below"
        : "Temperature β · conditional ESS and acceptance",
      12,
      H * 0.765,
      "left",
      "italic 13px Alegreya",
      palette.dim,
    );
    label(c, "0", 12, H - 12, "left", "12px Alegreya", palette.dim);
    label(c, "1", W - 12, H - 12, "right", "12px Alegreya", palette.dim);
  }
  let row = 0;
  for (const { op, k, v, alpha, size } of ops) {
    const col = colors[k];
    c.globalAlpha = alpha;
    if (op === 10) {
      const text = labels[v[2]];
      const caption = (v[1] - b) / (t - b) > 0.5;
      const [x, y] = caption ? [12, 15 + row++ * 18] : screen(v);
      c.font = "italic 14px Alegreya";
      const width = Math.min(W - 24, c.measureText(text).width);
      const left = Math.max(12, Math.min(x, W - 12 - width));
      c.fillStyle = palette.paper + "eb";
      c.fillRect(left - 3, y - 9, width + 6, 18);
      c.fillStyle = col;
      c.textBaseline = "middle";
      c.textAlign = "left";
      c.fillText(text, left, y, W - 24);
    } else {
      const pts = seq(v.length / 2, (i) => screen([v[2 * i], v[2 * i + 1]]));
      if (op === 1) line(c, pts, col, size);
      if (op === 2) for (const p of pts) dot(c, ...p, size, col);
      if (op === 7) for (let i = 0; i < pts.length; i += 2) line(c, pts.slice(i, i + 2), col, size);
    }
  }
  c.globalAlpha = 1;
}
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let spatial = false,
  yaw = 0.55,
  tilt = 0.54,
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
  // Offsets are fractions of the viewport, measured from its centre.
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
  tilt = 0.54;
  Object.assign(zoom, { scale: 1, x: 0, y: 0 });
  text("resetCamera", "100%");
  cameraDirty = true;
  schedule();
}

// Coalesce pointer events, auto-rotation and sampler steps into one paint.
function schedule() {
  if (frame == null && (stateDirty || cameraDirty || (spatial && rotating && !menu)))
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
  $("camera").hidden = !on;
  $("probe").hidden = true;
  $("map").classList.toggle("spatial", on);
  $("map").tabIndex = on ? 0 : -1;
  for (const el of document.querySelectorAll('[data-layer="hpd"], [data-layer="strips"]')) el.hidden = on;
  rotation();
  cameraDirty = false;
  render(false);
}
$("plane").onclick = () => perspective(false);
$("relief").onclick = () => perspective(true);
$("orbit").onclick = () => {
  destination = null;
  rotating = !rotating;
  rotation();
};
$("opacity").oninput = $("logHeight").onchange = () => render(false);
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
let activeSurface, activeLog, camera, transport, requestedSurface, gpu;
function drawSurface(c, W, H, scene) {
  const log = $("logHeight").checked;
  const n = Math.min(301, field.k + 32);
  field.rawSurface ??= surface_grid(target.key, targetSeed, n);
  if (activeSurface !== field || activeLog !== log) {
    camera = surface(field.rawSurface, n, target.eq === "1", log);
    activeSurface = field;
    activeLog = log;
  }
  const bottom = scene.overlays.some((o) => o.op === 1) ? Math.ceil(H * 0.27) : 0;
  if (scene.grid && !requestedSurface) {
    requestedSurface = true;
    worker.postMessage({ type: "surface", run, n, bounds: field.rawSurface.slice(n * n) });
  }
  const opacity = Number($("opacity").value) / 100;
  plotHeight = H - bottom;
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
  c.drawImage(frame.plate, 0, 0, W, H - bottom);
  c.globalAlpha = 1;
  if (frame.mesh) c.drawImage(frame.mesh, 0, 0, W, H - bottom);
  return frame;
}
function sampleDisc(scale, radius, color) {
  const disc = document.createElement("canvas");
  disc.width = disc.height = 2 * Math.ceil((radius + 1) * scale);
  const c = disc.getContext("2d");
  c.scale(scale, scale);
  const center = disc.width / (2 * scale);
  dot(c, center, center, radius, color, palette.paper + "ad", 0.65);
  return disc;
}
// Camera motion does not change the chain. Retain the last WASM snapshot
// until the sampler advances or the view or layer selection changes.
let snapshot;
function snapshotForView() {
  const scene = decodeScene(state.ops, layers, spatial);
  scene.labels = state.labels.split("\x1f");
  const samples = state.samples;
  let max = 0;
  for (let i = 2; i < samples.length; i += 3) max = Math.max(max, samples[i]);
  return { scene, samples, max };
}
function render(update = true) {
  if (!state) return;
  const { base, W, H, scale, L, T, width, height, small } = view,
    c = $("map").getContext("2d");
  c.setTransform(scale, 0, 0, scale, 0, 0);
  if (update || !snapshot) snapshot = snapshotForView();
  const { scene, samples, max } = snapshot;
  const frame = spatial ? drawSurface(c, W, H, scene) : null;
  const xy = frame ? frame.project : view.xy;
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
    const radius = small ? 1.65 : 2.4;
    const color = palette.plum + (spatial ? "b0" : "c9");
    // Uniform draws share a prepainted disc. Keep individual alpha blending
    // at overlaps, and exact radii for importance-weighted samples.
    const key = spatial ? "spatialDot" : "planarDot";
    const disc = (view[key] ??= sampleDisc(scale, radius, color));
    const side = disc.width / scale;
    for (let i = 0; i < samples.length; i += 3) {
      const w = samples[i + 2];
      if (w <= 0) continue;
      const p = [samples[i], samples[i + 1]];
      if (frame && !frame.contains(p)) continue;
      const [x, y] = xy(p);
      if (w === max)
        c.drawImage(disc, round(x * scale) / scale - side / 2, round(y * scale) / scale - side / 2, side, side);
      else dot(c, x, y, radius * (0.4 + 0.6 * sqrt(w / max)), color, palette.paper + "ad", 0.65);
    }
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
  const out = $("probe");
  out.hidden = x < L || x > R || y < T || y > B;
  out.textContent =
    "(" + (l + ((x - L) / width) * (r - l)).toFixed(2) + ", " + (t - ((y - T) / height) * (t - b)).toFixed(2) + ")";
  out.style.left = (x > R - 115 ? x - 115 : x + 12) + "px";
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
      };
    }
    input.onchange = () => {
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
  text("source", kernel(method));
  $("reroll").hidden = target.key !== "fuzzed";
  text("targetHeading", target.name);
  text("blurb", target.blurb);
  text("equation", equations[tid]);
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
  stateDirty = false;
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
  if (data.grid) transport = data.grid;
  state = data;
  snapshot = null;
  stateDirty = true;
  if (data.revision === revision && playing && !data.running && !menu && !document.hidden) {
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
function restart() {
  run++;
  revision = 0;
  state = null;
  snapshot = null;
  stateDirty = false;
  requestedSurface = false;
  transport = null;
  stageCode = null;
  $("pipeline").replaceChildren();
  text("draws", "0");
  text("evals", "0");
  text("event", "Preparing sampler…");
  worker.postMessage({
    type: "start",
    run,
    args: [target.key, targetSeed, method.key, seed, ...params],
    bins: field.k,
  });
  permalink();
  resize();
  play(playing);
}
function checkpoint(i) {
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
const stageHints = new Map([
  ["Scout & symmetry", "Phase-0 scouts map modes, prune traps, and fold exact coordinate symmetries."],
  ["Warmup & basin evidence", "Explorers weigh basins with e-values while warmup adapts funnels and Fisher metrics."],
  ["Freeze plan", "The routed kernel and target-space geometry are locked before production."],
  ["Production chains", "Two chains take turns. Dashed arcs mark symmetry spreads or delegated jumps."],
  ["Pilot & basin discovery", "Each path follows a climb toward a mode."],
  ["CGTT frame check", "The axes show local curvature at each candidate mode."],
  ["Freeze geometry", "The two dots mark the chain starts."],
  ["Live chain stepping", "The chains take turns. The line traces the latest move."],
]);
function readout() {
  stages();
  const phase = state.phase;
  text(
    "event",
    method.key === "cascade_v08" || method.key === "sota" ? (stageHints.get(phase) ?? phase) : phase,
  );
  text("draws", num(state.count));
  text("evals", num(state.evals));
  const dl = $("draws").closest("dl"),
    metrics = records(state.metrics)
      .filter(([k]) => k !== "Draws" && k !== "Oracle evaluations")
      .map(([k, v]) => [k === "Mean accept stat" ? "Mean acceptance" : k, v]);
  if (!metrics.some(([k]) => k === "Geometry"))
    metrics.push([
      "Geometry",
      [
        "Basins & empirical spread",
        "Local ellipses",
        "Transport map",
        "Particle islands",
        "Frozen map",
        "Adapted scales",
        "Trajectory tree",
        "Leapfrog path",
        "Gaussian jumps",
        "Radial probes",
        "Curl field",
        "Interval boxes",
        "Student-t chart",
        "Harmonic frame",
        "Coordinate grid",
        "Conditional slices",
        "Temperature path",
        "Linear flights",
        "Reflections",
        "Live points",
        "Laguerre cells",
        "Coupled paths",
        "Draft paths",
        "Probe field",
        "Local charts",
        "Velocity flips",
        "Basin maps",
      ][mid],
    ]);
  while (dl.children.length > metrics.length + 2) dl.lastChild.remove();
  metrics.forEach(([k, v], i) => {
    let row = dl.children[i + 2];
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
  if (stateDirty || orbit || cameraDirty) render(stateDirty);
  if (stateDirty) worker.postMessage({ type: "ack", run, serial: state.serial });
  stateDirty = false;
  cameraDirty = !!destination;
  schedule();
}
$("play").onclick = () => {
  if (state?.halted) restart();
  play(!playing);
};
for (const id of ["step", "next"])
  $(id).onclick = () => {
    setPlayback(false);
    syncPlayback(id === "step" ? "step" : "draw");
  };
$("pauseStage").onchange = () => syncPlayback();
document.addEventListener("visibilitychange", () => syncPlayback());
$("reset").onclick = () => {
  seed = newSeed();
  restart();
};
$("rate").oninput = () => {
  permalink();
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
  thumb($("thumbnail"), tid);
  glyph();
  resize();
  if (menu) list();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeMenu();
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
  const control = { " ": "play", s: "step", d: "next", r: "reset" }[e.key.toLowerCase()];
  if (control) {
    e.preventDefault();
    $(control).click();
  }
});
choose();
new ResizeObserver(resize).observe($("map"));
document.fonts.ready.then(resize);
play(true);
