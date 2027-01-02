// Run after build.sh. Exercise spatial semantics against both an analytic
// ridge and real sampler commands, without depending on a browser.
import { meshIndices, pacer } from "../web/terrain-gl.js";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, { Engine, surface_grid, density_grid, log_density, target_keys, method_keys } from "../web/pkg/atlas_core.js";
import { decodeScene, fall, trace, ellipse, isolines, roll, valley, HEAD, LOCAL, LINK, PROFILE, ROLL, SLICE } from "../web/geometry.js";
import { METHODS } from "../web/methods.js";
import { POSTERIORS, POSTERIOR_FAMILIES, METHOD_FAMILIES, indexOf } from "../web/catalog.js";

// The surface is a valley: the peak of the density is the floor, height is
// energy at 1/10 per nat, and the walls bend into a rim that never passes 1.
assert.ok(valley(0) === 0);
assert.ok(Math.abs(valley(-3) - 0.3) < 1e-12);
for (let u = 0; u < 40; u += 0.25) {
  assert.ok(valley(-u - 0.25) > valley(-u));
  assert.ok(valley(-u, true) <= 1 && valley(-u) < 1);
}
assert.equal(valley(-Infinity), 1);
assert.ok(valley(0, true) === 0);

// The tracer must put a level set where the function takes that value.
{
  const n = 80,
    k = n + 1;
  const bowl = Float64Array.from({ length: k * k }, (_, a) => -(((a % k) - 40) ** 2 + (Math.floor(a / k) - 40) ** 2));
  const loops = isolines(bowl, n, -400, -1e6);
  assert.equal(loops.length, 1);
  assert.ok(loops[0].every((p) => !p[2]));
  // A clipped level set must mark every point it adds to close the loop.
  const clipped = isolines(bowl, n, -2000, -1e6).flat();
  assert.ok(clipped.some((p) => p[2]));
  for (const [u, v, closure] of clipped)
    if (!closure) assert.ok(Math.abs(Math.hypot(u * k - 40.5, v * k - 40.5) - Math.sqrt(2000)) < 0.05);
  for (const [u, v] of loops[0]) assert.ok(Math.abs(Math.hypot(u * k - 40.5, v * k - 40.5) - 20) < 0.05);
}

// A one-cell spike between regular mesh rows must survive rotation.
const size = 269;
const heights = new Float32Array(size * size);
const peak = 134 * size + 134;
heights[peak] = 1;
const moving = meshIndices(heights, size, true);
const still = meshIndices(heights, size, false);
assert.ok(moving.includes(peak));
assert.ok(moving.length < still.length / 5);
assert.equal(still.length, 6 * (size - 1) ** 2);
assert.ok(moving.every((i) => i < heights.length));

// A slow renderer gives up resolution while the camera moves, never when it rests.
{
  const run = (gap, frames) => {
    const pace = pacer();
    let now = 1,
      ratio;
    for (let i = 0; i < frames; i++) ratio = pace(2, true, (now += gap));
    return [ratio, pace(2, false, now)];
  };
  assert.deepEqual(run(16.7, 200), [2, 2]);
  assert.deepEqual(run(90, 200), [0.75, 2]);
}

const frame = {
  spacing: [0.05, 0.05],
  bounds: [-1, 1, -1, 1],
  contains: ([x, y]) => Math.max(Math.abs(x), Math.abs(y)) <= 1,
  elevation: ([x]) => 1 - x * x,
  project: (p, z = frame.elevation(p)) => [...p, z],
};
const across = [
  [-1, 0],
  [1, 0],
];
const ridge = trace(frame, across, 0);
const jump = trace(frame, across, LINK);
assert.equal(ridge[20][2], 1);
assert.deepEqual(jump[0], ridge[0]);
assert.deepEqual(jump.at(-1), ridge.at(-1));
assert.ok(jump[20][2] > 1);
assert.deepEqual(trace(frame, across, LOCAL), [
  [-1, 0, 1],
  [1, 0, 1],
]);
assert.ok(ellipse(frame, [0, 0, 0.8, 0.2, 0.3]).every((p) => p[2] === 1));
assert.ok(
  trace(
    frame,
    [
      [0, 0],
      [2, 0],
      [0, 0],
    ],
    0,
  ).includes(null),
);

// A fall starts level above the rim and ends on the ground.
{
  const [start, half, end] = fall(frame, [0, 0, 1, 0.5, 0, 0.5, 0.8, 0, 0]);
  assert.ok(start[2] > 1 && start[2] > half[2] && half[2] > end[2]);
  assert.deepEqual(end, [0.8, 0, frame.elevation([0.8, 0])]);
}

// Truncated records, bad lengths and falls without whole triples are not drawn.
{
  const all = { path: true, frame: true };
  const read = (...ops) => decodeScene(Float64Array.from(ops), all, false).commands.length;
  const dot = [2, 0, 1, 1, 0, 2, 0, 0];
  assert.equal(read(...dot, ...dot), 2);
  assert.equal(read(...dot, 2, 0, 1), 1);
  for (const n of [3, -1, 1.5, NaN, Infinity]) assert.equal(read(...dot, 2, 0, 1, 1, 0, n, 0, 0), 1);
  assert.equal(read(13, 0, 1, 1, 0, 0, ...dot), 1);
  assert.equal(read(13, 0, 1, 1, 0, 2, 0, 0, ...dot), 1);
  assert.equal(read(13, 0, 1, 1, 0, 3, 0, 0, 1), 1);
}

// A segment far wider than the surface still follows it at full resolution,
// and enters and leaves exactly at the edges.
{
  const wide = trace(
    frame,
    [
      [-4000, 0.5],
      [4000, 0.5],
    ],
    0,
  ).filter(Boolean);
  assert.equal(wide[0][0], -1);
  assert.equal(wide.at(-1)[0], 1);
  assert.ok(wide.length > 35);
  for (const [x, , z] of wide) assert.ok(Math.abs(z - (1 - x * x)) < 1e-12);
  const beside = [
    [-4000, 2],
    [4000, 2],
  ];
  assert.deepEqual(trace(frame, beside, 0), []);
}

await init({ module_or_path: await readFile(new URL("../web/pkg/atlas_core_bg.wasm", import.meta.url)) });
function check(method, target, params, advance, verify) {
  const e = new Engine(target, 1, method, 1710, ...params);
  try {
    advance(e);
    const ops = e.scene();
    const layers = { path: true, frame: true };
    const plane = decodeScene(ops, layers, false);
    const spatial = decodeScene(ops, layers, true);
    assert.equal(plane.overlays.length + plane.cells.length, 0);
    verify(spatial, plane, e);
  } finally {
    e.free();
  }
}
check(
  "cascade_v08",
  "banana",
  [0, 1],
  (e) => assert.ok(e.advance_to_stage(2)),
  ({ commands }) => {
    assert.ok(commands.some((o) => o.op === 4));
  },
);
// HMC, NUTS, MAMS and Cascade show the path that they integrate, and the marble moves
// along its last step without leaving it or changing the engine's own geometry.
for (const [method, params] of [
  ["hmc", [0.05, 12]],
  ["nuts", [NaN, NaN]],
  ["mams", [NaN, NaN]],
  ["cascade_v08", [0, 1]],
])
  for (const target of ["banana", "funnel"])
    check(
      method,
      target,
      params,
      (e) => {
        e.step_draws(3);
        const rolls = () => decodeScene(e.scene(), { path: true, frame: true }, false).commands.some((o) => o.op === HEAD);
        for (let i = 0; i < 40 && (i < 5 || !rolls()); i++) e.step_micro();
      },
      (spatial, { commands }) => {
        const name = `${method} on ${target}`;
        const marbles = commands.filter((o) => o.op === HEAD);
        assert.equal(marbles.length, 1, name);
        const step = [...marbles[0].v];
        const path = commands.find((o) => o.op === 1 && o.flags & ROLL);
        assert.ok(path.v.length >= 4, name);
        assert.ok(step.length >= 4 && (method === "cascade_v08" || step.length === 4), name);
        assert.deepEqual([...path.v.slice(-step.length)], step, name);
        assert.equal(roll(commands, 1), commands);
        // Halfway through its first leg, both the marble and the path end there.
        const half = roll(commands, 1 / (step.length - 2));
        const place = [(step[0] + step[2]) / 2, (step[1] + step[3]) / 2];
        const ends = [half.find((o) => o.op === HEAD), half.find((o) => o.op === 1 && o.flags & ROLL)];
        for (const { v } of ends) v.slice(-2).forEach((x, i) => assert.ok(Math.abs(x - place[i]) < 1e-12, name));
        assert.deepEqual(ends[1].v.slice(0, -2), [...path.v.slice(0, path.v.length - step.length + 2)], name);
        assert.deepEqual([...marbles[0].v], step, name);
      },
    );
check(
  "crown_os",
  "banana",
  [1024, 0],
  (e) => {
    for (let i = 0; i < 41; i++) e.step_micro();
  },
  ({ cells, commands }) => {
    assert.ok(cells.length > 1);
    assert.ok(commands.some((o) => o.op === 5));
  },
);
// The partition must cover the whole surface, on the wide posteriors most of all.
// It once stopped at the 2D viewport.
for (const target of ["funnel", "banana", "student_t", "four_modes"])
  check(
    "crown_os",
    target,
    [NaN, NaN],
    (e) => e.step_draws(1),
    ({ cells }, plane, e) => {
      const n = 60;
      const [l, r, b, t] = surface_grid(target, 1, n).subarray(n * n);
      const view = e.bounds();
      assert.ok(l <= view[0] && r >= view[1] && b <= view[2] && t >= view[3]);
      for (let i = 0; i < n * n; i++) {
        const x = l + ((r - l) * ((i % n) + 0.503)) / n,
          y = b + ((t - b) * (Math.floor(i / n) + 0.503)) / n;
        const owners = cells.filter(({ v }) => x >= v[0] && x < v[2] && y >= v[1] && y < v[3]);
        assert.equal(owners.length, 1, `${target}: ${owners.length} cells at ${x}, ${y}`);
      }
    },
  );
check(
  "inla",
  "banana",
  [NaN, NaN],
  (e) => e.step_draws(1),
  ({ commands }, plane) => {
    assert.ok(plane.commands.some((o) => o.flags & PROFILE));
    assert.ok(commands.some((o) => o.flags & SLICE));
    assert.ok(!commands.some((o) => o.flags & PROFILE));
  },
);
// Four modes fits a local transform at just one peak. Its inverse must
// remain available on all four, regardless of the planar lattice extent.
check(
  "reparam_hmc",
  "four_modes",
  [NaN, NaN],
  (e) => e.step_draws(1),
  (spatial, plane, e) => {
    assert.ok(spatial.grid);
    assert.equal(plane.grid, 0);
    const n = 81;
    const raw = surface_grid("four_modes", 1, n);
    const grid = e.transport_grid(raw.subarray(n * n), n);
    assert.equal(grid.length, 2 * n * n);
    const quadrants = new Set();
    for (let i = 0; i < n * n; i++) {
      if (raw[i] < -2) continue;
      assert.ok(Number.isFinite(grid[2 * i]) && Number.isFinite(grid[2 * i + 1]));
      quadrants.add(Number(i % n > n / 2) + 2 * Number(i >= (n * n) / 2));
    }
    assert.equal(quadrants.size, 4);
    assert.equal(decodeScene(e.scene(), { frame: false, path: true }, true).grid, 0);
  },
);
// Tempered SMC: a cloud, a ladder that ends at 1, and arched particle moves.
check(
  "smc",
  "four_modes",
  [256, 0.6],
  (e) => e.step_draws(1),
  ({ commands }, plane, e) => {
    const cloud = commands.find((o) => o.op === 3);
    assert.equal(cloud.v.length, 3 * 256);
    const [kind, ...ladder] = e.narration_chart();
    assert.equal(kind, 2);
    assert.equal(ladder.at(-2), 1);
    for (let i = 2; i < ladder.length; i += 2) assert.ok(ladder[i] > ladder[i - 2]);
    // One step earlier the last sweep has just moved the particles.
    const before = new Engine("four_modes", 1, "smc", 1710, 256, 0.6);
    while (before.micro_steps() < e.micro_steps() - 1) before.step_micro();
    assert.ok(decodeScene(before.scene(), { path: true, frame: true }, true).commands.some((o) => o.op === 7 && o.flags & LINK));
    before.free();
  },
);
// The water line of a slice passes between the ball and the shore it hits.
check(
  "slice_billiards",
  "banana",
  [NaN, NaN],
  (e) => e.step_micro(),
  ({ commands }, plane, e) => {
    const [level] = commands.find((o) => o.op === 11).v;
    const n = 236,
      k = n + 1;
    const grid = density_grid("banana", 1, k, k);
    const top = grid.indexOf(0),
      [l, r, b, t] = e.bounds();
    const peak = log_density("banana", 1, l + (((top % k) + 0.5) / k) * (r - l), b + ((Math.floor(top / k) + 0.5) / k) * (t - b));
    const relative = level - peak;
    assert.ok(relative < 0);
    const loops = isolines(grid, n, relative, -1e6);
    assert.ok(loops.length > 0);
    const [[[u, v]]] = loops;
    const near = grid[Math.round(v * k - 0.5) * k + Math.round(u * k - 0.5)];
    assert.ok(Math.abs(near - relative) < 1.5, `shore at ${near}, level ${relative}`);
  },
);
// Every energy chart point must balance with the dashed starting total.
check(
  "hmc",
  "banana",
  [0.02, 12],
  (e) => {
    for (let i = 0; i < 10; i++) e.step_micro();
  },
  ({ commands }, plane, e) => {
    const [kind, total, ...energy] = e.narration_chart();
    assert.equal(kind, 1);
    assert.ok(energy.length > 0);
    for (let i = 0; i < energy.length; i += 2) assert.ok(Math.abs(energy[i] + energy[i + 1] - total) < 0.05);
    assert.ok(commands.some((o) => o.op === 11 && Math.abs(o.v[0] + total) < 1e-9));
  },
);
// The methods on a frozen pilot show the geometry they fitted.
const until = (e, found) => {
  for (let i = 0; i < 4000; i++) {
    e.step_micro();
    if (e.sample_count() && found(decodeScene(e.scene(), { path: true, frame: true }, true).commands)) return;
  }
  assert.fail(`${e.method()} never showed its geometry`);
};
// Every particle leaves the upper plane, and the finished ones have landed.
check(
  "beckmann_coulomb",
  "banana",
  [NaN, NaN],
  (e) => e.step_draws(1),
  ({ commands }) => {
    const falls = commands.filter((o) => o.op === 13 && o.k < 6 && o.k !== 2);
    assert.equal(falls.length, 16);
    for (const { v } of falls) {
      assert.equal(v[2], 1);
      assert.ok(v.at(-1) >= 0 && v.at(-1) < 1e-9);
      for (let i = 5; i < v.length; i += 3) assert.ok(v[i] < v[i - 3]);
    }
  },
);
// Lobes in opposite phase make dark lines. Lobes in phase make none.
for (const [phase, dark] of [
  [Math.PI, true],
  [0, false],
])
  check(
    "att_psm",
    "four_modes",
    [phase, NaN],
    (e) => e.step_draws(1),
    ({ commands }) => {
      assert.equal(commands.some((o) => o.op === 7 && o.v.length >= 4), dark, `phase ${phase}`);
      assert.ok(commands.filter((o) => o.op === 4).length > 1);
    },
  );
check(
  "litho_ilt",
  "banana",
  [NaN, NaN],
  (e) => e.step_draws(1),
  ({ commands }) => assert.ok(commands.some((o) => o.op === 3 && o.v.length > 3 * 100)),
);
// A curve gets a dashed mandrel between two spacers. Separate modes get steered lobes.
for (const [target, curved] of [
  ["banana", true],
  ["donut", true],
  ["four_modes", false],
])
  check(
    "smo_sadp",
    target,
    [NaN, NaN],
    (e) => e.step_draws(1),
    ({ commands }) => {
      const mandrel = commands.filter((o) => o.op === 1 && o.k === 6 && o.flags & 1);
      const spacers = commands.filter((o) => o.op === 1 && o.k === 1);
      assert.deepEqual([mandrel.length, spacers.length], curved ? [1, 2] : [0, 0], target);
      assert.equal(commands.filter((o) => o.op === 6).length, curved ? 0 : 4, target);
    },
  );
// A ray keeps its speed through a total reflection and meets the marble at its end.
check(
  "snell_billiard",
  "four_modes",
  [NaN, NaN],
  (e) => until(e, (c) => c.some((o) => o.op === 9 && o.k === 5) && c.some((o) => o.op === HEAD)),
  ({ commands }) => {
    const ray = commands.find((o) => o.op === 1 && o.flags & ROLL);
    assert.deepEqual([...ray.v.slice(-4)], [...commands.find((o) => o.op === HEAD).v]);
    assert.ok(commands.some((o) => o.op === 7 && o.k === 6));
  },
);
// A mirror sends a point along the ray from its centre: |a − c| |b − c| = R².
check(
  "kelvin_mobius",
  "donut",
  [NaN, NaN],
  (e) => until(e, (c) => c.some((o) => o.op === 6)),
  ({ commands }) => {
    const { v } = commands.find((o) => o.op === 6);
    const [cx, cy] = commands.findLast((o) => o.op === 2 && o.k === 5).v;
    const [x, y] = commands.find((o) => o.op === 1 && o.k === 5 && o.flags & 2).v;
    const [ax, ay, bx, by] = [v[0] - cx, v[1] - cy, v[2] - cx, v[3] - cy];
    const r2 = (x - cx) ** 2 + (y - cy) ** 2;
    assert.ok(Math.abs(Math.hypot(ax, ay) * Math.hypot(bx, by) - r2) < 1e-6 * r2);
    assert.ok(Math.abs(ax * by - ay * bx) < 1e-6 * r2);
  },
);
// Top-10 visual showcase geometry checks: every new sampler emits its signature geometry.
for (const [method, target, predicate] of [
  ["bohmian_pilot_wave", "four_modes", (c) => c.some((o) => o.op === 7) && c.some((o) => o.op === 14)],
  ["physarum_slime_mold", "donut", (c) => c.some((o) => o.op === 7) && c.some((o) => o.op === 4)],
  ["ring_polymer", "four_modes", (c) => c.some((o) => o.op === 1 && (o.flags & 2) !== 0) && c.some((o) => o.op === 9)],
  ["lorentz_magnetic_hmc", "banana", (c) => c.some((o) => o.op === 1) && c.some((o) => o.op === 6)],
  ["romanesco_phyllotaxis", "four_modes", (c) => c.some((o) => o.op === 7) && c.some((o) => o.op === 4)],
  ["breathing_mass_barostat", "funnel", (c) => c.some((o) => o.op === 4) && c.some((o) => o.op === 1)],
  ["quark_chromodynamics", "funnel", (c) => c.some((o) => o.op === 7) && c.some((o) => o.op === 2)],
  ["zonotope_cftp", "stiff_gaussian", (c) => c.some((o) => o.op === 1 && (o.flags & 2) !== 0) && c.some((o) => o.op === 9)],
  ["lifted_ecmc_wolff_cluster", "donut", (c) => c.some((o) => o.op === 1) && c.some((o) => o.op === 6)],
  ["ald_ale_conformal_shells", "funnel", (c) => c.filter((o) => o.op === 11).length >= 4],
]) {
  check(
    method,
    target,
    [NaN, NaN],
    (e) => {
      e.step_draws(2);
      if (method === "lorentz_magnetic_hmc" || method === "breathing_mass_barostat") {
        e.step_micro();
        e.step_micro();
        e.step_micro();
      }
    },
    (spatial, { commands }) => {
      assert.ok(predicate(commands), `${method} on ${target} missing expected visual signature`);
    },
  );
}
// Verify rolling marble contract on Lorentz-Magnetic HMC and Breathing-Mass Barostat too.
for (const method of ["lorentz_magnetic_hmc", "breathing_mass_barostat"])
  for (const target of ["banana", "funnel"])
    check(
      method,
      target,
      [NaN, NaN],
      (e) => {
        e.step_draws(1);
        for (let i = 0; i < 4; i++) e.step_micro();
      },
      (spatial, { commands }) => {
        const marbles = commands.filter((o) => o.op === HEAD);
        assert.equal(marbles.length, 1, `${method} on ${target}: missing rolling HEAD`);
        const path = commands.find((o) => o.op === 1 && o.flags & ROLL);
        assert.ok(path && path.v.length >= 4, `${method} on ${target}: missing rolling PATH`);
      },
    );
// The catalogue, the engine and the text must list the same entries.
const same = (a, b) => assert.deepEqual([...a].sort(), [...b].sort());
const posteriors = target_keys().split(",");
const engineMethods = method_keys().split(",");
assert.equal(engineMethods.length, 37, `expected 37 methods, got ${engineMethods.length}`);
same(posteriors, Object.keys(POSTERIORS));
same(posteriors, POSTERIOR_FAMILIES.flatMap(([, keys]) => keys));
same(engineMethods, METHODS.map((m) => m.key));
same(METHODS.map((m) => m.key), METHOD_FAMILIES.flatMap(([, keys]) => keys));
// Verify every method has an explicit glyph mapping in app.js.
const appSrc = await readFile(new URL("../web/app.js", import.meta.url), "utf8");
for (const { key, geometry } of METHODS) {
  const e = new Engine("banana", 1, key, 1, NaN, NaN);
  assert.equal(e.method(), key);
  assert.ok(geometry);
  assert.ok(appSrc.includes(`${key}:`), `${key} missing explicit glyph entry in app.js`);
  e.free();
}
assert.equal(METHODS[indexOf(METHODS, "sota", "hmc")].key, "cascade_v08");
assert.equal(METHODS[indexOf(METHODS, "teleport", "hmc")].key, "kelvin_mobius");
assert.equal(METHODS[indexOf(METHODS, "cascade_v04", "hmc")].key, "cascade_v08");
assert.equal(METHODS[indexOf(METHODS, "mbar", "hmc")].key, "jet_is");
assert.equal(METHODS[indexOf(METHODS, "psis_is", "hmc")].key, "jet_is");
assert.equal(METHODS[indexOf(METHODS, "speculative", "hmc")].key, "cascade_v08");
assert.equal(METHODS[indexOf(METHODS, "no_such_method", "hmc")].key, "hmc");
console.log("Spatial geometry checks passed.");
