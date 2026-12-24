// Run after build.sh. Exercise spatial semantics against both an analytic
// ridge and real sampler commands, without depending on a browser.
import { meshIndices } from "../web/terrain-gl.js";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, { Engine, surface_grid } from "../web/pkg/atlas_core.js";
import { decodeScene, trace, ellipse, LOCAL, LINK, PROFILE, SLICE } from "../web/geometry.js";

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

const frame = {
  spacing: [0.05, 0.05],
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
check(
  "sota",
  "banana",
  [0, 1],
  (e) => assert.ok(e.advance_to_stage(1)),
  ({ commands }) => {
    assert.ok(commands.some((o) => o.op === 7 && o.flags & LOCAL));
    assert.ok(commands.some((o) => o.op === 4 && !(o.flags & LOCAL)));
  },
);
check(
  "cascade",
  "four_modes",
  [2, 1],
  (e) => assert.ok(e.advance_to_stage(4)),
  ({ overlays, commands }) => {
    assert.ok(overlays.some((o) => o.op === 1));
    assert.ok(commands.some((o) => o.op === 2));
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
check(
  "teleport",
  "ring_of_eight",
  [0.9, 0.15],
  (e) => {
    for (let i = 0; i < 1000; i++) {
      e.step_micro();
      if (decodeScene(e.scene(), { frame: true, path: true }, true).commands.some((o) => o.op === 6)) break;
    }
  },
  ({ commands }) => assert.ok(commands.some((o) => o.op === 6 && o.flags & LINK)),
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
console.log("Spatial geometry checks passed.");
