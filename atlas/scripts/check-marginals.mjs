// After check-wasm-against-local-numenomics.sh --bindgen, run with Node 22+.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, { Engine, density_grid } from "../web/pkg/atlas_core.js";
import { empiricalDensity, exactDensity, stripScale } from "../web/marginals.js";

await init({ module_or_path: await readFile(new URL("../web/pkg/atlas_core_bg.wasm", import.meta.url)) });
const n = 237;
const area = (d) => d.reduce((sum, v) => sum + v, 0) / n;
const edge = new Float64Array(n);
edge[0] = edge[n - 1] = 10;
const small = empiricalDensity(edge);
assert.ok(Math.abs(area(small) - 1) < 1e-12);
assert.ok(small[5] > small[0] / 2 && Math.abs(small[0] - small[n - 1]) < 1e-12);

// Check Cascade v0.8 on both the original regression seed (1710) and seed 42.
const method = "cascade_v08";
for (const seed of [1710, 42]) {
  for (const key of ["gp_periodic", "banana", "logistic", "stiff_gaussian"]) {
    const engine = new Engine(key, 1, method, seed, 0, 1);
    assert.equal(engine.step_draws(3088), 3088);
    const hist = engine.marginals(n);
    const mass = [new Float64Array(n), new Float64Array(n)];
    const grid = density_grid(key, 1, n, n);
    let total = 0;
    for (let i = 0; i < grid.length; i++) {
      const value = Math.exp(grid[i]);
      mass[0][i % n] += value;
      mass[1][Math.floor(i / n)] += value;
      total += value;
    }
    for (const axis of [0, 1]) {
      const exact = exactDensity(mass[axis], total);
      const empirical = empiricalDensity(hist.subarray(axis * n, (axis + 1) * n));
      const tv = 0.5 * area(empirical.map((d, i) => Math.abs(d - exact[i])));
      console.log(method, seed, key, axis, { tv, exactPeak: Math.max(...exact), empiricalPeak: Math.max(...empirical) });
      assert.ok(Math.abs(area(exact) - 1) < 1e-12 && Math.abs(area(empirical) - 1) < 1e-12);
      assert.ok(tv < 0.12, `${method} seed ${seed} ${key} marginal TV ${tv}`);
      if (key === "gp_periodic" && axis === 0) {
        const [lo, hi] = engine.bounds();
        const at = (x) => empirical[Math.floor(((x - lo) * n) / (hi - lo))];
        assert.ok(at(-0.4065) < Math.min(at(-0.448), at(-0.331)));
        for (const x of [-1.477, -1.137, -0.73]) {
          assert.ok(at(x) > Math.max(at(x - 0.05), at(x + 0.05)), `${method} seed ${seed} unresolved harmonic at ${x}`);
        }
      }
    }
    engine.free();
  }
}

// The methods on a frozen pilot, at their defaults and far from them. The chains
// need more draws than the weighted methods.
const quarter = Math.PI / 4;
for (const [method, draws, limit, settings] of [
  ["beckmann_coulomb", 6000, 0.06, [[NaN, NaN], [1.5, 0.3]]],
  ["att_psm", 6000, 0.06, [[NaN, NaN], [quarter, 0.15]]],
  ["litho_ilt", 6000, 0.06, [[NaN, NaN], [0.6, 0]]],
  ["smo_sadp", 6000, 0.06, [[NaN, NaN], [1.2, 0.4]]],
  ["snell_billiard", 120000, 0.06, [[NaN, NaN], [4, 0.7]]],
  ["kelvin_mobius", 120000, 0.06, [[NaN, NaN], [0.25, 0.6]]],
  ["romanesco_phyllotaxis", 6000, 0.06, [[NaN, NaN]]],
  ["physarum_slime_mold", 6000, 0.08, [[NaN, NaN]]],
  ["ald_ale_conformal_shells", 6000, 0.08, [[NaN, NaN]]],
  ["bohmian_pilot_wave", 6000, 0.10, [[NaN, NaN]]],
])
  for (const key of ["banana", "donut", "four_modes", "funnel"]) {
    const grid = density_grid(key, 1, n, n);
    const mass = [new Float64Array(n), new Float64Array(n)];
    let total = 0;
    for (let i = 0; i < grid.length; i++) {
      const value = Math.exp(grid[i]);
      mass[0][i % n] += value;
      mass[1][Math.floor(i / n)] += value;
      total += value;
    }
    for (const params of settings) {
      const engine = new Engine(key, 1, method, 1710, ...params);
      // A step can publish several draws. One that publishes none means a stalled sampler.
      while (engine.sample_count() < draws) {
        const before = engine.sample_count();
        engine.step_draws(1);
        assert.ok(engine.sample_count() > before, `${method} stalled on ${key} after ${before} draws`);
      }
      const hist = engine.marginals(n);
      const tv = [0, 1].map((axis) => {
        const exact = exactDensity(mass[axis], total);
        const empirical = empiricalDensity(hist.subarray(axis * n, (axis + 1) * n), engine.ess());
        return 0.5 * area(empirical.map((d, i) => Math.abs(d - exact[i])));
      });
      console.log(method, key, params, tv.map((v) => v.toFixed(3)));
      for (const v of tv) assert.ok(v < limit, `${method} ${key} ${params} marginal TV ${v}`);
      engine.free();
    }
  }

// Early-run spikes (e.g. gp_periodic seed 1710 at 10 draws) scale both curves linearly without clamping.
{
  const engine = new Engine("gp_periodic", 1, method, 1710, 0, 1);
  assert.equal(engine.step_draws(10), 10);
  const hist = engine.marginals(n);
  const grid = density_grid("gp_periodic", 1, n, n);
  const massY = new Float64Array(n);
  let total = 0;
  for (let i = 0; i < grid.length; i++) {
    const value = Math.exp(grid[i]);
    massY[Math.floor(i / n)] += value;
    total += value;
  }
  const exact = exactDensity(massY, total);
  const empirical = empiricalDensity(hist.subarray(n));
  const scale = stripScale(exact, empirical);
  assert.ok(empirical.every((d) => d / scale <= 1) && exact.every((d) => d / scale <= 1));
  assert.ok(Math.abs(area(empirical.map((d) => d / scale)) - area(exact.map((d) => d / scale))) < 1e-12);
  engine.free();
}

// Verify empirical marginal accuracy for Lifted ECMC + Wolff reflection on curved and ring targets.
for (const key of ["banana", "donut"]) {
  const grid = density_grid(key, 1, n, n);
  const mass = [new Float64Array(n), new Float64Array(n)];
  let total = 0;
  for (let i = 0; i < grid.length; i++) {
    const value = Math.exp(grid[i]);
    mass[0][i % n] += value;
    mass[1][Math.floor(i / n)] += value;
    total += value;
  }
  const engine = new Engine(key, 1, "lifted_ecmc_wolff_cluster", 1710, NaN, NaN);
  while (engine.sample_count() < 10000) {
    const before = engine.sample_count();
    engine.step_draws(10);
    assert.ok(engine.sample_count() > before, `lifted_ecmc_wolff_cluster stalled on ${key}`);
  }
  const hist = engine.marginals(n);
  const tv = [0, 1].map((axis) => {
    const exact = exactDensity(mass[axis], total);
    const empirical = empiricalDensity(hist.subarray(axis * n, (axis + 1) * n), engine.ess());
    return 0.5 * area(empirical.map((d, i) => Math.abs(d - exact[i])));
  });
  console.log("lifted_ecmc_wolff_cluster", key, tv.map((v) => v.toFixed(3)));
  for (const v of tv) assert.ok(v < 0.06, `lifted_ecmc_wolff_cluster ${key} marginal TV ${v}`);
  engine.free();
}
