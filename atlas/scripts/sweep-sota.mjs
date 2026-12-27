// Sweep Cascade v0.8 over every posterior. Node 22+. Run once per WASM build. Old builds only report a combined flag.
// node scripts/sweep-sota.mjs --legacy > before.csv
// node scripts/sweep-sota.mjs > after.csv
// Set SOTA_JOBS=8 to run independent seeds in parallel and retain CSV row order.
import { once } from "node:events";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { readFile } from "node:fs/promises";
import init, { Engine, target_keys } from "../web/pkg/atlas_core.js";

await init({ module_or_path: await readFile(new URL("../web/pkg/atlas_core_bg.wasm", import.meta.url)) });
const legacy = process.argv.includes("--legacy");

function measure(target, seed, draws) {
  const engine = new Engine(target, 1, "cascade_v08", seed, 0, 1);
  try {
    const done = engine.step_draws(draws);
    const metrics = Object.fromEntries(engine.metrics().split("\x1e").map((pair) => pair.split("\x1f")));
    const route = metrics["Routed kernel"];
    const flags = metrics["Divergences or reversibility rejects"];
    const combined = legacy || flags !== undefined;
    const tv = engine.tv_to_truth();
    const divergences = Number(metrics.Divergences ?? 0);
    const rejects = Number(metrics["Reversibility rejects"] ?? 0);
    const failed =
      !route ||
      done !== draws ||
      !Number.isFinite(tv) ||
      (!combined && (tv > 0.30 || divergences > 0 || rejects > 0));
    const row = [
      target, seed, done, route, metrics.Basins,
      combined ? "" : divergences,
      combined ? "" : rejects,
      combined ? (flags ?? metrics.Divergences ?? 0) : "",
      tv, engine.evals(),
    ].join(",");
    return { row, failed };
  } finally {
    engine.free();
  }
}

if (!isMainThread) {
  parentPort.postMessage(workerData.map(({ index, args }) => ({ index, ...measure(...args) })));
} else {
  const jobs = Number(process.env.SOTA_JOBS ?? 1);
  if (!Number.isSafeInteger(jobs) || jobs < 1 || jobs > 64) throw new Error("SOTA_JOBS must be 1–64");
  const cases = target_keys().split(",").flatMap((key) => [42, 1, 7, 123, 2026].map((seed) => [key, seed, 1000]));
  for (let seed = 1; seed <= 64; seed++) cases.push(["gp_periodic", seed, 3088]);

  console.log("target,seed,draws,route,basins,divergences,reversibility_rejects,legacy_flags,tv,evals");
  function report({ row, failed }) {
    console.log(row);
    if (failed) process.exitCode = 1;
  }
  if (jobs === 1) {
    for (const args of cases) report(measure(...args));
  } else {
    // Stripe the expensive GP cases across workers. Each owns a separate WASM instance.
    const batches = Array.from({ length: jobs }, () => []);
    cases.forEach((args, index) => batches[index % jobs].push({ index, args }));
    const rows = await Promise.all(batches.map(async (batch) => {
      const worker = new Worker(new URL(import.meta.url), { workerData: batch, argv: process.argv.slice(2) });
      const [results] = await once(worker, "message");
      return results;
    }));
    rows.flat().sort((a, b) => a.index - b.index).forEach(report);
  }
}
