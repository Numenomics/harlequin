import init, { Engine } from "./pkg/atlas_core.js";
import { GRID } from "./geometry.js";

const ready = init();
self.onunhandledrejection = () => {
  clearTimeout(timer);
  self.postMessage({ error: true });
};

let engine, run, method, bins, timer, due, surface, gridKind;
let running = false,
  rate = 1,
  pauseStage = false,
  revision = 0;
let sent = 0,
  acknowledged = 0,
  lastPublication = 0;

// The worker owns the only live chain. Backpressure limits the number of
// snapshots in transit without coupling the number of steps to the display.
function publish(force = false, skipped = false) {
  const now = performance.now();
  if (!force && (sent !== acknowledged || now - lastPublication < 1000 / 30)) return;
  const ops = engine.scene();
  const samples = engine.samples(4000);
  const count = engine.sample_count();
  const marginals = count ? engine.marginals(bins) : null;
  const transfer = [ops.buffer, samples.buffer];
  if (marginals) transfer.push(marginals.buffer);
  let grid;
  if (surface) {
    for (let i = 0; i < ops.length; i += 6 + ops[i + 5]) {
      const kind = ops[i + 4] & GRID;
      if (!kind || kind === gridKind) continue;
      gridKind = kind;
      grid = engine.transport_grid(surface.bounds, surface.n);
      transfer.push(grid.buffer);
      break;
    }
  }
  self.postMessage(
    {
      run,
      revision,
      serial: ++sent,
      running,
      skipped,
      ops,
      samples,
      count,
      marginals,
      grid,
      ess: count && engine.draw_kind() === 1 ? engine.ess() : undefined,
      labels: engine.scene_labels(),
      stages: engine.stages(),
      phase: engine.phase_label(),
      evals: engine.evals(),
      metrics: engine.metrics(),
      halted: engine.halted(),
    },
    transfer,
  );
  lastPublication = now;
}

function advance() {
  const start = performance.now();
  const before = engine.stages();
  let changed = false;
  // Catch up to the sampler clock in short bursts. Slow kernels must yield
  // to pause/reset messages and never accumulate unbounded time debt.
  do {
    const pilot = method === "mbar" || (!engine.sample_count() && ["cascade_v04", "sheaf_atlas"].includes(method));
    for (let i = 0; i < (pilot ? 24 : 1); i++) {
      const drew = engine.step_micro();
      changed = engine.stages() !== before;
      if (changed || drew || engine.halted() || performance.now() - start >= 6) break;
    }
    if (changed || engine.halted()) {
      if (pauseStage || engine.halted()) running = false;
      due = performance.now() + 620 / Math.min(rate, 2);
      break;
    }
    due += (engine.sample_count() ? 34 : 54) / rate;
  } while (due <= performance.now() && performance.now() - start < 6);
  publish(changed || !running);
  if (running) {
    const now = performance.now();
    due = Math.max(due, now - 30);
    timer = setTimeout(advance, Math.max(0, due - now));
  }
}

self.onmessage = async ({ data: m }) => {
  await ready;
  if (m.type === "start") {
    clearTimeout(timer);
    engine?.free();
    run = m.run;
    method = m.args[2];
    bins = m.bins;
    surface = null;
    gridKind = 0;
    engine = new Engine(...m.args);
    running = false;
    revision = 0;
    publish(true);
    return;
  }
  if (m.run !== run) return;
  if (m.type === "ack") {
    acknowledged = m.serial;
    return;
  }
  if (m.type === "surface") {
    surface = m;
    publish(true);
    return;
  }
  clearTimeout(timer);
  revision = m.revision;
  pauseStage = m.pauseStage;
  rate = m.rate;
  let skipped = false;
  if (m.type === "checkpoint") {
    skipped = !engine.advance_to_stage(m.index);
    if (!skipped) gridKind = 0;
  } else if (m.type === "step") engine.step_micro();
  else if (m.type === "draw") engine.step_draws(1);
  running = m.running && !engine.halted();
  publish(true, skipped);
  if (running) {
    due = performance.now();
    timer = setTimeout(advance, 0);
  }
};
