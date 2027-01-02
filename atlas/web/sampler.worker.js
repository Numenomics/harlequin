import init, { Engine } from "./pkg/atlas_core.js";
import { GRID } from "./geometry.js";

const ready = init();
self.onunhandledrejection = () => {
  clearTimeout(timer);
  self.postMessage({ error: true });
};

let engine, args, replay, run, method, bins, timer, due, surface, gridKind;
let running = false,
  rate = 1,
  pauseStage = false,
  revision = 0;
let sent = 0,
  acknowledged = 0,
  lastPublication = 0,
  lastReadout = 0,
  lastEpoch = -1;

// The worker owns the only live chain. Backpressure limits the number of
// snapshots in transit without coupling the number of steps to the display.
function publish(force = false, skipped = false) {
  const now = performance.now();
  if (!force && (sent !== acknowledged || now - lastPublication < 1000 / 65)) return;
  const ops = engine.scene();
  const count = engine.sample_count();
  const drawKind = engine.draw_kind();
  const transfer = [ops.buffer];
  // Check monotonic draw_epoch in O(1) instead of scanning 12,000 floats at 65Hz.
  // Transfer samples.buffer and marginals.buffer zero-copy whenever draws change.
  const epoch = engine.draw_epoch();
  let samples,
    marginals = null;
  if (epoch !== lastEpoch) {
    lastEpoch = epoch;
    samples = engine.samples(4000);
    transfer.push(samples.buffer);
    if (count) {
      marginals = engine.marginals(bins);
      transfer.push(marginals.buffer);
    }
  }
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
  // Single narrate() evaluation via narrate_step() + take_narration_chart().
  // Throttle narration & metrics string formatting during fast playback (rate > 1).
  const sendReadout = force || !running || rate <= 1 || now - lastReadout >= 50;
  let narration, chart, metrics;
  if (sendReadout) {
    narration = engine.narrate_step();
    chart = engine.take_narration_chart();
    transfer.push(chart.buffer);
    metrics = engine.metrics();
    lastReadout = now;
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
      drawKind,
      drawRewriteEpoch: engine.draw_rewrite_epoch(),
      marginals,
      grid,
      ess: count && drawKind === 1 ? engine.ess() : undefined,
      labels: engine.scene_labels(),
      stages: engine.stages(),
      phase: engine.phase_label(),
      evals: engine.evals(),
      narration,
      chart,
      metrics,
      halted: engine.halted(),
      step: engine.micro_steps(),
      beat: beat(),
    },
    transfer,
  );
  lastPublication = now;
}

// Back replays the run from its seed and stops one step earlier. Work in short
// slices, so a restart, a checkpoint or another Back can cut in.
function rewind() {
  const start = performance.now();
  const { next, target } = replay;
  while (next.micro_steps() < target && !next.halted()) {
    if (performance.now() - start > 12) {
      timer = setTimeout(rewind, 0);
      return;
    }
    next.step_micro();
  }
  engine.free();
  engine = next;
  gridKind = 0;
  lastEpoch = -1;
  const { then } = replay;
  replay = null;
  if (then) control(then);
  else publish(true);
}
function cancelReplay() {
  replay?.next.free();
  replay = null;
}

// The time between two moves, and the hold on a new stage.
const beat = () => (engine.sample_count() ? 34 : 54) / rate;

function advance() {
  const start = performance.now();
  const before = engine.stages();
  let changed = false;
  let drew = false;
  // Catch up to the sampler clock in short bursts. Slow kernels must yield
  // to pause/reset messages and never accumulate unbounded time debt.
  do {
    const pilot = method === "mbar" || (!engine.sample_count() && method === "cascade_v04");
    for (let i = 0; i < (pilot ? 24 : 1); i++) {
      drew = engine.step_micro();
      changed = engine.stages() !== before;
      if (changed || drew || engine.halted() || performance.now() - start >= 6) break;
    }
    const cyclic = method === "smc" || method === "sticky_zigzag";
    if (changed || engine.halted() || (pauseStage && cyclic && drew)) {
      // Cyclic methods change stage on almost every step; only stop for
      // `pauseStage` when they finish a full cycle and publish draws.
      if (engine.halted() || (pauseStage && (!cyclic || drew))) running = false;
      due = performance.now() + 620 / (cyclic ? rate : Math.min(rate, 2));
      break;
    }
    due += beat();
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
    cancelReplay();
    engine?.free();
    run = m.run;
    method = m.args[2];
    bins = m.bins;
    surface = null;
    gridKind = 0;
    lastEpoch = -1;
    lastReadout = 0;
    args = m.args;
    engine = new Engine(...args);
    if (m.stage !== undefined) engine.advance_to_stage(m.stage);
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
  control(m);
};

function control(m) {
  revision = m.revision;
  pauseStage = m.pauseStage;
  if (m.type === "back") {
    running = false;
    // A second Back during a replay goes one step further.
    const target = (replay?.target ?? engine.micro_steps()) - 1;
    if (target < 0) return replay ? rewind() : publish(true);
    if (replay && replay.next.micro_steps() <= target) replay = { next: replay.next, target };
    else {
      cancelReplay();
      replay = { next: new Engine(...args), target };
    }
    return rewind();
  }
  if (m.type === "checkpoint" || m.type === "refit") cancelReplay();
  if (replay) {
    // Finish the replay first. A plain control must not replace a queued step.
    const queued = replay.then?.type;
    replay.then = queued && m.type === "control" ? { ...m, type: queued } : m;
    return rewind();
  }
  const wasRunning = running;
  rate = m.rate;
  let skipped = false;
  if (m.type === "refit") {
    const [p1, p2] = m.params;
    args = [args[0], args[1], args[2], args[3], p1, p2];
    if (!engine.refit_params(p1, p2)) {
      // Fallback when pilot isn't frozen yet or method needs full rebuild.
      engine.free();
      engine = new Engine(...args);
      if (m.stage !== undefined) engine.advance_to_stage(m.stage);
    }
    gridKind = 0;
    lastEpoch = -1;
  } else if (m.type === "checkpoint") {
    skipped = !engine.advance_to_stage(m.index);
    if (!skipped) {
      gridKind = 0;
      lastEpoch = -1;
    }
  } else if (m.type === "step") engine.step_micro();
  else if (m.type === "phase") engine.step_next_phase();
  else if (m.type === "draw") engine.step_draws(1);
  running = m.running && !engine.halted();
  publish(true, skipped);
  if (running) {
    // A changed setting keeps the current move on screen for its full time.
    const now = performance.now();
    due = wasRunning ? Math.min(due, now + beat()) : now;
    timer = setTimeout(advance, Math.max(0, due - now));
  }
}
