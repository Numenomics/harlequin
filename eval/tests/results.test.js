const { test } = require("node:test");
const assert = require("node:assert/strict");
const {
  completion,
  allPass,
  atlasCompletion,
  isApinRunPayload,
  adaptApinRunRecords,
  normalizeRelease,
} = require("../web/results.js");
const release = require("../web/data/releases/9ed045a.json");
const { targets, n_seeds } = release.paper_evals;

test("completion counts observed runs, including partial results and timeouts", () => {
  assert.deepEqual(completion(targets, "Cascade_vNext"), {totals: [40, 22, 10, 0], n: 72});
  assert.equal(completion(targets, "Nutpie").n, 60);
  assert.deepEqual(completion(targets.filter(t => t.locked_ood), "Cascade_vNext").totals, [8, 11, 5, 0]);
  assert.deepEqual(completion(targets, "TailFlow_SBI").totals, [0, 0, 15, 0]);
  assert.deepEqual(atlasCompletion(release.atlas, "vnext_eps004"), [170, 170]);
});

test("every seed is stricter than a median or a completed run", () => {
  const count = method => targets.filter(t => allPass(t.methods[method], n_seeds)).length;
  assert.equal(count("Cascade_vNext"), 1);
  assert.equal(count("Plain_NUTS"), 7);
  assert.equal(targets.filter(t => t.methods.Plain_NUTS.gate).length, 8);
});

test("missing diagnostics, failed or duplicate seeds cannot pass", () => {
  const good = { seed: [0, 1], status: ["ok", "ok"], max_rhat: [1, 1.01], divs: [0, 0] };
  assert.ok(allPass({seeds: good}, 2));
  assert.ok(!allPass({seeds: good}, 3));
  for (const change of [{seed: [0, 0]}, {max_rhat: [1, null]}, {divs: [0]}, {status: ["ok", "incomplete"]}]) {
    assert.ok(!allPass({seeds: {...good, ...change}}, 2));
  }
});

test("apin run.json adapter ingests single and multi-record payloads alongside schema 3 releases", () => {
  assert.equal(isApinRunPayload(release), false);
  assert.equal(normalizeRelease(release), release);

  const single = {
    id: "v3:cli:test1",
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "core",
    method: "defensive_is_bridge",
    method_summary: "Defensive mixture IS with bridge estimator.",
    s_exploratory: 1.0,
    s_standard: 0.933,
    s_precision: 0.767,
    primary_score: 0.933,
    wall_s_median: 0.5,
    evals_median: 2000,
    metrics: { target: "eight_schools", dim: 10, max_rhat: 1.004, divs: 0, min_ess: 400 },
  };
  assert.equal(isApinRunPayload(single), true);
  assert.equal(isApinRunPayload([single]), true);
  assert.equal(isApinRunPayload({ submissions: [single] }), true);

  const adapted = normalizeRelease(single);
  assert.equal(adapted.schema, 3);
  assert.equal(adapted.rev, "v3:cli:test1");
  assert.equal(adapted.source_format, "apin_run_json");
  assert.equal(adapted.paper_evals.n_targets, 1);
  assert.deepEqual(adapted.paper_evals.methods, ["defensive_is_bridge"]);
  const cell = adapted.paper_evals.targets[0].methods.defensive_is_bridge;
  assert.equal(cell.status, "ok");
  assert.equal(cell.gate, true);
  assert.equal(cell.ess_per_s, 800);
  assert.equal(cell.ess_per_kgrad, 200);
  assert.equal(cell.apin.primary_score, 0.933);
  assert.deepEqual(completion(adapted.paper_evals.targets, "defensive_is_bridge"), { totals: [1, 0, 0, 0], n: 1 });
  assert.equal(allPass(cell, 1), true);

  const second = {
    ...single,
    id: "v3:cli:test2",
    method: "claimed_only",
    primary_score: null,
    s_standard: null,
    claimed_primary_score: 0.75,
    claimed_wall_s: 1.2,
    metrics: undefined,
    claimed_metrics: { target: "eight_schools", dim: 10, max_rhat: 1.05, divs: 2 },
  };
  const multi = adaptApinRunRecords([single, second], { rev: "batch-1" });
  assert.equal(multi.rev, "batch-1");
  assert.equal(multi.paper_evals.n_targets, 1);
  assert.deepEqual(multi.paper_evals.methods, ["defensive_is_bridge", "claimed_only"]);
  assert.equal(multi.paper_evals.targets[0].methods.claimed_only.status, "unverified");
  assert.equal(multi.paper_evals.targets[0].methods.claimed_only.gate, false);
  assert.throws(() => normalizeRelease({ bogus: true }), /Unsupported benchmark JSON/);
});
