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
const v05 = require("../web/data/releases/v05_sota.json");
const manifest = require("../web/data/releases.json");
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
  // R-hat or divergences that were never recorded are null or absent, not 0
  assert.ok(!allPass({seeds: {seed: [0, 1], status: ["ok", "ok"], max_rhat: [null, null], divs: [null, null]}}, 2));
  assert.ok(!allPass({seeds: {seed: [0, 1], status: ["ok", "ok"]}}, 2));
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

test("v0.5 bake-off completion counts every run, with crashes and invalid draws in the last slot", () => {
  const { targets: bakeoff } = normalizeRelease(v05).paper_evals;
  assert.deepEqual(completion(bakeoff, "numenomics"), {totals: [42, 0, 0, 0], n: 42});
  assert.deepEqual(completion(bakeoff, "numenomics_gpu_t4"), {totals: [6, 0, 0, 0], n: 6});
  assert.deepEqual(completion(bakeoff, "nutpie"), {totals: [36, 0, 0, 6], n: 42});
  assert.deepEqual(completion(bakeoff, "numpyro"), {totals: [40, 0, 0, 2], n: 42});
  assert.deepEqual(completion(bakeoff, "walnutpie"), {totals: [42, 0, 0, 0], n: 42});
  assert.equal(bakeoff.length, 24);
  assert.deepEqual(bakeoff.filter(t => t.suite.startsWith("gpu-")).map(t => t.suite), ["gpu-T4/dev", "gpu-T4/val", "gpu-T4/holdout"]);
});

test("v0.5 cells complete to schema 3 with unmeasured diagnostics null, never passing or failing", () => {
  assert.equal(v05.source_format, "apin_sota_bakeoff");
  assert.equal(v05.schema, 3);
  assert.equal(v05.date, "2026-12-12");
  const { targets: bakeoff } = normalizeRelease(v05).paper_evals;
  const cpu = bakeoff[0].methods.numenomics;
  assert.equal(cpu.n, 2);
  assert.equal(cpu.ok_count, 2);
  assert.equal(cpu.status, "ok");
  assert.deepEqual(cpu.seeds.seed, [0, 1]);
  assert.deepEqual(cpu.seeds.divs, [null, null]);
  assert.deepEqual(cpu.seeds.max_rhat, [null, null]);
  assert.equal(cpu.divs, null);
  assert.equal(cpu.max_rhat, null);
  assert.equal(cpu.ess_per_s, null);
  assert.equal(cpu.ess_per_kgrad, null);
  assert.equal(cpu.mean_err, null);
  assert.equal(cpu.sd_err, null);
  assert.equal(cpu.sliced_w1, null);
  assert.equal(cpu.rhat_ok, 0);
  assert.equal(cpu.div_free, 0);
  assert.equal(cpu.ran, 2);
  assert.equal(cpu.gate, null);
  assert.equal(cpu.min_ess, 433.688);
  assert.equal(cpu.apin.bias_ess, 433.688);
  // the median is taken over the recorded seed times, as for any schema-3 cell
  assert.ok(Math.abs(cpu.time_s - (1.0026 + 0.7307) / 2) < 1e-12);
  assert.equal(cpu.evals, 146860.5);
  assert.equal(cpu.apin.rungs, "Precision×2");
  assert.equal(cpu.apin.routing_kernel, "MultiChartBridge×2");

  // evals == 0 is the "not recorded" sentinel, so those cells carry no per-seed evaluations
  const unrecorded = bakeoff[0].methods.cmdstan_diag_e;
  assert.equal(unrecorded.evals, null);
  assert.equal("evals" in unrecorded.seeds, false);

  // a crashed seed is counted, not dropped
  const partial = bakeoff.find(t => t.suite === "cpu-1/val" && t.target === "val_rotated_multidriver_funnel_16d").methods.numpyro;
  assert.deepEqual(partial.seeds.status, ["crash", "ok"]);
  assert.equal(partial.status, "incomplete");
  assert.equal(partial.ok_count, 1);

  // the GPU lane records case-level medians only
  const gpu = bakeoff.at(-1).methods.numenomics_gpu_t4;
  assert.equal(bakeoff.at(-1).dim, null);
  assert.deepEqual(gpu.seeds.status, ["ok", "ok"]);
  assert.deepEqual(gpu.seeds.time_s, [null, null]);
  assert.equal(gpu.time_s, 14.2454);
  assert.equal(gpu.max_rhat, 1.1362);
  assert.equal(gpu.gate, null);
  assert.equal(gpu.apin.arena, "posterior");

  // no seed of any cell can pass a gate that was never measured
  for (const t of bakeoff) for (const cell of Object.values(t.methods)) assert.equal(allPass(cell, 2), false);
  assert.equal(allPass(v05.paper_evals.targets[0].methods.numenomics, 2), false);
});

test("v0.5 ratios compare like with like on Bias-ESS and skip zero denominators", () => {
  const { targets: bakeoff, rel_summary } = v05.paper_evals;
  const cpu = bakeoff.filter(t => t.suite.startsWith("cpu-"));
  assert.ok(cpu.every(t => Object.keys(t.rel).every(k => k === "nutpie")));
  assert.ok(bakeoff.filter(t => t.suite.startsWith("gpu-")).every(t => Object.keys(t.rel).every(k => k === "blackjax_nuts_t4")));
  // nutpie produced no usable draw set on these models, so there is nothing to divide by
  const skipped = cpu.filter(t => !t.rel.nutpie).map(t => `${t.suite} ${t.target}`);
  assert.deepEqual(skipped, [
    "cpu-1/dev ill_cond_gaussian_100d",
    "cpu-1/holdout holdout_skew_anisotropic_64d",
    "cpu-8/dev ill_cond_gaussian_100d",
  ]);
  const first = cpu[0];
  // the ratio is taken from the unrounded Bias-ESS values, then rounded
  const fromRounded = first.methods.numenomics.min_ess / first.methods.nutpie.min_ess;
  assert.ok(Math.abs(first.rel.nutpie.min_ess / fromRounded - 1) < 1e-4);
  assert.equal(rel_summary.nutpie.min_ess.n, 18);
  assert.equal(rel_summary.blackjax_nuts_t4.min_ess.n, 3);
});

test("v0.5 friends split into 36 classical rows and 20 BNN predictions", () => {
  const f = normalizeRelease(v05).friends;
  assert.equal(f.n_classical, 4);
  assert.equal(f.n_nn, 3);
  assert.equal(f.classical.length, 36);
  assert.equal(f.nn_bnn.length, 20);
  // rows follow the plan's case order
  assert.deepEqual(f.classical_models, ["friends_few_group_j4", "friends_ordinal_j5_k4", "friends_hmetad_sdt", "friends_gp_lengthscale_funnel"]);
  assert.deepEqual(f.nn_datasets, ["friends_bnn_xor_moons", "friends_breast_cancer_bnn", "friends_digits_bnn"]);
  for (const model of f.classical_models) assert.equal(f.classical.filter(r => r.model === model).length, 9);
  // a ratio against nutpie only where nutpie produced a usable draw set
  assert.deepEqual(f.classical.filter(r => r.rel).map(r => r.model), ["friends_few_group_j4", "friends_ordinal_j5_k4", "friends_hmetad_sdt"]);
  assert.ok(f.classical.filter(r => r.rel).every(r => r.method === "numenomics" && r.rel.nutpie.min_ess > 0));
  const abstained = f.classical.find(r => r.model === "friends_gp_lengthscale_funnel" && r.method === "numenomics");
  assert.deepEqual(abstained.seeds.status, ["abstain", "abstain"]);
  assert.equal(abstained.status, "incomplete");
  const perDataset = Object.fromEntries(f.nn_datasets.map(d => [d, f.nn_bnn.filter(r => r.dataset === d).length]));
  assert.deepEqual(perDataset, {"friends_bnn_xor_moons": 7, "friends_breast_cancer_bnn": 7, "friends_digits_bnn": 6});
  for (const r of f.nn_bnn) {
    assert.equal(r.dim, null);
    assert.equal(r.model, r.dataset);
    for (const key of ["acc_pct", "nll", "elpd", "ece", "brier"]) assert.equal(typeof r[key], "number", `${r.dataset}/${r.method} ${key}`);
    assert.equal(typeof r.timeout, "boolean");
  }
});

test("release index defaults to the bake-off and archives the v0.3 releases intact", () => {
  assert.equal(manifest.default_rev, "v05_sota");
  assert.equal(manifest.baseline_rev, "9ed045a");
  assert.deepEqual(manifest.releases.map(r => r.rev), ["v05_sota", "9ed045a", "3c665b32", "bcddd967", "4527f33"]);
  const [current, ...archived] = manifest.releases;
  assert.equal(current.date, "2026-12-12");
  assert.equal(current.label, "Numenomics v0.5 — apin SOTA bake-off (Referee v2)");
  assert.equal(current.hardware_badge, "apin bake-off · cpu-1/cpu-8/GPU-T4");
  assert.equal(current.summary[0].headline, "48/48");
  assert.equal(current.summary[0].sub, "CPU 42/42 · GPU-T4 6/6");
  assert.deepEqual(current.summary, v05.summary);
  for (const r of archived) {
    assert.equal(r.archived, true);
    assert.ok(r.label.endsWith(" — archived pre-v0.5 (v0.3 dev)"), r.label);
    // an archived release keeps its own scoreboard, untouched
    assert.deepEqual(r.summary, require(`../web/data/releases/${r.rev}.json`).summary);
  }
  assert.equal(archived[0].label, "Cascade Symmetry-Quotient — archived pre-v0.5 (v0.3 dev)");
  assert.equal(archived[0].summary[0].headline, "1/29");
});
