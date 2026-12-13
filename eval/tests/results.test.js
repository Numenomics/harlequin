const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { createHash } = require("node:crypto");
const { test } = require("node:test");
const assert = require("node:assert/strict");
const {
  completion,
  allPass,
  atlasCompletion,
  isApinRunPayload,
  adaptApinRunRecords,
  normalizeRelease,
  restoreArchive,
  benchmarkRows,
  distribution,
  standing,
  winners,
  engineName,
  certified,
  iidLabel,
  iidSize,
} = require("../web/results.js");
function readArchive(rev) {
  const read = (name) => readFileSync(join(__dirname, "../web/data/releases", name), "utf8");
  const source = read(rev + ".json");
  return restoreArchive(source, JSON.parse(source).atlas.cell_files.map(read));
}
const release = JSON.parse(readArchive("9ed045a"));
const v05 = require("../web/data/releases/v05_sota.json");
const manifest = require("../web/data/releases.json");
const { targets, n_seeds } = release.paper_evals;

test("completion counts observed runs, including partial results and timeouts", () => {
  assert.deepEqual(completion(targets, "Cascade_vNext"), { totals: [40, 22, 10, 0], n: 72 });
  assert.equal(completion(targets, "Nutpie").n, 60);
  assert.deepEqual(
    completion(
      targets.filter((t) => t.locked_ood),
      "Cascade_vNext",
    ).totals,
    [8, 11, 5, 0],
  );
  assert.deepEqual(completion(targets, "TailFlow_SBI").totals, [0, 0, 15, 0]);
  assert.deepEqual(atlasCompletion(release.atlas, "vnext_eps004"), [170, 170]);
});

test("every seed is stricter than a median or a completed run", () => {
  const count = (method) => targets.filter((t) => allPass(t.methods[method], n_seeds)).length;
  assert.equal(count("Cascade_vNext"), 1);
  assert.equal(count("Plain_NUTS"), 7);
  assert.equal(targets.filter((t) => t.methods.Plain_NUTS.gate).length, 8);
});

test("missing diagnostics, failed or duplicate seeds cannot pass", () => {
  const good = { seed: [0, 1], status: ["ok", "ok"], max_rhat: [1, 1.01], divs: [0, 0] };
  assert.ok(allPass({ seeds: good }, 2));
  assert.ok(!allPass({ seeds: good }, 3));
  for (const change of [
    { seed: [0, 0] },
    { max_rhat: [1, null] },
    { divs: [0] },
    { status: ["ok", "incomplete"] },
  ]) {
    assert.ok(!allPass({ seeds: { ...good, ...change } }, 2));
  }
  // R-hat or divergences that were never recorded are null or absent, not 0
  assert.ok(
    !allPass(
      { seeds: { seed: [0, 1], status: ["ok", "ok"], max_rhat: [null, null], divs: [null, null] } },
      2,
    ),
  );
  assert.ok(!allPass({ seeds: { seed: [0, 1], status: ["ok", "ok"] } }, 2));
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
  assert.deepEqual(completion(adapted.paper_evals.targets, "defensive_is_bridge"), {
    totals: [1, 0, 0, 0],
    n: 1,
  });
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
  assert.deepEqual(completion(bakeoff, "numenomics"), { totals: [42, 0, 0, 0], n: 42 });
  assert.deepEqual(completion(bakeoff, "numenomics_gpu_t4"), { totals: [6, 0, 0, 0], n: 6 });
  assert.deepEqual(completion(bakeoff, "nutpie"), { totals: [36, 0, 0, 6], n: 42 });
  assert.deepEqual(completion(bakeoff, "numpyro"), { totals: [40, 0, 0, 2], n: 42 });
  assert.deepEqual(completion(bakeoff, "walnutpie"), { totals: [42, 0, 0, 0], n: 42 });
  assert.equal(bakeoff.length, 24);
  assert.deepEqual(
    bakeoff.filter((t) => t.suite.startsWith("gpu-")).map((t) => t.suite),
    ["gpu-T4/dev", "gpu-T4/val", "gpu-T4/holdout"],
  );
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
  assert.equal(cpu.min_ess, 433.68795909317714);
  assert.equal(cpu.apin.bias_ess, 433.68795909317714);
  // per_case has the exact median. The two seed times are rounded.
  assert.equal(cpu.time_s, 0.8666311285005577);
  assert.equal(cpu.apin.bias_ess_per_s, cpu.apin.bias_ess / cpu.time_s);
  assert.equal(cpu.evals, 146860.5);
  assert.equal(cpu.apin.rungs, "Precision×2");
  assert.equal(cpu.apin.routing_kernel, "MultiChartBridge×2");

  // evals == 0 is the "not recorded" sentinel, so those cells carry no per-seed evaluations
  const unrecorded = bakeoff[0].methods.cmdstan_diag_e;
  assert.equal(unrecorded.evals, null);
  assert.equal("evals" in unrecorded.seeds, false);

  // a crashed seed is counted, not dropped
  const partial = bakeoff.find(
    (t) => t.suite === "cpu-1/val" && t.target === "val_rotated_multidriver_funnel_16d",
  ).methods.numpyro;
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
  const cpu = bakeoff.filter((t) => t.suite.startsWith("cpu-"));
  assert.ok(cpu.every((t) => Object.keys(t.rel).every((k) => k === "nutpie")));
  assert.ok(
    bakeoff
      .filter((t) => t.suite.startsWith("gpu-"))
      .every((t) => Object.keys(t.rel).every((k) => k === "blackjax_nuts_t4")),
  );
  // nutpie produced no usable draw set on these models, so there is nothing to divide by
  const skipped = cpu.filter((t) => !t.rel.nutpie).map((t) => `${t.suite} ${t.target}`);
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
  assert.deepEqual(f.classical_models, [
    "friends_few_group_j4",
    "friends_ordinal_j5_k4",
    "friends_hmetad_sdt",
    "friends_gp_lengthscale_funnel",
  ]);
  assert.deepEqual(f.nn_datasets, [
    "friends_bnn_xor_moons",
    "friends_breast_cancer_bnn",
    "friends_digits_bnn",
  ]);
  for (const model of f.classical_models)
    assert.equal(f.classical.filter((r) => r.model === model).length, 9);
  // a ratio against nutpie only where nutpie produced a usable draw set
  assert.deepEqual(
    f.classical.filter((r) => r.rel).map((r) => r.model),
    ["friends_few_group_j4", "friends_ordinal_j5_k4", "friends_hmetad_sdt"],
  );
  assert.ok(
    f.classical.filter((r) => r.rel).every((r) => r.method === "numenomics" && r.rel.nutpie.min_ess > 0),
  );
  const abstained = f.classical.find(
    (r) => r.model === "friends_gp_lengthscale_funnel" && r.method === "numenomics",
  );
  assert.deepEqual(abstained.seeds.status, ["abstain", "abstain"]);
  assert.equal(abstained.status, "incomplete");
  const perDataset = Object.fromEntries(
    f.nn_datasets.map((d) => [d, f.nn_bnn.filter((r) => r.dataset === d).length]),
  );
  assert.deepEqual(perDataset, {
    friends_bnn_xor_moons: 7,
    friends_breast_cancer_bnn: 7,
    friends_digits_bnn: 6,
  });
  for (const r of f.nn_bnn) {
    assert.equal(r.dim, null);
    assert.equal(r.model, r.dataset);
    for (const key of ["acc_pct", "nll", "elpd", "ece", "brier"])
      assert.equal(typeof r[key], "number", `${r.dataset}/${r.method} ${key}`);
    assert.equal(typeof r.timeout, "boolean");
  }
});

test("release index defaults to the bake-off and archives the v0.3 releases intact", () => {
  assert.equal(manifest.default_rev, "v05_sota");
  assert.equal(manifest.baseline_rev, "9ed045a");
  assert.deepEqual(
    manifest.releases.map((r) => r.rev),
    ["v05_sota", "9ed045a", "3c665b32", "bcddd967", "4527f33"],
  );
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

test("every archive download reproduces the original JSON byte for byte", () => {
  const expected = {
    "9ed045a": "ec3c385e6b8842216c8d0cd403144156b67393f6a3d5b7477f028c78aa1efe9f",
    "3c665b32": "bc1a687fec7bbb8b87f346c724fb9303e1db326c4ba27cdff0327744996de087",
    bcddd967: "873678e2e7a68c486d04d4828363f997e7f7eb22339cc04a43435c5e73126863",
    "4527f33": "4de4170e19ca3d9fe955cb077d010ef5858750ffbaac6f3f7865d6d236646a8f",
  };
  for (const [rev, hash] of Object.entries(expected)) {
    assert.equal(createHash("sha256").update(readArchive(rev)).digest("hex"), hash);
  }
});

const good = { reliability: "ok", bias_ess: 40, wall_s: 5, rungs: "Standard×2" };
const failed = { ...good, reliability: "silent_fail", bias_ess: 100, wall_s: 1 };
const abstained = { ...failed, reliability: "abstain" };
test("iid@n uses the weaker seed for eligibility and shows both passes", () => {
  assert.deepEqual(
    ["Precision", "Standard", "Intermediate", "Exploratory", "none", "Fail"].map(iidSize),
    [1000, 250, 62, 15, 0, 0],
  );
  assert.equal(iidLabel({ rungs: "Precision×2" }), "iid@1000 ×2");
  assert.equal(iidLabel({ rungs: { none: 1, Standard: 1 } }), "iid@250 · Fail");
  assert.equal(iidLabel({ rungs: "none×2" }), "Fail ×2");
  assert.ok(!certified({ ...good, rungs: "none×1+Precision×1" }));
  assert.ok(!certified({ ...good, bias_ess: 2 }));
  assert.ok(!certified({ ...good, rungs: null }));
  assert.ok(certified(good));
});

test("unconditional quantiles include silent failures, abstentions and missing values", () => {
  const cells = [good, failed, abstained, { ...good, bias_ess: 60 }];
  assert.deepEqual(distribution(cells, "bias_ess"), {
    q1: 0,
    median: 20,
    q3: 45,
    pass250: 2,
    pass15: 2,
    fail: 1,
    abstain: 1,
  });
  assert.equal(distribution(cells, "wall_s").median, Infinity);
  assert.equal(distribution([good, good, failed], "wall_s").median, 5);
  assert.equal(distribution([failed, abstained], "wall_s").median, Infinity);
  assert.equal(distribution(cells, "bias_ess_per_1k_evals").median, 0);
  assert.equal(distribution(cells, "elpd").median, -Infinity);
  assert.equal(distribution(cells, "ece").median, Infinity);
});

test("optima exclude flagged results even on ties and require iid@62 for speed", () => {
  const row = {
    methods: {
      good,
      tied: { ...good },
      failed,
      abstained,
      fast: { ...good, rungs: "Exploratory×2", wall_s: 2, bias_ess: 20 },
    },
  };
  assert.deepEqual([...winners(row, "bias_ess")], ["good", "tied"]);
  assert.deepEqual([...winners(row, "wall_s")], ["good", "tied"]);
  assert.equal(winners({ methods: { failed, abstained } }, "bias_ess").size, 0);
  assert.equal(winners(row, "ece").size, 0);
  const tie = { methods: { good, failed: { ...failed, bias_ess: 40 } } };
  assert.deepEqual([...winners(tie, "bias_ess")], ["good"]);
});

test("real release retains all posterior cells and ranks engines independently of the displayed measure", () => {
  const all = benchmarkRows(v05);
  const cpu = all.filter((t) => t.lane === "cpu-1");
  assert.equal(cpu.length, 12);
  const ids = Object.keys(cpu[0].methods);
  const order = standing(cpu, ids, "bias_ess");
  assert.equal(order[0].id, "numenomics");
  assert.equal(order[0].pass250, 8);
  assert.equal(order[0].median, 113.61659445990125);
  assert.deepEqual(
    order.map((a) => a.id),
    standing(cpu, ids, "wall_s").map((a) => a.id),
  );
  const bnn = all.filter((t) => t.split === "bnn");
  assert.equal(bnn.length, 3);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).length, 27);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).filter((m) => m.predictive).length, 20);
  assert.equal(bnn[0].methods.numenomics.reliability, "abstain");
  assert.equal(all.filter((t) => t.suite === 2).length, 3);
  assert.equal(
    all.some((t) => t.lane === "cpu-8" && t.split === "holdout"),
    false,
  );
});

test("raw apin.run.v1 and GPU uploads preserve engine keys, rates and predictions", () => {
  const method = "numenomics:/content/numenomics/target/release/numenomics-worker";
  for (const id of [method, "numenomics", "numenomics_gpu_t4"]) assert.equal(engineName(id), "Cascade");
  const doc = {
    schema: "apin.run.v1",
    hardware_profile: "cpu-8",
    split: "applied",
    methods: [method],
    case_ids: ["custom_bnn"],
    per_case: {
      custom_bnn: {
        [method]: {
          bias_ess: { bias_ess: 17, worst_group: "rbf" },
          median_wall_s: 2,
          median_evals: 4000,
          rungs: { Standard: 2 },
          reliability: "ok",
          predictive_summary: { elpd: -13, ece: 0.23 },
        },
      },
    },
  };
  assert.ok(isApinRunPayload(doc));
  const m = benchmarkRows(doc)[0].methods.numenomics;
  assert.equal(m.bias_ess_per_s, 8.5);
  assert.equal(m.bias_ess_per_1k_evals, 4.25);
  assert.equal(m.predictive.elpd, -13);
  assert.equal(iidLabel(m), "iid@250 ×2");
  assert.throws(() => benchmarkRows({ ...doc, quarantined_shards: [0] }), /quarantined/);
  const gpu = benchmarkRows({
    schema_version: "v3.2-colab-gpu-t4",
    runs: [
      {
        method: "numenomics_gpu_t4",
        precision: "fp64",
        metrics: { cases: [{ case: "toy_2d", bias_ess: 50, wall_s: 2 }] },
      },
    ],
  });
  assert.equal(gpu[0].methods.numenomics_gpu_t4.bias_ess_per_s, 25);
  assert.equal(gpu[0].methods.numenomics_gpu_t4.precision, "fp64");
});

test("adaptApinRunRecords aggregates repeated seeds and separates hardware profiles", () => {
  const base = {
    arena: "posterior",
    output_contract: "distribution",
    access_contract: "blackbox",
    workload: "single",
    hardware_profile: "cpu-1",
    suite: "core",
    method: "defensive_is_bridge",
    primary_score: 0.9,
    wall_s_median: 0.5,
    metrics: { target: "eight_schools", dim: 10, max_rhat: 1.004, divs: 0, min_ess: 400 },
  };
  const seed15 = { ...base, id: "r15", seed: 15, primary_score: 0.2 };
  const seed16 = {
    ...base,
    id: "r16",
    seed: 16,
    primary_score: 0.8,
    status: "timeout",
    wall_s_median: 10.0,
    metrics: { target: "eight_schools", dim: 10, status: "timeout", max_rhat: null, divs: null, min_ess: null },
  };
  const gpuRun = {
    ...base,
    id: "r_gpu",
    seed: 15,
    hardware_profile: "gpu-T4",
    wall_s_median: 0.2,
  };

  const adapted = adaptApinRunRecords([seed15, seed16, gpuRun], { rev: "multi-seed-hw" });
  const reversed = adaptApinRunRecords([seed16, seed15, gpuRun], { rev: "multi-seed-hw" });
  assert.equal(adapted.paper_evals.n_targets, 2);
  assert.equal(adapted.paper_evals.n_seeds, 2);

  const cpuTarget = adapted.paper_evals.targets.find((t) => t.suite === "cpu-1/core");
  const gpuTarget = adapted.paper_evals.targets.find((t) => t.suite === "gpu-T4/core");
  assert.ok(cpuTarget, "expected cpu-1/core target");
  assert.ok(gpuTarget, "expected gpu-T4/core target");
  assert.equal(cpuTarget.target, "eight_schools (cpu-1)");
  assert.equal(gpuTarget.target, "eight_schools (gpu-T4)");

  const cpuCell = cpuTarget.methods.defensive_is_bridge;
  const cpuCellRev = reversed.paper_evals.targets.find((t) => t.suite === "cpu-1/core").methods.defensive_is_bridge;
  assert.equal(cpuCell.n, 2);
  assert.equal(cpuCell.ok_count, 1);
  assert.equal(cpuCell.timeout_count, 1);
  assert.equal(cpuCell.status, "incomplete");
  assert.equal(cpuCell.apin.primary_score, 0.5);
  assert.equal(cpuCellRev.apin.primary_score, 0.5);
  assert.deepEqual(cpuCell.seeds.seed, [15, 16]);
  assert.deepEqual(cpuCell.seeds.status, ["ok", "timeout"]);

  const gpuCell = gpuTarget.methods.defensive_is_bridge;
  assert.equal(gpuCell.n, 1);
  assert.equal(gpuCell.time_s, 0.2);
  assert.deepEqual(gpuCell.seeds.seed, [15]);
});
