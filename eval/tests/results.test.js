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
  measure,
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
const v05PrismSbi = require("../web/data/releases/v05_prism_sbi.json");
const v05PfnPpd = require("../web/data/releases/v05_pfn_ppd.json");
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
  assert.deepEqual(completion(bakeoff, "numenomics"), { totals: [48, 0, 0, 0], n: 48 });
  assert.deepEqual(completion(bakeoff, "numenomics_gpu_t4"), { totals: [6, 0, 0, 0], n: 6 });
  assert.deepEqual(completion(bakeoff, "nutpie"), { totals: [48, 0, 0, 0], n: 48 });
  assert.deepEqual(completion(bakeoff, "numpyro"), { totals: [48, 0, 0, 0], n: 48 });
  assert.deepEqual(completion(bakeoff, "walnutpie"), { totals: [48, 0, 0, 0], n: 48 });
  assert.equal(bakeoff.length, 27);
  assert.deepEqual(
    bakeoff.filter((t) => t.suite.startsWith("gpu-")).map((t) => t.suite),
    ["gpu-T4/dev", "gpu-T4/val", "gpu-T4/holdout"],
  );
});

test("v0.5 cells complete to schema 3 with unmeasured diagnostics null, never passing or failing", () => {
  assert.equal(v05.source_format, "apin_sota_bakeoff");
  assert.equal(v05.schema, 3);
  assert.equal(v05.date, "2026-12-14");
  const norm = normalizeRelease(v05);
  const { targets: bakeoff } = norm.paper_evals;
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
  assert.equal(cpu.min_ess, 380.31017596469854);
  assert.equal(cpu.apin.bias_ess, 380.31017596469854);
  // per_case has the exact median. The two seed times are rounded.
  assert.equal(cpu.time_s, 0.2884349914966151);
  assert.equal(cpu.apin.bias_ess_per_s, cpu.apin.bias_ess / cpu.time_s);
  assert.equal(cpu.evals, 159408);
  assert.equal(cpu.apin.rungs, "Precision×2");
  assert.equal(cpu.apin.routing_kernel, "MultiChartBridge×2");

  // evals == 0 is the "not recorded" sentinel, so those cells carry no per-seed evaluations
  const unrecorded = bakeoff[0].methods.pathfinder;
  assert.equal(unrecorded.evals, null);
  assert.equal("evals" in unrecorded.seeds, false);
  assert.equal(bakeoff[0].methods.cmdstan_diag_e.evals, 19866);
  assert.equal("evals" in bakeoff[0].methods.cmdstan_diag_e.seeds, true);

  // a timed-out seed is counted, not dropped, and its 0 sentinel never halves the measured seed's count
  const partial = norm.friends.bnn_posterior.find(
    (r) => r.model === "friends_breast_cancer_bnn" && r.method === "cmdstan_dense_e",
  );
  assert.deepEqual(partial.seeds.status, ["timeout", "ok"]);
  assert.equal(partial.status, "incomplete");
  assert.equal(partial.ok_count, 1);
  assert.deepEqual(partial.seeds.evals, [null, 4909870]);
  assert.equal(partial.evals, 4909873);
  assert.equal(partial.apin.evals, 4909873);
  assert.equal(partial.apin.median_grad_evals, 4909873);
  assert.equal(partial.apin.evals_source, "cmdstan_leapfrog_csv");

  // SMC preserves separate gradient and density counts alongside total evaluations
  const smc = bakeoff[0].methods.blackjax_smc;
  assert.equal(smc.apin.evals_source, "sampler_steps");
  assert.ok(smc.apin.median_grad_evals > 0 && smc.apin.median_density_evals > 0);
  assert.equal(smc.apin.evals, smc.apin.median_grad_evals + smc.apin.median_density_evals);

  // negative evaluation sentinels normalize to null and never yield a negative rate
  const negAdapted = normalizeRelease({
    schema: "apin.run.v1",
    hardware_profile: "cpu-1",
    split: "dev",
    case_ids: ["toy_2d"],
    methods: ["nutpie"],
    per_case: {
      toy_2d: {
        nutpie: {
          bias_ess: { bias_ess: 120, worst_group: "mean" },
          median_wall_s: 1.5,
          median_evals: -1,
          median_grad_evals: -1,
          rungs: { Standard: 2 },
          median_n_rel: 250,
          reliability: "ok",
        },
      },
    },
  });
  const negCell = negAdapted.paper_evals.targets[0].methods.nutpie;
  assert.equal(negCell.evals, null);
  assert.equal(negCell.apin.evals, null);
  assert.equal(negCell.apin.bias_ess_per_1k_evals, null);

  // benchmarkRows() also normalizes schema-3 bake-off releases before extracting dashboard cells
  const negRows = benchmarkRows({
    schema: 3,
    source_format: "apin_sota_bakeoff",
    paper_evals: {
      targets: [
        {
          suite: "cpu-1/dev",
          target: "toy_2d",
          dim: 2,
          methods: {
            nutpie: {
              seeds: { status: ["ok", "ok"], time_s: [1, 1], evals: [-1, -1], divs: [null, null], max_rhat: [null, null] },
              min_ess: 120,
              apin: {
                bias_ess: 120,
                wall_s: 1,
                evals: -1,
                bias_ess_per_s: 120,
                bias_ess_per_1k_evals: -120000,
                rungs: "Standard×2",
                reliability: "ok",
              },
            },
          },
        },
      ],
    },
  });
  assert.equal(negRows[0].methods.nutpie.evals, null);
  assert.equal(negRows[0].methods.nutpie.bias_ess_per_1k_evals, null);
  assert.equal(measure(negRows[0].methods.nutpie, "bias_ess_per_1k_evals"), null);
  assert.equal(distribution([negRows[0].methods.nutpie], "bias_ess_per_1k_evals").median, 0);

  // the GPU lane records case-level medians only
  const gpu = bakeoff.at(-1).methods.numenomics_gpu_t4;
  assert.equal(bakeoff.at(-1).dim, null);
  assert.deepEqual(gpu.seeds.status, ["ok", "ok"]);
  assert.deepEqual(gpu.seeds.time_s, [null, null]);
  assert.equal(gpu.time_s, 24.4985);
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
  // passive metering allows nutpie to complete all 24 CPU models
  const skipped = cpu.filter((t) => !t.rel.nutpie).map((t) => `${t.suite} ${t.target}`);
  assert.deepEqual(skipped, []);
  const first = cpu[0];
  // the ratio is taken from the unrounded Bias-ESS values, then rounded
  const fromRounded = first.methods.numenomics.min_ess / first.methods.nutpie.min_ess;
  assert.ok(Math.abs(first.rel.nutpie.min_ess / fromRounded - 1) < 1e-4);
  assert.equal(rel_summary.nutpie.min_ess.n, 24);
  assert.equal(rel_summary.blackjax_nuts_t4.min_ess.n, 3);
});

test("v0.5 friends split into 36 classical rows and 21 BNN predictions", () => {
  const f = normalizeRelease(v05).friends;
  assert.equal(f.n_classical, 4);
  assert.equal(f.n_nn, 3);
  assert.equal(f.classical.length, 36);
  assert.equal(f.nn_bnn.length, 21);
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
  // a ratio against nutpie on every classical model where both produced usable draw sets
  assert.deepEqual(
    f.classical.filter((r) => r.rel).map((r) => r.model),
    ["friends_few_group_j4", "friends_ordinal_j5_k4", "friends_hmetad_sdt", "friends_gp_lengthscale_funnel"],
  );
  assert.ok(
    f.classical.filter((r) => r.rel).every((r) => r.method === "numenomics" && r.rel.nutpie.min_ess > 0),
  );
  const gpFunnel = f.classical.find(
    (r) => r.model === "friends_gp_lengthscale_funnel" && r.method === "numenomics",
  );
  assert.deepEqual(gpFunnel.seeds.status, ["ok", "ok"]);
  assert.equal(gpFunnel.status, "ok");
  const perDataset = Object.fromEntries(
    f.nn_datasets.map((d) => [d, f.nn_bnn.filter((r) => r.dataset === d).length]),
  );
  assert.deepEqual(perDataset, {
    friends_bnn_xor_moons: 9,
    friends_breast_cancer_bnn: 9,
    friends_digits_bnn: 3,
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
  assert.equal(current.date, "2026-12-14");
  assert.equal(current.label, "Numenomics v0.5 — apin SOTA bake-off (Referee v2)");
  assert.equal(current.hardware_badge, "apin bake-off · cpu-1/cpu-8/GPU");
  assert.equal(current.summary[0].headline, "54/54");
  assert.equal(current.summary[0].sub, "CPU 48/48 · GPU 6/6");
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
  assert.equal(order[0].pass250, 9);
  assert.equal(order[0].median, 139.35388832820715);
  assert.deepEqual(
    order.map((a) => a.id),
    standing(cpu, ids, "wall_s").map((a) => a.id),
  );
  const bnn = all.filter((t) => t.split === "bnn");
  assert.equal(bnn.length, 3);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).length, 27);
  assert.equal(bnn.flatMap((t) => Object.values(t.methods)).filter((m) => m.predictive).length, 21);
  assert.equal(bnn[0].methods.numenomics.reliability, "ok");
  assert.equal(all.filter((t) => t.suite === 2).length, 3);
  assert.equal(
    all.some((t) => t.lane === "cpu-8" && t.split === "holdout"),
    true,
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

test("Prism SBI & Amortized suite retains all 20 tasks, penalizes timeouts unconditionally, and supports raw uploads", () => {
  assert.equal(v05.prism_sbi_file, "v05_prism_sbi.json");
  const sbiAll = benchmarkRows({ ...v05, prism_sbi: v05PrismSbi }).filter((r) => r.suite === 3);
  assert.equal(sbiAll.length, 20);
  const sbiOnly = sbiAll.filter((r) => r.track === "sbi");
  const amortOnly = sbiAll.filter((r) => r.track === "amortized");
  assert.equal(sbiOnly.length, 15);
  assert.equal(amortOnly.length, 5);
  assert.equal(sbiOnly.filter((r) => r.split === "dev").length, 8);
  assert.equal(sbiOnly.filter((r) => r.split === "holdout").length, 5);
  assert.equal(sbiOnly.filter((r) => r.split === "frontier").length, 2);
  assert.equal(amortOnly.filter((r) => r.split === "frontier").length, 2);
  assert.equal(engineName("prism"), "Prism");
  assert.equal(engineName("bf_flow_matching"), "BF Flow");
  assert.equal(engineName("sbi_npe_nsf"), "sbi NPE");

  const ids = Object.keys(sbiOnly[0].methods);
  assert.equal(ids.length, 15);
  const order = standing(sbiOnly, ids, "energy_score");
  assert.equal(order[0].id, "prism");
  assert.equal(order[0].pass15, 15);
  assert.equal(order[0].fail, 0);
  const amortOrder = standing(amortOnly, Object.keys(amortOnly[0].methods), "energy_score");
  assert.deepEqual(
    amortOrder.slice(0, 2).map((r) => r.id).sort(),
    ["bf_coupling_spline_oracle_polished", "prism"],
  );
  assert.equal(amortOrder.find((r) => r.id === "prism").pass15, 5);
  assert.equal(amortOrder.find((r) => r.id === "prism").fail, 0);
  // Standing order stays invariant across selected SBI measures
  assert.deepEqual(
    order.map((a) => a.id),
    standing(sbiOnly, ids, "infer_ms").map((a) => a.id),
  );
  // Sample-only methods report null log q rather than -Infinity when every cell lacks a closed-form density
  const fmpeLogQ = distribution(
    sbiOnly.map((r) => r.methods.sbi_fmpe),
    "heldout_log_q",
  );
  assert.equal(fmpeLogQ.median, null);
  // Coverage winners choose the completed engine closest to nominal 0.90
  const covWin = winners(
    {
      methods: {
        over: { sbi: true, status: "ok", coverage_90: 0.99 },
        exact: { sbi: true, status: "ok", coverage_90: 0.902 },
        timed_out: { sbi: true, status: "timeout", coverage_90: 0.9 },
      },
    },
    "coverage_90",
  );
  assert.deepEqual([...covWin], ["exact"]);

  // Direct upload of multi-budget and multi-seed prism.sbi_bench.v2 preserves each budget lane and aggregates seeds
  const uploaded = benchmarkRows({
    schema_version: "prism.sbi_bench.v2",
    hardware: { gpu: "NVIDIA GeForce RTX 5090" },
    track_a_sbi: [
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 0,
        n_sim: 1000,
        mean_energy_score: 0.31,
        es_skill: 0.45,
      },
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 1,
        n_sim: 1000,
        mean_energy_score: 0.29,
        es_skill: 0.49,
      },
      {
        family_id: "two_moons",
        split: "dev",
        method_id: "prism",
        status: "ok",
        seed: 0,
        n_sim: 5000,
        mean_energy_score: 0.21,
        es_skill: 0.62,
      },
    ],
  });
  assert.equal(uploaded.length, 2);
  assert.deepEqual(
    uploaded.map((r) => r.lane),
    ["RTX 5090 · N = 1,000", "RTX 5090 · N = 5,000"],
  );
  assert.equal(uploaded[0].methods.prism.n_seeds, 2);
  assert.ok(Math.abs(uploaded[0].methods.prism.energy_score - 0.3) < 1e-12);
  assert.equal(uploaded[1].methods.prism.energy_score, 0.21);
});

test("PFN & PPD suite retains all 14 paired families, distinguishes ∞ from missing densities, and supports uploads", () => {
  assert.equal(v05.pfn_ppd_file, "v05_pfn_ppd.json");
  const pfnAll = benchmarkRows({ ...v05, prism_sbi: v05PrismSbi, pfn_ppd: v05PfnPpd }).filter((r) => r.suite === 4);
  assert.equal(pfnAll.length, 14);
  const declared = pfnAll.filter((r) => r.track !== "blind");
  const blind = pfnAll.filter((r) => r.track === "blind");
  assert.equal(declared.length, 10);
  assert.equal(blind.length, 4);
  assert.equal(engineName("NumenomicsPFN"), "PFN v2");
  assert.equal(engineName("NumenomicsPFNAuto"), "PFN Auto");
  assert.equal(engineName("PriorLabsTabPFNV2"), "TabPFN v2");

  const declIds = Object.keys(declared[0].methods);
  assert.equal(declIds.length, 9);
  const order = standing(declared, declIds, "energy_score");
  assert.deepEqual(
    new Set(order.slice(0, 2).map((a) => a.id)),
    new Set(["NumenomicsPFN", "NumenomicsPFNDyadic"]),
  );
  assert.equal(order[0].pass15, 10);
  assert.equal(order[1].pass15, 10);

  // Analytical Grade-A Bayes Oracle is a reference column and never claims contender winner badges
  const gradeARow = declared.find((r) => r.grade === "A");
  assert.equal(gradeARow.methods.ExactBayesOracle.oracle_ref, true);
  assert.equal(winners(gradeARow, "joint_nll").has("ExactBayesOracle"), false);

  // Sample-only particle methods report null joint_nll median rather than +Infinity
  const hmcJnll = distribution(
    declared.map((r) => r.methods.NumPyHMC),
    "joint_nll",
  );
  assert.equal(hmcJnll.median, null);

  // Duplicate-site latent targets omit ambient densities without turning blind medians infinite
  const autoBlindJnll = distribution(
    blind.map((r) => r.methods.NumenomicsPFNAuto),
    "joint_nll",
  );
  assert.ok(Number.isFinite(autoBlindJnll.median));

  // Direct upload of pfn_ppd.sota.v1 creates suite-4 rows
  const uploadedPfn = benchmarkRows({
    schema_version: "pfn_ppd.sota.v1",
    family_meta: {
      pfn_nig_v1: {
        track: "declared",
        split: "dev",
        grade: "A",
        binary: false,
        latent: false,
        has_decision: false,
        n_context: 48,
        n_queries: 8,
        feature_dim: 4,
      },
    },
    sota_k10_rows: [
      {
        family: "pfn_nig_v1",
        split: "dev",
        grade: "A",
        method: "NumenomicsPFN",
        k: 10,
        failures: 0,
        energy: 0.91,
        joint_nll: 1.42,
        marginal_crps: 0.58,
        cov90: 0.9,
        warm_ms: 0.45,
      },
    ],
    blind_rows: [],
  });
  assert.equal(uploadedPfn.length, 1);
  assert.equal(uploadedPfn[0].suite, 4);
  assert.equal(uploadedPfn[0].methods.NumenomicsPFN.energy_score, 0.91);

  // Both MMM families expose counterfactual decision scores, and infinite excess_nll is preserved
  for (const mmmId of ["pfn_mmm_grid_v1", "pfn_mmm_v1"]) {
    const mmmRow = declared.find((r) => r.target === mmmId);
    assert.equal(mmmRow.has_decision, true);
    assert.equal(mmmRow.methods.NumenomicsPFN.no_decision, false);
    assert.ok(Number.isFinite(mmmRow.methods.NumenomicsPFN.decision_crps));
  }
  const bmaRow = declared.find((r) => r.target === "pfn_bma_v1");
  assert.equal(bmaRow.methods.PriorLabsTabPFNBalanced.joint_nll_infinite, true);
  assert.equal(bmaRow.methods.PriorLabsTabPFNBalanced.excess_nll_infinite, true);

  // Direct upload of apin.pfn_ppd.v1 summaries/rows creates suite-4 rows and infers has_decision
  const uploadedApinPfn = benchmarkRows({
    schema_version: "apin.pfn_ppd.v1",
    reports: [
      {
        method_id: "NumenomicsPFN",
        suite: ["pfn_mmm_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.97,
        joint_nll_per_response: 0.51,
        marginal_crps: 0.24,
        decision_crps: 0.059,
        coverage: { "0.9": 0.9 },
        warm_seconds: 0.02,
      },
      {
        method_id: "DiagonalPFN",
        suite: ["pfn_mmm_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.98,
        joint_nll_per_response: 0.53,
        marginal_crps: 0.25,
        coverage: { "0.9": 0.89 },
        warm_seconds: 0.002,
      },
      {
        method_id: "BalancedCoupling",
        suite: ["pfn_robust_v1"],
        grade: "C",
        k: 10,
        failures: 0,
        energy: 0.85,
        joint_nll_per_response: 1.01,
        marginal_crps: 0.31,
        coverage: { "0.9": 0.91 },
        warm_seconds: 0.003,
      },
      {
        method_id: "PriorLabsTabPFNBalanced",
        suite: ["pfn_bma_v1"],
        grade: "A",
        k: 10,
        failures: 0,
        energy: 5.42,
        infinite_fields: { joint_nll: "+inf", excess_nll: "+inf" },
        marginal_crps: 2.47,
        coverage: { "0.9": 0.275 },
        warm_ms: 307.7,
      },
    ],
  });
  assert.equal(uploadedApinPfn.length, 3);
  assert.equal(uploadedApinPfn[0].has_decision, true);
  assert.deepEqual(Object.keys(uploadedApinPfn[0].methods), ["NumenomicsPFN", "DiagonalPFN"]);
  assert.ok(Math.abs(uploadedApinPfn[0].methods.NumenomicsPFN.infer_ms - 20) < 1e-9);
  assert.deepEqual(Object.keys(uploadedApinPfn[1].methods), ["BalancedCoupling"]);
  assert.equal(uploadedApinPfn[1].methods.BalancedCoupling.energy_score, 0.85);
  assert.equal(uploadedApinPfn[2].methods.PriorLabsTabPFNBalanced.excess_nll_infinite, true);
});

test("Suite 3 optimizes all six measures across both rosters without awarding the control", () => {
  const rows = benchmarkRows({ ...v05, prism_sbi: v05PrismSbi }).filter((r) => r.suite === 3);
  assert.match(engineName("prior_only_control"), /control/i);
  assert.equal(engineName("amortized_npe"), "Ridge Gaussian");
  assert.equal(engineName("amortized_npe_oracle_polished"), "Ridge Gaussian+");
  const loss = {
    energy_score: (v) => v,
    es_skill: (v) => -v,
    heldout_log_q: (v) => -v,
    ref_c2st: (v) => v,
    coverage_90: (v) => Math.abs(v - 0.9),
    infer_ms: (v) => v,
  };
  let noRef = 0;
  for (const row of rows) {
    assert.equal(Object.keys(row.methods).length, row.track === "sbi" ? 15 : 21);
    for (const [key, score] of Object.entries(loss)) {
      const entries = Object.entries(row.methods)
        .filter(([id, m]) => id !== "prior_only_control" && m.status === "ok" && Number.isFinite(m[key]))
        .map(([id, m]) => [id, score(m[key])]);
      const optimum = Math.min(...entries.map(([, v]) => v));
      const expected = new Set(entries.filter(([, v]) => v <= optimum + 1e-12).map(([id]) => id));
      assert.deepEqual(winners(row, key), expected, row.target + " " + key);
      if (!expected.size) {
        assert.equal(key, "ref_c2st");
        noRef++;
      }
    }
  }
  assert.equal(noRef, 9);
  assert.deepEqual(winners({ methods: { prior_only_control: rows[0].methods.prior_only_control } }, "infer_ms"), new Set());
});

test("C2ST medians omit no-reference targets but penalize failures on measured targets", () => {
  const rows = benchmarkRows({ ...v05, prism_sbi: v05PrismSbi }).filter((r) => r.suite === 3);
  const cell = (target, id) => rows.find((r) => r.target === target).methods[id];
  const missing = cell("ddm_varn", "prism");
  const skipped = cell("frontier_ill_posed_inverse_64d", "sbi_simformer");
  const valid = cell("two_moons", "prism");
  const timeout = { ...valid, status: "timeout" };
  assert.equal(skipped.status, "skipped");
  assert.equal(distribution([missing], "ref_c2st").median, null);
  assert.equal(distribution([valid, missing], "ref_c2st").median, valid.ref_c2st);
  assert.equal(distribution([skipped], "ref_c2st").median, Infinity);
  assert.equal(distribution([timeout], "ref_c2st").median, Infinity);
  assert.equal(distribution([valid, missing, timeout], "ref_c2st").median, Infinity);
  assert.equal(distribution([timeout], "heldout_log_q").median, -Infinity);
  assert.equal(distribution([cell("amortized_slcp_5d", "prism")], "heldout_log_q").median, null);
});

test("Lighthouse Frontier preserves track, budgets and protocol metadata through upload", () => {
  const task = { family_id: "new", method_id: "prism", status_kind: "timeout", split: "frontier" };
  const upload = {
    schema_version: "prism.lighthouse.v1",
    n_sim: 12000,
    timeout_policy: { mode: "unconstrained" },
    oracle_polisher: "adaptive",
    tiers: ["frontier"],
    lighthouse: {
      track_a_sbi: [task],
      track_c_amortized: [{ ...task, family_id: "oracle", n_sim: 24000 }],
    },
  };
  const rows = benchmarkRows(upload);
  assert.deepEqual(rows.map(({ split, track, protocol }) => [split, track, protocol.n_sim]), [
    ["frontier", "sbi", 12000],
    ["frontier", "amortized", 24000],
  ]);
  assert.equal(rows[0].methods.prism.status, "timeout");
  for (const k of ["timeout_policy", "oracle_polisher", "tiers"])
    assert.deepEqual(rows[1].protocol[k], upload[k]);
});
