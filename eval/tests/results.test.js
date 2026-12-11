const { test } = require("node:test");
const assert = require("node:assert/strict");
const { completion, allPass, atlasCompletion } = require("../web/results.js");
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
