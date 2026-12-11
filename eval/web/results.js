/* Release schema 3. Count observed runs separately from model-level medians. */
const EvalResults = {
  completion(targets, method) {
    const totals = [0, 0, 0, 0];
    for (const target of targets) {
      for (const status of target.methods[method]?.seeds.status ?? []) {
        const i = ["ok", "incomplete", "timeout"].indexOf(status);
        totals[i < 0 ? 3 : i]++;
      }
    }
    return { totals, n: totals.reduce((a, b) => a + b, 0) };
  },

  allPass({ seeds }, expected) {
    return expected > 0 && seeds.status.length === expected &&
      new Set(seeds.seed).size === expected &&
      seeds.status.every((status, i) => status === "ok" &&
        Number.isFinite(seeds.max_rhat[i]) && seeds.max_rhat[i] <= 1.01 && seeds.divs[i] === 0);
  },

  atlasCompletion(atlas, method) {
    const cells = atlas.targets.map(t => atlas.cells[t][method]).filter(Boolean);
    return ["ok_count", "n"].map(k => cells.reduce((sum, c) => sum + c[k], 0));
  },
};
if (typeof module !== "undefined") module.exports = EvalResults;
