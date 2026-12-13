/* Release schema 3 + apin run.json adapter.
 * Count observed runs separately from model-level medians, and adapt
 * Numenomics/apin run.json records into the schema-3 viewer shape.
 * Lean bake-off releases (source_format "apin_sota_bakeoff") are completed to
 * the same shape here, so an unmeasured diagnostic is null, never a pass or a
 * fail. */
const EvalResults = (() => {
  const finiteNum = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

  const median = (vals) => {
    const clean = vals.filter((v) => v !== null && v !== undefined && Number.isFinite(v)).sort((a, b) => a - b);
    if (!clean.length) return null;
    const mid = clean.length >> 1;
    return clean.length % 2 ? clean[mid] : (clean[mid - 1] + clean[mid]) / 2;
  };

  const BAKEOFF_FORMAT = "apin_sota_bakeoff";

  function isApinRecord(obj) {
    return Boolean(
      obj &&
      typeof obj === "object" &&
      !Array.isArray(obj) &&
      obj.schema !== 3 &&
      typeof obj.method === "string" &&
      obj.method.trim() &&
      (typeof obj.arena === "string" || typeof obj.output_contract === "string")
    );
  }

  function extractApinRecords(data) {
    if (Array.isArray(data) && data.length > 0 && data.every(isApinRecord)) return data;
    if (isApinRecord(data)) return [data];
    if (data && typeof data === "object" && data.schema !== 3) {
      const list = data.records ?? data.submissions ?? data.runs;
      if (Array.isArray(list) && list.length > 0 && list.every(isApinRecord)) return list;
    }
    throw new Error("Expected an apin run.json record, array of records, or { records | submissions | runs } envelope");
  }

  function isApinRunPayload(data) {
    try {
      return extractApinRecords(data).length > 0;
    } catch {
      return false;
    }
  }

  // Per-seed arrays of one cell: every diagnostic, null where a seed has none.
  function seedsFromArrays(s) {
    const n = s.status.length;
    const numArr = (key) => Array.from({ length: n }, (_, i) => finiteNum(s[key]?.[i]));
    return {
      seed: Array.from({ length: n }, (_, i) => (Number.isInteger(s.seed?.[i]) ? s.seed[i] : i)),
      status: s.status.map((st) => (typeof st === "string" ? st : "ok")),
      time_s: numArr("time_s"),
      evals: numArr("evals"),
      divs: numArr("divs"),
      max_rhat: numArr("max_rhat"),
      min_ess: numArr("min_ess"),
      ess_per_s: numArr("ess_per_s"),
      mean_err: numArr("mean_err"),
      sd_err: numArr("sd_err"),
      sliced_w1: numArr("sliced_w1"),
      ess_per_kgrad: numArr("ess_per_kgrad"),
    };
  }

  // One recorded run: the same arrays, of length one.
  function seedsFromRecord(rec, metrics) {
    const timeS = finiteNum(rec.wall_s_median ?? rec.claimed_wall_s ?? metrics.time_s ?? metrics.wall_s);
    const evals = finiteNum(rec.evals_median ?? metrics.evals ?? metrics.evals_median);
    const minEss = finiteNum(metrics.min_ess ?? metrics.bulk_min_ess);
    const essPerS = finiteNum(metrics.ess_per_s) ?? (minEss !== null && timeS !== null && timeS > 0 ? minEss / timeS : null);
    const essPerKgrad = finiteNum(metrics.ess_per_kgrad) ?? (minEss !== null && evals !== null && evals > 0 ? minEss / (evals / 1000) : null);
    const rawStatus = metrics.status ?? rec.status;
    const status = typeof rawStatus === "string"
      ? rawStatus
      : (rec.primary_score !== undefined && rec.primary_score !== null) || (rec.s_standard !== undefined && rec.s_standard !== null)
        ? "ok"
        : "unverified";
    return {
      seed: [0],
      status: [status],
      time_s: [timeS],
      evals: [evals],
      divs: [finiteNum(metrics.divs ?? metrics.n_divergences)],
      max_rhat: [finiteNum(metrics.max_rhat)],
      min_ess: [minEss],
      ess_per_s: [essPerS],
      mean_err: [finiteNum(metrics.mean_err ?? metrics.mean_err_max)],
      sd_err: [finiteNum(metrics.sd_err ?? metrics.sd_err_max)],
      sliced_w1: [finiteNum(metrics.sliced_w1)],
      ess_per_kgrad: [essPerKgrad],
    };
  }

  // Count observed runs separately from the medians of their diagnostics. A
  // gate needs both R-hat and divergences; without either it is null.
  function summarizeSeeds(seeds) {
    const n = seeds.status.length;
    const okCount = seeds.status.filter((x) => x === "ok").length;
    const timeoutCount = seeds.status.filter((x) => x === "timeout").length;
    const incompleteCount = seeds.status.filter((x) => x === "incomplete").length;
    const unverifiedCount = seeds.status.filter((x) => x === "unverified").length;
    const status = timeoutCount === n
      ? "timeout"
      : okCount === n
        ? "ok"
        : unverifiedCount === n || (okCount + unverifiedCount === n && unverifiedCount > 0)
          ? "unverified"
          : "incomplete";

    const maxRhat = median(seeds.max_rhat);
    const divs = median(seeds.divs);
    const ran = seeds.status.filter((x) => x !== "timeout").length;
    return {
      n,
      ok_count: okCount,
      timeout_count: timeoutCount,
      incomplete_count: incompleteCount,
      unverified_count: unverifiedCount,
      status,
      seeds,
      time_s: median(seeds.time_s),
      evals: median(seeds.evals),
      divs,
      max_rhat: maxRhat,
      min_ess: median(seeds.min_ess),
      ess_per_s: median(seeds.ess_per_s),
      mean_err: median(seeds.mean_err),
      sd_err: median(seeds.sd_err),
      sliced_w1: median(seeds.sliced_w1),
      ess_per_kgrad: median(seeds.ess_per_kgrad),
      rhat_ok: seeds.max_rhat.filter((v) => v !== null && v <= 1.01).length,
      div_free: seeds.divs.filter((v) => v === 0).length,
      ran,
      gate: maxRhat !== null && divs !== null ? maxRhat <= 1.01 && divs === 0 : null,
    };
  }

  function buildSeedCell(rec, metrics) {
    const s = metrics.seeds && typeof metrics.seeds === "object" && Array.isArray(metrics.seeds.status)
      ? metrics.seeds
      : null;
    return {
      ...summarizeSeeds(s ? seedsFromArrays(s) : seedsFromRecord(rec, metrics)),
      apin: {
        id: rec.id ?? null,
        arena: rec.arena ?? null,
        output_contract: rec.output_contract ?? null,
        access_contract: rec.access_contract ?? null,
        workload: rec.workload ?? null,
        hardware_profile: rec.hardware_profile ?? null,
        primary_score: finiteNum(rec.primary_score ?? rec.claimed_primary_score ?? rec.s_standard),
        s_exploratory: finiteNum(rec.s_exploratory),
        s_standard: finiteNum(rec.s_standard),
        s_precision: finiteNum(rec.s_precision),
        method_summary: typeof rec.method_summary === "string" ? rec.method_summary : null,
      },
    };
  }

  function adaptApinRunRecords(input, opts = {}) {
    const records = extractApinRecords(input);
    const targetMap = new Map();
    const suites = [];
    const suiteCounts = {};
    const methods = [];
    const hwProfiles = new Set();
    let maxSeeds = 1;

    for (const rec of records) {
      const metrics = rec.metrics && typeof rec.metrics === "object"
        ? rec.metrics
        : rec.claimed_metrics && typeof rec.claimed_metrics === "object"
          ? rec.claimed_metrics
          : {};
      const suite = rec.suite || rec.arena || "apin";
      const arena = rec.arena || "posterior";
      const targetName = metrics.target || rec.target ||
        `${arena}:${suite} (${rec.output_contract || "distribution"}, ${rec.access_contract || "blackbox"}, ${rec.workload || "single"})`;
      const dim = finiteNum(metrics.dim ?? rec.dim) ?? 0;
      const lockedOod = Boolean(rec.locked_ood ?? metrics.locked_ood ?? suite === "ood_heldout");
      const key = `${suite}\0${targetName}`;

      if (!targetMap.has(key)) {
        targetMap.set(key, {
          suite,
          target: targetName,
          dim,
          locked_ood: lockedOod,
          methods: {},
          rel: {},
        });
        if (!suites.includes(suite)) suites.push(suite);
        suiteCounts[suite] = (suiteCounts[suite] || 0) + 1;
      }

      const entry = targetMap.get(key);
      if (dim > 0 && entry.dim === 0) entry.dim = dim;
      const cell = buildSeedCell(rec, metrics);
      entry.methods[rec.method] = cell;
      if (cell.n > maxSeeds) maxSeeds = cell.n;
      if (!methods.includes(rec.method)) methods.push(rec.method);
      if (typeof rec.hardware_profile === "string" && rec.hardware_profile) {
        hwProfiles.add(rec.hardware_profile);
      }
    }

    const targets = [...targetMap.values()];
    const nOod = targets.filter((t) => t.locked_ood).length;
    const hwText = hwProfiles.size ? [...hwProfiles].join(", ") : "apin";
    const first = records[0];
    const rev = opts.rev || (records.length === 1 && first.id ? String(first.id) : "apin-run");
    const date = opts.date || (typeof first.created_at === "string" ? first.created_at.slice(0, 10) : "apin");

    return {
      schema: 3,
      rev,
      label: opts.label || `apin run.json (${records.length} record${records.length === 1 ? "" : "s"})`,
      date,
      hardware: hwText,
      hardware_badge: `apin · ${hwText}`,
      source_format: "apin_run_json",
      summary: [],
      paper_evals: {
        n_targets: targets.length,
        n_ood_targets: nOod,
        n_seeds: maxSeeds,
        suites,
        suite_counts: suiteCounts,
        methods,
        targets,
      },
      highd: {
        n_targets: 0,
        n_seeds: 0,
        vnext_converged: 0,
        gate: { vnext: 0, v02: 0 },
        targets: [],
      },
      friends: {
        n_classical: 0,
        n_nn: 0,
        classical_models: [],
        classical: [],
        nn_datasets: [],
        nn_bnn: [],
      },
      atlas: {
        n_targets: 0,
        n_seeds: 0,
        n_baseline_methods: 0,
        oracle_methods: [],
        methods: [],
        baseline_methods: [],
        targets: [],
        per_target: {},
        cells: {},
        wins: {},
      },
    };
  }

  // A bake-off cell stores its per-seed records and observed values. Complete
  // it: counts and medians from the seeds, R-hat and divergences null where the
  // lanes did not record them, and the headline Bias-ESS first in its context.
  function completeBakeoffCell(cell) {
    const { seeds, apin, ...rest } = cell;
    const out = { ...rest, ...summarizeSeeds(seedsFromArrays(seeds)) };
    if (out.seeds.evals.every((v) => v === null)) delete out.seeds.evals;
    // A reported case-level value is kept even when its seeds are not on record.
    for (const key of ["time_s", "evals", "max_rhat", "min_ess"]) {
      if (key in cell) out[key] = finiteNum(cell[key]);
    }
    out.apin = { bias_ess: out.min_ess, ...apin };
    return out;
  }

  function completeBakeoffRelease(data) {
    return {
      ...data,
      paper_evals: data.paper_evals && {
        ...data.paper_evals,
        targets: data.paper_evals.targets.map((t) => ({
          ...t,
          methods: Object.fromEntries(Object.entries(t.methods).map(([m, c]) => [m, completeBakeoffCell(c)])),
        })),
      },
      friends: data.friends && {
        ...data.friends,
        classical: (data.friends.classical || []).map(completeBakeoffCell),
      },
    };
  }

  function normalizeRelease(data, opts = {}) {
    if (data && typeof data === "object" && !Array.isArray(data) && data.schema === 3) {
      return data.source_format === BAKEOFF_FORMAT ? completeBakeoffRelease(data) : data;
    }
    if (isApinRunPayload(data)) {
      return adaptApinRunRecords(data, opts);
    }
    throw new Error("Unsupported benchmark JSON: expected schema 3 release or apin run.json record(s)");
  }

  return {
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

    // R-hat or divergences that were never recorded (null per seed) cannot pass.
    allPass({ seeds }, expected) {
      return expected > 0 && seeds.status.length === expected &&
        new Set(seeds.seed).size === expected &&
        seeds.status.every((status, i) => status === "ok" &&
          Number.isFinite(seeds.max_rhat?.[i]) && seeds.max_rhat[i] <= 1.01 && seeds.divs?.[i] === 0);
    },

    atlasCompletion(atlas, method) {
      const cells = atlas.targets.map((t) => atlas.cells[t][method]).filter(Boolean);
      return ["ok_count", "n"].map((k) => cells.reduce((sum, c) => sum + c[k], 0));
    },

    isApinRunPayload,
    adaptApinRunRecords,
    normalizeRelease,
  };
})();
if (typeof module !== "undefined") module.exports = EvalResults;
