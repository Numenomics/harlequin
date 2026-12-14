/* Release schema 3 + apin run.json adapter.
 * Count observed runs separately from model-level medians, and adapt
 * Numenomics/apin run.json records into the schema-3 viewer shape.
 * Lean bake-off releases (source_format "apin_sota_bakeoff") are completed to
 * the same shape here, so an unmeasured diagnostic is null, never a pass or a
 * fail. */
const EvalResults = (() => {
  const finiteNum = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  const posNum = (v) => {
    const n = finiteNum(v);
    return n !== null && n > 0 ? n : null;
  };

  const median = (vals) => {
    const clean = vals
      .filter((v) => v !== null && v !== undefined && Number.isFinite(v))
      .sort((a, b) => a - b);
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
      (typeof obj.arena === "string" || typeof obj.output_contract === "string"),
    );
  }

  function extractApinRecords(data) {
    if (Array.isArray(data) && data.length > 0 && data.every(isApinRecord)) return data;
    if (isApinRecord(data)) return [data];
    if (data && typeof data === "object" && data.schema !== 3) {
      const list = data.records ?? data.submissions ?? data.runs;
      if (Array.isArray(list) && list.length > 0 && list.every(isApinRecord)) return list;
    }
    throw new Error(
      "Expected an apin run.json record, array of records, or { records | submissions | runs } envelope",
    );
  }

  function isApinRunPayload(data) {
    if (data?.schema === "apin.run.v1") return !!data.per_case;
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
      evals: Array.from({ length: n }, (_, i) => posNum(s.evals?.[i])),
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
    const evals = posNum(rec.evals_median ?? metrics.evals ?? metrics.evals_median);
    const minEss = finiteNum(metrics.min_ess ?? metrics.bulk_min_ess);
    const essPerS =
      finiteNum(metrics.ess_per_s) ??
      (minEss !== null && timeS !== null && timeS > 0 ? minEss / timeS : null);
    const essPerKgrad =
      finiteNum(metrics.ess_per_kgrad) ??
      (minEss !== null && evals !== null && evals > 0 ? minEss / (evals / 1000) : null);
    const rawStatus = metrics.status ?? rec.status;
    const status =
      typeof rawStatus === "string"
        ? rawStatus
        : (rec.primary_score !== undefined && rec.primary_score !== null) ||
            (rec.s_standard !== undefined && rec.s_standard !== null)
          ? "ok"
          : "unverified";
    const rawSeed = rec.seed ?? metrics.seed;
    const seedVal = Number.isInteger(rawSeed) ? rawSeed : 0;
    return {
      seed: [seedVal],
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
    const status =
      timeoutCount === n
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
    const s =
      metrics.seeds && typeof metrics.seeds === "object" && Array.isArray(metrics.seeds.status)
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
      _apin_scores: {
        primary_score: [finiteNum(rec.primary_score ?? rec.claimed_primary_score ?? rec.s_standard)],
        s_exploratory: [finiteNum(rec.s_exploratory)],
        s_standard: [finiteNum(rec.s_standard)],
        s_precision: [finiteNum(rec.s_precision)],
      },
    };
  }

  function mergeSeedArrays(a, b) {
    const keys = [
      "seed",
      "status",
      "time_s",
      "evals",
      "divs",
      "max_rhat",
      "min_ess",
      "ess_per_s",
      "mean_err",
      "sd_err",
      "sliced_w1",
      "ess_per_kgrad",
    ];
    const out = {};
    for (const k of keys) {
      out[k] = [...(a[k] || []), ...(b[k] || [])];
    }
    return out;
  }

  function mergeSeedCells(prev, next) {
    const mergedSeeds = mergeSeedArrays(prev.seeds, next.seeds);
    const scoreKeys = ["primary_score", "s_exploratory", "s_standard", "s_precision"];
    const mergedScores = {};
    const summarizedScores = {};
    for (const k of scoreKeys) {
      mergedScores[k] = [...(prev._apin_scores?.[k] || [prev.apin[k]]), ...(next._apin_scores?.[k] || [next.apin[k]])];
      summarizedScores[k] = median(mergedScores[k]);
    }
    return {
      ...summarizeSeeds(mergedSeeds),
      apin: {
        ...prev.apin,
        ...Object.fromEntries(Object.entries(next.apin).filter(([, v]) => v !== null && v !== undefined)),
        ...summarizedScores,
      },
      _apin_scores: mergedScores,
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

    const distinctHw = new Set(
      records.map((r) => (typeof r.hardware_profile === "string" ? r.hardware_profile.trim() : "")).filter(Boolean),
    );
    const multiHw = distinctHw.size > 1;

    for (const rec of records) {
      const metrics =
        rec.metrics && typeof rec.metrics === "object"
          ? rec.metrics
          : rec.claimed_metrics && typeof rec.claimed_metrics === "object"
            ? rec.claimed_metrics
            : {};
      const hw = typeof rec.hardware_profile === "string" ? rec.hardware_profile.trim() : "";
      const baseSuite = rec.suite || rec.arena || "apin";
      const suite = multiHw && hw ? `${hw}/${baseSuite}` : baseSuite;
      const arena = rec.arena || "posterior";
      const targetName =
        metrics.target ||
        rec.target ||
        `${arena}:${baseSuite} (${rec.output_contract || "distribution"}, ${rec.access_contract || "blackbox"}, ${rec.workload || "single"})`;
      const dim = finiteNum(metrics.dim ?? rec.dim) ?? 0;
      const lockedOod = Boolean(rec.locked_ood ?? metrics.locked_ood ?? baseSuite === "ood_heldout");
      const key = `${hw}\0${baseSuite}\0${targetName}`;

      const targetLabel = multiHw && hw ? `${targetName} (${hw})` : targetName;
      if (!targetMap.has(key)) {
        targetMap.set(key, {
          suite,
          target: targetLabel,
          dim,
          locked_ood: lockedOod,
          methods: Object.create(null),
          rel: {},
        });
        if (!suites.includes(suite)) suites.push(suite);
        suiteCounts[suite] = (suiteCounts[suite] || 0) + 1;
      }

      const entry = targetMap.get(key);
      if (dim > 0 && entry.dim === 0) entry.dim = dim;
      const cell = buildSeedCell(rec, metrics);
      const merged = entry.methods[rec.method] ? mergeSeedCells(entry.methods[rec.method], cell) : cell;
      entry.methods[rec.method] = merged;
      if (merged.n > maxSeeds) maxSeeds = merged.n;
      if (!methods.includes(rec.method)) methods.push(rec.method);
      if (hw) {
        hwProfiles.add(hw);
      }
    }

    const targets = [...targetMap.values()].map((t) => ({
      ...t,
      methods: Object.fromEntries(
        Object.entries(t.methods).map(([m, cell]) => {
          const { _apin_scores: _, ...clean } = cell;
          return [m, clean];
        }),
      ),
    }));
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
    const { seeds = { status: [] }, apin, ...rest } = cell;
    const out = { ...rest, ...summarizeSeeds(seedsFromArrays(seeds)) };
    if (out.seeds.evals.every((v) => v === null)) delete out.seeds.evals;
    // A reported case-level value is kept even when its seeds are not on record.
    for (const key of ["time_s", "evals", "max_rhat", "min_ess"]) {
      if (key in cell) out[key] = key === "evals" ? posNum(cell[key]) : finiteNum(cell[key]);
    }
    if (seeds.n_rel) out.seeds.n_rel = seeds.n_rel;
    if (apin?.wall_s != null) out.time_s = apin.wall_s;
    if (apin && "evals" in apin) out.evals = posNum(apin.evals);
    const nextApin = { bias_ess: out.min_ess, ...apin };
    if ("evals" in nextApin) {
      nextApin.evals = posNum(nextApin.evals);
      nextApin.bias_ess_per_1k_evals =
        nextApin.evals !== null && nextApin.bias_ess !== null ? (nextApin.bias_ess * 1000) / nextApin.evals : null;
    }
    out.apin = nextApin;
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
        bnn_posterior: (data.friends.bnn_posterior || []).map(completeBakeoffCell),
      },
    };
  }

  function normalizeRelease(data, opts = {}) {
    if (data && typeof data === "object" && !Array.isArray(data) && data.schema === 3) {
      return data.source_format === BAKEOFF_FORMAT ? completeBakeoffRelease(data) : data;
    }
    if (data?.schema === "apin.run.v1") return adaptBakeoff(data);
    if (isApinRunPayload(data)) {
      return adaptApinRunRecords(data, opts);
    }
    throw new Error("Unsupported benchmark JSON: expected schema 3 release or apin run.json record(s)");
  }

  // Preserve the wire IDs. Only the displayed name changes.
  const engineNames = new Map(
    Object.entries({
      numenomics: "Cascade",
      numenomics_gpu_t4: "Cascade",
      nutpie: "nutpie",
      walnutpie: "walnutpie",
      cmdstan_diag_e: "CmdStan diag",
      cmdstan_dense_e: "CmdStan dense",
      pathfinder: "Pathfinder",
      numpyro: "NumPyro",
      blackjax_nuts: "BlackJAX NUTS",
      blackjax_smc: "BlackJAX SMC",
      blackjax_nuts_t4: "BlackJAX NUTS",
      prism: "Prism",
      prism_raw: "Prism raw",
      bf_flow_matching: "BF Flow",
      bf_coupling_spline: "BF Spline",
      bf_coupling_spline_oracle_polished: "BF Spline+",
      bf_coupling_affine: "BF Affine",
      bf_coupling_affine_oracle_polished: "BF Affine+",
      bf_diffusion: "BF Diff",
      bf_consistency: "BF Consist",
      sbi_npe_nsf: "sbi NPE",
      sbi_npe_nsf_oracle_polished: "sbi NPE+",
      sbi_fmpe: "sbi FMPE",
      sbi_npse: "sbi NPSE",
      sbi_simformer: "Simformer",
      aegis_repaired_static_mask: "Aegis JAX",
      aegis_repaired_static_mask_oracle_polished: "Aegis+",
      amortized_npe: "Ridge Gaussian",
      amortized_npe_oracle_polished: "Ridge Gaussian+",
      cascade_repeated: "Cascade",
      frozen_bank_abc: "kNN ABC",
      prior_only_control: "Prior control",
      NumenomicsPFN: "PFN v2",
      NumenomicsPFNAuto: "PFN Auto",
      NumenomicsPFNDyadic: "PFN Dyadic",
      PriorLabsTabPFNV2: "TabPFN v2",
      PriorLabsTabPFNBalanced: "TabPFN Bal",
      EpICL: "EpICL",
      EpiCopula: "EpICL Cop",
      NGBoost: "NGBoost",
      NumPyHMC: "NumPy HMC",
      ConjugateRidge: "Conj Ridge",
      ExactBayesOracle: "Bayes Oracle",
      EmpiricalBayes: "Emp Bayes",
      Laplace: "Laplace",
      DiagonalPFN: "Diag PFN",
      BalancedCoupling: "Bal PFN",
    }),
  );
  const canonical = (id) => (id.startsWith("numenomics:") ? "numenomics" : id);
  const engineName = (id) => engineNames.get(canonical(id)) ?? id;

  // Per-run equivalence sizes for N = 1,000. median_n_rel alone loses mixed outcomes.
  const sizes = new Map(
    Object.entries({ Precision: 1000, Standard: 250, Intermediate: 62, Exploratory: 15, none: 0, Fail: 0 }),
  );
  const iidSize = (rung) => sizes.get(rung) ?? 0;
  function equivalents(cell) {
    const counts =
      typeof cell?.rungs === "string"
        ? cell.rungs.split("+").map((part) => part.split("×"))
        : Object.entries(cell?.rungs ?? {});
    return counts
      .filter(([, count]) => Number(count) > 0)
      .map(([name, count]) => [iidSize(name), Number(count)])
      .sort((a, b) => b[0] - a[0]);
  }
  function iidLabel(cell) {
    return (
      equivalents(cell)
        .map(([n, count]) => (n ? "iid@" + n : "Fail") + (count > 1 ? " ×" + count : ""))
        .join(" · ") || "–"
    );
  }
  const weakest = (cell) => equivalents(cell).at(-1)?.[0] ?? 0;
  const certified = (cell) =>
    cell?.sbi || cell?.pfn ? cell.status === "ok" : cell?.reliability === "ok" && cell.bias_ess > 2 && weakest(cell) >= 15;
  const lower = [
    "wall_s",
    "mean_nll",
    "brier",
    "ece",
    "mean_err",
    "spread_err",
    "tail_err",
    "asinh_mmd",
    "max_split_rhat",
    "energy_score",
    "infer_ms",
    "train_s",
    "ref_c2st",
    "sbc_ks_stat",
    "joint_nll",
    "marginal_crps",
    "marginal_nll",
    "decision_crps",
    "excess_nll",
  ];
  const measure = (cell, key) =>
    key === "iid" ? weakest(cell) : finiteNum(cell?.predictive?.[key] ?? cell?.[key]);
  function candidatesFor(row, key) {
    return Object.entries(row.methods).filter(
      ([id, m]) =>
        id !== "prior_only_control" &&
        !m?.oracle_ref &&
        certified(m) &&
        (key !== "wall_s" || m?.sbi || m?.pfn || weakest(m) >= 62) &&
        measure(m, key) != null,
    );
  }
  function winners(row, key) {
    const candidates = candidatesFor(row, key);
    if (!candidates.length) return new Set();
    if (key === "coverage_90") {
      const bestErr = Math.min(...candidates.map(([, m]) => Math.abs(measure(m, key) - 0.9)));
      return new Set(
        candidates.filter(([, m]) => Math.abs(measure(m, key) - 0.9) <= bestErr + 1e-12).map(([id]) => id),
      );
    }
    const optimum = (lower.includes(key) ? Math.min : Math.max)(
      ...candidates.map(([, m]) => measure(m, key)),
    );
    return new Set(candidates.filter(([, m]) => measure(m, key) === optimum).map(([id]) => id));
  }

  // Interpolate on the original scale before plotting. An infinite endpoint
  // with positive weight makes the result infinite, even for an even sample.
  function distribution(cells, key) {
    const penalty =
      ["elpd", "heldout_log_q", "es_skill"].includes(key) ? -Infinity : lower.includes(key) ? Infinity : 0;
    // Keep completion counts over the full track. Only score targets that offer this metric.
    const sbi = cells.some((m) => m?.sbi);
    const densityKey = key === "joint_nll" || key === "marginal_nll" || key === "excess_nll";
    const isPfnInf = (m) =>
      Boolean(m?.pfn && ((key === "joint_nll" && m.joint_nll_infinite) || (key === "excess_nll" && m.excess_nll_infinite)));
    const runs = sbi ? cells.filter((m) => m && m.status !== "unavailable") : cells;
    const scored =
      key === "excess_nll" && runs.some((m) => m?.no_oracle)
        ? runs.filter((m) => !m?.no_oracle)
        : densityKey && runs.some((m) => m?.no_ambient_density)
          ? runs.filter((m) => !m?.no_ambient_density)
          : key === "decision_crps" && runs.some((m) => m?.no_decision)
            ? runs.filter((m) => !m?.no_decision)
            : runs.filter((m) => !m?.unavailable?.includes(key));
    const sampleOnly =
      sbi && key === "heldout_log_q" && scored.some(certified) && scored.every((m) => measure(m, key) == null);
    const pfnMissingDensity =
      densityKey &&
      scored.some((m) => m?.pfn) &&
      scored.every((m) => measure(m, key) == null && !isPfnInf(m));
    const values =
      sampleOnly || pfnMissingDensity || !scored.length
        ? []
        : scored.map((m) => (certified(m) ? (measure(m, key) ?? penalty) : penalty)).sort((a, b) => a - b);
    function quantile(p) {
      if (!values.length) return null;
      const i = p * (values.length - 1),
        a = values[Math.floor(i)],
        b = values[Math.ceil(i)];
      if (a === b || !Number.isFinite(a)) return a;
      return a + (b - a) * (i % 1);
    }
    return {
      q1: quantile(0.25),
      median: quantile(0.5),
      q3: quantile(0.75),
      pass250: cells.filter((m) => certified(m) && (m?.sbi || m?.pfn || weakest(m) >= 250)).length,
      pass15: cells.filter(certified).length,
      fail: runs.filter((m) => !certified(m) && m?.reliability !== "abstain").length,
      ...(sbi ? { timeout: runs.filter((m) => m.status === "timeout").length } : {}),
      abstain: cells.filter((m) => m?.reliability === "abstain").length,
    };
  }
  function standing(rows, engines, key) {
    if (rows[0]?.suite === 4) {
      return engines
        .map((id) => {
          const cells = rows.map((r) => r.methods[id]);
          return {
            id,
            cells,
            ...distribution(cells, key),
            es: distribution(cells, "energy_score").median ?? Infinity,
            crps: distribution(cells, "marginal_crps").median ?? Infinity,
          };
        })
        .sort((a, b) => b.pass15 - a.pass15 || a.es - b.es || a.crps - b.crps);
    }
    if (rows[0]?.suite === 3) {
      return engines
        .map((id) => {
          const cells = rows.map((r) => r.methods[id]);
          return {
            id,
            cells,
            ...distribution(cells, key),
            skill: distribution(cells, "es_skill").median ?? -Infinity,
            es: distribution(cells, "energy_score").median ?? Infinity,
          };
        })
        .sort((a, b) => b.pass15 - a.pass15 || b.skill - a.skill || a.es - b.es);
    }
    return engines
      .map((id) => {
        const cells = rows.map((r) => r.methods[id]);
        return { id, cells, ...distribution(cells, key), bias: distribution(cells, "bias_ess").median };
      })
      .sort((a, b) => b.pass250 - a.pass250 || b.pass15 - a.pass15 || b.bias - a.bias);
  }

  // apin.run.v1 reports unrounded case medians. The shorter cells table
  // rounds individual times, so deriving rates from those rows loses precision.
  function adaptBakeoff(doc) {
    if (doc.quarantined_shards?.length) throw new Error("This run contains quarantined shards.");
    const targets = (doc.case_ids ?? Object.keys(doc.per_case)).map((target) => {
      const group = doc.per_case[target];
      const methods = Object.fromEntries(
        (doc.methods ?? Object.keys(group)).map((id) => {
          const a = group[id];
          const bias = a.bias_ess?.bias_ess ?? finiteNum(a.bias_ess);
          const wall = a.median_wall_s,
            evals = posNum(a.median_evals),
            gradEvals = posNum(a.median_grad_evals),
            densityEvals = posNum(a.median_density_evals);
          const apin = {
            bias_ess: bias,
            wall_s: wall,
            evals,
            bias_ess_per_s: wall && bias != null ? bias / wall : null,
            bias_ess_per_1k_evals: evals && bias != null ? (bias * 1000) / evals : null,
            rungs: a.rungs,
            median_n_rel: a.median_n_rel,
            worst_group: a.bias_ess?.worst_group,
            reliability: a.reliability,
            compile_s: a.median_compile_s,
            rmst_s: a.rmst_s,
            ...(a.evals_source ? { evals_source: a.evals_source } : {}),
            ...(gradEvals !== null ? { median_grad_evals: gradEvals } : {}),
            ...(densityEvals !== null ? { median_density_evals: densityEvals } : {}),
            routing_kernel: Object.entries(a.routing?.kernel ?? {})
              .map(([k, n]) => k + "×" + n)
              .join("+"),
            predictive: a.predictive_summary,
          };
          return [canonical(id), { apin, min_ess: bias, time_s: wall, evals }];
        }),
      );
      return { target, suite: doc.hardware_profile + "/" + doc.split, methods };
    });
    if (!targets.length || !Object.keys(targets[0].methods).length)
      throw new Error("No scored cases in this run.");
    return {
      schema: 3,
      source_format: "apin_case_summary",
      paper_evals: { targets, n_targets: targets.length },
    };
  }

  function sbiStatus(m, key) {
    if (!m || m.status === "unavailable") return "Unavailable";
    if (m.status === "timeout") return "Timeout";
    if (m.status === "skipped") return "Skipped";
    if (m.status !== "ok") return m.status === "incomplete" ? "Incomplete" : "Error";
    if (key && measure(m, key) == null)
      return key === "ref_c2st" && m.unavailable?.includes(key) ? "No ref" : "Unavailable";
    return "Completed";
  }
  function sbiCellFromRaw(raw) {
    const rawStatus = String(raw.status_kind ?? raw.status ?? "ok").toLowerCase();
    const status =
      ["ok", "unavailable", "incomplete"].includes(rawStatus)
        ? rawStatus
        : rawStatus.includes("timeout") || rawStatus.includes("exceeded")
          ? "timeout"
          : rawStatus.includes("skipped") || rawStatus.includes("unsupported token budget")
            ? "skipped"
            : "error";
    return {
      sbi: true,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      energy_score: finiteNum(raw.energy_score ?? raw.mean_energy_score),
      es_skill: finiteNum(raw.es_skill),
      heldout_log_q: finiteNum(raw.heldout_log_q ?? raw.mean_heldout_log_q),
      coverage_90: finiteNum(raw.coverage_90),
      sbc_ks_stat: finiteNum(raw.sbc_ks_stat),
      ref_c2st: finiteNum(raw.ref_c2st ?? raw.ref_c2st_mean),
      ref_sw1: finiteNum(raw.ref_sw1 ?? raw.ref_sw1_mean),
      train_s: finiteNum(raw.train_s ?? raw.train_wall_s),
      infer_ms: finiteNum(raw.infer_ms ?? raw.batch_infer_ms_per_obs ?? raw.infer_wall_ms),
      worst_es: finiteNum(raw.worst_es ?? raw.worst_stratum_es),
    };
  }
  function mergeSbiCells(list) {
    if (list.length === 1) return sbiCellFromRaw(list[0]);
    const cells = list.map(sbiCellFromRaw);
    const statuses = cells.map((c) => c.status);
    const status = statuses.every((s) => s === "ok")
      ? "ok"
      : statuses.every((s) => s === "skipped")
        ? "skipped"
        : statuses.includes("timeout")
          ? "timeout"
          : "incomplete";
    const out = {
      sbi: true,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      n_seeds: cells.length,
    };
    for (const k of [
      "energy_score",
      "es_skill",
      "heldout_log_q",
      "coverage_90",
      "sbc_ks_stat",
      "ref_c2st",
      "ref_sw1",
      "train_s",
      "infer_ms",
      "worst_es",
    ]) {
      out[k] = median(cells.map((c) => c[k]));
    }
    return out;
  }
  function sbiLaneLabel(hw, nSim) {
    const gpuStr = String(hw?.gpu ?? "");
    const match = /RTX \d+\w*|Tesla T4/.exec(gpuStr);
    const dev = match ? match[0] : "GPU/CPU";
    return nSim ? `${dev} · N = ${Number(nSim).toLocaleString("en-US")}` : dev;
  }
  function sbiRowsFromBlock(block) {
    if (!block?.targets?.length) return [];
    const protocol = { ...block.provenance, ...block.protocol };
    return block.targets.map((t) => {
      const nSim = finiteNum(t.n_sim) ?? finiteNum(protocol.n_sim);
      const methods = Object.fromEntries(
        Object.entries(t.methods).map(([id, c]) => [id, Array.isArray(c) ? mergeSbiCells(c) : sbiCellFromRaw(c)]),
      );
      // A column alone cannot distinguish a missing reference from a failed run.
      const cells = Object.values(methods);
      const unavailable = ["ref_c2st", "heldout_log_q"].filter((key) => cells.every((m) => measure(m, key) == null));
      for (const cell of cells) cell.unavailable = unavailable;
      return {
        target: t.target,
        lane: sbiLaneLabel(protocol.hardware, nSim),
        protocol: { ...protocol, n_sim: nSim },
        split: t.split,
        unavailable,
        track: t.track ?? (t.split === "amortized" ? "amortized" : "sbi"),
        suite: 3,
        dim: finiteNum(t.dim),
        obs_dim: finiteNum(t.obs_dim),
        obs_kind: t.obs_kind ?? "dense",
        bounded: Boolean(t.bounded),
        methods,
      };
    });
  }
  function collectUploadedSbiTargets(tracks, fmeta, fallbackNSim) {
    const groups = new Map();
    for (const [track, splitOverride] of tracks) {
      for (const r of track) {
        if (r.scenario && r.scenario !== "in_distribution") continue;
        const fam = r.family_id;
        const meta = fmeta?.[fam] ?? {};
        const tier = meta.split ?? r.split;
        const split = tier === "frontier" ? tier : splitOverride ?? tier ?? "dev";
        const nSim = finiteNum(r.n_sim) ?? finiteNum(meta.n_sim) ?? finiteNum(fallbackNSim);
        const key = `${nSim ?? ""}\0${splitOverride}\0${split}\0${fam}`;
        if (!groups.has(key)) {
          groups.set(key, {
            target: fam,
            track: splitOverride ?? "sbi",
            split,
            n_sim: nSim,
            dim: meta.theta_dim ?? (Number(/_(\d+)d$/.exec(fam)?.[1]) || null),
            obs_dim: meta.obs_dim ?? null,
            obs_kind: meta.obs_kind ?? "dense",
            bounded: Boolean(meta.has_bounded_support),
            methods: Object.create(null),
          });
        }
        const bucket = groups.get(key).methods;
        if (!bucket[r.method_id]) bucket[r.method_id] = [];
        bucket[r.method_id].push(r);
      }
    }
    return [...groups.values()].sort((a, b) => (a.n_sim ?? 0) - (b.n_sim ?? 0));
  }
  function sbiRowsFromBenchUpload(data) {
    if (data?.provenance?.schema_version === "prism.lighthouse.v1" && data.targets) return sbiRowsFromBlock(data);
    const source =
      data?.schema_version === "prism.lighthouse.v1" ? data.lighthouse
        : data?.schema_version === "prism.sbi_bench.v2" ? data : null;
    if (!source) return null;
    const protocol = { ...source.protocol, ...data.protocol };
    for (const key of ["hardware", "n_sim", "n_eval", "n_draws", "n_ref_cases", "timeout_policy", "oracle_polisher", "tiers"])
      protocol[key] = data[key] ?? source[key] ?? protocol[key];
    return sbiRowsFromBlock({
      protocol,
      targets: collectUploadedSbiTargets(
        [
          [source.track_a_sbi ?? [], null],
          [source.track_c_amortized ?? [], "amortized"],
        ],
        source.family_meta,
        protocol.n_sim,
      ),
    });
  }
  function pfnCellFromRaw(raw, methodId, targetMeta) {
    const rawStatus = String(raw?.status ?? (Number(raw?.failures ?? 0) === 0 ? "ok" : "error"));
    const status =
      rawStatus === "ok"
        ? "ok"
        : rawStatus === "skipped" || rawStatus === "unavailable"
          ? "skipped"
          : rawStatus === "timeout"
            ? "timeout"
            : "error";
    const infFields = raw?.infinite_fields ?? {};
    const rawJnll = raw?.joint_nll ?? raw?.joint_nll_per_response;
    const rawExcess = raw?.excess_nll;
    const jnllInf = Boolean(raw?.joint_nll_infinite || infFields.joint_nll || rawJnll === Infinity);
    const excessInf = Boolean(
      raw?.excess_nll_infinite || infFields.excess_nll || rawExcess === Infinity || (jnllInf && targetMeta?.grade === "A"),
    );
    return {
      pfn: true,
      oracle_ref: methodId === "ExactBayesOracle",
      no_ambient_density: Boolean(targetMeta?.latent),
      no_oracle: Boolean(targetMeta?.grade && targetMeta.grade !== "A"),
      no_decision: !targetMeta?.has_decision,
      status,
      reliability: status === "skipped" ? "abstain" : status,
      skip_reason: raw?.skip_reason ?? null,
      provenance: raw?.provenance ?? null,
      contrast_mode: raw?.contrast_mode ?? null,
      k: finiteNum(raw?.k ?? targetMeta?.k),
      energy_score: finiteNum(raw?.energy_score ?? raw?.energy),
      joint_nll: jnllInf ? null : finiteNum(rawJnll),
      joint_nll_infinite: jnllInf,
      marginal_crps: finiteNum(raw?.marginal_crps),
      marginal_nll: finiteNum(raw?.marginal_nll),
      decision_crps: finiteNum(raw?.decision_crps),
      excess_nll: excessInf ? null : finiteNum(rawExcess),
      excess_nll_infinite: excessInf,
      coverage_90: finiteNum(raw?.coverage_90 ?? raw?.cov90 ?? raw?.coverage?.["0.9"] ?? raw?.coverage?.[0.9]),
      infer_ms: finiteNum(
        raw?.infer_ms ?? raw?.warm_ms ?? (Number.isFinite(raw?.warm_seconds) ? 1000 * raw.warm_seconds : null),
      ),
      train_s: finiteNum(raw?.train_s ?? raw?.train_seconds),
    };
  }
  function pfnRowsFromBlock(block) {
    if (!block?.targets?.length) return [];
    return block.targets.map((t) => {
      const rawMethods = t.methods ?? {};
      const hasDecision =
        Boolean(t.has_decision) ||
        Object.values(rawMethods).some((c) => finiteNum(c?.decision_crps) !== null);
      const targetMeta = { ...t, has_decision: hasDecision };
      return {
        target: t.target,
        track: t.track ?? (t.split === "blind" ? "blind" : "declared"),
        lane: "CPU · paired SOTA",
        split: t.split,
        grade: t.grade ?? null,
        suite: 4,
        dim: finiteNum(t.dim ?? t.n_queries),
        n_context: finiteNum(t.n_context),
        feature_dim: finiteNum(t.feature_dim),
        binary: Boolean(t.binary),
        latent: Boolean(t.latent),
        has_decision: hasDecision,
        k: finiteNum(t.k),
        methods: Object.fromEntries(
          Object.entries(rawMethods).map(([id, c]) => [id, pfnCellFromRaw(c, id, targetMeta)]),
        ),
      };
    });
  }
  function pfnRowsFromUpload(data) {
    if (Array.isArray(data?.targets) && (Array.isArray(data.declared_methods) || Array.isArray(data.blind_methods))) {
      return pfnRowsFromBlock(data);
    }
    const isSotaSchema = data?.schema_version === "pfn_ppd.sota.v1";
    const isApinPfnSchema =
      data?.schema_version === "apin.pfn_ppd.v1" ||
      (!data?.schema_version &&
        data?.suite_id === "apin.pfn_ppd.v1" &&
        (Array.isArray(data?.rows) ||
          Array.isArray(data?.sota_k10_rows) ||
          Array.isArray(data?.blind_rows) ||
          Array.isArray(data?.reports) ||
          Array.isArray(data?.summaries)));
    if (!isSotaSchema && !isApinPfnSchema) return null;
    const fmeta = data.family_meta ?? {};
    const normalizeRecord = (r) => {
      const family =
        r?.family ??
        (Array.isArray(r?.suite) && r.suite.length === 1
          ? r.suite[0]
          : typeof r?.suite === "string"
            ? r.suite
            : Array.isArray(r?.suite) && r.suite.length > 1
              ? r.suite.join("+")
              : "pfn_suite");
      return { ...r, family, method: r?.method ?? r?.method_id };
    };
    const fallbackList = (data.rows ?? data.reports ?? data.summaries ?? []).map(normalizeRecord);
    const hasExplicitSplit = Boolean(data.sota_k10_rows?.length || data.blind_rows?.length);
    const isBlindRecord = (r) =>
      r.track === "blind" ||
      r.split === "blind" ||
      fmeta[r.family]?.track === "blind" ||
      String(r.family).startsWith("blind_");
    const declaredRows = hasExplicitSplit
      ? (data.sota_k10_rows?.length ? data.sota_k10_rows : fallbackList.filter((r) => !isBlindRecord(r))).map(
          normalizeRecord,
        )
      : fallbackList.filter((r) => !isBlindRecord(r));
    const blindRows = hasExplicitSplit
      ? (data.blind_rows ?? []).map(normalizeRecord)
      : fallbackList.filter(isBlindRecord);
    const declaredOrder = [
      "NumenomicsPFN",
      "NumenomicsPFNDyadic",
      "PriorLabsTabPFNV2",
      "PriorLabsTabPFNBalanced",
      "EpICL",
      "NGBoost",
      "NumPyHMC",
      "ConjugateRidge",
      "ExactBayesOracle",
    ];
    const blindOrder = [
      "NumenomicsPFNAuto",
      "EpICL",
      "EpiCopula",
      "PriorLabsTabPFNV2",
      "PriorLabsTabPFNBalanced",
      "NGBoost",
      "ConjugateRidge",
    ];
    const targets = [];
    const byDeclared = new Map();
    for (const r of declaredRows) {
      if (!byDeclared.has(r.family)) byDeclared.set(r.family, Object.create(null));
      byDeclared.get(r.family)[r.method] = r;
    }
    for (const [fam, group] of byDeclared) {
      const meta = fmeta[fam] ?? {};
      const extraIds = Object.keys(group).filter((id) => !declaredOrder.includes(id));
      const orderedIds = [
        ...declaredOrder.filter(
          (id) =>
            group[id] ||
            (isSotaSchema && ((id === "ExactBayesOracle" && meta.grade !== "A") || (id === "EpICL" && meta.binary))),
        ),
        ...extraIds,
      ];
      const methods = Object.create(null);
      for (const id of orderedIds) {
        methods[id] =
          group[id] ??
          (id === "ExactBayesOracle"
            ? { status: "skipped", skip_reason: "grade_a_only" }
            : { status: "skipped", skip_reason: "continuous_only" });
      }
      const firstRow = Object.values(group)[0];
      targets.push({
        target: fam,
        track: "declared",
        split: meta.split ?? firstRow?.split ?? "dev",
        grade: meta.grade ?? firstRow?.grade ?? null,
        dim: meta.n_queries ?? null,
        n_context: meta.n_context ?? null,
        feature_dim: meta.feature_dim ?? null,
        binary: Boolean(meta.binary),
        latent: Boolean(meta.latent),
        has_decision:
          Boolean(meta.has_decision) || Object.values(group).some((r) => finiteNum(r?.decision_crps) !== null),
        k: firstRow?.k ?? null,
        methods,
      });
    }
    const byBlind = new Map();
    for (const r of blindRows) {
      if (!byBlind.has(r.family)) byBlind.set(r.family, Object.create(null));
      byBlind.get(r.family)[r.method] = r;
    }
    for (const [fam, group] of byBlind) {
      const meta = fmeta[fam] ?? {};
      const extraIds = Object.keys(group).filter((id) => !blindOrder.includes(id));
      const ids = [...blindOrder.filter((id) => group[id]), ...extraIds];
      const methods = Object.fromEntries(ids.map((id) => [id, group[id]]));
      const firstRow = Object.values(group)[0];
      targets.push({
        target: fam,
        track: "blind",
        split: "blind",
        grade: "blind",
        dim: meta.n_queries ?? null,
        n_context: meta.n_context ?? null,
        feature_dim: meta.feature_dim ?? null,
        binary: Boolean(meta.binary),
        latent: Boolean(meta.latent),
        has_decision:
          Boolean(meta.has_decision) || Object.values(group).some((r) => finiteNum(r?.decision_crps) !== null),
        k: firstRow?.k ?? null,
        methods,
      });
    }
    return pfnRowsFromBlock({ targets });
  }
  // Dimensions without a suffix come from apin_eval/{friends,gpu}_targets.py.
  const dimensions = new Map(
    Object.entries({
      friends_few_group_j4: 6,
      friends_ordinal_j5_k4: 17,
      friends_hmetad_sdt: 22,
      friends_gp_lengthscale_funnel: 27,
      friends_bnn_xor_moons: 28,
      friends_breast_cancer_bnn: 259,
      friends_digits_bnn: 612,
      gpu_hier_500g_20k: 507,
    }),
  );
  function benchmarkRows(data) {
    const uploadedSbi = sbiRowsFromBenchUpload(data);
    if (uploadedSbi) return uploadedSbi;
    const uploadedPfn = pfnRowsFromUpload(data);
    if (uploadedPfn) return uploadedPfn;
    const rows = [];
    function add(target, suite, methods, dim) {
      const [lane, split] = suite.split("/");
      const applied = split === "applied";
      const bnn = applied && (target.includes("bnn") || Object.values(methods).some((m) => m.predictive));
      rows.push({
        target,
        lane,
        split: applied ? (bnn ? "bnn" : "classical") : split,
        suite: lane === "gpu-T4" ? 2 : applied ? 1 : 0,
        methods,
        dim: dim ?? dimensions.get(target) ?? (Number(/_(\d+)d$/.exec(target)?.[1]) || null),
      });
    }
    if (data.schema_version === "v3.2-colab-gpu-t4") {
      const cases = new Map();
      for (const run of data.runs)
        for (const c of run.metrics.cases) {
          if (!cases.has(c.case)) cases.set(c.case, Object.create(null));
          cases.get(c.case)[run.method] = {
            ...c,
            precision: run.precision,
            s_exploratory: run.s_exploratory,
            s_standard: run.s_standard,
            bias_ess_per_s: c.wall_s && c.bias_ess != null ? c.bias_ess / c.wall_s : null,
          };
        }
      for (const [name, methods] of cases) add(name, "gpu-T4/" + (data.split ?? "gpu"), methods);
      return rows;
    }
    const release = normalizeRelease(data);
    if (!["apin_case_summary", BAKEOFF_FORMAT].includes(release.source_format)) return [];
    for (const t of release.paper_evals.targets) {
      add(
        t.target,
        t.suite,
        Object.fromEntries(Object.entries(t.methods).map(([id, cell]) => [id, cell.apin])),
        t.dim,
      );
    }
    const friends = release.friends;
    if (friends?.bnn_posterior) {
      const cells = [...friends.classical, ...friends.bnn_posterior];
      for (const model of [...friends.classical_models, ...friends.nn_datasets]) {
        const methods = Object.fromEntries(
          cells
            .filter((c) => c.model === model)
            .map((c) => [
              c.method,
              {
                ...c.apin,
                predictive: friends.nn_bnn.find((p) => p.model === model && p.method === c.method),
              },
            ]),
        );
        add(model, "cpu-8/applied", methods);
      }
    }
    if (release.prism_sbi?.targets) {
      rows.push(...sbiRowsFromBlock(release.prism_sbi));
    }
    if (release.pfn_ppd?.targets) {
      rows.push(...pfnRowsFromBlock(release.pfn_ppd));
    }
    return rows;
  }

  // Keep the original decimal spellings and key order for archive downloads.
  function restoreArchive(text, parts) {
    const files = JSON.parse(text).atlas.cell_files;
    if (parts.length !== files.length) throw new Error("Missing archive records.");
    const cells = parts.map((part) => part.trim().slice(1, -1)).join(",");
    return text.replace('"cell_files":' + JSON.stringify(files), () => '"cells":{' + cells + "}");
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
      return (
        expected > 0 &&
        seeds.status.length === expected &&
        new Set(seeds.seed).size === expected &&
        seeds.status.every(
          (status, i) =>
            status === "ok" &&
            Number.isFinite(seeds.max_rhat?.[i]) &&
            seeds.max_rhat[i] <= 1.01 &&
            seeds.divs?.[i] === 0,
        )
      );
    },

    atlasCompletion(atlas, method) {
      const cells = atlas.targets.map((t) => atlas.cells[t][method]).filter(Boolean);
      return ["ok_count", "n"].map((k) => cells.reduce((sum, c) => sum + c[k], 0));
    },

    engineName,
    iidSize,
    iidLabel,
    certified,
    candidatesFor,
    winners,
    sbiStatus,
    distribution,
    standing,
    lower,
    measure,
    benchmarkRows,
    restoreArchive,
    isApinRunPayload,
    adaptApinRunRecords,
    normalizeRelease,
  };
})();
if (typeof module !== "undefined") module.exports = EvalResults;
