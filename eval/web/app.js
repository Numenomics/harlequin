"use strict";
const $ = (id) => document.getElementById(id);
const names = {
  exact_bimodal_2d: "Bimodal",
  exact_multimodal_4d: "Multimodal",
  exact_student_t_4d: "Student t",
  exact_funnel_10d: "Funnel",
  ill_cond_gaussian_100d: "Ill-conditioned Gaussian",
  student_t_mix_10d: "Student t mixture",
  val_rotated_multidriver_funnel_16d: "Rotated multidriver funnel",
  val_twisted_banana_12d: "Twisted banana",
  val_logistic_tail_bimodal_8d: "Logistic-tail bimodal",
  holdout_crossed_hierarchy_20d: "Crossed hierarchy",
  holdout_skew_anisotropic_64d: "Skew anisotropic",
  holdout_laplace_multimodal_10d: "Laplace multimodal",
  friends_few_group_j4: "Few groups, J = 4",
  friends_gp_lengthscale_funnel: "GP length-scale funnel",
  friends_hmetad_sdt: "Hierarchical meta-d′",
  friends_ordinal_j5_k4: "Ordinal, J = 5, K = 4",
  friends_bnn_xor_moons: "XOR moons",
  friends_breast_cancer_bnn: "Breast cancer",
  friends_digits_bnn: "Digits",
  gpu_highd_bimodal_64d: "Bimodal",
  gpu_blr_50k_64d: "BLR, N = 50k",
  gpu_hier_500g_20k: "Hierarchy, N = 20k",
};
const { engineName, iidLabel, certified, winners, distribution, lower, measure, benchmarkRows } = EvalResults;
const suites = ["Diagnostic Spine", "Applied & Predictive", "Accelerator Scaling"];
const splits = { dev: "Dev", val: "Val", holdout: "Sealed", classical: "Classical", bnn: "BNN", gpu: "GPU" };
const metrics = {
  bias_ess: "Bias-ESS",
  bias_ess_per_s: "Bias-ESS/s",
  bias_ess_per_1k_evals: "Bias-ESS/1k evals",
  wall_s: "Wall time (s)",
  iid: "iid@n pass",
};
const pred = { elpd: "ELPD", mean_nll: "Mean NLL", brier: "Brier", ece: "ECE", accuracy: "Accuracy" };
const gpu = {
  bias_ess: "Bias-ESS",
  bias_ess_per_s: "Bias-ESS/s",
  wall_s: "Wall s",
  mean_err: "Mean error",
  spread_err: "Spread error",
  tail_err: "Tail error",
  asinh_mmd: "asinh MMD",
  min_ess_bulk: "Min bulk ESS",
  min_ess_tail: "Min tail ESS",
  max_split_rhat: "Max split R̂",
};
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const label = (r) => (Object.hasOwn(names, r.target) ? names[r.target] : r.target);
const charts = EvalCharts({ esc, label, fmt });
const group = (r) => (Object.hasOwn(splits, r.split) ? splits[r.split] : r.split);
function laneName(lane) {
  if (lane !== "gpu-T4") return lane;
  const smi = current?.data?.gpu?.nvidia_smi || current?.data?.provenance?.gpu?.nvidia_smi || current?.data?.hardware || "";
  const match = /NVIDIA GeForce (RTX \d+\w*)|Tesla T4/.exec(smi);
  return match ? match[1] || match[0] : "GPU";
}
const engines = (rows) => [...new Set(rows.flatMap((r) => Object.keys(r.methods)))];
const predictive = () => Object.hasOwn(pred, s.metric);
const byEval = "bias_ess_per_1k_evals";
const state = () => ({
  suite: 0,
  lane: "cpu-1",
  metric: "bias_ess",
  target: null,
  engine: null,
  sort: null,
  summary: true,
});
let s = state(),
  rows = [],
  manifest,
  current,
  version = 0;
const narrowGPU = matchMedia("(max-width:1220px)");
const preference = matchMedia("(prefers-color-scheme: dark)");
function theme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").innerHTML =
    '<span class="' +
    (!dark ? "on" : "") +
    '">Light</span> / <span class="' +
    (dark ? "on" : "") +
    '">Dark</span>';
  $("theme").setAttribute("aria-pressed", String(dark));
}
theme(preference.matches);
preference.onchange = () => theme(preference.matches);
$("theme").onclick = () => {
  preference.onchange = null;
  theme(document.documentElement.dataset.theme !== "dark");
};

function fmt(v, k) {
  if (v === Infinity || v === -Infinity) return v < 0 ? "−∞" : "∞";
  if (!Number.isFinite(v)) return "–";
  if (k === "evals") return v.toLocaleString("en-US");
  if (k === "iid") return v ? String(v) : "Fail";
  if (v === 0) return "0";
  const digits =
    k === "wall_s" || k === byEval
      ? 3
      : ["elpd", "bias_ess", "bias_ess_per_s", "min_ess_bulk", "min_ess_tail"].includes(k)
        ? 2
        : 4;
  return Math.abs(v) < 10 ** -digits ? v.toPrecision(2) : v.toFixed(digits);
}
function number(m, k) {
  const value = measure(m, k);
  if (value != null) return fmt(value, k);
  const text = Object.hasOwn(pred, k)
    ? m?.reliability === "abstain"
      ? "Abstain"
      : "No score"
    : m && (k === byEval || k === "evals")
      ? "No count"
      : "–";
  return '<span class="flag">' + text + "</span>";
}
function status(m) {
  if (!m || certified(m)) return "";
  return m.reliability === "abstain"
    ? '<sup title="Abstained">‡</sup>'
    : '<sup title="Failed iid@15, returned invalid draws or scored Bias-ESS ≤ 2">†</sup>';
}
function kernel(m) {
  return (
    m?.routing_kernel
      ?.replaceAll("WalnutsNuts", "WALNUTS")
      .replaceAll("RowMhmc", "ROW-MHMC")
      .replaceAll("×", " ×")
      .replaceAll("+", " + ") || ""
  );
}
const button = (key, id, text, active) =>
  `<button data-${key}="${esc(id)}" aria-pressed="${active}">${text}</button>`;
function toolbar() {
  const choices = s.suite === 2 ? gpu : predictive() ? pred : metrics;
  const tabs = suites
    .map((title, i) => {
      const n = rows.filter((r) => r.suite === i && (i || r.lane === s.lane)).length;
      return n ? button("suite", i, title + "<small>" + n + "</small>", s.suite === i) : "";
    })
    .join("");
  const lanes = [...new Set(rows.filter((r) => r.suite === s.suite).map((r) => r.lane))];
  const hardware =
    lanes.length > 1
      ? '<div class="lanes" role="group" aria-label="Hardware lane">' +
        lanes.map((l) => button("lane", l, esc(laneName(l)), s.lane === l)).join("") +
        "</div>"
      : '<span class="lane">' + esc(laneName(lanes[0])) + "</span>";
  const options = Object.entries(choices)
    .map(([k, v]) => `<option value="${k}" ${k === s.metric ? "selected" : ""}>${v}</option>`)
    .join("");
  const applied = rows.filter((r) => r.suite === 1),
    n = applied.filter((r) => r.split === "bnn").length;
  const views =
    s.suite === 1 && n
      ? `<div class="views"><div class="lanes" role="group" aria-label="Applied benchmark">
    ${button("view", "posterior", "Posterior (" + applied.length + ")", !predictive())}
    ${button("view", "predictive", "Held-out BNN predictions (" + n + ")", predictive())}</div>
    <span class="caption">${predictive() ? "Higher ELPD and accuracy are better. Lower loss and ECE are better." : "Classical models and Bayesian neural networks"}</span></div>`
      : "";
  return `<div class="toolbar"><div class="suites" role="group" aria-label="Evaluation suite">${tabs}</div>
    <div class="controls">${hardware}<label><span>Measure &nbsp;</span><select id="metric" aria-label="Matrix measure">${options}</select></label></div></div>${views}`;
}

function matrixRow(r, first, count, ids) {
  const k = s.metric,
    selected = r.target === s.target,
    best = winners(r, k);
  const values = ids.map((e) => measure(r.methods[e], k)).filter(Number.isFinite);
  const min = Math.min(0, ...values),
    max = Math.max(0, ...values);
  const target = esc(r.target);
  const cells = ids
    .map((id) => {
      const m = r.methods[id],
        v = measure(m, k),
        focus = selected && id === s.engine;
      const hint = [
        label(r),
        engineName(id),
        iidLabel(m),
        m?.median_n_rel != null ? "Median n_rel " + m.median_n_rel : "",
        m?.worst_group,
        kernel(m),
      ]
        .filter(Boolean)
        .join(" · ");
      const route = kernel(m)
        .replaceAll("MultiChartBridge", "MCB")
        .replaceAll("ROW-MHMC", "ROW")
        .replaceAll("WALNUTS", "WN")
        .replaceAll(" ×2", "");
      const track =
        Number.isFinite(v) && k !== "iid"
          ? `<span class="track" style="--value:${(100 * (v - min)) / (max - min || 1)}%"></span>`
          : "";
      const display =
        k === "iid" ? iidLabel(m).replace(" · ", '<span class="second"> · </span>') : number(m, k);
      const size = k !== "iid" && v != null && display.length >= 7 ? " long" : "";
      const routed = route && k !== "iid";
      return `<td class="${best.has(id) ? "best" : certified(m) ? "" : "flagged"} ${focus ? "focused" : ""}">
      <button class="cell${size}${routed ? " routed" : ""}" data-target="${target}" data-engine="${esc(id)}"
        title="${esc(hint)}" aria-pressed="${focus}">${display}${status(m)}${track}${routed ? '<span class="kernel">' + esc(route) + "</span>" : ""}</button></td>`;
    })
    .join("");
  return `<tr class="${selected ? "chosen" : ""}">
    ${first ? `<th class="group" scope="rowgroup" rowspan="${count}"><span>${esc(group(r))}</span></th>` : ""}
    <th class="target" scope="row"><button title="${target}" data-target="${target}" aria-pressed="${selected}">${esc(label(r))}</button></th>
    <td class="dim">${esc(r.dim ?? "–")}</td>${cells}</tr>`;
}
function quarantine(cols) {
  const e = current.data.provenance?.excluded?.find((item) => item.suite === "cpu-8/holdout")?.evidence;
  if (s.suite !== 0 || s.lane !== "cpu-8" || !e) return "";
  return `<tbody><tr class="quarantine"><th scope="row" class="group"><span>Sealed</span></th><td colspan="${cols + 2}"><div>
    <span><b>Holdout quarantined.</b> Clock drift reached ${(100 * e.max_drift).toFixed(2)}%, above the ${100 * e.drift_limit}% limit. We excluded all ${esc(e.n_cells)} runs.</span>
    <button id="sealed">View cpu-1 holdout</button></div></td></tr></tbody>`;
}
function matrix(rs, ids) {
  const k = s.metric,
    n = rs.length;
  const head = ids
    .map((id) => {
      const [main, ...rest] = engineName(id).split(" ");
      return (
        '<th scope="col">' +
        (id === "pathfinder" ? "Path<wbr>finder" : esc(main)) +
        (rest.length ? "<small>" + esc(rest.join(" ")) + "</small>" : "") +
        "</th>"
      );
    })
    .join("");
  const body = [...new Set(rs.map((r) => r.split))]
    .map((split) => {
      const part = rs.filter((r) => r.split === split);
      return "<tbody>" + part.map((r, i) => matrixRow(r, i === 0, part.length, ids)).join("") + "</tbody>";
    })
    .join("");
  const stats = ids.map((id) =>
    distribution(
      rs.map((r) => r.methods[id]),
      k,
    ),
  );
  const penalty = k === "elpd" ? "−∞" : lower.includes(k) ? "∞" : "0";
  const criterion =
    k === "wall_s"
      ? "Fastest with both seeds at ≥iid@62"
      : (lower.includes(k) ? "Lowest" : "Highest") + " among passing engines";
  return `<div class="scroll"><table class="matrix ${k === "iid" ? "rungView" : ""}" aria-label="${suites[s.suite]} by target and engine">
    <colgroup><col><col><col><col span="${ids.length}"></colgroup>
    <thead><tr><th>Split</th><th>Target</th><th><i>d</i></th>${head}</tr></thead>${body}${quarantine(ids.length)}
    <tfoot><tr><th scope="row" colspan="3">${k === "iid" ? "Median n (weaker seed)" : "Median · " + n + " targets"}</th>
      ${stats.map((a) => "<td>" + fmt(a.median, k) + "</td>").join("")}</tr>
    <tr class="counts"><th scope="row" colspan="3">≥iid@250 · † fail${s.suite === 1 ? " ‡ abstain" : ""}</th>
      ${stats.map((a) => `<td>${a.pass250}/${n} · ${a.fail}†${a.abstain ? " " + a.abstain + "‡" : ""}</td>`).join("")}</tr></tfoot>
    </table></div>
    <div class="key"><b>${criterion}</b><span class="alert">† Silent failure &nbsp; ‡ Abstention</span>
      <span>Failures and abstentions count as ${penalty} in medians.</span><span>Select a cell for details.</span></div>
    ${k === byEval ? '<p class="caption">Only engines that report evaluation counts appear in the matrix.</p>' : ""}
    ${k === "iid" ? '<p class="caption">Equivalent i.i.d. size per seed. ×2 means both seeds passed at the same size. Fail means &lt; 15.</p>' : ""}`;
}

function inspect(r, ids) {
  const k = s.metric,
    axis = k === "iid" ? "bias_ess" : k,
    best = winners(r, k);
  const columns = predictive()
    ? { ...pred, bias_ess: "Bias-ESS" }
    : {
        bias_ess: "Bias-ESS",
        bias_ess_per_s: "Bias-ESS/s",
        wall_s: "Wall s",
        bias_ess_per_1k_evals: "Bias-ESS/1k",
        evals: "Evals",
      };
  const data = ids.map((id) => ({ id, m: r.methods[id] }));
  if (s.sort)
    data.sort((a, b) => {
      const x = measure(a.m, s.sort),
        y = measure(b.m, s.sort);
      return x == null || y == null ? Number(x == null) - Number(y == null) : s.dir * (x - y);
    });
  const vs = data.map(({ m }) => measure(m, axis)).filter(Number.isFinite);
  const lo = Math.min(0, ...vs),
    hi = Math.max(0, ...vs);
  const head = Object.entries(columns)
    .map(([key, title]) => {
      const sorted = s.sort === key;
      return `<th ${sorted ? 'aria-sort="' + (s.dir === 1 ? "ascending" : "descending") + '"' : ""}>
      <button data-sort="${key}">${title}${sorted ? (s.dir === 1 ? " ↑" : " ↓") : ""}</button></th>`;
    })
    .join("");
  const body = data
    .map(({ id, m }) => {
      const v = measure(m, axis);
      const dot =
        v == null
          ? ""
          : `<div class="dots ${certified(m) ? "" : "bad"}" style="--value:${(100 * (v - lo)) / (hi - lo || 1)}%"></div>`;
      const scores = Object.keys(columns)
        .map((key) => {
          if (predictive() && !m?.predictive && key in pred)
            return key === "elpd" ? '<td colspan="5" class="missing">No prediction</td>' : "";
          if (!(m?.evals > 0) && [byEval, "evals"].includes(key))
            return key === byEval ? '<td colspan="2" class="missing">No count</td>' : "";
          const evalNote =
            key === "evals" && m?.evals_source
              ? ' title="' +
                esc(
                  m.evals_source +
                    (m.median_density_evals > 0
                      ? ` · grad ${fmt(m.median_grad_evals, "evals")} + density ${fmt(m.median_density_evals, "evals")}`
                      : ""),
                ) +
                '"'
              : "";
          return `<td class="${key === k ? (best.has(id) ? "val" : "active") : ""}"${evalNote}>${number(m, key)}</td>`;
        })
        .join("");
      return `<tr class="${s.engine === id ? "selected" : ""}"><th scope="row">${esc(engineName(id))}${status(m)}</th>
      <td class="axis">${dot}</td>${scores}<td class="${certified(m) ? "" : "alert"}" title="Median n_rel ${esc(m?.median_n_rel ?? "unavailable")}">${iidLabel(m)}</td>
      <td>${esc(m?.worst_group ?? "–")}</td></tr>`;
    })
    .join("");
  const route = kernel(r.methods.numenomics);
  return `<section id="inspect" aria-live="polite"><div class="heading">
    <h2 title="${esc(r.target)}">${esc(label(r))} ${r.dim ? "<i>(d = " + esc(r.dim) + ")</i>" : ""}
      <span class="meta">${esc(laneName(r.lane))} · ${esc(group(r))}</span></h2>
    ${route ? '<span class="caption">Cascade kernel &nbsp; <strong>' + esc(route) + "</strong></span>" : ""}</div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Engine</th>
    <th class="axis"><div class="scale"><span>${fmt(lo, axis)}</span><b>${columns[axis]}</b><span>${fmt(hi, axis)}</span></div></th>
    ${head}<th>Equivalent i.i.d. size</th><th>Worst group</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
}

function accelerator(rs) {
  const k = s.metric;
  const pairs = rs.map((r) =>
    Object.entries(r.methods)
      .reverse()
      .map(([id, m]) => ({ r, id, m })),
  );
  const all = pairs.flat(),
    top = Math.max(0, ...all.map(({ m }) => measure(m, k)).filter(Number.isFinite));
  const keys = Object.keys(gpu);
  const target = (r) =>
    esc(label(r)) + "<small>" + esc(group(r)) + (r.dim ? " · <i>d</i> = " + esc(r.dim) : "") + "</small>";
  const engine = ({ id, m }) =>
    esc(engineName(id)) + "<small>" + esc(m.precision?.toUpperCase()) + "</small>";
  const compare = (key) =>
    `<th class="${key === k ? "metric" : ""}"><button data-gpu="${key}">${gpu[key]}</button></th>`;
  const result = (m, key) => `<td class="${key === k ? "metric" : ""}">${number(m, key)}</td>`;
  const table = narrowGPU.matches
    ? `<table class="gpu transposed"><thead><tr><th rowspan="2" class="left">Measure</th>
    ${pairs.map((p) => `<th colspan="${p.length}">${target(p[0].r)}</th>`).join("")}</tr>
    <tr>${all.map((a) => "<th>" + engine(a) + "</th>").join("")}</tr></thead>
    <tbody>${keys.map((key) => "<tr>" + compare(key) + all.map((a) => result(a.m, key)).join("") + "</tr>").join("")}</tbody>`
    : `<table class="gpu"><thead><tr><th class="left">Target</th><th class="left">Engine</th>${keys.map(compare).join("")}</tr></thead>
    ${pairs
      .map(
        (p) =>
          "<tbody>" +
          p
            .map(
              (a, i) => `<tr>${i ? "" : '<th rowspan="' + p.length + '">' + target(a.r) + "</th>"}
      <th scope="row">${engine(a)}</th>${keys.map((key) => result(a.m, key)).join("")}</tr>`,
            )
            .join("") +
          "</tbody>",
      )
      .join("")}`;
  const bars = pairs
    .map(
      (p) => `<div class="pair"><p><strong>${esc(label(p[0].r))}</strong></p>
    ${p.map(({ id, m }) => `<p>${esc(engineName(id))}<b>${number(m, k)}</b></p><i style="--value:${(100 * (measure(m, k) ?? 0)) / (top || 1)}%"></i>`).join("")}</div>`,
    )
    .join("");
  const pct = (v) => (Number.isFinite(v) ? (100 * v).toFixed(1) + "%" : "–");
  return `<div class="scroll">${table}</table></div>
    <div class="heading"><h2>${gpu[k]} by target</h2><span class="caption">Linear scale from 0 to ${fmt(top, k)} · ${lower.includes(k) ? "Lower" : "Higher"} is better</span></div>
    <div class="paired">${bars}</div>
    <div class="heading"><h2>Moment tests</h2><span class="caption">Pass rates across time budgets</span></div>
    <div class="scroll"><table class="detail"><thead><tr><th class="left">Target</th><th class="left">Engine</th>
    <th>Completed</th><th>S<sub>exp</sub> (τ ≤ 0.25)</th><th>S<sub>std</sub> (τ ≤ 0.10)</th></tr></thead>
    ${pairs
      .map(
        (p) =>
          "<tbody>" +
          p
            .map(
              ({
                r,
                id,
                m,
              }) => `<tr><th scope="row">${esc(label(r))}</th><td class="left">${esc(engineName(id))}</td>
      <td>${esc(m.ok)}</td><td>${pct(m.s_exploratory)}</td><td>${pct(m.s_standard)}</td></tr>`,
            )
            .join("") +
          "</tbody>",
      )
      .join("")}</table></div>
    <details><summary>GPU measures</summary><p>Each engine uses the precision shown beside its name. The GPU tests compare moment errors with reference values.
    Bulk and tail ESS report minima across coordinates. Split R̂ reports the maximum.</p></details>`;
}

function protocol() {
  return `<p class="caption method">† The engine returned draws without abstaining, yet failed iid@15 or scored Bias-ESS &lt; 2. Referee v2 also flags a score of exactly 2 and invalid runs.</p>
    <details><summary>Equivalent i.i.d. size and Bias-ESS</summary>
    <p>Referee v2 compares one 1,000-draw run with <i>n</i> exact i.i.d. draws. At α = 0.05, a run passes iid@<i>n</i> if all five discrepancies fall at or below their conformal 1 − α/5 quantiles under the empirical null. A pass means the test could not distinguish the run from that sample.</p>
    <p>The discrepancies measure whitened mean distance (T₁), rank-Gaussian copula error (T₂), maximum sliced W₁ over 64 directions (T₃), asinh-MMD² (T₄) and mode, radial or neck mass error (T₅).</p>
    <p>The test labels give the largest passing size. Precision means iid@1000, Standard iid@250, Intermediate iid@62 and Exploratory iid@15. Fail means &lt; 15 and sets <i>n</i><sub>rel</sub> to 0. ×2 means both seeds gave the same result. For shorter runs, the referee caps <i>n</i><sub>rel</sub> at the actual draw count. Hover over a cell to see the median across seeds.</p>
    <p>Bias-ESS takes the minimum across 64 hidden functionals. For each one, the referee divides its reference variance by the mean squared error estimated across seeds with two independent reference halves. The score cannot exceed 1,000. The worst group contains the limiting functional.</p>
    <p>Both seeds must pass and the referee must mark the result reliable. The ≥iid@250 count requires both seeds to reach that size. The plot orders engines by this count, then by the count at ≥iid@15, then by median Bias-ESS across all targets.</p>
    <p>Rates divide Bias-ESS by median wall time or by the median number of evaluations in thousands. Compilation time is separate. Bars span the observed row range from zero. Open circles mark flagged results.</p>
    <p>Each target contributes once. Failures, abstentions and missing scores count as zero for Bias-ESS, rates, equivalent size and accuracy, as −∞ for ELPD and as ∞ for wall time and prediction losses.</p>
    </details>`;
}
function cpu(rs) {
  const ids = engines(rs);
  const shown =
    s.metric === byEval ? ids.filter((id) => rs.some((r) => measure(r.methods[id], byEval) != null)) : ids;
  const r = rs.find((r) => r.target === s.target) ?? rs[0];
  s.target = r.target;
  const summary = predictive()
    ? ""
    : `<div class="summary">
    <div class="plot-title"><span>${metrics[s.metric]} · ${rs.length} targets</span>
      <span class="legend">Log scale &nbsp; │ Target &nbsp; ━ Interquartile range &nbsp; ◆ Median</span>
      <button id="summary" aria-expanded="${s.summary}" aria-controls="spine-svg">${s.summary ? "Hide" : "Show"} summary plot</button></div>
    <svg id="spine-svg" role="img" aria-label="Distribution across targets by engine, log scale" ${s.summary ? "" : "hidden"}></svg></div>`;
  const bnn = predictive()
    ? `<div class="heading"><h2>ELPD vs calibration error <i>· ${esc(label(r))}</i></h2>
    <span class="caption">Higher ELPD to the right · Lower ECE at the top</span></div>
    <div class="scroll"><svg id="bnn-svg" role="img" aria-label="Held-out ELPD versus expected calibration error"></svg></div>`
    : "";
  return (
    summary +
    (shown.length ? matrix(rs, shown) : '<p class="note">No engine reported evaluation counts.</p>') +
    bnn +
    inspect(r, ids) +
    protocol()
  );
}
const back = '<div class="heading"><button id="return"><u>Return to Cascade v0.5</u></button></div>';
function render() {
  const rs = rows.filter(
    (r) => r.suite === s.suite && (s.suite || r.lane === s.lane) && (!predictive() || r.split === "bnn"),
  );
  const open = document.querySelector("details")?.open;
  $("main").innerHTML = toolbar() + (s.suite === 2 ? accelerator(rs) : cpu(rs)) + (current.file ? back : "");
  if (open) document.querySelector("details").open = true;
  if (predictive())
    charts.scatter(
      $("bnn-svg"),
      rs.find((r) => r.target === s.target),
      s.engine,
    );
  else if (s.suite !== 2 && s.summary) charts.strip($("spine-svg"), rs, engines(rs), s.metric);
}
$("main").onchange = (ev) => {
  if (ev.target.id !== "metric") return;
  s.metric = ev.target.value;
  s.sort = null;
  render();
  $("metric").focus({ preventScroll: true });
};
$("main").onclick = (ev) => {
  const b = ev.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (b.id === "return") return loadRelease(manifest.default_rev);
  if ("suite" in d) {
    if (+d.suite === s.suite) return;
    s = { ...state(), suite: +d.suite, lane: s.lane, summary: s.summary };
  } else if (d.lane) s.lane = d.lane;
  else if (b.id === "sealed") {
    s.lane = "cpu-1";
    s.target = rows.find((r) => r.lane === s.lane && r.split === "holdout").target;
  } else if (d.view) {
    if (b.getAttribute("aria-pressed") === "true") return;
    if (d.view === "predictive") {
      s.posterior = s.metric;
      s.metric = s.prediction ?? "elpd";
    } else {
      s.prediction = s.metric;
      s.metric = s.posterior ?? "bias_ess";
    }
    s.sort = null;
  } else if (d.target) {
    s.target = d.target;
    s.engine = d.engine ?? null;
  } else if (d.sort) {
    s.dir = d.sort === s.sort ? -s.dir : lower.includes(d.sort) ? 1 : -1;
    s.sort = d.sort;
  } else if (d.gpu) s.metric = d.gpu;
  else if (b.id === "summary") s.summary = !s.summary;
  else return;
  const left = Array.from(document.querySelectorAll(".scroll"), (x) => x.scrollLeft);
  render();
  if (!("suite" in d))
    document.querySelectorAll(".scroll").forEach((el, i) => (el.scrollLeft = left[i] || 0));
  const selector =
    b.id === "sealed"
      ? ".chosen .target button"
      : b.id
        ? "#" + b.id
        : Object.entries(d)
            .map(([k, v]) => "[data-" + k + '="' + CSS.escape(v) + '"]')
            .join("");
  document.querySelector(selector)?.focus({ preventScroll: true });
};
narrowGPU.onchange = () => {
  if (rows.length && s.suite === 2) render();
};
new ResizeObserver(() => {
  if (rows.length && s.suite !== 2) {
    const svg = $("spine-svg") || $("bnn-svg");
    if (svg && svg.clientWidth && svg.clientWidth !== Number(svg.dataset.width)) render();
  }
}).observe($("main"));

function archiveTable(data) {
  const body = data.summary
    .map(
      (q) => `<tr><th scope="row">${esc(q.label)}</th><td>${esc(q.headline)}</td>
    <td class="left">${esc(q.criterion)}</td><td class="left">${esc(q.sub)}</td></tr>`,
    )
    .join("");
  return `<div class="note"><b>Archived v0.3</b><span>These runs used self-diagnostics (R̂, divergences and bulk ESS). They predate Referee v2 and use a different scoring protocol.</span></div>
    <div class="heading"><h2>${esc(data.label)}</h2><span class="caption">${esc(data.rev)} · ${esc(data.date)} · ${esc(data.hardware_badge)}</span></div>
    <div class="scroll"><table class="detail archived"><thead><tr><th class="left">Measure</th><th>Result</th>
    <th class="left">Criterion</th><th class="left">Comparison</th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function recordTable(data) {
  const release = EvalResults.normalizeRelease(data);
  const body = release.paper_evals.targets
    .flatMap((r) =>
      Object.entries(r.methods).map(
        ([id, m]) =>
          `<tr><th scope="row">${esc(r.target)}</th><td class="left">${esc(engineName(id))}</td><td>${esc(m.status)}</td>
    <td>${fmt(m.apin?.primary_score, "score")}</td><td>${fmt(m.time_s, "wall_s")}</td><td>${fmt(m.evals, "evals")}</td>
    <td>${fmt(m.min_ess, "bias_ess")}</td><td>${fmt(m.max_rhat, "max_split_rhat")}</td><td>${fmt(m.divs, "evals")}</td></tr>`,
      ),
    )
    .join("");
  return `<div class="heading"><h2>Local apin results</h2><span>${esc(release.hardware)}</span></div>
    <div class="scroll"><table class="detail archived"><thead><tr><th class="left">Target</th><th class="left">Engine</th>
    <th>Status</th><th>Score</th><th>Wall s</th><th>Evals</th><th>Min ESS</th><th>Max R̂</th><th>Divergences</th></tr></thead>
    <tbody>${body}</tbody></table></div>`;
}
async function fetchText(path) {
  const response = await fetch("data/" + path);
  if (!response.ok) throw new Error("Could not load " + path + ".");
  return response.text();
}
async function loadRelease(rev, file) {
  const request = ++version;
  $("error").hidden = true;
  $("download").disabled = true;
  try {
    const text = await (file ? file.text() : fetchText("releases/" + rev + ".json"));
    if (request !== version) return;
    const data = JSON.parse(text),
      archived = data.schema === 3 && !data.source_format && Array.isArray(data.summary);
    const dataset = archived ? [] : benchmarkRows(data);
    if (
      dataset.some(
        (r) =>
          typeof r.target !== "string" ||
          !Object.keys(r.methods).length ||
          Object.values(r.methods).some((m) => !m || typeof m !== "object"),
      )
    )
      throw new Error("Missing target or method results.");
    const table = dataset.length ? "" : archived ? archiveTable(data) : recordTable(data);
    current = { rev, data, text, file };
    rows = dataset;
    s = state();
    if (rows.length) {
      s.suite = rows[0].suite;
      s.lane = rows[0].lane;
      render();
    } else $("main").innerHTML = table + back;
    $("source").textContent = file
      ? "Local file · " + file.name
      : archived
        ? "Cascade v0.3 · " + rev
        : "Cascade v0.5 · apin Referee v2 · " + data.date;
    $("release").querySelector('[value="local"]')?.remove();
    if (file) $("release").add(new Option(file.name, "local"));
    $("release").value = rev;
  } catch (error) {
    if (request !== version) return;
    $("error").hidden = false;
    $("error").textContent = file
      ? error.message.includes("quarantined")
        ? "This run contains quarantined shards. Choose a scored run."
        : "Choose a valid apin run.json or bake-off file."
      : "Could not load the release. Select it again to retry.";
    if (!current) $("main").textContent = "";
    $("release").value = current?.rev ?? "";
  } finally {
    if (request === version) $("download").disabled = !current;
  }
}
$("release").onchange = (ev) => loadRelease(ev.target.value);
$("load").onclick = () => $("file").click();
$("file").onchange = (ev) => {
  const file = ev.target.files[0];
  if (file) loadRelease("local", file);
  ev.target.value = "";
};
$("download").onclick = async () => {
  const { file, data, rev, text } = current;
  $("error").hidden = true;
  try {
    let source = text;
    if (!file && data.atlas?.cell_files) {
      const parts = await Promise.all(data.atlas.cell_files.map((path) => fetchText("releases/" + path)));
      source = EvalResults.restoreArchive(text, parts);
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([source], { type: "application/json" }));
    a.download = file?.name ?? rev + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch {
    $("error").hidden = false;
    $("error").textContent = "Could not download the full release. Try again.";
  }
};
async function start() {
  try {
    manifest = JSON.parse(await fetchText("releases.json"));
    for (const r of manifest.releases) {
      const title = r.archived
        ? "v0.3 · " + r.rev + " · " + r.label.split(" —")[0]
        : "Cascade v0.5 (apin Referee v2)";
      $("release").add(new Option(title, r.rev));
    }
    await loadRelease(manifest.default_rev);
  } catch {
    $("main").textContent = "Could not load the release list. Reload the page to retry.";
  }
}
start();
