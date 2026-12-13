/* Numenomics Eval — page controller: loads release JSON (schema 3) and maps
 * every exported metric onto the EvalCharts primitives, in the vocabulary
 * samplers are judged by: rank-normalised R̂ ≤ 1.01, divergences, bulk/tail
 * ESS, ESS per 1k evaluations and relative efficiency vs NUTS. The apin
 * bake-off release adds Referee v2 rungs and Bias-ESS and keeps the
 * diagnostics it never measured visibly unmeasured. */
(() => {
  "use strict";
  const C = window.EvalCharts;
  const { esc, fmt } = C;
  const $ = (id) => document.getElementById(id);

  // apin v0.5 bake-off, and the sibling sites the page cross-references.
  const BAKEOFF_FORMAT = "apin_sota_bakeoff";
  const XREF = {
    flywheel: "https://apin.numenomics.com",
    atlas: "https://atlas.numenomics.com",
  };

  const state = {
    manifest: null,
    cache: new Map(),
    rev: null,
    base: null,
    tab: "paper",
    atlas: { metric: "tv", enc: "tv", pinTarget: null, pinMethod: null, ghost: true, paretoTarget: null },
    highd: { metric: "gated", ghost: true },
    friends: { metric: "gate", ghost: true },
    nn: { metric: "acc_pct" },
    paper: { suite: "all", metric: "gate" },
  };

  /* ================================================================ data */

  async function load(rev) {
    if (!rev || rev === "none") return null;
    if (!state.cache.has(rev)) {
      state.cache.set(rev, fetch(`data/releases/${rev}.json`).then((r) => {
        if (!r.ok) throw new Error(`release ${rev}: HTTP ${r.status}`);
        return r.json();
      }).then((data) => EvalResults.normalizeRelease(data, { rev })));
    }
    return state.cache.get(rev);
  }

  function ingestApinData(data, name) {
    const rev = (name || "apin-run").replace(/\.json$/i, "");
    const normalized = EvalResults.normalizeRelease(data, { rev });
    const key = normalized.rev;
    if (normalized._blobUrl) URL.revokeObjectURL(normalized._blobUrl);
    normalized._blobUrl = URL.createObjectURL(new Blob([JSON.stringify(normalized, null, 2)], { type: "application/json" }));
    state.cache.set(key, Promise.resolve(normalized));
    if (!state.manifest.releases.some((r) => r.rev === key)) {
      state.manifest.releases.unshift({
        rev: key,
        label: normalized.label || key,
        date: normalized.date || "apin",
        hardware_badge: normalized.hardware_badge || "apin",
        summary: normalized.summary || [],
      });
    }
    return selectRelease(key, state.base);
  }

  let R = null; // current release
  let B = null; // baseline release (or null)

  // The apin bake-off: Referee v2 rungs and Bias-ESS, no R̂ or divergences on CPU.
  const isBakeoff = () => Boolean(R && (R.source_format === BAKEOFF_FORMAT || R.rev === "v05_sota"));

  /* ================================================================ widgets */



  function bindSeg(id, get, set) {
    const host = $(id);
    const btns = () => [...host.querySelectorAll("[role=radio]")];
    const sync = () => btns().forEach((b) => {
      const on = b.dataset.v === get();
      b.setAttribute("aria-checked", on);
      b.tabIndex = on ? 0 : -1;
    });
    host.addEventListener("click", (e) => {
      const b = e.target.closest("[role=radio]");
      if (!b) return;
      set(b.dataset.v);
      sync();
      if (!b.isConnected) btns().find((x) => x.dataset.v === get())?.focus({ preventScroll: true });
    });
    host.addEventListener("keydown", (e) => {
      if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(e.key)) return;
      e.preventDefault();
      const list = btns();
      const i = list.findIndex((b) => b.dataset.v === get());
      const n = list[(i + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : list.length - 1)) % list.length];
      set(n.dataset.v);
      sync();
      btns().find((b) => b.dataset.v === n.dataset.v)?.focus();
    });
    sync();

    return sync;
  }

  function status(kind, text) {
    const icon = { ok: "✓", incomplete: "◐", timeout: "⏱", unverified: "?", fail: "✕", warn: "!", crash: "✕", invalid: "✕", abstain: "◐" }[kind] || "•";
    return `<span class="st st-${esc(kind)}"><b aria-hidden="true">${icon}</b>${esc(text ?? kind)}</span>`;
  }

  const mcell = (id) => `<span class="mcell">${C.glyphIcon(id, 12)}${esc(C.method(id).label)}</span>`;
  const pill = (t) => (t ? `<span class="pill">${esc(t)}</span>` : "—");
  const seedList = (arr, kind) => (arr || []).map((v) => fmt(v, kind)).join("  ");

  /* ================================================================ header */

  // "date · rev — label", plus an archived marker when the label carries none of its own
  function releaseOption(r) {
    const label = String(r.label ?? "");
    return `${esc(r.date)} · ${esc(r.rev)} — ${esc(label)}${r.archived && !/\barchived\b/i.test(label) ? " · archived" : ""}`;
  }

  function renderHeader() {
    $("hw-badge").textContent = R.hardware_badge;
    $("download").href = R._blobUrl || `data/releases/${R.rev}.json`;
    $("download").download = `${R.rev}.json`;
    const rel = state.manifest.releases;
    $("release-select").innerHTML = rel.map((r) => `<option value="${esc(r.rev)}">${releaseOption(r)}</option>`).join("");
    $("release-select").value = state.rev;
    $("baseline-select").innerHTML =
      rel.filter((r) => r.rev !== state.rev).map((r) => `<option value="${r.rev}">${r.rev}</option>`).join("") +
      `<option value="none">none</option>`;
    $("baseline-select").value = state.base || "none";
    const tc = {
      paper: R.paper_evals ? R.paper_evals.n_targets : "—",
      highd: R.highd.n_targets,
      friends: `${R.friends.n_classical}+${R.friends.n_nn}`,
      atlas: R.atlas.n_targets,
    };
    for (const [k, v] of Object.entries(tc)) $(`tc-${k}`).textContent = v;
    $("foot").innerHTML = `<span>${esc(R.rev)}</span><span>${esc(R.date)}</span><span>${esc(R.hardware)}</span>`;
  }

  /* ================================================================ atlas */

  const ATLAS_FOCUS = ["vnext_eps004", "vnext", "cascade_v02", "best_general", "crown_os"];

  function atlasCell(rel, target, m) {
    if (!rel) return null;
    const a = rel.atlas;
    if (m === "best_general") {
      const bm = a.per_target[target]?.best_general?.method;
      return bm ? { ...a.cells[target][bm], _method: bm } : null;
    }
    return a.cells[target]?.[m] || null;
  }

  function atlasTip(target, m, c) {
    if (!c) return "";
    const n = R.atlas.methods.length;
    const real = c._method || m;
    const bc = atlasCell(B, target, m);
    const s = c.seeds;
    return C.tipRows(
      `${C.glyphIcon(m === "best_general" ? "best_general" : real, 12)} ${esc(C.method(real).label)}${c._method ? " · best non-oracle" : ""}`,
      esc(target),
      [
        ["Median TV", fmt(c.tv?.median)],
        ["Mean TV", fmt(c.tv?.mean)],
        ["IQR", `${fmt(c.tv?.q25)} – ${fmt(c.tv?.q75)}`],
        ["Min – max", `${fmt(c.tv?.min)} – ${fmt(c.tv?.max)}`],
        ["OK", `${c.ok_count}/${c.n}`],
        ["Rank", `${c.rank ?? "—"} of ${n}`],
        ["Relative to best", fmt(c.rel_best, "x")],
        ["Median time (s)", fmt(c.median_time_s)],
        ["Median draws", fmt(c.median_draws, "int")],
        ["Draws/s", fmt(c.draws_per_s)],
        c.median_ess !== undefined ? ["Median ESS", fmt(c.median_ess)] : null,
        c.median_evals !== undefined ? ["Median evals", fmt(c.median_evals, "int")] : null,
        bc ? [`${B.rev} median TV`, fmt(bc.tv?.median)] : null,
        ["Seed TV", `<span class="seeds">${seedList(s.tv)}</span>`],
        ["Seed time", `<span class="seeds">${seedList(s.time_s)}</span>`],
      ]
    );
  }

  function renderAtlas() {
    const a = R.atlas;
    $("atlas-note").textContent = R.rev === "9ed045a"
      ? "The raw files mark all 170 runs at ε = 0.04 as complete. A separate report flags 130 failures. The discrepancy is unresolved, so treat these rankings as provisional."
      : "";
    const figs = [$("atlas-fig"), $("atlas-matrix"), $("atlas-detail")].map((h) => h.closest(".fig"));
    if (!a || !a.targets.length) {
      // The bake-off ran no 2D grid targets; point at the sites that did.
      const pointer = isBakeoff();
      $("atlas-dims").innerHTML = pointer
        ? `This bake-off has no 2D grid targets. Samplers drawn against ground-truth grids are in the <a href="${XREF.atlas}">2D interactive teaching atlas</a>, and the paired Referee v2 leaderboard is on <a href="${XREF.flywheel}">apin Flywheel</a>.`
        : "No 2D atlas records in this dataset.";
      $("atlas-wins").innerHTML = "";
      $("atlas-key").innerHTML = "";
      $("atlas-fig").innerHTML = "";
      $("atlas-matrix").innerHTML = "";
      $("atlas-detail-title").textContent = "Pinned";
      $("atlas-detail").innerHTML = "";
      $("atlas-unpin").hidden = true;
      $("atlas-guide").hidden = pointer;
      figs.forEach((f) => (f.hidden = pointer));
      return;
    }
    $("atlas-guide").hidden = false;
    figs.forEach((f) => (f.hidden = false));
    $("atlas-dims").innerHTML = `<b>${a.n_targets}</b> targets <b>${a.n_baseline_methods}</b> comparison methods <b>${a.n_seeds}</b> seeds`;
    // win grid
    const vk = Object.keys(a.wins);
    const crit = [["vs_v02", "TV ≤ v0.2"], ["vs_general", "TV ≤ best general"], ["vs_all", "TV ≤ best overall"]];
    $("atlas-wins").innerHTML = `<table class="wins"><thead><tr><th></th><th scope="col">Runs marked complete</th>${crit.map(([, l]) => `<th scope="col">${l}</th>`).join("")}</tr></thead><tbody>${vk
      .map((k) => `<tr><th scope="row">${mcell(k)}</th><td>${frac(...EvalResults.atlasCompletion(a, k))}</td>${crit.map(([c]) => {
        const w = a.wins[k][c];
        const bw = B?.atlas?.wins?.[k]?.[c];
        const d = bw === undefined ? "" : w - bw;
        return `<td><b>${w}</b>/${a.n_targets}${d !== "" && d !== 0 ? ` <span class="${d > 0 ? "up" : "down"}">${d > 0 ? "+" : ""}${d}</span>` : ""}</td>`;
      }).join("")}</tr>`)
      .join("")}</tbody></table>`;

    const focus = ATLAS_FOCUS.filter((m) => m === "best_general" || a.methods.includes(m));
    $("atlas-key").innerHTML = C.legend(focus) + (B && state.atlas.ghost ? `<span class="key-item"><svg class="glyph" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="3.6" class="ghost-k"/></svg><span>${esc(B.rev)} median</span></span>` : "") + `<span class="key-item"><svg class="glyph" width="22" height="14" aria-hidden="true"><line x1="2" x2="20" y1="7" y2="7" class="iqr-k"/><circle cx="5" cy="7" r="1.8" class="seed-k"/><circle cx="16" cy="7" r="1.8" class="seed-k"/></svg><span>IQR · seeds</span></span>`;

    const targets = a.targets;
    if (!state.atlas.paretoTarget || !targets.includes(state.atlas.paretoTarget)) state.atlas.paretoTarget = state.atlas.pinTarget || targets[0];
    $("atlas-target").innerHTML = targets.map((t) => `<option>${esc(t)}</option>`).join("");
    $("atlas-target").value = state.atlas.paretoTarget;
    $("atlas-target-wrap").hidden = state.atlas.metric !== "pareto";
    $("atlas-ghost").closest(".check").hidden = state.atlas.metric === "pareto" || !B;

    const host = $("atlas-fig");
    const metric = state.atlas.metric;
    if (metric === "pareto") {
      const t = state.atlas.paretoTarget;
      const pts = a.methods.map((m) => {
        const c = a.cells[t][m];
        if (!c || !c.tv) return null;
        const isFocus = ATLAS_FOCUS.includes(m);
        return { method: m, x: c.median_time_s, y: c.tv.median, label: C.method(m).short, context: !isFocus, tip: atlasTip(t, m, c) };
      }).filter(Boolean);
      C.scatter(host, {
        aria: `Total variation versus wall time for ${t}`,
        panels: [{ title: t, points: pts }],
        x: { scale: "log", label: "median wall time (s), log" },
        y: { scale: "log", label: "median TV = ½∑|p̂ − p|", better: "lower" },
        front: true,
        height: 380,
      });
    } else {
      const ghost = state.atlas.ghost && B;
      const groups = targets.map((t) => ({
        key: t,
        label: t,
        meta: `best ${a.per_target[t].best_general.method}`,
        rows: focus.map((m) => {
          const c = atlasCell(R, t, m);
          const bc = ghost ? atlasCell(B, t, m) : null;
          let cell = null;
          if (c) {
            if (metric === "tv") cell = { value: c.tv?.median, lo: c.tv?.q25, hi: c.tv?.q75, seeds: c.seeds.tv, ghost: bc?.tv?.median };
            if (metric === "time") cell = { value: c.median_time_s, lo: c.time?.q25, hi: c.time?.q75, seeds: c.seeds.time_s, ghost: bc?.median_time_s };
            if (metric === "ok") cell = { value: c.ok_count, ghost: bc?.ok_count, mark: true };
          }
          return { method: m, cells: [cell], tip: atlasTip(t, m, c) };
        }),
      }));
      const panel = {
        tv: { title: "TV = ½∑|p̂ − p|", unit: "median, IQR, 10 seeds", scale: "log", better: "lower" },
        time: { title: "Wall time", unit: "s", scale: "log", better: "lower" },
        ok: { title: "Completion", unit: "ok / 10", scale: "linear", better: "higher", bar: true, min: 0, max: 10 },
      }[metric];
      C.rowChart(host, {
        aria: `Atlas ${panel.title} by target`,
        groups,
        panels: [panel],
        pitch: 17,
        highlight: state.atlas.pinTarget,
        onGroup: (k) => pinAtlas(k, null),
      });
    }
    renderAtlasMatrix();
    renderAtlasDetail();
  }

  function pinAtlas(target, m) {
    state.atlas.pinTarget = target;
    state.atlas.pinMethod = m;
    if (target) state.atlas.paretoTarget = target;
    renderAtlas();
  }

  function renderAtlasMatrix() {
    const a = R.atlas;
    if (!a || !a.targets.length) { $("atlas-matrix").innerHTML = ""; return; }
    const enc = state.atlas.enc;
    const def = {
      tv: { kind: "log", label: "median TV = ½∑|p̂ − p|", get: (c) => c.tv?.median, text: (v) => v.toFixed(3).replace(/^0\./, "."), best: (c) => c.rank === 1 },
      rel: { kind: "log", label: "median TV ÷ row best", get: (c) => c.rel_best, text: (v) => (v < 10 ? v.toFixed(2) : v.toFixed(0)), best: (c) => c.rank === 1, fmt: (v) => fmt(v, "x") },
      time: { kind: "log", label: "median wall time (s)", get: (c) => c.median_time_s, text: (v) => fmt(v), best: null },
      rank: { kind: "linear", label: `rank of ${a.methods.length}`, get: (c) => c.rank, text: (v) => String(v), best: (c) => c.rank === 1, fmt: (v) => String(Math.round(v)) },
      ok: { kind: "linear", label: "ok seeds of 10", get: (c) => c.ok_count, text: (v) => String(v), best: null, invert: true, fmt: (v) => String(Math.round(v)) },
    }[enc];
    const fastest = {};
    if (enc === "time") for (const t of a.targets) {
      fastest[t] = Math.min(...a.methods.map((m) => a.cells[t][m]?.median_time_s).filter((v) => v !== null && v !== undefined));
    }
    C.matrix($("atlas-matrix"), {
      rows: a.targets.map((t) => ({ key: t, label: t })),
      cols: a.methods.map((m) => ({ key: m, label: C.METHODS[m] ? C.method(m).short : m, focus: ATLAS_FOCUS.includes(m) })),
      cell: (t, m) => {
        const c = a.cells[t][m];
        if (!c) return null;
        const v = def.get(c);
        if (v === null || v === undefined) return null;
        return {
          v,
          text: def.text(v),
          tip: atlasTip(t, m, c),
          best: enc === "time" ? v === fastest[t] : def.best ? def.best(c) : false,
          flag: c.ok_count < c.n,
        };
      },
      scale: { kind: def.kind, label: def.label, invert: def.invert, fmt: def.fmt },
      pinRow: state.atlas.pinTarget,
      pinCol: state.atlas.pinMethod,
      onRow: (t) => pinAtlas(state.atlas.pinTarget === t ? null : t, null),
      onCol: (m) => pinAtlas(null, state.atlas.pinMethod === m ? null : m),
    });
  }

  function renderAtlasDetail() {
    const a = R.atlas;
    if (!a || !a.targets.length) { $("atlas-detail").innerHTML = ""; return; }
    const pm = state.atlas.pinMethod;
    const pt = state.atlas.pinTarget || (pm ? null : a.targets[0]);
    $("atlas-unpin").hidden = !(state.atlas.pinMethod || state.atlas.pinTarget);
    const base = (t, m) => atlasCell(B, t, m)?.tv?.median;
    const cols = [
      { key: "rank", label: "Rank", kind: "int" },
      { key: "med", label: "Median TV", spark: { scale: "log" }, get: (r) => r.c.tv?.median },
      { key: "mean", label: "Mean", get: (r) => r.c.tv?.mean },
      { key: "q25", label: "Q25", get: (r) => r.c.tv?.q25 },
      { key: "q75", label: "Q75", get: (r) => r.c.tv?.q75 },
      { key: "min", label: "Min", get: (r) => r.c.tv?.min },
      { key: "max", label: "Max", get: (r) => r.c.tv?.max },
      { key: "ok", label: "Completed", kind: "int", get: (r) => r.c.ok_count },
      { key: "time", label: "Time (s)", spark: { scale: "log" }, get: (r) => r.c.median_time_s },
      { key: "draws", label: "Draws", kind: "int", get: (r) => r.c.median_draws },
      { key: "dps", label: "Draws/s", get: (r) => r.c.draws_per_s },
      { key: "rel", label: "÷ best", kind: "x", get: (r) => r.c.rel_best },
    ];
    if (a.cells[a.targets[0]][a.methods[a.methods.length - 1]]?.median_ess !== undefined) {
      cols.push({ key: "ess", label: "ESS", get: (r) => r.c.median_ess }, { key: "evals", label: "Evals", kind: "int", get: (r) => r.c.median_evals });
    }
    if (B) cols.push({ key: "dbase", label: `Δ vs ${B.rev}`, title: "median TV minus baseline median TV", get: (r) => (r.b === undefined || r.b === null || r.c.tv?.median === undefined ? null : r.c.tv.median - r.b) });

    let rows, first;
    if (pm) {
      $("atlas-detail-title").innerHTML = `${C.glyphIcon(pm, 13)} ${esc(C.method(pm).label)} <span class="dim">across ${a.n_targets} targets</span>`;
      rows = a.targets.map((t, i) => ({ i, t, m: pm, c: a.cells[t][pm], b: base(t, pm) })).filter((r) => r.c);
      first = { key: "t", label: "Target", kind: "text", get: (r) => r.i, html: (r) => esc(r.t) };
    } else {
      $("atlas-detail-title").innerHTML = `${esc(pt)} <span class="dim">all ${a.methods.length} methods</span>`;
      rows = a.methods.map((m) => ({ t: pt, m, c: a.cells[pt][m], b: base(pt, m) })).filter((r) => r.c);
      first = { key: "m", label: "Method", kind: "text", get: (r) => r.m, html: (r) => mcell(r.m) };
    }
    rows.forEach((r) => (r.rank = r.c.rank));
    C.table($("atlas-detail"), {
      columns: [first, ...cols],
      rows,
      sort: pm ? { key: "t", dir: 1 } : { key: "rank", dir: 1 },
      rowClass: (r) => (ATLAS_FOCUS.includes(r.m) && !pm ? "focus" : ""),
    });
  }

  /* ================================================================ shared sampler vocabulary */

  // Every tab that runs MCMC speaks the same panels: rank-normalised R̂ on a
  // log(R̂ − 1) axis with the Vehtari et al. (2021) 1.01 line, divergences as
  // a green 0 or a red count, bulk/tail ESS, ESS per 1k evaluations,
  // standardised moment errors and vNext ÷ comparator lollipops centred at 1×.
  const RHAT_PANEL = { title: "max R̂", unit: "rank-normalised split-R̂", scale: "log", better: "lower", tick: C.rhatTick, axis: "", refs: [{ v: 0.01, label: "1.01" }] };
  const DIV_PANEL = { title: "Divergences", scale: "linear", better: "lower", bar: true, noteRoom: 26 };
  const MU_ERR = "|μ̂ − μ*| / σ*";
  const SD_ERR = "|σ̂ − σ*| / σ*";
  const nn = (v) => v !== null && v !== undefined && Number.isFinite(v);
  const median = (vs) => {
    const s = vs.filter(nn).sort((a, b) => a - b);
    if (!s.length) return null;
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const divNote = (v) => (nn(v) ? { note: v === 0 ? "0" : fmt(v, "int"), noteCls: v === 0 ? "good" : "crit" } : {});
  const gateHtml = (pass, text) => (pass === null || pass === undefined ? "—" : pass ? status("ok", text || "pass") : status("fail", text || "fail"));
  const ratioCls = (v) => (nn(v) ? (v >= 1 ? "up" : "down") : "");
  const ratioHtml = (v) => (nn(v) ? `<span class="ratio ${ratioCls(v)}">${fmt(v, "x")}</span>` : "—");
  const seedKey = `<span class="key-item"><svg class="glyph" width="22" height="14" aria-hidden="true"><circle cx="5" cy="7" r="1.8" class="seed-k"/><circle cx="11" cy="7" r="1.8" class="seed-k"/><circle cx="17" cy="7" r="1.8" class="seed-k"/></svg><span>seeds</span></span>`;
  const rhatKey = `<span class="key-item"><svg class="glyph" width="16" height="14" aria-hidden="true"><line x1="8" x2="8" y1="1" y2="13" class="ref-k"/></svg><span>R̂ = 1.01</span></span>`;
  const divKey = `<span class="key-item"><b class="note-k good">0</b><b class="note-k crit">12</b><span>divergences</span></span>`;
  const ratioKey = (vs, hero = "Cascade") => `<span class="key-item"><svg class="glyph" width="28" height="14" aria-hidden="true"><line x1="14" x2="14" y1="1" y2="13" class="unity-k"/><line x1="14" x2="26" y1="7" y2="7" class="stem-k win"/></svg><span>${esc(hero)} ÷ ${esc(vs)} &gt; 1×</span></span><span class="key-item"><svg class="glyph" width="28" height="14" aria-hidden="true"><line x1="14" x2="14" y1="1" y2="13" class="unity-k"/><line x1="2" x2="14" y1="7" y2="7" class="stem-k loss"/></svg><span>&lt; 1×</span></span>`;

  /* ---- what a release measures ------------------------------------------
   * Legacy releases report each sampler's own ESS, R̂ and divergences. The apin
   * bake-off reports Referee v2 rungs and Bias-ESS and never recorded R̂ or
   * divergences on its CPU lanes, so the same views must say "unmeasured"
   * there instead of "0 of n". */

  const ESS_NAME = () => (isBakeoff() ? "Bias-ESS (worst group)" : "Reported ESS");
  const ESS_SHORT = () => (isBakeoff() ? "Bias-ESS" : "ESS");
  const noData = (host, text) => { host.innerHTML = `<p class="dims">${esc(text)}</p>`; };
  const seeded = (c, field) => (c.seeds?.[field] || []).some(nn);
  // "k of n" over recorded seeds; "—" when the release recorded no such seed value
  const seedFrac = (c, field, k) => (isBakeoff() && !seeded(c, field) ? "—" : `${k}/${c.ran}`);
  const runsFrac = (cells) => frac(cells.reduce((s, c) => s + c.ok_count, 0), cells.reduce((s, c) => s + c.n, 0));
  // A gate nobody measured reads "—", never "0 of n": unmeasured is not failed.
  const gateCell = (cells) => (isBakeoff() && !cells.some((c) => c.gate !== null && c.gate !== undefined)
    ? "—"
    : frac(cells.filter((c) => c.gate).length, cells.length));
  // R̂ or divergences a lane never recorded, neither per cell nor per seed
  const unmeasured = (sp, c) => isBakeoff() && (sp.f === "max_rhat" || sp.f === "divs") && !nn(c[sp.f]) && !seeded(c, sp.f);
  const missingLabel = (sp, c) => (c.status === "timeout" ? "timeout"
    : sp.unv && c.unverified_count ? "no reference"
    : unmeasured(sp, c) ? "unmeasured" : "n/a");
  const diagNote = (ids) => (isBakeoff() && ids.some((k) => k === "rhat" || k === "divs")
    ? `<span class="key-item"><span class="note-k">—</span><span>no mark: not recorded by this lane, so unmeasured and not failed</span></span>`
    : "");

  // Outcomes apin records per run; the run bars fold them into their last slot.
  const APIN_KINDS = ["crash", "invalid", "abstain"];
  const WORST_KIND = [...APIN_KINDS, "timeout", "incomplete"];
  const worstOf = (statuses, fallback) => WORST_KIND.find((k) => statuses.includes(k)) || fallback;
  const worstKind = (c) => worstOf(c.seeds.status, c.status);
  const seedStatus = (s) => s.status.map((st) => (APIN_KINDS.includes(st) ? status(st, st) : esc(st))).join("  ");
  const reliabilityChip = (k) => (k ? status(k === "silent_fail" ? "fail" : k === "ok" ? "ok" : k, k) : "—");
  // Referee v2 context stored with each bake-off cell
  const refereeRows = (c) => {
    const a = c.apin;
    if (!a) return [];
    return [
      a.reliability ? ["Referee reliability", reliabilityChip(a.reliability)] : null,
      a.rungs ? ["Rungs (iid@n)", esc(a.rungs)] : null,
      nn(a.bias_ess_median) ? [`${ESS_SHORT()} median`, fmt(a.bias_ess_median)] : null,
      a.worst_group ? ["Worst functional group", esc(a.worst_group)] : null,
      nn(a.median_n_rel) ? ["Reliable draws (median)", fmt(a.median_n_rel, "int")] : null,
      nn(a.rmst_s) ? ["Time to a reliable draw (s)", fmt(a.rmst_s)] : null,
      nn(a.compile_s) ? ["Model build (s), not in wall time", fmt(a.compile_s)] : null,
      a.routing_kernel ? ["Routing kernel", esc(a.routing_kernel)] : null,
    ];
  };

  /* ---- heroes and comparators -------------------------------------------
   * Ratios and highlights are written for the hero of a target: Cascade in the
   * archived releases, Numenomics in the bake-off. Comparators are whatever the
   * release's rel blocks name, legacy ones first. */
  const HEROES = ["numenomics", "numenomics_gpu_t4", "Cascade_vNext"];
  // First hero in a methods object, or in a list of method ids.
  const heroOf = (m) => (m ? HEROES.find((h) => (Array.isArray(m) ? m.includes(h) : Boolean(m[h]))) || null : null);
  const COMPARATORS = ["Plain_NUTS", "Nutpie"];
  const comparatorsOf = (rows) => {
    const named = new Set(rows.flatMap((r) => Object.keys(r.rel || {})));
    return [...COMPARATORS.filter((k) => named.has(k)), ...[...named].filter((k) => !COMPARATORS.includes(k))];
  };
  // One name for a set of methods when a view mixes several of them.
  const familyName = (ids, fallback) => {
    const first = ids.length ? C.method(ids[0]).short.split(" ")[0] : "";
    return ids.length && ids.every((id) => C.method(id).short.split(" ")[0] === first) ? first : fallback;
  };
  const REL3 = [
    { title: "ESS", f: "min_ess" },
    { title: "ESS / 1k evals", f: "ess_per_kgrad" },
    { title: "ESS/s", f: "ess_per_s" },
  ];
  // "× NUTS ESS · /1k · /s" for a full legacy block; only the parts a block carries otherwise.
  const relRow = (k, block) => {
    const parts = REL3.filter((p) => p.f in block);
    const names = { min_ess: ESS_SHORT(), ess_per_kgrad: "/1k", ess_per_s: "/s" };
    return [
      `× ${C.method(k).short} ${parts.map((p) => names[p.f]).join(" · ")}`,
      parts.map((p) => fmt(block[p.f], "x")).join(" · "),
    ];
  };
  // Ratio panels that carry data in the current selection.
  const relPanelsOf = (blocks, ess) => REL3
    .filter((p) => blocks.some((b) => b && nn(b[p.f])))
    .map((p) => (p.f === "min_ess" ? { ...p, title: ess } : p));

  // Split n panels across stacked charts so each panel keeps a readable width.
  function rowCharts(host, spec) {
    const W = host.clientWidth || host.parentElement.clientWidth || 800;
    const per = Math.max(1, Math.min(spec.panels.length, Math.floor((W - (W < 620 ? 136 : 228)) / 230)));
    const chunks = [];
    for (let i = 0; i < spec.panels.length; i += per) chunks.push([i, Math.min(spec.panels.length, i + per)]);
    host.innerHTML = chunks.map(() => `<div class="sub-host"></div>`).join("");
    [...host.children].forEach((h, k) => {
      const [a, b] = chunks[k];
      C.rowChart(h, {
        ...spec,
        panels: spec.panels.slice(a, b),
        groups: spec.groups.map((g) => ({ ...g, rows: g.rows.map((r) => ({ ...r, cells: r.cells.slice(a, b) })) })),
      });
    });
  }

  // methods × headline diagnostics, shown in each panel header
  function methodSummary(id, cols, rows) {
    $(id).innerHTML = `<table class="wins"><thead><tr><th></th>${cols.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>${rows
      .map((r) => `<tr><th scope="row">${mcell(r.m)}</th>${r.cells.map((c) => `<td>${c}</td>`).join("")}</tr>`)
      .join("")}</tbody></table>`;
  }
  const frac = (k, n) => (n ? `<b>${k}</b>/${n}` : "—");
  // median over the targets that report the metric; flags a short sample (censored / no grads)
  const medN = (vs, total) => {
    const n = vs.filter(nn).length;
    return `<b>${fmt(median(vs))}</b>${n && n < total ? ` <span class="dim">n=${n}</span>` : ""}`;
  };

  /* ================================================================ high-d */

  // f = summary field, s = per-run field, x = value transform
  const HD_PANELS = {
    bulk_s: { title: "Bulk ESS/s", unit: "R̂-gated, min over coords", scale: "log", better: "higher", f: "median_gated_bulk_min_ess_per_s", s: "gated_bulk_min_ess_per_s", missing: "censored" },
    tail_s: { title: "Tail ESS/s", unit: "R̂-gated, min over coords", scale: "log", better: "higher", f: "median_gated_tail_min_ess_per_s", s: "gated_tail_min_ess_per_s", missing: "censored" },
    bulk: { title: "Bulk ESS", unit: "min over coords", scale: "log", better: "higher", f: "median_bulk_ess", s: "raw_bulk_min_ess" },
    tail: { title: "Tail ESS", unit: "min over coords", scale: "log", better: "higher", f: "median_tail_ess", s: "raw_tail_min_ess" },
    rhat: { ...RHAT_PANEL, f: "median_max_rhat", s: "max_rhat", x: C.rhatX, missing: "n/a" },
    divs: { ...DIV_PANEL, unit: "total, all seeds", f: "total_divergences", s: null, div: true },
    bulk_k: { title: "Bulk ESS / 1k evaluations", scale: "log", better: "higher", f: "median_bulk_ess_per_kgrad", s: "bulk_ess_per_kgrad", missing: "no grads" },
    tail_k: { title: "Tail ESS / 1k evaluations", scale: "log", better: "higher", f: "median_tail_ess_per_kgrad", s: "tail_ess_per_kgrad", missing: "no grads" },
    bess: { title: "Bias-ESS/s", unit: "worst moment", scale: "log", better: "higher", f: "median_bias_ess_per_s", s: "bias_ess_per_s_worst" },
    mu: { title: MU_ERR, unit: "max over coords", scale: "log", better: "lower", f: "median_mean_err", s: "mean_err_max" },
    sd: { title: SD_ERR, unit: "max over coords", scale: "log", better: "lower", f: "median_sd_err", s: "sd_err_max" },
    eps: { title: "Worst moment error ε", scale: "linear", better: "lower", f: "median_worst_eps", s: "worst_eps", hi: "max_worst_eps", tol: true },
    tte_exec: { title: "Time to ε, exec", unit: "s", scale: "log", better: "lower", f: "median_time_to_eps_exec_s", s: "time_to_eps_exec_s", missing: "censored" },
    tte_total: { title: "Time to ε, total", unit: "s", scale: "log", better: "lower", f: "median_time_to_eps_total_s", s: "time_to_eps_total_s", missing: "censored" },
    cens: { title: "Censored", unit: "%", scale: "linear", better: "lower", bar: true, min: 0, max: 100, f: "censored_rate", pct: true },
  };
  const HD_VIEWS = {
    gated: ["bulk_s", "tail_s"], bulk_tail: ["bulk", "tail"], rhat: ["rhat", "divs"], kgrad: ["bulk_k", "tail_k"],
    bess: ["bess"], err: ["mu", "sd"], eps: ["eps"], tte: ["tte_exec", "tte_total"], div: ["divs", "cens"],
  };
  const HD_REL = [
    { title: "Bulk ESS/s", f: "bulk_ess_per_s" },
    { title: "Tail ESS/s", f: "tail_ess_per_s" },
    { title: "Bias-ESS/s", f: "bias_ess_per_s" },
  ];

  function hdTip(t, k, slot) {
    if (!slot) return "";
    const s = slot.summary;
    const runs = slot.runs;
    return C.tipRows(`${C.glyphIcon(k, 12)} ${esc(C.method(k).label)}`, esc(t), [
      ["Route", esc(s.route)],
      ["Status", `${Math.round((s.converged_rate ?? 0) * runs.length)}/${runs.length} passed`],
      ["max R̂ median / worst", `${fmt(s.median_max_rhat, "rhat")} / ${fmt(s.max_max_rhat, "rhat")}`],
      ["R̂ ≤ 1.01", `${s.rhat_ok}/${s.rhat_n}`],
      ["Divergences", fmt(s.total_divergences, "int")],
      ["Bulk / tail ESS", `${fmt(s.median_bulk_ess)} / ${fmt(s.median_tail_ess)}`],
      ["Bulk / tail ESS/s", `${fmt(s.median_gated_bulk_min_ess_per_s)} / ${fmt(s.median_gated_tail_min_ess_per_s)}`],
      ["Evaluations", fmt(s.median_evals, "int")],
      ["Bulk ESS / 1k evals", fmt(s.median_bulk_ess_per_kgrad)],
      [MU_ERR, fmt(s.median_mean_err)],
      [SD_ERR, fmt(s.median_sd_err)],
      ["Worst ε median / max", `${fmt(s.median_worst_eps)} / ${fmt(s.max_worst_eps)}`],
      ["Bias-ESS/s", fmt(s.median_bias_ess_per_s)],
      ["Time to ε exec / total", `${fmt(s.median_time_to_eps_exec_s)} / ${fmt(s.median_time_to_eps_total_s)}`],
      ["Censored / timed out", `${fmt(s.censored_rate, "pct")} / ${fmt(s.timed_out_rate, "pct")}`],
      ["Certificates", `${(s.certificates || []).length}`],
      ["Seed status", `<span class="seeds">${runs.map((r) => esc(r.status)).join("  ")}</span>`],
      ["Seed R̂", `<span class="seeds">${runs.map((r) => fmt(r.max_rhat, "rhat")).join("  ")}</span>`],
    ]);
  }

  const HD_KEY = (k) => (k === "vnext" ? "Cascade_vNext" : "v02");

  function renderHighd() {
    const h = R.highd || {};
    const empty = !(h.targets || []).length;
    const figs = [$("highd-fig"), $("highd-table")].map((el) => el.closest(".fig"));
    if (empty) {
      $("highd-dims").textContent = isBakeoff()
        ? "This bake-off has no separate high-dimensional accuracy suite. Its 100-dimensional and 64-dimensional models are scored by the Referee under Posterior models."
        : "No high-dimensional records in this dataset.";
      ["highd-sum", "highd-key", "highd-fig", "highd-table"].forEach((id) => ($(id).innerHTML = ""));
      $("highd-ghost").closest(".check").hidden = true;
      figs.forEach((f) => (f.hidden = isBakeoff()));
      return;
    }
    figs.forEach((f) => (f.hidden = false));
    $("highd-dims").innerHTML = `<b>${h.n_targets}</b> targets <b>${h.n_seeds}</b> seeds <b>${h.vnext_converged}</b>/${h.n_targets} met the accuracy test`;
    const sum = (k, f) => h.targets.map((t) => t[k]?.summary?.[f]);
    methodSummary("highd-sum", ["Accuracy test", "R̂ ≤ 1.01, no divergences", "Bulk ESS/s", "Tail ESS/s", "ESS / 1k evals"],
      ["vnext", "v02"].map((k) => ({
        m: HD_KEY(k),
        cells: [
          frac(h.targets.filter((t) => (t[k]?.summary?.converged_rate ?? 0) > 0.5).length, h.n_targets),
          frac(h.gate?.[k] ?? 0, h.n_targets),
          medN(sum(k, "median_gated_bulk_min_ess_per_s"), h.n_targets),
          medN(sum(k, "median_gated_tail_min_ess_per_s"), h.n_targets),
          medN(sum(k, "median_bulk_ess_per_kgrad"), h.n_targets),
        ],
      })));

    const view = state.highd.metric;
    const ghost = state.highd.ghost && B && view !== "rel" && view !== "frontier";
    const bmap = Object.fromEntries((B?.highd?.targets || []).map((t) => [t.target, t]));
    $("highd-ghost").closest(".check").hidden = !B || view === "rel" || view === "frontier";
    const ghostKey = ghost ? `<span class="key-item"><svg class="glyph" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="3.6" class="ghost-k"/></svg><span>${esc(B.rev)} median</span></span>` : "";
    const host = $("highd-fig");

    if (view === "rel") {
      $("highd-key").innerHTML = C.legend(["v02"]) + ratioKey("v0.2");
      const groups = h.targets.filter((t) => t.vnext && t.v02).map((t) => ({
        key: t.target, label: t.target, meta: t.vnext?.summary?.route ? `Cascade ${t.vnext.summary.route}` : "",
        rows: [{
          method: "v02",
          tip: hdTip(t.target, "Cascade_vNext", t.vnext),
          cells: HD_REL.map((p) => {
            const v = t.rel_v02?.[p.f];
            return { value: nn(v) ? v : null, missing: "v0.2 censored", note: nn(v) ? fmt(v, "x") : null, noteCls: v >= 1 ? "good" : "crit" };
          }),
        }],
      }));
      rowCharts(host, { aria: "High-D relative efficiency, Cascade over v0.2", groups, panels: HD_REL.map((p) => ({ title: `${p.title} × v0.2`, ratio: true, better: "higher", noteRoom: 40 })), pitch: 18 });
    } else if (view === "frontier") {
      $("highd-key").innerHTML = C.legend(["Cascade_vNext", "v02"]);
      C.scatter(host, {
        aria: "High-D bulk ESS against evaluations",
        panels: h.targets.map((t) => ({
          title: t.target,
          points: ["vnext", "v02"].filter((k) => t[k]).map((k) => ({
            method: HD_KEY(k), x: t[k].summary.median_evals, y: t[k].summary.median_bulk_ess, label: C.method(HD_KEY(k)).short, tip: hdTip(t.target, HD_KEY(k), t[k]),
          })),
        })),
        x: { scale: "log", label: "evaluations, log", better: "← cheaper" },
        y: { scale: "log", label: "Reported ESS", better: "higher" },
        sharedX: false, front: true, height: 210, cols: { wide: 4, narrow: 2 },
      });
    } else {
      $("highd-key").innerHTML = C.legend(["Cascade_vNext", "v02"]) + ghostKey + seedKey + (view === "rhat" || view === "div" ? (view === "rhat" ? rhatKey : "") + divKey : "");
      const specs = HD_VIEWS[view].map((k) => HD_PANELS[k]);
      const tol = h.targets[0]?.vnext?.runs?.[0]?.eps_tol;
      const panels = specs.map((p) => ({ ...p, refs: p.tol && tol ? [{ v: tol, label: `tol ${tol}` }] : p.refs || [] }));
      const val = (s, p) => {
        const v = s?.[p.f];
        if (!nn(v)) return null;
        return p.pct ? v * 100 : p.x ? p.x(v) : v;
      };
      const groups = h.targets.map((t) => ({
        key: t.target,
        label: t.target,
        meta: t.vnext?.summary?.route ? `Cascade ${t.vnext.summary.route}` : "",
        rows: ["vnext", "v02"].filter((k) => t[k]).map((k) => {
          const slot = t[k];
          const bslot = ghost ? bmap[t.target]?.[k] : null;
          return {
            method: HD_KEY(k),
            tip: hdTip(t.target, HD_KEY(k), slot),
            cells: panels.map((p) => {
              const v = val(slot.summary, p);
              const seeds = p.s ? slot.runs.map((r) => (nn(r[p.s]) ? (p.x ? p.x(r[p.s]) : r[p.s]) : null)) : [];
              return {
                value: p.scale === "log" && !(v > 0) ? null : v,
                hi: p.hi ? slot.summary[p.hi] : null,
                lo: p.hi ? Math.min(...slot.runs.map((r) => r[p.s]).filter(nn)) : null,
                seeds: p.scale === "log" ? seeds.map((x) => (x > 0 ? x : null)) : seeds,
                ghost: bslot && val(bslot.summary, p) !== null ? val(bslot.summary, p) : null,
                missing: p.missing || "n/a",
                mark: p.bar,
                ...(p.div ? divNote(v) : {}),
              };
            }),
          };
        }),
      }));
      rowCharts(host, { aria: "High-D comparison", groups, panels, pitch: 15 });
    }

    const active = { gated: "bulk", bulk_tail: "rbulk", rhat: "rhat", kgrad: "kgrad", bess: "bess", err: "mu", eps: "eps", tte: "tte_exec", div: "divs", rel: "xbulk", frontier: "evals" }[view];
    const rows = [];
    h.targets.forEach((t, i) => ["vnext", "v02"].forEach((k) => {
      if (!t[k]) return;
      rows.push({ i, t: t.target, k: HD_KEY(k), s: t[k].summary, runs: t[k].runs, rel: k === "vnext" ? t.rel_v02 : null });
    }));
    const sc = (key, label, f, kind, scale) => ({ key, label, kind, get: (r) => r.s[f], spark: key === active ? { scale, color: (r) => C.method(r.k).color } : null });
    C.table($("highd-table"), {
      columns: [
        { key: "t", label: "Target", kind: "text", get: (r) => r.i, html: (r) => esc(r.t) },
        { key: "m", label: "Method", kind: "text", get: (r) => r.k, html: (r) => mcell(r.k) },
        { key: "route", label: "Route", kind: "text", get: (r) => r.s.route, html: (r) => pill(r.s.route) },
        { key: "conv", label: "Status", kind: "text", get: (r) => r.s.converged_rate, html: (r) => {
          const n = r.runs.length, c = Math.round((r.s.converged_rate ?? 0) * n);
          return status(c === n ? "ok" : c === 0 ? "fail" : "incomplete", `${c}/${n} passed`);
        } },
        { key: "gate", label: "Diagnostic screen", kind: "text", get: (r) => (r.s.gate ? 1 : 0), html: (r) => gateHtml(r.s.gate) },
        sc("rhat", "max R̂", "median_max_rhat", "rhat", "linear"),
        { key: "rhok", label: "R̂ ≤ 1.01", kind: "text", get: (r) => r.s.rhat_ok, html: (r) => `${r.s.rhat_ok}/${r.s.rhat_n}` },
        sc("divs", "Divergences", "total_divergences", "int", "linear"),
        sc("bulk", "Bulk ESS/s", "median_gated_bulk_min_ess_per_s", undefined, "log"),
        sc("tail", "Tail ESS/s", "median_gated_tail_min_ess_per_s", undefined, "log"),
        sc("rbulk", "Bulk ESS", "median_bulk_ess", undefined, "log"),
        sc("rtail", "Tail ESS", "median_tail_ess"),
        sc("evals", "Evaluations", "median_evals", "int", "log"),
        sc("kgrad", "ESS/1k evals", "median_bulk_ess_per_kgrad", undefined, "log"),
        { key: "xbulk", label: "× v0.2 bulk", title: "Cascade ÷ v0.2, bulk ESS/s", get: (r) => r.rel?.bulk_ess_per_s, html: (r) => ratioHtml(r.rel?.bulk_ess_per_s) },
        sc("mu", MU_ERR, "median_mean_err", undefined, "log"),
        sc("sd", SD_ERR, "median_sd_err"),
        sc("eps", "ε median", "median_worst_eps", undefined, "linear"),
        sc("epsmax", "ε max", "max_worst_eps"),
        sc("bess", "Bias-ESS/s", "median_bias_ess_per_s", undefined, "log"),
        sc("tte_exec", "t→ε exec", "median_time_to_eps_exec_s", undefined, "log"),
        sc("tte_total", "t→ε total", "median_time_to_eps_total_s"),
        sc("ttime", "Total s", "median_total_time_s"),
        { key: "cens", label: "Censored", kind: "pct", get: (r) => r.s.censored_rate },
        { key: "tout", label: "Timed out", kind: "pct", get: (r) => r.s.timed_out_rate },
        { key: "cert", label: "Certs", kind: "int", title: "certificate claims", get: (r) => (r.s.certificates || []).length },
      ],
      rows,
      sort: { key: "t", dir: 1 },
    });
  }

  /* ================================================================ friends */

  const FR_PANELS = {
    rhat: { ...RHAT_PANEL, f: "max_rhat", x: C.rhatX },
    divs: { ...DIV_PANEL, f: "divs", div: true },
    min_ess: { title: "Reported ESS", scale: "log", better: "higher", f: "min_ess" },
    ess_per_kgrad: { title: "ESS / 1k evaluations", scale: "log", better: "higher", f: "ess_per_kgrad" },
    ess_per_s: { title: "ESS/s", scale: "log", better: "higher", f: "ess_per_s" },
    z: { title: `max ${MU_ERR}`, scale: "log", better: "lower", f: "max_z_err", missing: "no reference" },
    sdr: { title: `max ${SD_ERR}`, scale: "log", better: "lower", f: "max_sd_rel", missing: "no reference" },
    time_s: { title: "Wall time", unit: "s", scale: "log", better: "lower", f: "time_s" },
    evals: { title: "Evaluations", scale: "log", better: "lower", f: "evals" },
  };
  const FR_VIEWS = {
    gate: ["rhat", "divs", "min_ess", "ess_per_kgrad"], min_ess: ["min_ess"], ess_per_kgrad: ["ess_per_kgrad"], ess_per_s: ["ess_per_s"],
    rhat: ["rhat"], divs: ["divs"], err: ["z", "sdr"], time_s: ["time_s"], evals: ["evals"],
  };
  const FR_ORDER = ["Cascade_vNext", "Cascade_v02", "Plain_NUTS"];
  // The bake-off reports the Referee's Bias-ESS and computes no ESS per evaluation.
  const frPanels = () => (isBakeoff()
    ? { ...FR_PANELS, min_ess: { ...FR_PANELS.min_ess, title: ESS_NAME(), unit: "Referee v2" } }
    : FR_PANELS);
  // Default Diagnostics on the bake-off: Bias-ESS and wall time are what it
  // recorded; R-hat/divergences would be all "unmeasured".
  const frView = (view) => (isBakeoff() && view === "gate" ? ["min_ess", "time_s"] : FR_VIEWS[view]);

  function frTip(r) {
    return C.tipRows(`${C.glyphIcon(r.method, 12)} ${esc(C.method(r.method).label)}`, esc(r.model), [
      ...(isBakeoff() ? ["Runs", status(worstKind(r), `${worstKind(r)} ${r.ok_count}/${r.n}`)] : []),
      ["R̂ ≤ 1.01, no divergences", gateHtml(r.gate)],
      ["max R̂", fmt(r.max_rhat, "rhat")], ["Divergences", fmt(r.divs, "int")],
      [ESS_NAME(), fmt(r.min_ess)], ["ESS / 1k evals", fmt(r.ess_per_kgrad)], ["ESS/s", fmt(r.ess_per_s)],
      ["Time (s)", fmt(r.time_s)], ["Evals", fmt(r.evals, "int")],
      ...Object.keys(r.rel || {}).filter((k) => r.rel[k]).map((k) => relRow(k, r.rel[k])),
      ...refereeRows(r),
      r.route ? ["Route", esc(r.route)] : null, r.ok !== null && r.ok !== undefined ? ["ok", String(r.ok)] : null,
      nn(r.max_z_err) ? [`max ${MU_ERR}`, fmt(r.max_z_err)] : null,
      nn(r.max_sd_rel) ? [`max ${SD_ERR}`, fmt(r.max_sd_rel)] : null,
      r.low_d_logM_ess != null ? ["Low-d logM ESS", fmt(r.low_d_logM_ess)] : null,
      r.elpd != null ? ["ELPD", fmt(r.elpd)] : null, r.brier != null ? ["Brier", fmt(r.brier)] : null,
      r.fn_ess != null ? ["Fn ESS", fmt(r.fn_ess)] : null, r.fn_rhat != null ? ["Fn R̂", fmt(r.fn_rhat, "rhat")] : null,
      ...(isBakeoff() && r.seeds ? [["Seed status", `<span class="seeds">${seedStatus(r.seeds)}</span>`]] : []),
    ]);
  }

  function renderFriends() {
    const f = R.friends;
    const bake = isBakeoff();
    $("friends-dims").innerHTML = `<b>${f.n_classical}</b> classical <b>${f.n_nn}</b> NN/BNN`;
    // Legacy methods in their fixed order, then the release's own methods as first seen.
    const seen = [...new Set(f.classical.map((r) => r.method))];
    const present = seen.filter((m) => FR_ORDER.includes(m)).concat(seen.filter((m) => !FR_ORDER.includes(m)));
    const comps = comparatorsOf(f.classical);
    const has = (field) => f.classical.some((r) => r[field] !== null && r[field] !== undefined);
    const relHas = (field) => f.classical.some((r) => Object.values(r.rel || {}).some((b) => nn(b[field])));
    const sumCols = [
      ["Runs ok", (rs) => runsFrac(rs), bake],
      ["R̂ ≤ 1.01, no divergences", (rs) => gateCell(rs), true],
      [ESS_NAME(), (rs) => medN(rs.map((r) => r.min_ess), rs.length), true],
      ["ESS / 1k evals", (rs) => medN(rs.map((r) => r.ess_per_kgrad), rs.length), !bake || has("ess_per_kgrad")],
      ["ESS/s", (rs) => medN(rs.map((r) => r.ess_per_s), rs.length), !bake || has("ess_per_s")],
    ].filter(([, , show]) => show);
    methodSummary("friends-sum", sumCols.map(([label]) => label), present.map((m) => {
      const rs = f.classical.filter((r) => r.method === m);
      return { m, cells: sumCols.map(([, cell]) => cell(rs)) };
    }));

    const view = state.friends.metric;
    const ghost = state.friends.ghost && B && view !== "rel" && view !== "frontier";
    $("friends-ghost").closest(".check").hidden = !B || view === "rel" || view === "frontier";
    const host = $("friends-fig");
    const find = (model, m) => f.classical.find((x) => x.model === model && x.method === m);
    const bfind = (model, m) => (B?.friends?.classical || []).find((x) => x.model === model && x.method === m);
    const heroOfModel = (model) => heroOf(f.classical.filter((x) => x.model === model).map((x) => x.method));
    // The hero's route (legacy) or routing kernel (bake-off) captions each model.
    const heroMeta = (model) => {
      const hero = heroOfModel(model);
      const r = hero ? find(model, hero) : null;
      const route = r?.route || r?.apin?.routing_kernel;
      return hero && route ? `${C.method(hero).short} ${route}` : "";
    };

    if (view === "rel") {
      const heroes = [...new Set(f.classical_models.map(heroOfModel).filter(Boolean))];
      const vs = bake ? familyName(comps, "comparator") : "NUTS";
      const hero = bake ? familyName(heroes, "hero") : "Cascade";
      const relPanels = relPanelsOf(f.classical.map((r) => r.rel), ESS_SHORT());
      $("friends-key").innerHTML = C.legend(comps) + ratioKey(vs, hero);
      const groups = f.classical_models.map((model) => {
        const h = heroOfModel(model);
        const vn = h ? find(model, h) : null;
        return {
          key: model, label: model, meta: heroMeta(model),
          rows: comps.map((k) => ({
            method: k, tip: vn ? frTip(vn) : "",
            cells: relPanels.map((p) => {
              const v = vn?.rel?.[k]?.[p.f];
              return { value: nn(v) && v > 0 ? v : null, missing: v === 0 ? "0" : "n/a", note: nn(v) && v > 0 ? fmt(v, "x") : null, noteCls: v >= 1 ? "good" : "crit" };
            }),
          })),
        };
      });
      if (relPanels.length) {
        rowCharts(host, {
          aria: bake ? `Friends relative ${ESS_SHORT()}, ${hero} over ${vs}` : "Friends relative efficiency, Cascade over NUTS",
          groups, panels: relPanels.map((p) => ({ title: `${p.title} × ${vs}`, ratio: true, better: "higher", noteRoom: 40 })), pitch: 18,
        });
      } else noData(host, "No efficiency ratios in this selection.");
    } else if (view === "frontier") {
      $("friends-key").innerHTML = C.legend(present);
      C.scatter(host, {
        aria: bake ? `Friends ${ESS_NAME()} against evaluations` : "Friends min ESS against evaluations",
        panels: f.classical_models.map((model) => ({
          title: model,
          points: present.map((m) => find(model, m)).filter(Boolean).map((r) => ({ method: r.method, x: r.evals, y: r.min_ess, label: C.method(r.method).short, tip: frTip(r) })),
        })),
        x: { scale: "log", label: "evaluations, log", better: "← cheaper" },
        y: { scale: "log", label: ESS_NAME(), better: "higher" },
        sharedX: false, front: true, height: 220, cols: { wide: 3, narrow: 1 },
      });
    } else {
      const ids = frView(view);
      $("friends-key").innerHTML = C.legend(present) + (ghost ? `<span class="key-item"><svg class="glyph" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="3.6" class="ghost-k"/></svg><span>${esc(B.rev)}</span></span>` : "") + (ids.includes("rhat") ? rhatKey : "") + (ids.includes("divs") ? divKey : "") + diagNote(ids);
      const panels = ids.map((k) => frPanels()[k]);
      const val = (r, p) => {
        const v = r?.[p.f];
        if (!nn(v)) return null;
        return p.x ? p.x(v) : v;
      };
      const groups = f.classical_models.map((model) => ({
        key: model, label: model, meta: heroMeta(model),
        rows: present.map((m) => {
          const r = find(model, m);
          if (!r) return null;
          return {
            method: m, tip: frTip(r),
            cells: panels.map((p) => {
              const v = val(r, p);
              const bad = p.scale === "log" && !(v > 0);
              const bv = ghost ? val(bfind(model, m), p) : null;
              return {
                value: bad ? null : v,
                missing: bad ? (r[p.f] === 0 ? "0" : unmeasured(p, r) ? "unmeasured" : p.missing || "n/a") : null,
                ghost: bv !== null && !(p.scale === "log" && !(bv > 0)) ? bv : null,
                mark: p.bar,
                ...(p.div ? divNote(v) : {}),
              };
            }),
          };
        }).filter(Boolean),
      }));
      rowCharts(host, { aria: bake ? `Friends ${ESS_NAME()} and wall time` : "Friends diagnostics", groups, panels, pitch: 15 });
    }

    const active = { gate: bake ? "min_ess" : "max_rhat", min_ess: "min_ess", ess_per_kgrad: "ess_per_kgrad", ess_per_s: "ess_per_s", rhat: "max_rhat", divs: "divs", err: "max_z_err", time_s: "time_s", evals: "evals", rel: bake ? `x_${comps[0]}_min_ess` : "x_min_ess", frontier: "evals" }[view];
    const num = (key, label, kind, scale) => ({ key, label, kind, spark: key === active ? { scale: scale || "log", color: (r) => C.method(r.method).color } : null });
    const heroName = bake ? familyName([...new Set(f.classical_models.map(heroOfModel).filter(Boolean))], "hero") : "Cascade";
    const xcol = (k, p, suffix) => (bake && !relHas(p.f) ? null : {
      key: bake ? `x_${k}_${p.f}` : `x_${p.f}`,
      label: `× ${C.method(k).short}${suffix}`,
      title: `${heroName} ÷ ${C.method(k).label}, ${p.f}`,
      get: (r) => r.rel?.[k]?.[p.f],
      html: (r) => ratioHtml(r.rel?.[k]?.[p.f]),
    });
    // A column the bake-off never measured is left out rather than shown empty.
    const keep = (column, field) => (!bake || !field || has(field) ? column : null);
    C.table($("friends-table"), {
      columns: [
        { key: "model", label: "Model", kind: "text", get: (r) => f.classical_models.indexOf(r.model), html: (r) => esc(r.model) },
        { key: "method", label: "Method", kind: "text", get: (r) => r.method, html: (r) => mcell(r.method) },
        ...(bake ? [{ key: "runs", label: "Runs", kind: "text", get: (r) => r.ok_count, html: (r) => status(worstKind(r), `${worstKind(r)} ${r.ok_count}/${r.n}`) }] : []),
        { key: "gate", label: "Diagnostic screen", kind: "text", get: (r) => (r.gate ? 1 : 0), html: (r) => gateHtml(r.gate) },
        keep(num("max_rhat", "max R̂", "rhat", "linear"), "max_rhat"), keep(num("divs", "Divergences", "int", "linear"), "divs"),
        num("min_ess", bake ? ESS_SHORT() : "min ESS"),
        keep(num("ess_per_kgrad", "ESS/1k evals"), "ess_per_kgrad"), keep(num("ess_per_s", "ESS/s"), "ess_per_s"),
        ...comps.flatMap((k) => [xcol(k, REL3[0], ""), xcol(k, REL3[1], " /1k"), xcol(k, REL3[2], " /s")]),
        num("time_s", "Time (s)"), num("evals", "Evaluations", "int"),
        bake
          ? { key: "routing", label: "Routing", kind: "text", get: (r) => r.apin?.routing_kernel, html: (r) => pill(r.apin?.routing_kernel) }
          : { key: "route", label: "Route", kind: "text", get: (r) => r.route, html: (r) => pill(r.route) },
        ...(bake ? [] : [{ key: "ok", label: "ok", kind: "text", get: (r) => (r.ok === null || r.ok === undefined ? null : r.ok ? 1 : 0), html: (r) => (r.ok === null || r.ok === undefined ? "—" : r.ok ? status("ok", "true") : status("fail", "false")) }]),
        keep(num("max_z_err", MU_ERR), "max_z_err"), keep(num("max_sd_rel", SD_ERR), "max_sd_rel"), keep(num("low_d_logM_ess", "logM ESS"), "low_d_logM_ess"),
        keep(num("elpd", "ELPD"), "elpd"), keep(num("brier", "Brier"), "brier"), keep(num("fn_ess", "Fn ESS"), "fn_ess"), keep(num("fn_rhat", "Fn R̂", "rhat"), "fn_rhat"),
        ...(bake ? [
          { key: "relia", label: "Reliability", kind: "text", get: (r) => r.apin?.reliability, html: (r) => reliabilityChip(r.apin?.reliability) },
          { key: "rungs", label: "Rungs", kind: "text", get: (r) => r.apin?.rungs },
          { key: "n_rel", label: "Rel. draws", kind: "int", get: (r) => r.apin?.median_n_rel },
          { key: "rmst_s", label: "Reliable in (s)", get: (r) => r.apin?.rmst_s },
          { key: "compile_s", label: "Build (s)", get: (r) => r.apin?.compile_s },
        ] : []),
      ].filter(Boolean),
      rows: f.classical,
      sort: { key: "model", dir: 1 },
    });
    renderNN();
  }

  const NN_Y = {
    acc_pct: { label: "accuracy (%)", better: "higher" },
    nll: { label: "NLL", better: "lower" },
    elpd: { label: "ELPD", better: "higher" },
    ece: { label: "ECE", better: "lower" },
  };

  // Legacy predictive rows carry a timeout flag; bake-off rows carry per-run statuses.
  const nnStatus = (r) => {
    if (!Array.isArray(r.status)) return r.timeout ? status("timeout", "timeout") : status("ok", "ok");
    const kind = worstOf(r.status, r.timeout ? "timeout" : "ok");
    return status(kind, `${kind} ${r.status.filter((s) => s === "ok").length}/${r.status.length}`);
  };

  function renderNN() {
    const f = R.friends;
    $("nn-block").hidden = !f.nn_bnn.length;
    if (!f.nn_bnn.length) return;
    const y = NN_Y[state.nn.metric];
    const bake = isBakeoff();
    const methods = [...new Set(f.nn_bnn.map((r) => r.method))];
    const has = (field) => f.nn_bnn.some((r) => r[field] !== null && r[field] !== undefined);
    $("nn-key").innerHTML = C.legend(methods) + `<span class="key-item"><span class="rail-k">timeout</span></span>`;
    const dim = (r) => (r.dim === null || r.dim === undefined ? "" : ` · d=${r.dim}`);
    const tipOf = (r) => C.tipRows(`${C.glyphIcon(r.method, 12)} ${esc(C.method(r.method).label)}`, `${esc(r.model)}${dim(r)}`, [
      ["Status", nnStatus(r)],
      ["Time (s)", fmt(r.time_s)], ["Evals", fmt(r.evals, "int")], ["Divergences", fmt(r.divs, "int")],
      ["Acc %", fmt(r.acc_pct)], ["NLL", fmt(r.nll)], ["ELPD", fmt(r.elpd)], ["ECE", fmt(r.ece)],
      ...(has("brier") ? [["Brier", fmt(r.brier)]] : []),
      ["Fn R̂", fmt(r.fn_rhat, "rhat")], ["Fn ESS", fmt(r.fn_ess)], ["Fn ESS/s", fmt(r.fn_ess_per_s)],
      r.lp_map != null ? ["lp MAP", fmt(r.lp_map)] : null, r.draws != null ? ["Draws", fmt(r.draws, "int")] : null,
      r.ensemble_k != null ? ["Members", fmt(r.ensemble_k, "int")] : null,
    ]);
    // "name  d=612"; a dataset whose dimension is unknown shows its name alone
    const title = (d) => `${d}${dim(f.nn_bnn.find((r) => r.dataset === d)).replace(" · ", "  ")}`;
    C.scatter($("nn-fig"), {
      aria: `NN Pareto, ${y.label} against wall time`,
      panels: f.nn_datasets.map((d) => ({
        title: title(d),
        points: f.nn_bnn.filter((r) => r.dataset === d).map((r) => ({
          method: r.method, x: r.time_s, y: r[state.nn.metric], label: C.method(r.method).short, timeout: r.timeout, tip: tipOf(r),
        })),
      })),
      x: { scale: "log", label: "wall time (s), log" },
      y: { scale: "linear", label: y.label, better: y.better },
      front: true,
      height: 280,
    });
    const mk = state.nn.metric;
    const num = (key, label, kind) => ({ key, label, kind, spark: key === mk ? { scale: "linear", color: (r) => C.method(r.method).color } : null });
    const extra = { key: "extra", label: "Extra", kind: "text", get: (r) => r.lp_map ?? r.draws ?? r.ensemble_k, html: (r) => esc(r.lp_map != null ? `lp_map=${r.lp_map}` : r.draws != null ? `draws=${r.draws}` : r.ensemble_k != null ? `K=${r.ensemble_k}` : "—") };
    const keep = (column, field) => (!bake || !field || has(field) ? column : null);
    C.table($("nn-table"), {
      columns: [
        { key: "dataset", label: "Dataset", kind: "text", get: (r) => f.nn_datasets.indexOf(r.dataset), html: (r) => esc(r.dataset) },
        { key: "model", label: "Model", kind: "text" },
        { key: "method", label: "Method", kind: "text", get: (r) => r.method, html: (r) => mcell(r.method) },
        { key: "st", label: "Status", kind: "text", get: (r) => (r.timeout ? 1 : 0), html: (r) => nnStatus(r) },
        num("time_s", "Time (s)"), num("evals", "Evals", "int"), keep(num("divs", "Divergences", "int"), "divs"),
        num("acc_pct", "Acc %"), num("nll", "NLL"), num("elpd", "ELPD"), num("ece", "ECE"),
        ...(has("brier") ? [num("brier", "Brier")] : []),
        keep(num("fn_rhat", "Fn R̂", "rhat"), "fn_rhat"), keep(num("fn_ess", "Fn ESS"), "fn_ess"), keep(num("fn_ess_per_s", "Fn ESS/s"), "fn_ess_per_s"),
        ...(bake && !["lp_map", "draws", "ensemble_k"].some(has) ? [] : [extra]),
      ].filter(Boolean),
      rows: f.nn_bnn,
      sort: { key: "dataset", dir: 1 },
    });
  }

  /* ================================================================ paper */

  const SUITE_LABEL = {
    nuts_hmc: "HMC examples", nutpie: "Metric adaptation", pathfinder: "Pathfinder examples", bayesflow_sbi: "Simulators", ood_heldout: "Held-out models",
    "cpu-1/dev": "cpu-1 dev", "cpu-1/val": "cpu-1 val", "cpu-1/holdout": "cpu-1 holdout",
    "cpu-8/dev": "cpu-8 dev", "cpu-8/val": "cpu-8 val",
    "gpu-T4/dev": "GPU-T4 dev", "gpu-T4/val": "GPU-T4 val", "gpu-T4/holdout": "GPU-T4 holdout",
  };
  const PAPER_PANELS = {
    rhat: { ...RHAT_PANEL, f: "max_rhat", x: C.rhatX },
    divs: { ...DIV_PANEL, unit: "median of seeds", f: "divs", div: true },
    min_ess: { title: "Reported ESS", scale: "log", better: "higher", f: "min_ess" },
    ess_per_kgrad: { title: "ESS / 1k evaluations", scale: "log", better: "higher", f: "ess_per_kgrad" },
    ess_per_s: { title: "ESS/s", scale: "log", better: "higher", f: "ess_per_s" },
    mean_err: { title: MU_ERR, unit: "max over coords", scale: "log", better: "lower", f: "mean_err", unv: true },
    sd_err: { title: SD_ERR, unit: "max over coords", scale: "log", better: "lower", f: "sd_err", unv: true },
    time_s: { title: "Wall time", unit: "s", scale: "log", better: "lower", f: "time_s" },
    evals: { title: "Evaluations", scale: "log", better: "lower", f: "evals" },
  };
  const PAPER_VIEWS = {
    gate: ["rhat", "divs"], rhat: ["rhat"], divs: ["divs"], min_ess: ["min_ess"],
    ess_per_kgrad: ["ess_per_kgrad"], ess_per_s: ["ess_per_s"], err: ["mean_err", "sd_err"], time_s: ["time_s"], evals: ["evals"],
  };
  // Default Diagnostics on the bake-off: Bias-ESS and wall time are what it
  // recorded (min_ess/time_s after normalisation); max R-hat and divergences
  // are null on its CPU lanes, so a gate chart there would be all "unmeasured".
  const paperView = (view) => (isBakeoff() && view === "gate" ? ["min_ess", "time_s"] : PAPER_VIEWS[view]);
  // The bake-off's ESS is the Referee's Bias-ESS, not the sampler's own estimate.
  const paperPanels = () => (isBakeoff()
    ? { ...PAPER_PANELS, min_ess: { ...PAPER_PANELS.min_ess, title: ESS_NAME(), unit: "Referee v2" } }
    : PAPER_PANELS);

  function paperTip(t, m, c) {
    const s = c.seeds;
    const hero = heroOf(t.methods);
    const rel = m === hero ? t.rel || {} : {};
    const kind = isBakeoff() ? worstKind(c) : c.status;
    return C.tipRows(`${C.glyphIcon(m, 12)} ${esc(C.method(m).label)}`,
      `${esc(t.target)}${t.dim === null || t.dim === undefined ? "" : ` · d=${t.dim}`}${t.locked_ood ? " · held out" : ""}${isBakeoff() ? ` · ${SUITE_LABEL[t.suite] || t.suite}` : ""}`, [
      ["Status", status(kind, `${kind} ${c.ok_count}/${c.n}`)],
      ["R̂ ≤ 1.01, no divergences", gateHtml(c.gate)],
      ["max R̂", fmt(c.max_rhat, "rhat")], ["R̂ ≤ 1.01 seeds", seedFrac(c, "max_rhat", c.rhat_ok)],
      ["Divergences", fmt(c.divs)], ["Div-free seeds", seedFrac(c, "divs", c.div_free)],
      [ESS_NAME(), fmt(c.min_ess)], ["ESS / 1k evaluations", fmt(c.ess_per_kgrad)], ["ESS/s", fmt(c.ess_per_s)],
      ...Object.keys(rel).filter((k) => rel[k]).map((k) => relRow(k, rel[k])),
      [MU_ERR, fmt(c.mean_err)], [SD_ERR, fmt(c.sd_err)], ["Sliced W1", fmt(c.sliced_w1)],
      ["Time (s)", fmt(c.time_s)], ["Evaluations", fmt(c.evals, "int")],
      ["Timeouts / incomplete", `${c.timeout_count} / ${c.incomplete_count}`],
      c.apin?.arena ? ["apin arena", esc(c.apin.arena)] : null,
      c.apin?.output_contract ? ["apin contract", `${esc(c.apin.output_contract)} · ${esc(c.apin.access_contract || "—")} · ${esc(c.apin.workload || "—")}`] : null,
      c.apin?.primary_score != null ? ["apin primary score", fmt(c.apin.primary_score)] : null,
      c.apin && (c.apin.s_exploratory != null || c.apin.s_standard != null || c.apin.s_precision != null)
        ? ["apin S(exp/std/prec)", `${fmt(c.apin.s_exploratory)} / ${fmt(c.apin.s_standard)} / ${fmt(c.apin.s_precision)}`]
        : null,
      nn(c.apin?.min_ess_bulk) ? ["Min bulk / tail ESS (T4 lane)", `${fmt(c.apin.min_ess_bulk)} / ${fmt(c.apin.min_ess_tail)}`] : null,
      c.apin?.method_summary ? ["Summary", esc(c.apin.method_summary)] : null,
      ...refereeRows(c),
      ["Seed status", `<span class="seeds">${seedStatus(s)}</span>`],
      ["Seed R̂", `<span class="seeds">${(s.max_rhat || []).map((v) => fmt(v, "rhat")).join("  ")}</span>`],
      [`Seed ${isBakeoff() ? ESS_SHORT() : "min ESS"}`, `<span class="seeds">${seedList(s.min_ess)}</span>`],
    ]);
  }

  function renderPaper() {
    const p = R.paper_evals;
    $("paper-body").hidden = !p;
    $("paper-empty").hidden = !!p;
    $("paper-suite").hidden = !p;
    $("run-summary").hidden = !p;
    if (!p) {
      const has = state.manifest.releases.find((r) => (r.summary || []).some((g) => g.key === "conv" && g.total > (R.friends?.n_classical ?? 0)));
      $("paper-dims").textContent = "";
      $("paper-empty").innerHTML = `<p>No posterior model results in ${esc(R.rev)}.</p>${has ? `<button type="button" class="chip-btn" id="paper-jump">Open ${esc(has.rev)}</button>` : ""}`;
      const j = $("paper-jump");
      if (j) j.addEventListener("click", () => selectRelease(has.rev));
      return;
    }
    const bake = isBakeoff();
    $("paper-dims").textContent = p.n_ood_targets
      ? `${p.n_targets} model entries including ${p.n_ood_targets} held out, ${p.n_seeds} seeds each`
      : `${p.n_targets} model entries, ${p.n_seeds} seeds each`;
    const pills = [["all", `All ${p.n_targets}`]];
    if (p.n_ood_targets) pills.push(["ood", `Held out (${p.n_ood_targets})`]);
    pills.push(...p.suites.filter((s) => s !== "ood_heldout").map((s) => [s, `${SUITE_LABEL[s] || s} (${p.suite_counts[s]})`]));
    if (!pills.some(([v]) => v === state.paper.suite)) state.paper.suite = "all";
    $("paper-suite").innerHTML = pills.map(([v, l]) => `<button role="radio" data-v="${v}" aria-checked="${state.paper.suite === v}" tabindex="${state.paper.suite === v ? 0 : -1}">${esc(l)}</button>`).join("");
    if (!$("paper-suite")._bound) {
      $("paper-suite")._bound = true;
      bindSeg("paper-suite", () => state.paper.suite, (v) => { state.paper.suite = v; renderPaper(); });
    }
    const pick = (t) => state.paper.suite === "all" || (state.paper.suite === "ood" ? t.locked_ood : t.suite === state.paper.suite);
    const targets = p.targets.filter(pick);
    const present = p.methods.filter((m) => targets.some((t) => t.methods[m]));
    const comps = comparatorsOf(targets);

    const counts = present.map((m) => ({ m, ...EvalResults.completion(targets, m) }));
    const keys = ["Completed", "Incomplete", "Timed out", bake ? "Crashed / invalid / abstained" : "Other"].slice(0, counts.some((r) => r.totals[3]) ? 4 : 3);
    $("run-summary").innerHTML = `<div class="run-key">${keys.map((label, i) => `<span><i class="run-${i}"></i>${label}</span>`).join("")}</div>` +
      counts.map(({m, totals, n}) => `<div class="run-row"><strong>${esc(C.method(m).label)}</strong>
        <div class="run-bar" aria-hidden="true">${totals.map((v, i) => v ? `<span class="run-${i}" style="width:${100*v/n}%">${v/n >= 0.09 ? v : ""}</span>` : "").join("")}</div>
        <span class="run-count">${totals[0]} of ${n} completed</span>
        <span class="sr-only">${keys.slice(1).map((k,i) => `${totals[i+1]} ${k}`).join(", ")}</span></div>`).join("");

    const heroIds = [...new Set(targets.map((t) => heroOf(t.methods)).filter(Boolean))];
    const sumHeroes = heroIds.filter((h) => present.includes(h));
    const sumMethods = sumHeroes.length || comps.length ? [...sumHeroes, ...comps.filter((k) => !sumHeroes.includes(k))] : present;
    // Legacy columns stay as they are; the bake-off swaps the error count for Bias-ESS.
    const errorCol = !bake || p.targets.some((t) => Object.values(t.methods).some((c) => nn(c.mean_err)));
    const sumCols = [
      ["Models tested", (cells) => cells.length, true],
      ["Runs ok", (cells) => runsFrac(cells), bake],
      ["Median passes", (cells) => gateCell(cells), true],
      ["Every seed passes", (cells) => bake && !cells.some((c) => seeded(c, "max_rhat") && seeded(c, "divs"))
        ? "—"
        : frac(cells.filter((c) => EvalResults.allPass(c, p.n_seeds)).length, cells.length), true],
      [errorCol ? "Mean error available" : `${ESS_SHORT()} available`, (cells) => frac(cells.filter((c) => nn(errorCol ? c.mean_err : c.min_ess)).length, cells.length), true],
    ].filter(([, , show]) => show);
    methodSummary("paper-sum", sumCols.map(([label]) => label), sumMethods.map((m) => {
      const cells = targets.map((t) => t.methods[m]).filter(Boolean);
      return { m, cells: sumCols.map(([, cell]) => cell(cells)) };
    }));

    const view = state.paper.metric;
    const host = $("paper-fig");
    const short = (t) => t.target.replace(/^(hg14_|nutpie_|pf_|sbibm_|ood_)/, "");
    // The same model runs on several hardware profiles in the bake-off, so a
    // caption names the suite; a dimension is shown only when the release has one.
    const parts = (t, suite) => [suite ? SUITE_LABEL[t.suite] || t.suite : "", t.dim === null || t.dim === undefined ? "" : `d=${t.dim}`].filter(Boolean);
    const meta = (t) => [...parts(t, true), ...(t.locked_ood ? ["held out"] : [])].join(" · ");

    if (view === "rel") {
      const relPanels = relPanelsOf(targets.flatMap((t) => Object.values(t.rel || {})), ESS_SHORT());
      const heroName = bake ? familyName(heroIds, "hero") : "Cascade";
      const compName = bake ? familyName(comps, "comparator") : "comparator";
      $("paper-key").innerHTML = C.legend(comps) + ratioKey(compName, heroName);
      const groups = targets.filter((t) => comps.some((k) => t.rel?.[k])).map((t) => {
        const hero = heroOf(t.methods);
        const vn = hero ? t.methods[hero] : null;
        return {
          key: t.target, label: short(t), meta: meta(t),
          rows: comps.filter((k) => t.rel?.[k]).map((k) => ({
            method: k,
            tip: vn ? paperTip(t, hero, vn) : "",
            cells: relPanels.map((rp) => {
              const v = t.rel[k][rp.f];
              return { value: nn(v) && v > 0 ? v : null, missing: !nn(v) ? (vn?.status === "timeout" ? `${heroName} timeout` : "n/a") : "0", note: nn(v) && v > 0 ? fmt(v, "x") : null, noteCls: v >= 1 ? "good" : "crit" };
            }),
          })),
        };
      });
      if (relPanels.length) {
        rowCharts(host, {
          aria: bake ? `Relative ${ESS_SHORT()}, ${heroName} over ${compName}` : "Relative efficiency, Cascade over NUTS and Local Fisher-NUTS",
          groups, panels: relPanels.map((rp) => ({ title: `${rp.title}, ${heroName} ÷ ${compName}`, ratio: true, better: "higher", noteRoom: 40 })), pitch: 18,
        });
      } else noData(host, "No efficiency ratios in this selection.");
    } else if (view === "frontier" || view === "frontier_err") {
      const err = view === "frontier_err";
      $("paper-key").innerHTML = C.legend(present) + `<span class="key-item"><span class="rail-k">timeout</span></span>`;
      C.scatter(host, {
        aria: `${err ? "Standardised mean error" : ESS_NAME()} against evaluations, per posterior`,
        panels: targets.map((t) => ({
          title: short(t),
          sub: parts(t, bake).join(" · ") || undefined,
          points: present.filter((m) => t.methods[m]).map((m) => {
            const c = t.methods[m];
            return { method: m, x: c.evals, y: err ? c.mean_err : c.min_ess, label: C.method(m).short, timeout: c.status === "timeout" && !(c.evals > 0), tip: paperTip(t, m, c) };
          }),
        })),
        x: { scale: "log", label: "evaluations, log", better: "← cheaper" },
        y: { scale: "log", label: err ? MU_ERR : ESS_NAME(), better: err ? "lower" : "higher" },
        sharedX: false, front: true, height: 200, cols: { wide: 4, narrow: 2 },
      });
    } else {
      const ids = paperView(view);
      const all = paperPanels();
      const panels = ids.map((k) => all[k]);
      $("paper-key").innerHTML = C.legend(present) + seedKey + (ids.includes("rhat") ? rhatKey : "") + (ids.includes("divs") ? divKey : "") + diagNote(ids);
      const val = (v, sp) => (!nn(v) ? null : sp.x ? sp.x(v) : v);
      const groups = targets.map((t) => ({
        key: t.target, label: short(t), meta: meta(t),
        rows: p.methods.filter((m) => t.methods[m]).map((m) => {
          const c = t.methods[m];
          return {
            method: m,
            tip: paperTip(t, m, c),
            cells: panels.map((sp) => {
              const v = val(c[sp.f], sp);
              const okv = v !== null && (sp.scale !== "log" || v > 0);
              return {
                value: okv ? v : null,
                seeds: sp.div ? [] : (c.seeds[sp.f] || []).map((x) => val(x, sp)).map((x) => (sp.scale === "log" && !(x > 0) ? null : x)),
                missing: missingLabel(sp, c),
                mark: sp.bar,
                flag: !sp.div && ids.length === 1 && c.status !== "ok" && c.status !== "unverified" && okv ? `${c.ok_count}/${c.n} ok` : null,
                ...(sp.div && okv ? divNote(v) : {}),
              };
            }),
          };
        }),
      }));
      rowCharts(host, { aria: `Paper suites ${panels.map((x) => x.title).join(", ")}`, groups, panels, pitch: 17 });
    }

    const rows = [];
    targets.forEach((t, i) => p.methods.forEach((m) => {
      if (t.methods[m]) rows.push({ i, t, m, c: t.methods[m] });
    }));
    const active = { gate: bake ? "min_ess" : "max_rhat", rhat: "max_rhat", divs: "divs", min_ess: "min_ess", ess_per_kgrad: "ess_per_kgrad", ess_per_s: "ess_per_s", err: "mean_err", time_s: "time_s", evals: "evals", rel: `x_${comps[0]}`, frontier: "evals", frontier_err: "evals" }[view];
    const num = (key, label, kind, scale) => ({ key, label, kind, get: (r) => r.c[key], spark: key === active ? { scale: scale || PAPER_PANELS[key]?.scale || "linear", color: (r) => C.method(r.m).color } : null });
    const heroName = bake ? familyName(heroIds, "hero") : "Cascade";
    const isHeroRow = (r) => r.m === heroOf(r.t.methods);
    const has = (field) => targets.some((t) => Object.values(t.methods).some((c) => c[field] !== null && c[field] !== undefined));
    const relHas = (field) => targets.some((t) => Object.values(t.rel || {}).some((b) => nn(b[field])));
    // A column the bake-off never measured is left out rather than shown empty.
    const keep = (column, field) => (!bake || !field || has(field) ? column : null);
    const xcol = (k, f, suffix, what) => (bake && !relHas(f) ? null : ({
      key: `${f === "min_ess" ? "x" : "xk"}_${k}`,
      label: `× ${C.method(k).short}${suffix}`,
      title: `${heroName} ÷ ${C.method(k).label}, ${what}`,
      get: (r) => (isHeroRow(r) ? r.t.rel?.[k]?.[f] : null),
      html: (r) => (isHeroRow(r) ? ratioHtml(r.t.rel?.[k]?.[f]) : ""),
    }));
    const kindOf = (r) => (bake ? worstKind(r.c) : r.c.status);
    C.table($("paper-table"), {
      columns: [
        { key: "suite", label: "Suite", kind: "text", get: (r) => r.t.suite, html: (r) => esc(SUITE_LABEL[r.t.suite] || r.t.suite) },
        { key: "target", label: "Target", kind: "text", get: (r) => r.i, html: (r) => `${r.t.locked_ood ? '<span class="lock-b" title="locked held-out OOD">held out</span> ' : ""}${esc(r.t.target)}` },
        { key: "dim", label: "d", kind: "int", get: (r) => r.t.dim },
        { key: "method", label: "Method", kind: "text", get: (r) => r.m, html: (r) => mcell(r.m) },
        { key: "gate", label: "Diagnostic screen", kind: "text", get: (r) => (r.c.gate ? 1 : 0), html: (r) => gateHtml(r.c.gate) },
        num("max_rhat", "max R̂", "rhat", "linear"),
        { key: "rhok", label: "R̂ ≤ 1.01", kind: "text", get: (r) => r.c.rhat_ok, html: (r) => seedFrac(r.c, "max_rhat", r.c.rhat_ok) },
        keep(num("divs", "Divergences"), "divs"),
        { key: "dfree", label: "0-div seeds", kind: "text", get: (r) => r.c.div_free, html: (r) => seedFrac(r.c, "divs", r.c.div_free) },
        num("min_ess", bake ? ESS_SHORT() : "min ESS"),
        keep(num("ess_per_kgrad", "ESS/1k evals"), "ess_per_kgrad"), keep(num("ess_per_s", "ESS/s"), "ess_per_s"),
        ...comps.flatMap((k) => [xcol(k, "min_ess", "", ESS_NAME()), xcol(k, "ess_per_kgrad", " /1k", "ESS per 1k evaluations")]),
        keep(num("mean_err", MU_ERR), "mean_err"), keep(num("sd_err", SD_ERR), "sd_err"), keep(num("sliced_w1", "Sliced W1"), "sliced_w1"),
        num("time_s", "Time (s)"), num("evals", "Evaluations", "int"),
        { key: "status", label: "Status", kind: "text", get: (r) => r.c.status, html: (r) => status(kindOf(r), `${kindOf(r)} ${r.c.ok_count}/${r.c.n}`) },
        { key: "timeout_count", label: "Timeouts", kind: "int", get: (r) => r.c.timeout_count },
        { key: "unverified_count", label: "Unverified", kind: "int", get: (r) => r.c.unverified_count },
        ...(bake ? [
          { key: "failed", label: "Failed runs", kind: "int", title: "crashed, invalid or abstained", get: (r) => r.c.n - r.c.ok_count - r.c.timeout_count - r.c.incomplete_count - r.c.unverified_count },
          { key: "relia", label: "Reliability", kind: "text", get: (r) => r.c.apin?.reliability, html: (r) => reliabilityChip(r.c.apin?.reliability) },
          { key: "rungs", label: "Rungs", kind: "text", get: (r) => r.c.apin?.rungs },
          { key: "n_rel", label: "Rel. draws", kind: "int", get: (r) => r.c.apin?.median_n_rel },
          { key: "rmst_s", label: "Reliable in (s)", get: (r) => r.c.apin?.rmst_s },
          { key: "compile_s", label: "Build (s)", get: (r) => r.c.apin?.compile_s },
          { key: "routing", label: "Routing", kind: "text", get: (r) => r.c.apin?.routing_kernel, html: (r) => pill(r.c.apin?.routing_kernel) },
        ] : []),
      ].filter(Boolean),
      rows,
      sort: { key: "target", dir: 1 },
      rowClass: (r) => (r.t.locked_ood ? "locked" : ""),
    });
  }

  /* ================================================================ shell */

  /* Guide copy depends on what a release measures. The archived v0.3 copy and
   * the metric-button labels are captured from the page before the first
   * release is shown, then restored verbatim for every release that is not
   * the bake-off. */
  const GUIDE_IDS = ["paper-guide", "paper-read", "highd-guide", "friends-guide"];
  const GUIDE = {};
  const BUTTON = {};
  const BAKEOFF_BUTTONS = {
    '#friends-metric [data-v="rel"]': () => `× ${comparatorsOf(R.friends?.classical || [])[0] || "comparator"}`,
  };
  const BAKEOFF_GUIDE = {
    "paper-guide": "Each run is compared with exact reference draws by the apin Referee v2. Bias-ESS counts how many exact draws one run is worth on 64 functionals the sampler never sees, and the chart reports the worst functional group, so 1,000 is the ceiling for 1,000 draws. The default Diagnostics chart therefore shows Bias-ESS and wall time, the measures this lane did record. R̂ and divergences were not recorded, so their views show a dash: unmeasured, neither passed nor failed.",
    "paper-read": `<summary>How to read the measurements</summary>
          <p>Bias-ESS uses a split-reference estimate. The runs are compared with two independent halves of the reference draws on 64 secret functionals, and the smallest value is the headline. Exact draws score about their own size. A run that stays in one mode scores about 1.</p>
          <p>A rung is the largest sample size on a fixed ladder at which a single run still looks like that many exact draws. With 1,000 draws the ladder is Exploratory 15, Intermediate 62, Standard 250 and Precision 1,000, and the reliable-draw count is that size.</p>
          <p>Reliability summarises a method’s two runs on one model. ok means every run reached a rung and the worst-group Bias-ESS is above 2. silent_fail means the draws look usable but fail that test. abstain means the method declined to answer.</p>
          <p>Every method runs twice per model with the same two seeds, four chains and a 60-second budget. cpu-1 pins one thread per run and cpu-8 uses eight, so wall times compare only within one hardware profile. The GPU-T4 lane compares BlackJAX NUTS with Numenomics on three models.</p>
          <p>Wall time covers sampling only. Building the model comes first and is listed separately. Evaluations are metered for nutpie and walnutpie and reported by its own worker for numenomics. The other samplers record none, so the evaluation charts are incomplete by design.</p>
          <p>The cpu-8 holdout shard drifted by more than 5% between its calibration probes and is left out. The high-dimensional accuracy suite and the 2D grid targets were not run.</p>`,
    "highd-guide": "This bake-off has no separate high-dimensional accuracy suite. Its 100-dimensional and 64-dimensional models are scored by the Referee and listed under Posterior models.",
    "friends-guide": "Four classical models and three Bayesian neural networks from the Friends literature, run with the same Referee, seeds and budget as the posterior models. The classical table shows rungs and Bias-ESS. The neural networks add prediction and calibration scores on held-out data: accuracy, NLL, ELPD, ECE and Brier. Runs that crashed, returned invalid draws or abstained stay in the tables.",
  };

  function captureGuides() {
    for (const id of GUIDE_IDS) if ($(id)) GUIDE[id] = $(id).innerHTML;
    if ($("paper-fig-title")) GUIDE["paper-fig-title"] = $("paper-fig-title").textContent;
    for (const sel of [...Object.keys(BAKEOFF_BUTTONS), '#paper-metric [data-v="min_ess"]', '#friends-metric [data-v="min_ess"]']) {
      const b = document.querySelector(sel);
      if (b) BUTTON[sel] = b.textContent;
    }
  }

  function renderGuides() {
    const bake = isBakeoff();
    for (const id of GUIDE_IDS) {
      const copy = bake ? BAKEOFF_GUIDE[id] : GUIDE[id];
      if ($(id) && copy != null) $(id).innerHTML = copy;
    }
    for (const [sel, text] of Object.entries(BUTTON)) {
      const b = document.querySelector(sel);
      if (b) b.textContent = bake ? (BAKEOFF_BUTTONS[sel] ? BAKEOFF_BUTTONS[sel]() : ESS_NAME()) : text;
    }
    if ($("paper-fig-title") && GUIDE["paper-fig-title"] != null) {
      $("paper-fig-title").textContent = bake ? "Bias-ESS and wall time" : GUIDE["paper-fig-title"];
    }
  }

  const RENDER = { atlas: renderAtlas, highd: renderHighd, friends: renderFriends, paper: renderPaper };

  function renderActive() {
    C.hideTip();
    RENDER[state.tab]();
  }

  function setTab(tab, focus) {
    state.tab = tab;
    $("baseline-select").closest("label").hidden = tab === "paper";
    document.querySelectorAll("#tabs [role=tab]").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
      if (on && focus) b.focus();
    });
    document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.id !== `panel-${tab}`));
    writeHash();
    renderActive();
  }

  function writeHash() {
    const h = `#${state.tab}/${state.rev}/${state.base || "none"}`;
    if (location.hash !== h) history.replaceState(null, "", h);
  }

  let selection = 0;
  async function selectRelease(rev, base) {
    const request = ++selection;
    state.rev = rev;
    const rel = state.manifest.releases;
    if (base === undefined) {
      base = state.base && state.base !== rev ? state.base : (rel.find((r) => r.rev === state.manifest.baseline_rev && r.rev !== rev) || rel.find((r) => r.rev !== rev) || {}).rev || "none";
    }
    state.base = base === rev ? "none" : base;
    try {
      const pair = await Promise.all([load(rev), load(state.base)]);
      if (request !== selection) return;
      [R, B] = pair;
    } catch (err) {
      document.querySelector("main").innerHTML = `<div class="empty"><p>${esc(err.message)}</p></div>`;
      return;
    }
    $("panel-paper").querySelector("h2").textContent = R.paper_evals ? "Run completion by method" : "Posterior models";
    $("panel-highd").querySelector("h2").textContent = (R.highd?.targets || []).length ? "Accuracy and sampling speed" : "High dimensions";
    renderGuides();
    if (state.atlas.pinMethod && !R.atlas.methods.includes(state.atlas.pinMethod)) state.atlas.pinMethod = null;
    if (state.atlas.pinTarget && !R.atlas.targets.includes(state.atlas.pinTarget)) state.atlas.pinTarget = null;
    renderHeader();

    setTab(state.tab);
  }

  function bindControls() {
    $("release-select").addEventListener("change", (e) => selectRelease(e.target.value));
    $("baseline-select").addEventListener("change", (e) => selectRelease(state.rev, e.target.value));
    const tabs = [...document.querySelectorAll("#tabs [role=tab]")];
    tabs.forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
    $("tabs").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const i = tabs.findIndex((b) => b.dataset.tab === state.tab);
      const n = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      setTab(n.dataset.tab, true);
    });
    bindSeg("atlas-metric", () => state.atlas.metric, (v) => { state.atlas.metric = v; renderAtlas(); });
    bindSeg("atlas-enc", () => state.atlas.enc, (v) => { state.atlas.enc = v; renderAtlasMatrix(); });
    bindSeg("highd-metric", () => state.highd.metric, (v) => { state.highd.metric = v; renderHighd(); });
    bindSeg("friends-metric", () => state.friends.metric, (v) => { state.friends.metric = v; renderFriends(); });
    bindSeg("nn-metric", () => state.nn.metric, (v) => { state.nn.metric = v; renderNN(); });
    bindSeg("paper-metric", () => state.paper.metric, (v) => { state.paper.metric = v; setTab("paper"); });
    $("atlas-target").addEventListener("change", (e) => { state.atlas.paretoTarget = e.target.value; renderAtlas(); });
    $("atlas-ghost").addEventListener("change", (e) => { state.atlas.ghost = e.target.checked; renderAtlas(); });
    $("highd-ghost").addEventListener("change", (e) => { state.highd.ghost = e.target.checked; renderHighd(); });
    $("friends-ghost").addEventListener("change", (e) => { state.friends.ghost = e.target.checked; renderFriends(); });
    $("atlas-unpin").addEventListener("click", () => pinAtlas(null, null));
    $("load-apin").addEventListener("click", () => $("apin-file").click());
    $("apin-file").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        await ingestApinData(parsed, file.name);
      } catch (err) {
        $("paper-empty").hidden = false;
        $("paper-empty").innerHTML = `<p>Could not load ${esc(file.name)}: ${esc(err.message)}</p>`;
      }
    });
    let raf = 0, lastW = window.innerWidth;
    window.addEventListener("resize", () => {
      if (window.innerWidth === lastW) return;
      lastW = window.innerWidth;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(renderActive);
    });
  }

  async function init() {
    captureGuides();
    bindControls();
    try {
      const res = await fetch("data/releases.json");
      if (!res.ok) throw new Error(`releases.json: HTTP ${res.status}`);
      state.manifest = await res.json();
    } catch (err) {
      document.querySelector("main").innerHTML = `<div class="empty"><p>${esc(err.message)}</p></div>`;
      return;
    }
    const [tab, rev, base] = location.hash.slice(1).split("/");
    if (Object.hasOwn(RENDER, tab)) state.tab = tab;
    const known = (r) => state.manifest.releases.some((x) => x.rev === r);
    await selectRelease(known(rev) ? rev : state.manifest.default_rev, known(base) || base === "none" ? base : undefined);
  }

  init();
})();
