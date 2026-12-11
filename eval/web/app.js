/* Numenomics Eval — page controller: loads release JSON (schema 3) and maps
 * every exported metric onto the EvalCharts primitives, in the vocabulary
 * samplers are judged by: rank-normalised R̂ ≤ 1.01, divergences, bulk/tail
 * ESS, ESS per 1k gradient evaluations and relative efficiency vs NUTS. */
(() => {
  "use strict";
  const C = window.EvalCharts;
  const { esc, fmt } = C;
  const $ = (id) => document.getElementById(id);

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
      }));
    }
    return state.cache.get(rev);
  }

  let R = null; // current release
  let B = null; // baseline release (or null)

  /* ================================================================ widgets */

  const segSyncs = [];
  const syncSegs = () => segSyncs.forEach((f) => f());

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
    });
    host.addEventListener("keydown", (e) => {
      if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(e.key)) return;
      e.preventDefault();
      const list = btns();
      const i = list.findIndex((b) => b.dataset.v === get());
      const n = list[(i + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : list.length - 1)) % list.length];
      set(n.dataset.v);
      sync();
      n.focus();
    });
    sync();
    segSyncs.push(sync);
    return sync;
  }

  function status(kind, text) {
    const icon = { ok: "✓", incomplete: "◐", timeout: "⏱", unverified: "?", fail: "✕", warn: "!" }[kind] || "•";
    return `<span class="st st-${kind}"><b aria-hidden="true">${icon}</b>${esc(text ?? kind)}</span>`;
  }

  const mcell = (id) => `<span class="mcell">${C.glyphIcon(id, 12)}${esc(C.method(id).label)}</span>`;
  const pill = (t) => (t ? `<span class="pill">${esc(t)}</span>` : "—");
  const seedList = (arr, kind) => (arr || []).map((v) => fmt(v, kind)).join("  ");

  /* ================================================================ header */

  function renderHeader() {
    $("hw-badge").textContent = R.hardware_badge;
    $("lean-badge").innerHTML = `Lean 4 <b>${R.lean_theorems}</b> theorems`;
    const rel = state.manifest.releases;
    $("release-select").innerHTML = rel.map((r) => `<option value="${r.rev}">${r.rev} · ${esc(r.label)}</option>`).join("");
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
    $("foot").innerHTML = `<span>${esc(R.rev)}</span><span>${esc(R.date)}</span><span>${esc(R.hardware)}</span><span>schema ${R.schema}</span>`;
  }

  // scoreboard key → the view it opens
  const SCORE_VIEW = { conv: ["paper", "gate"], rel_nuts: ["paper", "rel"], kgrad: ["paper", "ess_per_kgrad"], highd: ["highd", "gated"], atlas: ["atlas", "tv"] };

  function renderScoreboard() {
    const chron = [...state.manifest.releases].reverse();
    const baseSum = B ? B.summary : [];
    $("scoreboard").innerHTML = R.summary.map((g) => {
      const bg = baseSum.find((x) => x.key === g.key);
      const pips = Array.from({ length: g.total }, (_, i) => `<i class="${i < g.wins ? "on" : ""}"></i>`).join("");
      let delta;
      if (!B) delta = `<span class="delta none">no baseline</span>`;
      else if (!bg) delta = `<span class="delta new">new vs ${esc(B.rev)}</span>`;
      else if (bg.total !== g.total) delta = `<span class="delta new">n ${bg.total}→${g.total} vs ${esc(B.rev)}</span>`;
      else {
        const d = g.wins - bg.wins;
        const cls = d > 0 ? "up" : d < 0 ? "down" : "flat";
        const ic = d > 0 ? "▲" : d < 0 ? "▼" : "=";
        delta = `<span class="delta ${cls}"><b aria-hidden="true">${ic}</b>${d > 0 ? "+" : ""}${d} vs ${esc(B.rev)}</span>`;
      }
      // release spark: pass fraction across all releases, oldest → newest
      const pts = chron.map((r) => {
        const s = (r.summary || []).find((x) => x.key === g.key);
        return s && s.total ? { rev: r.rev, f: s.wins / s.total } : null;
      });
      const W = 84, H = 26;
      const xs = (i) => 4 + (i * (W - 8)) / Math.max(1, pts.length - 1);
      const ys = (f) => H - 4 - f * (H - 8);
      let path = "";
      let dots = "";
      pts.forEach((p, i) => {
        if (!p) return;
        path += `${path && pts[i - 1] ? "L" : "M"}${xs(i).toFixed(1)},${ys(p.f).toFixed(1)}`;
        const now = p.rev === R.rev, was = B && p.rev === B.rev;
        dots += `<circle cx="${xs(i).toFixed(1)}" cy="${ys(p.f).toFixed(1)}" r="${now ? 3.4 : 2.4}" class="${now ? "now" : was ? "was" : ""}"><title>${p.rev}: ${Math.round(p.f * 100)}%</title></circle>`;
      });
      const spark = `<svg class="spark-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true"><line x1="4" x2="${W - 4}" y1="${ys(1)}" y2="${ys(1)}" class="cap"/><line x1="4" x2="${W - 4}" y1="${ys(0)}" y2="${ys(0)}" class="cap"/><path d="${path}"/>${dots}</svg>`;
      const head = g.headline ?? `${g.wins}/${g.total}`;
      const [hb, hs] = head.includes("/") ? [head.split("/")[0], `/${head.split("/")[1]}`] : [head, ""];
      const tone = g.key === "rel_nuts" || g.key === "kgrad" ? (g.wins * 2 >= g.total ? "" : " low") : "";
      return `<button type="button" class="score s-${g.key}" data-key="${g.key}" aria-label="${esc(g.label)} ${esc(g.shape)}: ${esc(head)}; ${esc(g.sub || "")}">
        <span class="s-name">${esc(g.label)} <em>${esc(g.shape)}</em></span>
        <span class="s-frac${tone}"><b>${esc(hb)}</b><span>${esc(hs)}</span></span>
        <span class="pips" style="--n:${g.total}">${pips}</span>
        <span class="s-sub">${esc(g.sub || "")}</span>
        <span class="s-foot">${delta}${spark}</span>
        <span class="s-crit">${esc(g.criterion)}</span>
      </button>`;
    }).join("");
    $("scoreboard").querySelectorAll(".score").forEach((b) =>
      b.addEventListener("click", () => {
        const [tab, view] = SCORE_VIEW[b.dataset.key] || ["paper", null];
        if (view) state[tab === "atlas" ? "atlas" : tab].metric = view;
        if (tab === "paper") state.paper.suite = "all";
        syncSegs();
        setTab(tab, true);
      })
    );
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
    $("atlas-dims").innerHTML = `<b>${a.n_targets}</b> targets <b>${a.n_baseline_methods}</b> methods <b>${a.n_seeds}</b> seeds`;
    // win grid
    const vk = Object.keys(a.wins);
    const crit = [["vs_v02", "≤ v0.2"], ["vs_general", "≤ best non-oracle"], ["vs_all", "≤ best incl. oracle"]];
    $("atlas-wins").innerHTML = `<table class="wins"><thead><tr><th></th>${crit.map(([, l]) => `<th scope="col">${l}</th>`).join("")}</tr></thead><tbody>${vk
      .map((k) => `<tr><th scope="row">${mcell(k)}</th>${crit.map(([c]) => {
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
        pitch: 12,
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
      { key: "ok", label: "OK/10", kind: "int", get: (r) => r.c.ok_count },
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
  // a green 0 or a red count, bulk/tail ESS, ESS per 1k gradient evaluations,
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
  const ratioKey = (vs) => `<span class="key-item"><svg class="glyph" width="28" height="14" aria-hidden="true"><line x1="14" x2="14" y1="1" y2="13" class="unity-k"/><line x1="14" x2="26" y1="7" y2="7" class="stem-k win"/></svg><span>Cascade ÷ ${esc(vs)} &gt; 1×</span></span><span class="key-item"><svg class="glyph" width="28" height="14" aria-hidden="true"><line x1="14" x2="14" y1="1" y2="13" class="unity-k"/><line x1="2" x2="14" y1="7" y2="7" class="stem-k loss"/></svg><span>&lt; 1×</span></span>`;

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
    bulk_k: { title: "Bulk ESS / 1k grad evals", scale: "log", better: "higher", f: "median_bulk_ess_per_kgrad", s: "bulk_ess_per_kgrad", missing: "no grads" },
    tail_k: { title: "Tail ESS / 1k grad evals", scale: "log", better: "higher", f: "median_tail_ess_per_kgrad", s: "tail_ess_per_kgrad", missing: "no grads" },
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
      ["Status", `${Math.round((s.converged_rate ?? 0) * runs.length)}/${runs.length} CONVERGED`],
      ["max R̂ median / worst", `${fmt(s.median_max_rhat, "rhat")} / ${fmt(s.max_max_rhat, "rhat")}`],
      ["R̂ ≤ 1.01", `${s.rhat_ok}/${s.rhat_n}`],
      ["Divergences", fmt(s.total_divergences, "int")],
      ["Bulk / tail ESS", `${fmt(s.median_bulk_ess)} / ${fmt(s.median_tail_ess)}`],
      ["Bulk / tail ESS/s", `${fmt(s.median_gated_bulk_min_ess_per_s)} / ${fmt(s.median_gated_tail_min_ess_per_s)}`],
      ["Grad evals", fmt(s.median_evals, "int")],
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
    const h = R.highd;
    $("highd-dims").innerHTML = `<b>${h.n_targets}</b> targets <b>${h.n_seeds}</b> seeds <b>${h.vnext_converged}</b>/${h.n_targets} Cascade CONVERGED`;
    const sum = (k, f) => h.targets.map((t) => t[k]?.summary?.[f]);
    methodSummary("highd-sum", ["CONVERGED", "R̂ ≤ 1.01 ∧ 0 div", "Bulk ESS/s", "Tail ESS/s", "ESS / 1k evals"],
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
        aria: "High-D bulk ESS against gradient evaluations",
        panels: h.targets.map((t) => ({
          title: t.target,
          points: ["vnext", "v02"].filter((k) => t[k]).map((k) => ({
            method: HD_KEY(k), x: t[k].summary.median_evals, y: t[k].summary.median_bulk_ess, label: C.method(HD_KEY(k)).short, tip: hdTip(t.target, HD_KEY(k), t[k]),
          })),
        })),
        x: { scale: "log", label: "grad evals, log", better: "← cheaper" },
        y: { scale: "log", label: "min bulk ESS", better: "higher" },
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
          return status(c === n ? "ok" : c === 0 ? "fail" : "incomplete", `${c}/${n} CONVERGED`);
        } },
        { key: "gate", label: "R̂≤1.01 ∧ 0 div", kind: "text", get: (r) => (r.s.gate ? 1 : 0), html: (r) => gateHtml(r.s.gate) },
        sc("rhat", "max R̂", "median_max_rhat", "rhat", "linear"),
        { key: "rhok", label: "R̂ ≤ 1.01", kind: "text", get: (r) => r.s.rhat_ok, html: (r) => `${r.s.rhat_ok}/${r.s.rhat_n}` },
        sc("divs", "Divs", "total_divergences", "int", "linear"),
        sc("bulk", "Bulk ESS/s", "median_gated_bulk_min_ess_per_s", undefined, "log"),
        sc("tail", "Tail ESS/s", "median_gated_tail_min_ess_per_s", undefined, "log"),
        sc("rbulk", "Bulk ESS", "median_bulk_ess", undefined, "log"),
        sc("rtail", "Tail ESS", "median_tail_ess"),
        sc("evals", "Grad evals", "median_evals", "int", "log"),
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
    min_ess: { title: "min bulk ESS", scale: "log", better: "higher", f: "min_ess" },
    ess_per_kgrad: { title: "ESS / 1k grad evals", scale: "log", better: "higher", f: "ess_per_kgrad" },
    ess_per_s: { title: "ESS/s", scale: "log", better: "higher", f: "ess_per_s" },
    z: { title: `max ${MU_ERR}`, scale: "log", better: "lower", f: "max_z_err", missing: "no reference" },
    sdr: { title: `max ${SD_ERR}`, scale: "log", better: "lower", f: "max_sd_rel", missing: "no reference" },
    time_s: { title: "Wall time", unit: "s", scale: "log", better: "lower", f: "time_s" },
    evals: { title: "Grad evals", scale: "log", better: "lower", f: "evals" },
  };
  const FR_VIEWS = {
    gate: ["rhat", "divs", "min_ess", "ess_per_kgrad"], min_ess: ["min_ess"], ess_per_kgrad: ["ess_per_kgrad"], ess_per_s: ["ess_per_s"],
    rhat: ["rhat"], divs: ["divs"], err: ["z", "sdr"], time_s: ["time_s"], evals: ["evals"],
  };
  const REL3 = [
    { title: "MinESS", f: "min_ess" },
    { title: "ESS / 1k evals", f: "ess_per_kgrad" },
    { title: "ESS/s", f: "ess_per_s" },
  ];
  const FR_ORDER = ["Cascade_vNext", "Cascade_v02", "Plain_NUTS"];

  function frTip(r) {
    return C.tipRows(`${C.glyphIcon(r.method, 12)} ${esc(C.method(r.method).label)}`, esc(r.model), [
      ["R̂ ≤ 1.01 ∧ 0 div", gateHtml(r.gate)],
      ["max R̂", fmt(r.max_rhat, "rhat")], ["Divergences", fmt(r.divs, "int")],
      ["min bulk ESS", fmt(r.min_ess)], ["ESS / 1k evals", fmt(r.ess_per_kgrad)], ["ESS/s", fmt(r.ess_per_s)],
      ["Time (s)", fmt(r.time_s)], ["Grad evals", fmt(r.evals, "int")],
      r.rel?.Plain_NUTS ? ["× NUTS MinESS · /1k · /s", `${fmt(r.rel.Plain_NUTS.min_ess, "x")} · ${fmt(r.rel.Plain_NUTS.ess_per_kgrad, "x")} · ${fmt(r.rel.Plain_NUTS.ess_per_s, "x")}`] : null,
      r.route ? ["Route", esc(r.route)] : null, r.ok !== null && r.ok !== undefined ? ["ok", String(r.ok)] : null,
      nn(r.max_z_err) ? [`max ${MU_ERR}`, fmt(r.max_z_err)] : null,
      nn(r.max_sd_rel) ? [`max ${SD_ERR}`, fmt(r.max_sd_rel)] : null,
      r.low_d_logM_ess != null ? ["Low-d logM ESS", fmt(r.low_d_logM_ess)] : null,
      r.elpd != null ? ["ELPD", fmt(r.elpd)] : null, r.brier != null ? ["Brier", fmt(r.brier)] : null,
      r.fn_ess != null ? ["Fn ESS", fmt(r.fn_ess)] : null, r.fn_rhat != null ? ["Fn R̂", fmt(r.fn_rhat, "rhat")] : null,
    ]);
  }

  function renderFriends() {
    const f = R.friends;
    $("friends-dims").innerHTML = `<b>${f.n_classical}</b> classical <b>${f.n_nn}</b> NN/BNN`;
    const present = FR_ORDER.filter((m) => f.classical.some((r) => r.method === m));
    methodSummary("friends-sum", ["R̂ ≤ 1.01 ∧ 0 div", "min bulk ESS", "ESS / 1k evals", "ESS/s"], present.map((m) => {
      const rs = f.classical.filter((r) => r.method === m);
      return { m, cells: [
        frac(rs.filter((r) => r.gate).length, rs.length),
        medN(rs.map((r) => r.min_ess), rs.length),
        medN(rs.map((r) => r.ess_per_kgrad), rs.length),
        medN(rs.map((r) => r.ess_per_s), rs.length),
      ] };
    }));

    const view = state.friends.metric;
    const ghost = state.friends.ghost && B && view !== "rel" && view !== "frontier";
    $("friends-ghost").closest(".check").hidden = !B || view === "rel" || view === "frontier";
    const host = $("friends-fig");
    const find = (model, m) => f.classical.find((x) => x.model === model && x.method === m);
    const bfind = (model, m) => (B?.friends?.classical || []).find((x) => x.model === model && x.method === m);

    if (view === "rel") {
      $("friends-key").innerHTML = C.legend(["Plain_NUTS"]) + ratioKey("NUTS");
      const groups = f.classical_models.map((model) => {
        const vn = find(model, "Cascade_vNext");
        const rel = vn?.rel?.Plain_NUTS;
        return {
          key: model, label: model, meta: vn?.route ? `Cascade ${vn.route}` : "",
          rows: [{
            method: "Plain_NUTS", tip: vn ? frTip(vn) : "",
            cells: REL3.map((p) => {
              const v = rel?.[p.f];
              return { value: nn(v) ? v : null, missing: "n/a", note: nn(v) ? fmt(v, "x") : null, noteCls: v >= 1 ? "good" : "crit" };
            }),
          }],
        };
      });
      rowCharts(host, { aria: "Friends relative efficiency, Cascade over NUTS", groups, panels: REL3.map((p) => ({ title: `${p.title} × NUTS`, ratio: true, better: "higher", noteRoom: 40 })), pitch: 18 });
    } else if (view === "frontier") {
      $("friends-key").innerHTML = C.legend(present);
      C.scatter(host, {
        aria: "Friends min ESS against gradient evaluations",
        panels: f.classical_models.map((model) => ({
          title: model,
          points: present.map((m) => find(model, m)).filter(Boolean).map((r) => ({ method: r.method, x: r.evals, y: r.min_ess, label: C.method(r.method).short, tip: frTip(r) })),
        })),
        x: { scale: "log", label: "grad evals, log", better: "← cheaper" },
        y: { scale: "log", label: "min bulk ESS", better: "higher" },
        sharedX: false, front: true, height: 220, cols: { wide: 3, narrow: 1 },
      });
    } else {
      const ids = FR_VIEWS[view];
      $("friends-key").innerHTML = C.legend(present) + (ghost ? `<span class="key-item"><svg class="glyph" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="3.6" class="ghost-k"/></svg><span>${esc(B.rev)}</span></span>` : "") + (ids.includes("rhat") ? rhatKey : "") + (ids.includes("divs") ? divKey : "");
      const panels = ids.map((k) => FR_PANELS[k]);
      const val = (r, p) => {
        const v = r?.[p.f];
        if (!nn(v)) return null;
        return p.x ? p.x(v) : v;
      };
      const groups = f.classical_models.map((model) => {
        const vn = find(model, "Cascade_vNext");
        return {
          key: model, label: model, meta: vn?.route ? `Cascade ${vn.route}` : "",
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
                  missing: bad ? (r[p.f] === 0 ? "0" : p.missing || "n/a") : null,
                  ghost: bv !== null && !(p.scale === "log" && !(bv > 0)) ? bv : null,
                  mark: p.bar,
                  ...(p.div ? divNote(v) : {}),
                };
              }),
            };
          }).filter(Boolean),
        };
      });
      rowCharts(host, { aria: "Friends diagnostics", groups, panels, pitch: 15 });
    }

    const active = { gate: "rhat", min_ess: "min_ess", ess_per_kgrad: "ess_per_kgrad", ess_per_s: "ess_per_s", rhat: "max_rhat", divs: "divs", err: "max_z_err", time_s: "time_s", evals: "evals", rel: "x_min_ess", frontier: "evals" }[view];
    const num = (key, label, kind, scale) => ({ key, label, kind, spark: key === active ? { scale: scale || "log", color: (r) => C.method(r.method).color } : null });
    const xcol = (f, label) => ({ key: `x_${f}`, label, title: `Cascade ÷ NUTS, ${f}`, get: (r) => r.rel?.Plain_NUTS?.[f], html: (r) => ratioHtml(r.rel?.Plain_NUTS?.[f]) });
    C.table($("friends-table"), {
      columns: [
        { key: "model", label: "Model", kind: "text", get: (r) => f.classical_models.indexOf(r.model), html: (r) => esc(r.model) },
        { key: "method", label: "Method", kind: "text", get: (r) => r.method, html: (r) => mcell(r.method) },
        { key: "gate", label: "R̂≤1.01 ∧ 0 div", kind: "text", get: (r) => (r.gate ? 1 : 0), html: (r) => gateHtml(r.gate) },
        num("max_rhat", "max R̂", "rhat", "linear"), num("divs", "Divs", "int", "linear"),
        num("min_ess", "min ESS"), num("ess_per_kgrad", "ESS/1k evals"), num("ess_per_s", "ESS/s"),
        xcol("min_ess", "× NUTS"), xcol("ess_per_kgrad", "× NUTS /1k"), xcol("ess_per_s", "× NUTS /s"),
        num("time_s", "Time (s)"), num("evals", "Grad evals", "int"),
        { key: "route", label: "Route", kind: "text", get: (r) => r.route, html: (r) => pill(r.route) },
        { key: "ok", label: "ok", kind: "text", get: (r) => (r.ok === null || r.ok === undefined ? null : r.ok ? 1 : 0), html: (r) => (r.ok === null || r.ok === undefined ? "—" : r.ok ? status("ok", "true") : status("fail", "false")) },
        num("max_z_err", MU_ERR), num("max_sd_rel", SD_ERR), num("low_d_logM_ess", "logM ESS"),
        num("elpd", "ELPD"), num("brier", "Brier"), num("fn_ess", "Fn ESS"), num("fn_rhat", "Fn R̂", "rhat"),
      ],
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

  function renderNN() {
    const f = R.friends;
    $("nn-block").hidden = !f.nn_bnn.length;
    if (!f.nn_bnn.length) return;
    const y = NN_Y[state.nn.metric];
    const methods = [...new Set(f.nn_bnn.map((r) => r.method))];
    $("nn-key").innerHTML = C.legend(methods) + `<span class="key-item"><span class="rail-k">timeout</span></span>`;
    const tipOf = (r) => C.tipRows(`${C.glyphIcon(r.method, 12)} ${esc(C.method(r.method).label)}`, `${esc(r.model)} · d=${r.dim}`, [
      ["Status", r.timeout ? status("timeout", "timeout") : status("ok", "ok")],
      ["Time (s)", fmt(r.time_s)], ["Evals", fmt(r.evals, "int")], ["Divergences", fmt(r.divs, "int")],
      ["Acc %", fmt(r.acc_pct)], ["NLL", fmt(r.nll)], ["ELPD", fmt(r.elpd)], ["ECE", fmt(r.ece)],
      ["Fn R̂", fmt(r.fn_rhat, "rhat")], ["Fn ESS", fmt(r.fn_ess)], ["Fn ESS/s", fmt(r.fn_ess_per_s)],
      r.lp_map != null ? ["lp MAP", fmt(r.lp_map)] : null, r.draws != null ? ["Draws", fmt(r.draws, "int")] : null,
      r.ensemble_k != null ? ["Members", fmt(r.ensemble_k, "int")] : null,
    ]);
    C.scatter($("nn-fig"), {
      aria: `NN Pareto, ${y.label} against wall time`,
      panels: f.nn_datasets.map((d) => ({
        title: `${d}  d=${f.nn_bnn.find((r) => r.dataset === d).dim}`,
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
    C.table($("nn-table"), {
      columns: [
        { key: "dataset", label: "Dataset", kind: "text", get: (r) => f.nn_datasets.indexOf(r.dataset), html: (r) => esc(r.dataset) },
        { key: "model", label: "Model", kind: "text" },
        { key: "method", label: "Method", kind: "text", get: (r) => r.method, html: (r) => mcell(r.method) },
        { key: "st", label: "Status", kind: "text", get: (r) => (r.timeout ? 1 : 0), html: (r) => (r.timeout ? status("timeout", "timeout") : status("ok", "ok")) },
        num("time_s", "Time (s)"), num("evals", "Evals", "int"), num("divs", "Divs", "int"),
        num("acc_pct", "Acc %"), num("nll", "NLL"), num("elpd", "ELPD"), num("ece", "ECE"),
        num("fn_rhat", "Fn R̂", "rhat"), num("fn_ess", "Fn ESS"), num("fn_ess_per_s", "Fn ESS/s"),
        { key: "extra", label: "Extra", kind: "text", get: (r) => r.lp_map ?? r.draws ?? r.ensemble_k, html: (r) => esc(r.lp_map != null ? `lp_map=${r.lp_map}` : r.draws != null ? `draws=${r.draws}` : r.ensemble_k != null ? `K=${r.ensemble_k}` : "—") },
      ],
      rows: f.nn_bnn,
      sort: { key: "dataset", dir: 1 },
    });
  }

  /* ================================================================ paper */

  const SUITE_LABEL = { nuts_hmc: "NUTS/HMC", nutpie: "nutpie", pathfinder: "Pathfinder", bayesflow_sbi: "BayesFlow/sbibm", ood_heldout: "Locked OOD" };
  const SUITE_CITE = { nuts_hmc: "Hoffman & Gelman 2014", nutpie: "nutpie", pathfinder: "Zhang et al. 2022", bayesflow_sbi: "Lueckmann et al. 2021", ood_heldout: "held out" };
  const PAPER_PANELS = {
    rhat: { ...RHAT_PANEL, f: "max_rhat", x: C.rhatX },
    divs: { ...DIV_PANEL, unit: "median of seeds", f: "divs", div: true },
    min_ess: { title: "min bulk ESS", scale: "log", better: "higher", f: "min_ess" },
    ess_per_kgrad: { title: "ESS / 1k grad evals", scale: "log", better: "higher", f: "ess_per_kgrad" },
    ess_per_s: { title: "ESS/s", scale: "log", better: "higher", f: "ess_per_s" },
    mean_err: { title: MU_ERR, unit: "max over coords", scale: "log", better: "lower", f: "mean_err", unv: true },
    sd_err: { title: SD_ERR, unit: "max over coords", scale: "log", better: "lower", f: "sd_err", unv: true },
    time_s: { title: "Wall time", unit: "s", scale: "log", better: "lower", f: "time_s" },
    evals: { title: "Grad evals", scale: "log", better: "lower", f: "evals" },
  };
  const PAPER_VIEWS = {
    gate: ["rhat", "divs", "min_ess", "ess_per_kgrad"], rhat: ["rhat"], divs: ["divs"], min_ess: ["min_ess"],
    ess_per_kgrad: ["ess_per_kgrad"], ess_per_s: ["ess_per_s"], err: ["mean_err", "sd_err"], time_s: ["time_s"], evals: ["evals"],
  };
  const COMPARATORS = ["Plain_NUTS", "Nutpie"];

  function paperTip(t, m, c) {
    const s = c.seeds;
    const rel = m === "Cascade_vNext" ? t.rel || {} : {};
    return C.tipRows(`${C.glyphIcon(m, 12)} ${esc(C.method(m).label)}`, `${esc(t.target)} · d=${t.dim}${t.locked_ood ? " · locked OOD" : ""}`, [
      ["Status", status(c.status, `${c.status} ${c.ok_count}/${c.n}`)],
      ["R̂ ≤ 1.01 ∧ 0 div", gateHtml(c.gate)],
      ["max R̂", fmt(c.max_rhat, "rhat")], ["R̂ ≤ 1.01 seeds", `${c.rhat_ok}/${c.ran}`],
      ["Divergences", fmt(c.divs)], ["Div-free seeds", `${c.div_free}/${c.ran}`],
      ["min bulk ESS", fmt(c.min_ess)], ["ESS / 1k grad evals", fmt(c.ess_per_kgrad)], ["ESS/s", fmt(c.ess_per_s)],
      ...COMPARATORS.filter((k) => rel[k]).map((k) => [`× ${C.method(k).short} MinESS · /1k · /s`, `${fmt(rel[k].min_ess, "x")} · ${fmt(rel[k].ess_per_kgrad, "x")} · ${fmt(rel[k].ess_per_s, "x")}`]),
      [MU_ERR, fmt(c.mean_err)], [SD_ERR, fmt(c.sd_err)], ["Sliced W1", fmt(c.sliced_w1)],
      ["Time (s)", fmt(c.time_s)], ["Grad evals", fmt(c.evals, "int")],
      ["Timeouts / incomplete", `${c.timeout_count} / ${c.incomplete_count}`],
      ["Seed status", `<span class="seeds">${s.status.map(esc).join("  ")}</span>`],
      ["Seed R̂", `<span class="seeds">${(s.max_rhat || []).map((v) => fmt(v, "rhat")).join("  ")}</span>`],
      ["Seed min ESS", `<span class="seeds">${seedList(s.min_ess)}</span>`],
    ]);
  }

  function renderPaper() {
    const p = R.paper_evals;
    $("paper-body").hidden = !p;
    $("paper-empty").hidden = !!p;
    $("paper-sum").hidden = !p;
    if (!p) {
      const has = state.manifest.releases.find((r) => (r.summary || []).some((g) => g.key === "conv" && g.total > (R.friends?.n_classical ?? 0)));
      $("paper-dims").textContent = "";
      $("paper-empty").innerHTML = `<p>No paper or OOD runs in ${esc(R.rev)}.</p>${has ? `<button type="button" class="chip-btn" id="paper-jump">Open ${esc(has.rev)}</button>` : ""}`;
      const j = $("paper-jump");
      if (j) j.addEventListener("click", () => selectRelease(has.rev));
      return;
    }
    $("paper-dims").innerHTML = `<b>${p.n_paper}</b> paper <b>${p.n_ood_targets}</b> locked OOD <b>${p.n_seeds}</b> seeds`;
    const pills = [["all", `All ${p.n_targets}`], ["ood", `Locked OOD (${p.n_ood_targets})`]].concat(
      p.suites.filter((s) => s !== "ood_heldout").map((s) => [s, `${SUITE_LABEL[s] || s} (${p.suite_counts[s]})`])
    );
    $("paper-suite").innerHTML = pills.map(([v, l]) => `<button role="radio" data-v="${v}" aria-checked="${state.paper.suite === v}" tabindex="${state.paper.suite === v ? 0 : -1}">${v === "ood" ? '<b class="lock" aria-hidden="true">⊘</b>' : ""}${esc(l)}</button>`).join("");
    if (!$("paper-suite")._bound) {
      $("paper-suite")._bound = true;
      bindSeg("paper-suite", () => state.paper.suite, (v) => { state.paper.suite = v; renderPaper(); });
    }
    const pick = (t) => state.paper.suite === "all" || (state.paper.suite === "ood" ? t.locked_ood : t.suite === state.paper.suite);
    const targets = p.targets.filter(pick);
    const present = p.methods.filter((m) => targets.some((t) => t.methods[m]));
    const comps = COMPARATORS.filter((k) => targets.some((t) => t.rel?.[k]));

    // per-method headline diagnostics for the filtered targets
    methodSummary("paper-sum", ["R̂ ≤ 1.01 ∧ 0 div", "min bulk ESS", "ESS / 1k evals", "ESS/s", ...comps.map((k) => `× ${esc(C.method(k).short)} <span class="dim">MinESS</span>`)], present.map((m) => {
      const cs = targets.map((t) => t.methods[m]).filter(Boolean);
      return { m, cells: [
        frac(cs.filter((c) => c.gate).length, cs.length),
        medN(cs.map((c) => c.min_ess), cs.length),
        medN(cs.map((c) => c.ess_per_kgrad), cs.length),
        medN(cs.map((c) => c.ess_per_s), cs.length),
        ...comps.map((k) => {
          if (m !== "Cascade_vNext") return "";
          const v = median(targets.map((t) => t.rel?.[k]?.min_ess));
          return `<b class="ratio ${ratioCls(v)}">${fmt(v, "x")}</b>`;
        }),
      ] };
    }));

    const view = state.paper.metric;
    const host = $("paper-fig");
    const short = (t) => t.target.replace(/^(hg14_|nutpie_|pf_|sbibm_|ood_)/, "");
    const meta = (t) => `${SUITE_LABEL[t.suite] || t.suite} · d=${t.dim}${t.locked_ood ? " · locked" : ""}`;

    if (view === "rel") {
      $("paper-key").innerHTML = C.legend(comps) + ratioKey("comparator");
      const groups = targets.filter((t) => comps.some((k) => t.rel?.[k])).map((t) => ({
        key: t.target, label: short(t), meta: meta(t),
        rows: comps.filter((k) => t.rel?.[k]).map((k) => ({
          method: k,
          tip: paperTip(t, "Cascade_vNext", t.methods.Cascade_vNext),
          cells: REL3.map((rp) => {
            const v = t.rel[k][rp.f];
            const vn = t.methods.Cascade_vNext;
            return { value: nn(v) ? v : null, missing: vn?.status === "timeout" ? "Cascade timeout" : "n/a", note: nn(v) ? fmt(v, "x") : null, noteCls: v >= 1 ? "good" : "crit" };
          }),
        })),
      }));
      rowCharts(host, { aria: "Relative efficiency, Cascade over NUTS and nutpie", groups, panels: REL3.map((rp) => ({ title: `${rp.title}, Cascade ÷ comparator`, ratio: true, better: "higher", noteRoom: 40 })), pitch: 14 });
    } else if (view === "frontier" || view === "frontier_err") {
      const err = view === "frontier_err";
      $("paper-key").innerHTML = C.legend(present) + `<span class="key-item"><span class="rail-k">timeout</span></span>`;
      C.scatter(host, {
        aria: `${err ? "Standardised mean error" : "Min bulk ESS"} against gradient evaluations, per posterior`,
        panels: targets.map((t) => ({
          title: short(t),
          sub: `d=${t.dim}`,
          points: present.filter((m) => t.methods[m]).map((m) => {
            const c = t.methods[m];
            return { method: m, x: c.evals, y: err ? c.mean_err : c.min_ess, label: C.method(m).short, timeout: c.status === "timeout" && !(c.evals > 0), tip: paperTip(t, m, c) };
          }),
        })),
        x: { scale: "log", label: "grad evals, log", better: "← cheaper" },
        y: { scale: "log", label: err ? MU_ERR : "min bulk ESS", better: err ? "lower" : "higher" },
        sharedX: false, front: true, height: 200, cols: { wide: 4, narrow: 2 },
      });
    } else {
      const ids = PAPER_VIEWS[view];
      const panels = ids.map((k) => PAPER_PANELS[k]);
      $("paper-key").innerHTML = C.legend(present) + seedKey + (ids.includes("rhat") ? rhatKey : "") + (ids.includes("divs") ? divKey : "");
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
              const missing = c.status === "timeout" ? "timeout" : sp.unv && c.unverified_count ? "no reference" : "n/a";
              return {
                value: okv ? v : null,
                seeds: sp.div ? [] : (c.seeds[sp.f] || []).map((x) => val(x, sp)).map((x) => (sp.scale === "log" && !(x > 0) ? null : x)),
                missing,
                mark: sp.bar,
                flag: !sp.div && ids.length === 1 && c.status !== "ok" && c.status !== "unverified" && okv ? `${c.ok_count}/${c.n} ok` : null,
                ...(sp.div && okv ? divNote(v) : {}),
              };
            }),
          };
        }),
      }));
      rowCharts(host, { aria: `Paper suites ${panels.map((x) => x.title).join(", ")}`, groups, panels, pitch: 12 });
    }

    const rows = [];
    targets.forEach((t, i) => p.methods.forEach((m) => {
      if (t.methods[m]) rows.push({ i, t, m, c: t.methods[m] });
    }));
    const active = { gate: "max_rhat", rhat: "max_rhat", divs: "divs", min_ess: "min_ess", ess_per_kgrad: "ess_per_kgrad", ess_per_s: "ess_per_s", err: "mean_err", time_s: "time_s", evals: "evals", rel: "x_Plain_NUTS", frontier: "evals", frontier_err: "evals" }[view];
    const num = (key, label, kind, scale) => ({ key, label, kind, get: (r) => r.c[key], spark: key === active ? { scale: scale || PAPER_PANELS[key]?.scale || "linear", color: (r) => C.method(r.m).color } : null });
    const xcol = (k) => ({ key: `x_${k}`, label: `× ${C.method(k).short}`, title: `Cascade ÷ ${C.method(k).label}, min bulk ESS`, get: (r) => (r.m === "Cascade_vNext" ? r.t.rel?.[k]?.min_ess : null), html: (r) => (r.m === "Cascade_vNext" ? ratioHtml(r.t.rel?.[k]?.min_ess) : "") });
    const xk = (k) => ({ key: `xk_${k}`, label: `× ${C.method(k).short} /1k`, title: `Cascade ÷ ${C.method(k).label}, ESS per 1k grad evals`, get: (r) => (r.m === "Cascade_vNext" ? r.t.rel?.[k]?.ess_per_kgrad : null), html: (r) => (r.m === "Cascade_vNext" ? ratioHtml(r.t.rel?.[k]?.ess_per_kgrad) : "") });
    C.table($("paper-table"), {
      columns: [
        { key: "suite", label: "Suite", kind: "text", get: (r) => r.t.suite, html: (r) => esc(SUITE_LABEL[r.t.suite] || r.t.suite) },
        { key: "target", label: "Target", kind: "text", get: (r) => r.i, html: (r) => `${r.t.locked_ood ? '<span class="lock-b" title="locked held-out OOD">⊘ locked</span> ' : ""}${esc(r.t.target)}` },
        { key: "dim", label: "d", kind: "int", get: (r) => r.t.dim },
        { key: "method", label: "Method", kind: "text", get: (r) => r.m, html: (r) => mcell(r.m) },
        { key: "gate", label: "R̂≤1.01 ∧ 0 div", kind: "text", get: (r) => (r.c.gate ? 1 : 0), html: (r) => gateHtml(r.c.gate) },
        num("max_rhat", "max R̂", "rhat", "linear"),
        { key: "rhok", label: "R̂ ≤ 1.01", kind: "text", get: (r) => r.c.rhat_ok, html: (r) => `${r.c.rhat_ok}/${r.c.ran}` },
        num("divs", "Divs"),
        { key: "dfree", label: "0-div seeds", kind: "text", get: (r) => r.c.div_free, html: (r) => `${r.c.div_free}/${r.c.ran}` },
        num("min_ess", "min ESS"), num("ess_per_kgrad", "ESS/1k evals"), num("ess_per_s", "ESS/s"),
        ...COMPARATORS.flatMap((k) => [xcol(k), xk(k)]),
        num("mean_err", MU_ERR), num("sd_err", SD_ERR), num("sliced_w1", "Sliced W1"),
        num("time_s", "Time (s)"), num("evals", "Grad evals", "int"),
        { key: "status", label: "Status", kind: "text", get: (r) => r.c.status, html: (r) => status(r.c.status, `${r.c.status} ${r.c.ok_count}/${r.c.n}`) },
        { key: "timeout_count", label: "Timeouts", kind: "int", get: (r) => r.c.timeout_count },
        { key: "unverified_count", label: "Unverified", kind: "int", get: (r) => r.c.unverified_count },
      ],
      rows,
      sort: { key: "target", dir: 1 },
      rowClass: (r) => (r.t.locked_ood ? "locked" : ""),
    });
  }

  /* ================================================================ shell */

  const RENDER = { atlas: renderAtlas, highd: renderHighd, friends: renderFriends, paper: renderPaper };

  function renderActive() {
    C.hideTip();
    RENDER[state.tab]();
  }

  function setTab(tab, focus) {
    state.tab = tab;
    document.querySelectorAll("#tabs [role=tab]").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
      if (on && focus) b.focus();
    });
    document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.id !== `panel-${tab}`));
    document.querySelectorAll(".score").forEach((s) => {
      const [t, v] = SCORE_VIEW[s.dataset.key] || [];
      s.classList.toggle("active", t === tab && (t !== "paper" || v === state.paper.metric));
    });
    writeHash();
    renderActive();
  }

  function writeHash() {
    const h = `#${state.tab}/${state.rev}/${state.base || "none"}`;
    if (location.hash !== h) history.replaceState(null, "", h);
  }

  async function selectRelease(rev, base) {
    state.rev = rev;
    const rel = state.manifest.releases;
    if (base === undefined) {
      base = state.base && state.base !== rev ? state.base : (rel.find((r) => r.rev === state.manifest.baseline_rev && r.rev !== rev) || rel.find((r) => r.rev !== rev) || {}).rev || "none";
    }
    state.base = base === rev ? "none" : base;
    try {
      [R, B] = await Promise.all([load(rev), load(state.base)]);
    } catch (err) {
      document.querySelector("main").innerHTML = `<div class="empty"><p>${esc(err.message)}</p></div>`;
      return;
    }
    if (state.atlas.pinTarget && !R.atlas.targets.includes(state.atlas.pinTarget)) state.atlas.pinTarget = null;
    if (state.atlas.pinMethod && !R.atlas.methods.includes(state.atlas.pinMethod)) state.atlas.pinMethod = null;
    renderHeader();
    renderScoreboard();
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
    let raf = 0, lastW = window.innerWidth;
    window.addEventListener("resize", () => {
      if (window.innerWidth === lastW) return;
      lastW = window.innerWidth;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(renderActive);
    });
  }

  async function init() {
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
    if (RENDER[tab]) state.tab = tab;
    const known = (r) => state.manifest.releases.some((x) => x.rev === r);
    await selectRelease(known(rev) ? rev : state.manifest.default_rev, known(base) || base === "none" ? base : undefined);
  }

  init();
})();
