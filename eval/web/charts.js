/* Numenomics Eval — SVG chart engine.
 *
 * Four primitives, each driven by a plain-data spec:
 *   rowChart  — grouped rows (target → method sub-rows), median mark,
 *               IQR whisker, per-seed dots, baseline ghost, 1..n panels;
 *               `ratio` panels draw log-ratio lollipops centred at 1×
 *   scatter   — Pareto / efficiency-frontier scatter with a timeout rail,
 *               1..n small-multiple panels
 *   matrix    — targets × methods heatmap with pinning
 *   table     — sortable numeric table with inline sparkbars
 * plus the shared method key, number formatting and one tooltip.
 */
(() => {
  "use strict";

  /* ------------------------------------------------------------ methods */

  // One entity → one colour and one shape, everywhere on the page.
  const METHODS = {
    vnext_eps004: { label: "Cascade ε=0.04", short: "Cascade .04", color: "--m-blue", shape: "circle" },
    vnext:        { label: "Cascade ε=0.10", short: "Cascade .10", color: "--m-blue", shape: "circle", hollow: true },
    Cascade_vNext:{ label: "Cascade", short: "Cascade", color: "--m-blue", shape: "circle" },
    cascade_v02:  { label: "Cascade v0.2", short: "v0.2", color: "--m-orange", shape: "square" },
    Cascade_v02:  { label: "Cascade v0.2", short: "v0.2", color: "--m-orange", shape: "square" },
    v02:          { label: "Cascade v0.2", short: "v0.2", color: "--m-orange", shape: "square" },
    Plain_NUTS:   { label: "NUTS (position)", short: "NUTS", color: "--m-aqua", shape: "triangle" },
    nuts:         { label: "nuts", short: "nuts", color: "--m-aqua", shape: "triangle" },
    Nutpie:       { label: "NUTS (Fisher, local Rust — not external nutpie)", short: "Local Fisher-NUTS", color: "--m-yellow", shape: "diamond" },
    MultiPathfinder: { label: "Multi-Pathfinder", short: "Pathfinder", color: "--m-magenta", shape: "tridown" },
    TailFlow_SBI: { label: "TailFlow SBI", short: "TailFlow", color: "--m-green", shape: "plus" },
    crown_os:     { label: "crown_os (oracle)", short: "crown_os", color: "--m-violet", shape: "cross" },
    best_general: { label: "Best non-oracle", short: "best", color: "--ink-2", shape: "tick" },
    LBFGS_MAP:    { label: "L-BFGS MAP", short: "MAP", color: "--ink-2", shape: "cross" },
    Laplace_Diag: { label: "Laplace (diag)", short: "Laplace", color: "--ink-2", shape: "tridown", hollow: true },
    Deep_Ens_5:   { label: "Deep ensemble ×5", short: "Deep ens", color: "--ink-2", shape: "square", hollow: true },
    // apin v0.5 bake-off. `nutpie` is the external library; the legacy key
    // `Nutpie` above is the local Fisher-NUTS and keeps its own glyph.
    numenomics:       { label: "Numenomics v0.5 (CPU)", short: "Numenomics", color: "--m-blue", shape: "circle" },
    numenomics_gpu_t4:{ label: "Numenomics v0.5 (GPU T4)", short: "Numenomics T4", color: "--m-blue", shape: "circle", hollow: true },
    nutpie:           { label: "nutpie (external NUTS library)", short: "nutpie", color: "--m-orange", shape: "diamond" },
    walnutpie:        { label: "walnutpie (WALNUTS)", short: "walnutpie", color: "--m-orange", shape: "diamond", hollow: true },
    cmdstan_diag_e:   { label: "CmdStan NUTS (diagonal metric)", short: "CmdStan diag", color: "--m-green", shape: "square" },
    cmdstan_dense_e:  { label: "CmdStan NUTS (dense metric)", short: "CmdStan dense", color: "--m-green", shape: "square", hollow: true },
    pathfinder:       { label: "CmdStan multi-path Pathfinder", short: "Pathfinder", color: "--m-magenta", shape: "tridown" },
    numpyro:          { label: "NumPyro NUTS", short: "NumPyro", color: "--m-yellow", shape: "plus" },
    blackjax_nuts:    { label: "BlackJAX NUTS", short: "BlackJAX", color: "--m-aqua", shape: "triangle" },
    blackjax_smc:     { label: "BlackJAX tempered SMC", short: "BlackJAX SMC", color: "--m-violet", shape: "cross" },
    blackjax_nuts_t4: { label: "BlackJAX NUTS (GPU T4, fp32)", short: "BlackJAX T4", color: "--m-aqua", shape: "triangle", hollow: true },
  };

  function method(id) {
    return METHODS[id] || { label: id, short: id, color: "--ink-3", shape: "dot" };
  }

  function glyph(id, x, y, r, extra = "") {
    const m = method(id);
    return shape(m.shape, x, y, r, `var(${m.color})`, m.hollow, extra);
  }

  function shape(kind, x, y, r, color, hollow, extra = "") {
    const fill = hollow ? "var(--surface)" : color;
    const st = `fill:${fill};stroke:${color};stroke-width:${hollow ? 1.8 : 1.2}`;
    const a = `style="${st}" ${extra}`;
    const f = (n) => n.toFixed(1);
    switch (kind) {
      case "square":
        return `<rect x="${f(x - r * 0.86)}" y="${f(y - r * 0.86)}" width="${f(r * 1.72)}" height="${f(r * 1.72)}" ${a}/>`;
      case "triangle":
        return `<path d="M${f(x)},${f(y - r * 1.1)}L${f(x + r)},${f(y + r * 0.75)}L${f(x - r)},${f(y + r * 0.75)}Z" ${a}/>`;
      case "tridown":
        return `<path d="M${f(x)},${f(y + r * 1.1)}L${f(x + r)},${f(y - r * 0.75)}L${f(x - r)},${f(y - r * 0.75)}Z" ${a}/>`;
      case "diamond":
        return `<path d="M${f(x)},${f(y - r * 1.2)}L${f(x + r * 1.05)},${f(y)}L${f(x)},${f(y + r * 1.2)}L${f(x - r * 1.05)},${f(y)}Z" ${a}/>`;
      case "plus":
      case "cross": {
        const k = r * 1.05, w = r * 0.42;
        const d = `M${f(x - w)},${f(y - k)}h${f(2 * w)}v${f(k - w)}h${f(k - w)}v${f(2 * w)}h${f(-(k - w))}v${f(k - w)}h${f(-2 * w)}v${f(-(k - w))}h${f(-(k - w))}v${f(-2 * w)}h${f(k - w)}Z`;
        const rot = kind === "cross" ? ` transform="rotate(45 ${f(x)} ${f(y)})"` : "";
        return `<path d="${d}"${rot} ${a}/>`;
      }
      case "tick":
        return `<path d="M${f(x)},${f(y - r * 1.4)}V${f(y + r * 1.4)}M${f(x - r * 0.6)},${f(y - r * 1.4)}h${f(r * 1.2)}M${f(x - r * 0.6)},${f(y + r * 1.4)}h${f(r * 1.2)}" style="fill:none;stroke:${color};stroke-width:2" ${extra}/>`;
      default:
        return `<circle cx="${f(x)}" cy="${f(y)}" r="${f(r)}" ${a}/>`;
    }
  }

  function glyphIcon(id, size = 14) {
    const h = size / 2;
    return `<svg class="glyph" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" aria-hidden="true">${glyph(id, h, h, size * 0.32)}</svg>`;
  }

  function legend(ids) {
    return ids
      .map((id) => `<span class="key-item">${glyphIcon(id)}<span>${esc(method(id).label)}</span></span>`)
      .join("");
  }

  /* ------------------------------------------------------------ format */

  function esc(s) {
    return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function fmt(v, kind) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (kind === "int") return Math.round(v).toLocaleString("en-US");
    if (kind === "pct") return `${(v * 100).toFixed(v === 0 || v === 1 ? 0 : 1)}%`;
    if (kind === "pct100") return `${v.toFixed(2)}%`;
    if (kind === "x") return `${v.toFixed(v < 10 ? 2 : 1)}×`;
    if (kind === "rhat") return v.toFixed(3);
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a >= 1e6) return `${(v / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`;
    if (a >= 1e4) return `${(v / 1e3).toFixed(a >= 1e5 ? 0 : 1).replace(/\.0$/, "")}k`;
    if (a >= 100) return Math.round(v).toLocaleString("en-US");
    if (a >= 0.001) return String(Number(v.toPrecision(3)));
    return v.toExponential(1);
  }

  /* ------------------------------------------------------------ scales */

  function makeScale(kind, values, r0, r1, opts = {}) {
    let clean = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
    if (kind === "log") clean = clean.filter((v) => v > 0);
    let lo = opts.min ?? Math.min(...clean);
    let hi = opts.max ?? Math.max(...clean);
    if (!clean.length) { lo = kind === "log" ? 1 : 0; hi = kind === "log" ? 10 : 1; }
    if (kind === "log") {
      lo = Math.pow(10, Math.floor(Math.log10(lo) + 1e-9));
      hi = Math.pow(10, Math.ceil(Math.log10(hi) - 1e-9));
      if (hi <= lo) hi = lo * 10;
      const l0 = Math.log10(lo), l1 = Math.log10(hi);
      const s = (v) => r0 + ((Math.log10(Math.max(v, lo)) - l0) / (l1 - l0)) * (r1 - r0);
      const ticks = [];
      const span = l1 - l0;
      for (let e = Math.round(l0); e <= Math.round(l1); e++) {
        ticks.push({ v: Math.pow(10, e), major: true });
        if (span <= 2 && e < Math.round(l1)) {
          ticks.push({ v: 2 * Math.pow(10, e), major: false });
          ticks.push({ v: 5 * Math.pow(10, e), major: false });
        }
      }
      return { s, ticks, lo, hi, kind };
    }
    if (opts.zero !== false) lo = Math.min(0, lo);
    if (hi === lo) hi = lo + 1;
    const step = niceStep((hi - lo) / 5);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step - 1e-9) * step;
    const s = (v) => r0 + ((v - lo) / (hi - lo)) * (r1 - r0);
    const ticks = [];
    for (let v = lo; v <= hi + step / 2; v += step) ticks.push({ v: Number(v.toPrecision(10)), major: true });
    return { s, ticks, lo, hi, kind };
  }

  function niceStep(raw) {
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / p;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
  }

  // R̂ lives on a log(R̂ − 1) axis so 1.001, 1.01 and 1.1 are equally far apart.
  const RHAT_FLOOR = 1e-4;
  const rhatX = (r) => (r === null || r === undefined || !Number.isFinite(r) ? null : Math.max(r - 1, RHAT_FLOOR));
  function rhatTick(v) {
    if (v >= 1) return String(Number((1 + v).toPrecision(3)));
    const d = Math.max(1, Math.ceil(-Math.log10(v) - 1e-9));
    return (1 + v).toFixed(d);
  }
  const ratioTick = (v) => `${v >= 1 ? Number(v.toPrecision(2)) : Number(v.toPrecision(1))}×`;

  function tickLabel(v, kind, f) {
    if (f) return f(v);
    if (kind === "log") {
      const e = Math.log10(v);
      if (Math.abs(e - Math.round(e)) < 1e-9 && (e < -2 || e > 5)) return `1e${Math.round(e)}`;
    }
    return fmt(v);
  }

  /* ------------------------------------------------------------ tooltip */

  const tip = (() => {
    let el = null;
    function node() {
      if (!el) {
        el = document.createElement("div");
        el.className = "tip";
        el.setAttribute("role", "tooltip");
        document.body.appendChild(el);
      }
      return el;
    }
    function show(html, x, y) {
      const n = node();
      n.innerHTML = html;
      n.style.display = "block";
      const w = n.offsetWidth, h = n.offsetHeight;
      const vw = document.documentElement.clientWidth, vh = window.innerHeight;
      let left = x + 14, top = y + 14;
      if (left + w > vw - 8) left = Math.max(8, x - w - 14);
      if (top + h > vh - 8) top = Math.max(8, y - h - 14);
      n.style.transform = `translate(${left}px, ${top}px)`;
    }
    function hide() { if (el) el.style.display = "none"; }
    return { show, hide };
  })();

  // Marks carry data-tip="<index>" into host._tips.
  function bindTips(host) {
    if (host._tipBound) return;
    host._tipBound = true;
    // A host keeps this listener across renders, so an event from a nested
    // chart host (row-chart sub-hosts) must not be answered from this host's
    // stale _tips: only handle marks with no nearer _tips owner below it.
    const owned = (t) => {
      let n = t.parentNode;
      while (n && n !== host) {
        if (n._tips) return false;
        n = n.parentNode;
      }
      return n === host;
    };
    host.addEventListener("pointermove", (e) => {
      const t = e.target.closest("[data-tip]");
      if (!t) return tip.hide();
      if (!owned(t)) return; // nearer host already handled it; leave its tip alone
      if (!host._tips) return tip.hide();
      const tipHtml = host._tips[+t.dataset.tip];
      if (tipHtml == null) return tip.hide();
      tip.show(tipHtml, e.clientX, e.clientY);
    });
    host.addEventListener("pointerleave", tip.hide);
    host.addEventListener("focusin", (e) => {
      const t = e.target.closest("[data-tip]");
      if (!t || !host._tips || !owned(t)) return;
      const tipHtml = host._tips[+t.dataset.tip];
      if (tipHtml == null) return;
      const r = t.getBoundingClientRect();
      tip.show(tipHtml, r.right, r.top);
    });
    host.addEventListener("focusout", tip.hide);
  }

  function tipRows(title, sub, rows) {
    const body = rows
      .filter((r) => r)
      .map(([k, v]) => `<tr><th>${esc(k)}</th><td>${v}</td></tr>`)
      .join("");
    return `<div class="tip-h">${title}</div>${sub ? `<div class="tip-s">${sub}</div>` : ""}<table>${body}</table>`;
  }

  function width(host) {
    return Math.max(300, Math.floor(host.clientWidth || host.parentElement.clientWidth || 800));
  }

  function axisSvg(sc, x0, y0, y1, label, showLabels = true) {
    let out = "";
    let lastX = -Infinity;
    for (const t of sc.ticks) {
      const x = sc.s(t.v);
      out += `<line class="${t.major ? "grid" : "grid minor"}" x1="${x}" x2="${x}" y1="${y0}" y2="${y1}"/>`;
      if (showLabels && (t.major || sc.ticks.length < 14) && x - lastX >= 34) {
        lastX = x;
        out += `<text class="tick" x="${x}" y="${y1 + 13}" text-anchor="middle">${tickLabel(t.v, sc.kind, sc.tickFmt)}</text>`;
      }
    }
    if (label) out += `<text class="axis-label" x="${x0}" y="${y1 + 28}">${esc(label)}</text>`;
    return out;
  }

  /* ------------------------------------------------------------ rowChart */

  /* spec = {
   *   groups: [{ key, label, meta, badge, rows: [{ method, cells: [cell…], tip }] }],
   *   panels: [{ title, scale: "log"|"linear", unit, better: "lower"|"higher",
   *              bar: bool, min, max, refs: [{ v, label }], tick: fn(v) → label,
   *              ratio: bool — log-ratio lollipop from 1×, stem coloured win / loss }],
   *   highlight: groupKey, onGroup: fn(key)
   * }
   * cell = { value, lo, hi, seeds: [number|null], ghost, missing: "timeout"|…,
   *          note: text right of the mark, noteCls: "good"|"crit" }
   */
  function rowChart(host, spec) {
    const W = width(host);
    const narrow = W < 620;
    const labelW = narrow ? Math.min(118, W * 0.34) : Math.min(210, W * 0.22);
    const glyphW = 18;
    const pitch = spec.pitch || 13;
    const groupGap = 9;
    const top = 30;
    const panels = spec.panels;
    const gap = 22;
    const plotX0 = labelW + glyphW;
    const panelW = (W - plotX0 - 12 - gap * (panels.length - 1)) / panels.length;
    let y = top;
    // a group is never shorter than its two-line label (name + meta)
    const layout = spec.groups.map((g) => {
      const h = Math.max(g.rows.length * pitch, g.meta ? 26 : 14);
      const y0 = y;
      y += h + groupGap;
      return { g, y0, y1: y - groupGap, inset: (h - g.rows.length * pitch) / 2 };
    });
    const H = y + 34;

    const scales = panels.map((p, i) => {
      const vals = [];
      for (const g of spec.groups) for (const r of g.rows) {
        const c = r.cells[i];
        if (!c) continue;
        vals.push(c.value, c.lo, c.hi, c.ghost, ...(c.seeds || []));
      }
      for (const rf of p.refs || []) vals.push(rf.v);
      if (p.ratio) {
        // symmetric about 1× so wins and losses get equal room
        const m = Math.max(2, ...vals.filter((v) => v > 0).map((v) => Math.max(v, 1 / v)));
        vals.push(m, 1 / m);
      }
      const x0 = plotX0 + i * (panelW + gap);
      const room = p.noteRoom || 0;
      const sc = makeScale(p.ratio ? "log" : p.scale, vals, x0 + 6 + (p.ratio ? room : 0), x0 + panelW - 6 - room, { min: p.min, max: p.max, zero: p.zero });
      sc.tickFmt = p.tick || (p.ratio ? ratioTick : null);
      return { x0, sc };
    });

    const tips = [];
    let svg = "";
    // group bands
    layout.forEach(({ g, y0, y1 }, gi) => {
      const hl = spec.highlight && g.key === spec.highlight;
      if (gi % 2 === 0 || hl) svg += `<rect class="${hl ? "band hl" : "band"}" x="0" y="${y0 - 4}" width="${W}" height="${y1 - y0 + 8}"/>`;
    });
    // panels: title + grid + axis
    panels.forEach((p, i) => {
      const { x0, sc } = scales[i];
      const dir = p.better === "lower" ? "← better" : p.better === "higher" ? "better →" : "";
      svg += `<text class="panel-title" x="${x0 + 6}" y="14">${esc(p.title)}${p.unit && panelW > 340 ? ` <tspan class="unit">${esc(p.unit)}</tspan>` : ""}</text>`;
      if (dir && panelW > 240) svg += `<text class="better" x="${x0 + panelW - 6}" y="14" text-anchor="end">${dir}</text>`;
      svg += axisSvg(sc, x0 + 6, top - 8, H - 34, p.axis ?? (p.scale === "log" || p.ratio ? "log scale" : ""));
      if (p.ratio) {
        const x = sc.s(1);
        svg += `<line class="unity" x1="${x}" x2="${x}" y1="${top - 8}" y2="${H - 34}"/>`;
      }
      for (const rf of p.refs || []) {
        const x = sc.s(rf.v);
        svg += `<line class="ref" x1="${x}" x2="${x}" y1="${top - 8}" y2="${H - 34}"/><text class="ref-label" x="${x + 3}" y="${top - 1}">${esc(rf.label)}</text>`;
      }
    });
    // rows
    layout.forEach(({ g, y0, y1, inset }) => {
      const cy = (y0 + y1) / 2;
      const lbl = narrow && g.label.length > 18 ? g.label.slice(0, 17) + "…" : g.label;
      svg += `<g class="glabel" ${spec.onGroup ? `data-group="${esc(g.key)}" tabindex="0" role="button"` : ""}>`;
      svg += `<text class="gname" x="4" y="${g.meta ? cy - 2 : cy + 4}">${esc(lbl)}</text>`;
      if (g.meta) svg += `<text class="gmeta" x="4" y="${cy + 10}">${esc(g.meta)}</text>`;
      svg += `</g>`;
      g.rows.forEach((r, ri) => {
        const ry = y0 + inset + ri * pitch + pitch / 2;
        svg += glyph(r.method, labelW + 8, ry, 3.6);
        const ti = tips.push(r.tip || "") - 1;
        svg += `<rect class="hit" x="${labelW}" y="${ry - pitch / 2}" width="${W - labelW}" height="${pitch}" data-tip="${ti}"/>`;
        r.cells.forEach((c, i) => {
          if (!c) return;
          const { x0, sc } = scales[i];
          const p = panels[i];
          if (c.value === null || c.value === undefined) {
            if (c.missing) svg += `<text class="missing" x="${x0 + 8}" y="${ry + 3.5}">${esc(c.missing)}</text>`;
            return;
          }
          if (p.ratio) {
            const x1 = sc.s(1), xv = sc.s(c.value);
            svg += `<line class="stem ${c.value >= 1 ? "win" : "loss"}" x1="${x1}" x2="${xv}" y1="${ry}" y2="${ry}" pointer-events="none"/>`;
          }
          if (p.bar) {
            const xb = sc.s(sc.kind === "log" ? sc.lo : Math.max(0, sc.lo));
            svg += `<rect class="bar" x="${Math.min(xb, sc.s(c.value))}" y="${ry - 2.5}" width="${Math.max(1.5, Math.abs(sc.s(c.value) - xb))}" height="5" rx="1.5" style="fill:var(${method(r.method).color})" pointer-events="none"/>`;
          }
          if (c.lo !== null && c.lo !== undefined && c.hi !== null && c.hi !== undefined) {
            svg += `<line class="whisker" x1="${sc.s(c.lo)}" x2="${sc.s(c.hi)}" y1="${ry}" y2="${ry}" style="stroke:var(${method(r.method).color})" pointer-events="none"/>`;
          }
          for (const s of c.seeds || []) {
            if (s === null || s === undefined) continue;
            svg += `<circle class="seed" cx="${sc.s(s).toFixed(1)}" cy="${ry}" r="1.9" style="fill:var(${method(r.method).color})" pointer-events="none"/>`;
          }
          if (c.ghost !== null && c.ghost !== undefined) {
            const gx = sc.s(c.ghost);
            svg += `<line class="ghost-link" x1="${gx}" x2="${sc.s(c.value)}" y1="${ry}" y2="${ry}" pointer-events="none"/>`;
            svg += `<circle class="ghost" cx="${gx}" cy="${ry}" r="3.4" pointer-events="none"/>`;
          }
          if ((!p.bar || c.mark) && !c.noMark) svg += glyph(r.method, sc.s(c.value), ry, 4.2, 'class="mark" pointer-events="none"');
          if (c.note !== undefined && c.note !== null) {
            if (p.ratio) {
              // label sits beyond the lollipop head, away from its stem
              const left = c.value < 1;
              svg += `<text class="note ${c.noteCls || ""}" x="${sc.s(c.value) + (left ? -7 : 7)}" y="${ry + 3.5}"${left ? ' text-anchor="end"' : ""}>${esc(c.note)}</text>`;
            } else {
              const tail = [c.value, c.hi, ...(c.seeds || [])].filter((v) => v !== null && v !== undefined);
              const nx = p.bar ? Math.max(sc.s(c.value), sc.s(Math.max(0, sc.lo))) : sc.s(Math.max(...tail));
              svg += `<text class="note ${c.noteCls || ""}" x="${nx + 7}" y="${ry + 3.5}">${esc(c.note)}</text>`;
            }
          }
          if (c.flag) {
            const fx = Math.max(c.value, c.hi ?? c.value, ...(c.seeds || []).filter((s) => s !== null && s !== undefined));
            svg += `<text class="flag" x="${sc.s(fx) + 7}" y="${ry + 3.5}">${esc(c.flag)}</text>`;
          }
        });
      });
    });

    host._tips = tips;
    host.innerHTML = `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.aria || "")}">${svg}</svg>`;
    bindTips(host);
    if (spec.onGroup) {
      host.querySelectorAll("[data-group]").forEach((n) => {
        const go = () => spec.onGroup(n.dataset.group);
        n.addEventListener("click", go);
        n.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      });
    }
  }

  /* ------------------------------------------------------------ scatter */

  /* spec = { panels: [{ title, sub, points: [{ method, x, y, label, tip, timeout }] }],
   *          x: { scale, label, better }, y: { scale, label, better, tick, refs },
   *          front: bool, height, cols: { wide, narrow } } */
  function scatter(host, spec) {
    const W = width(host);
    const n = spec.panels.length;
    const cols = Math.min(n, spec.cols ? (W < 680 ? spec.cols.narrow : spec.cols.wide) : (W < 680 ? 1 : n));
    const rows = Math.ceil(n / cols);
    const pw = (W - (cols - 1) * 24) / cols;
    const ph = spec.height || 300;
    const railH = spec.panels.some((p) => p.points.some((q) => q.timeout)) ? 34 : 0;
    const m = { l: 52, r: 16, t: 28, b: 40 };
    const xWord = spec.x.better || "← faster";
    const H = rows * (ph + railH) + (rows - 1) * 20;
    const allX = spec.panels.flatMap((p) => p.points.map((q) => q.x)).filter((v) => spec.x.scale !== "log" || v > 0);
    const tips = [];
    let svg = "";

    spec.panels.forEach((p, i) => {
      const ox = (i % cols) * (pw + 24);
      const oy = Math.floor(i / cols) * (ph + railH + 20);
      const x0 = ox + m.l, x1 = ox + pw - m.r;
      const y0 = oy + m.t, y1 = oy + ph - m.b;
      const px = p.points.map((q) => q.x).filter((v) => v !== null && v !== undefined && (spec.x.scale !== "log" || v > 0));
      const sx = makeScale(spec.x.scale, spec.sharedX === false && px.length ? px : allX, x0, x1, { zero: false });
      const ys = p.points.filter((q) => !q.timeout).map((q) => q.y);
      const syRaw = makeScale(spec.y.scale, ys, 0, 1, { zero: spec.y.zero ?? false, min: spec.y.min, max: spec.y.max });
      const sy = { ...syRaw, s: (v) => y1 - syRaw.s(v) * (y1 - y0) };

      const small = pw < 300;
      const ttl = small && p.title.length > 24 ? p.title.slice(0, 23) + "…" : p.title;
      svg += `<text class="panel-title" x="${ox + 4}" y="${oy + 14}">${esc(ttl)}${p.sub && !small ? ` <tspan class="unit">${esc(p.sub)}</tspan>` : ""}</text>`;
      if (spec.y.better && !small) svg += `<text class="better" x="${x1}" y="${oy + 14}" text-anchor="end">${spec.y.better === "higher" ? "↑ better" : "↓ better"} · ${esc(xWord)}</text>`;
      let lastY = Infinity;
      for (const t of sy.ticks) {
        const y = sy.s(t.v);
        svg += `<line class="${t.major ? "grid" : "grid minor"}" x1="${x0}" x2="${x1}" y1="${y}" y2="${y}"/>`;
        if (lastY - y >= 12) {
          lastY = y;
          svg += `<text class="tick" x="${x0 - 6}" y="${y + 3.5}" text-anchor="end">${tickLabel(t.v, sy.kind, spec.y.tick)}</text>`;
        }
      }
      for (const rf of spec.y.refs || []) {
        if (rf.v < sy.lo || rf.v > sy.hi) continue;
        const y = sy.s(rf.v);
        svg += `<line class="ref" x1="${x0}" x2="${x1}" y1="${y}" y2="${y}"/><text class="ref-label" x="${x1 - 2}" y="${y - 3}" text-anchor="end">${esc(rf.label)}</text>`;
      }
      svg += axisSvg(sx, x0, y0, y1, "");
      svg += `<text class="axis-label" x="${x1}" y="${y1 + 28 + railH}" text-anchor="end">${esc(spec.x.label)}</text>`;
      svg += `<text class="axis-label" x="${ox + 4}" y="${y0 - 2}" transform="rotate(-90 ${ox + 4} ${y0 - 2})" text-anchor="end" dy="10">${esc(spec.y.label)}</text>`;

      const live = p.points.filter((q) => !q.timeout && q.y !== null && q.y !== undefined && q.x !== null && q.x !== undefined &&
        (spec.x.scale !== "log" || q.x > 0) && (spec.y.scale !== "log" || q.y > 0));
      if (spec.front && live.length > 1) {
        const hi = spec.y.better === "higher";
        const sorted = [...live].sort((a, b) => a.x - b.x || (hi ? b.y - a.y : a.y - b.y));
        const front = [];
        let best = hi ? -Infinity : Infinity;
        for (const q of sorted) if (hi ? q.y > best : q.y < best) { front.push(q); best = q.y; }
        let d = "";
        front.forEach((q, k) => {
          const X = sx.s(q.x), Y = sy.s(q.y);
          d += k === 0 ? `M${X},${Y}` : `H${X}V${Y}`;
          q._front = true;
        });
        svg += `<path class="front" d="${d}"/>`;
      }
      // grey context points first, focus methods on top
      const order = [...live].sort((a, b) => (a.context ? 0 : 1) - (b.context ? 0 : 1));
      // greedy label placement: try four corners, drop the label if all collide
      const placed = [];
      const place = (X, Y, text) => {
        const w = text.length * 6.1 + 2, h = 12;
        const cands = [[X + 8, Y - 6, "start"], [X + 8, Y + 14, "start"], [X - 8, Y - 6, "end"], [X - 8, Y + 14, "end"]];
        for (const [tx, ty, anchor] of cands) {
          const l = anchor === "end" ? tx - w : tx;
          const box = { l, r: l + w, t: ty - h + 2, b: ty + 2 };
          if (box.l < x0 - 4 || box.r > x1 + 14) continue;
          if (placed.some((q) => box.l < q.r && box.r > q.l && box.t < q.b && box.b > q.t)) continue;
          placed.push(box);
          return `<text class="pt-label" x="${tx}" y="${ty}"${anchor === "end" ? ' text-anchor="end"' : ""}>${esc(text)}</text>`;
        }
        return "";
      };
      for (const q of order) {
        const X = sx.s(q.x), Y = sy.s(q.y);
        const ti = tips.push(q.tip || "") - 1;
        if (q.context) svg += `<circle class="ctx" cx="${X}" cy="${Y}" r="3.4"/>`;
        else svg += glyph(q.method, X, Y, 5.2);
        if (q.label && !small && (!q.context || q._front)) svg += place(X, Y, q.label);
        svg += `<circle class="hit" cx="${X}" cy="${Y}" r="10" data-tip="${ti}"/>`;
      }
      if (railH && p.points.some((q) => q.timeout)) {
        const ry = y1 + railH - 6;
        svg += `<rect class="rail" x="${x0}" y="${ry - 9}" width="${x1 - x0}" height="18" rx="3"/>`;
        svg += `<text class="rail-label" x="${x0 + 6}" y="${ry + 4}">timeout</text>`;
        p.points.filter((q) => q.timeout).forEach((q, k) => {
          const X = sx.s(q.x) - k * 14;
          const ti = tips.push(q.tip || "") - 1;
          svg += glyph(q.method, X, ry, 4.6);
          svg += `<circle class="hit" cx="${X}" cy="${ry}" r="9" data-tip="${ti}"/>`;
        });
      }
    });
    host._tips = tips;
    host.innerHTML = `<svg class="chart" width="${W}" height="${H + 10}" viewBox="0 0 ${W} ${H + 10}" role="img" aria-label="${esc(spec.aria || "")}">${svg}</svg>`;
    bindTips(host);
  }

  /* ------------------------------------------------------------ matrix */

  /* spec = { rows: [{key,label}], cols: [{key,label,focus}], cell(r,c) → { v, text, tip, best },
   *          scale: { kind, invert }, pinRow, pinCol, onRow, onCol } */
  function matrix(host, spec) {
    const vals = [];
    const grid = spec.rows.map((r) => spec.cols.map((c) => {
      const x = spec.cell(r.key, c.key);
      if (x && x.v !== null && x.v !== undefined) vals.push(x.v);
      return x;
    }));
    const kind = spec.scale.kind;
    const lo = kind === "log" ? Math.min(...vals.filter((v) => v > 0)) : Math.min(...vals);
    const hi = Math.max(...vals);
    const t = (v) => {
      if (hi === lo) return 0.5;
      const f = kind === "log" ? (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) : (v - lo) / (hi - lo);
      return Math.max(0, Math.min(1, spec.scale.invert ? 1 - f : f));
    };
    const tips = [];
    let head = `<th class="corner" scope="col"></th>`;
    for (const c of spec.cols) {
      const pinned = spec.pinCol === c.key;
      head += `<th scope="col" class="${c.focus ? "focus" : ""}${pinned ? " pinned" : ""}"><button type="button" data-col="${esc(c.key)}" aria-pressed="${pinned}">${c.focus ? glyphIcon(c.key, 11) : ""}<span>${esc(c.label)}</span></button></th>`;
    }
    let body = "";
    spec.rows.forEach((r, i) => {
      const pinned = spec.pinRow === r.key;
      body += `<tr class="${pinned ? "pinned" : ""}"><th scope="row"><button type="button" data-row="${esc(r.key)}" aria-pressed="${pinned}">${esc(r.label)}</button></th>`;
      spec.cols.forEach((c, j) => {
        const x = grid[i][j];
        if (!x || x.v === null || x.v === undefined) { body += `<td class="na">—</td>`; return; }
        const p = Math.round(t(x.v) * 92 + 4);
        const ti = tips.push(x.tip || "") - 1;
        const cls = [p > 52 ? "dk" : "", x.best ? "best" : "", spec.pinCol === c.key ? "pc" : "", x.flag ? "fl" : ""].join(" ");
        body += `<td class="${cls}" style="--p:${p}%" data-tip="${ti}">${esc(x.text)}</td>`;
      });
      body += `</tr>`;
    });
    host._tips = tips;
    const fmtL = spec.scale.fmt || ((v) => fmt(v));
    host.innerHTML = `
      <div class="ramp-key"><span>${esc(fmtL(spec.scale.invert ? hi : lo))}</span><i class="ramp${spec.scale.invert ? " inv" : ""}"></i><span>${esc(fmtL(spec.scale.invert ? lo : hi))}</span><span class="ramp-note">${esc(spec.scale.label || "")}</span><span class="best-key"><i></i>row best</span></div>
      <div class="matrix-wrap"><table class="matrix"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    bindTips(host);
    host.querySelectorAll("[data-row]").forEach((b) => b.addEventListener("click", () => spec.onRow && spec.onRow(b.dataset.row)));
    host.querySelectorAll("[data-col]").forEach((b) => b.addEventListener("click", () => spec.onCol && spec.onCol(b.dataset.col)));
  }

  /* ------------------------------------------------------------ table */

  /* spec = { columns: [{ key, label, title, kind, get(row), html(row), spark: { scale }, cls }],
   *          rows, sort: { key, dir }, rowKey, rowClass(row) } */
  function table(host, spec) {
    const st = (host._sort = host._sort && spec.columns.some((c) => c.key === host._sort.key) ? host._sort : spec.sort || { key: spec.columns[0].key, dir: 1 });
    const col = spec.columns.find((c) => c.key === st.key) || spec.columns[0];
    const getv = (c, r) => (c.get ? c.get(r) : r[c.key]);
    const rows = [...spec.rows];
    if (!col.nosort) {
      rows.sort((a, b) => {
        const va = getv(col, a), vb = getv(col, b);
        const na = va === null || va === undefined, nb = vb === null || vb === undefined;
        if (na && nb) return 0;
        if (na) return 1;
        if (nb) return -1;
        if (typeof va === "string" || typeof vb === "string") return String(va).localeCompare(String(vb)) * st.dir;
        return (va - vb) * st.dir;
      });
    }
    // per-column spark extents
    const ext = {};
    for (const c of spec.columns) {
      if (!c.spark) continue;
      const vs = spec.rows.map((r) => getv(c, r)).filter((v) => v !== null && v !== undefined && (c.spark.scale !== "log" || v > 0));
      ext[c.key] = { lo: Math.min(...vs), hi: Math.max(...vs) };
    }
    const sparkW = (c, v) => {
      const e = ext[c.key];
      if (v === null || v === undefined || !e || !Number.isFinite(e.hi)) return 0;
      if (c.spark.scale === "log") {
        if (v <= 0) return 0;
        const l0 = Math.log10(e.lo) - 0.3, l1 = Math.log10(e.hi);
        return l1 === l0 ? 100 : ((Math.log10(v) - l0) / (l1 - l0)) * 100;
      }
      const lo = Math.min(0, e.lo);
      return e.hi === lo ? 100 : ((v - lo) / (e.hi - lo)) * 100;
    };
    const head = spec.columns
      .map((c) => {
        const active = c.key === st.key;
        const aria = active ? (st.dir > 0 ? "ascending" : "descending") : "none";
        const arrow = active ? (st.dir > 0 ? "▲" : "▼") : "";
        return `<th scope="col" aria-sort="${aria}" class="${c.kind === "text" || c.kind === "html" ? "tl" : ""} ${c.cls || ""} ${active ? "active" : ""}">${c.nosort ? esc(c.label) : `<button type="button" data-sort="${esc(c.key)}" ${c.title ? `title="${esc(c.title)}"` : ""}>${esc(c.label)}<span class="arr" aria-hidden="true">${arrow}</span></button>`}</th>`;
      })
      .join("");
    const body = rows
      .map((r) => {
        const cells = spec.columns
          .map((c) => {
            if (c.html) return `<td class="tl ${c.cls || ""}">${c.html(r)}</td>`;
            const v = getv(c, r);
            const txt = c.kind === "text" ? esc(v ?? "—") : esc(fmt(v, c.kind));
            if (c.spark) {
              const w = sparkW(c, v);
              return `<td class="spark ${c.cls || ""}"><i style="width:${w.toFixed(1)}%;${c.spark.color ? `background:var(${c.spark.color(r)})` : ""}"></i><span>${txt}</span></td>`;
            }
            return `<td class="${c.kind === "text" ? "tl" : ""} ${c.cls || ""}">${txt}</td>`;
          })
          .join("");
        return `<tr class="${spec.rowClass ? spec.rowClass(r) : ""}">${cells}</tr>`;
      })
      .join("");
    host.innerHTML = `<div class="table-wrap"><table class="data">${spec.caption ? `<caption>${esc(spec.caption)}</caption>` : ""}<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    host.querySelectorAll("[data-sort]").forEach((b) =>
      b.addEventListener("click", () => {
        const k = b.dataset.sort;
        const c = spec.columns.find((x) => x.key === k);
        host._sort = st.key === k ? { key: k, dir: -st.dir } : { key: k, dir: c.desc ? -1 : 1 };
        table(host, spec);
        const nb = host.querySelector(`[data-sort="${CSS.escape(k)}"]`);
        if (nb) nb.focus();
      })
    );
  }

  window.EvalCharts = { METHODS, method, glyph, glyphIcon, legend, esc, fmt, rowChart, scatter, matrix, table, tipRows, hideTip: tip.hide, rhatX, rhatTick, ratioTick };
})();
