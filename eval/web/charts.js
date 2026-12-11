(() => {
  const NS = "http://www.w3.org/2000/svg";

  const C = {
    ink: "#111827",
    muted: "#525E70",
    hairline: "#D1D7E0",
    hairStrong: "#B0B9C6",
    well: "#E6E9EF",
    surface: "#FFFFFF",
    vnext: "#0052CC",
    vnext004: "#003A99",
    v02: "#D94E1F",
    pass: "#0D7A5F",
    oracle: "#6B4C9A",
    nuts: "#64748B",
    warn: "#B45309",
    fail: "#B91C1C",
  };

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function clearAndSvg(container, width, height) {
    container.innerHTML = "";
    const svg = el("svg", {
      viewBox: `0 0 ${width} ${height}`,
      width,
      height,
      xmlns: NS,
    });
    container.appendChild(svg);
    return svg;
  }

  function fmt(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US");
    if (Math.abs(v) >= 10) return v.toFixed(1);
    if (Math.abs(v) >= 1) return v.toFixed(2);
    return v.toFixed(digits);
  }

  function renderGaugeStrip(container, release, baseline) {
    container.innerHTML = "";
    const a = release.atlas;
    const w = a.wins_eps004 || a.wins_eps010;
    const ba = baseline ? baseline.atlas : null;
    const bw = ba ? (ba.wins_eps004 || ba.wins_eps010) : null;

    const gauges = [
      { label: "Atlas vs v0.2", val: w.vs_v02, max: a.n_targets, bVal: bw ? bw.vs_v02 : null },
      { label: "Atlas vs Gen", val: w.vs_general, max: a.n_targets, bVal: bw ? bw.vs_general : null },
      { label: "Atlas vs All", val: w.vs_all, max: a.n_targets, bVal: bw ? bw.vs_all : null },
      { label: "High-D", val: release.highd.vnext_converged, max: release.highd.n_targets, bVal: baseline ? baseline.highd.vnext_converged : null },
      { label: "Friends", val: release.friends.vnext_wins_min_ess, max: release.friends.n_classical, bVal: baseline ? baseline.friends.vnext_wins_min_ess : null },
    ];
    if (release.paper_evals && release.paper_evals.targets) {
      const peOk = release.paper_evals.targets.filter((t) => (t.methods?.Cascade_vNext?.ok_count ?? 0) > 0).length;
      const bPeOk = baseline?.paper_evals?.targets
        ? baseline.paper_evals.targets.filter((t) => (t.methods?.Cascade_vNext?.ok_count ?? 0) > 0).length
        : null;
      gauges.push({ label: "Paper/OOD", val: peOk, max: release.paper_evals.n_targets, bVal: bPeOk });
    }

    const svg = el("svg", { viewBox: `0 0 ${gauges.length * 126} 34`, width: gauges.length * 126, height: 34 });
    gauges.forEach((g, i) => {
      const x = i * 126;
      const pct = g.max > 0 ? g.val / g.max : 0;
      const delta = g.bVal !== null && g.bVal !== undefined ? g.val - g.bVal : null;
      const grp = el("g", { transform: `translate(${x}, 0)` });
      grp.appendChild(el("rect", { x: 1, y: 1, width: 120, height: 32, fill: C.well, stroke: C.hairline }));
      grp.appendChild(el("text", { x: 8, y: 13, fill: C.muted, "font-size": 10, "font-family": "Space Grotesk, sans-serif", "font-weight": 600 }, g.label));
      const valStr = `${g.val}/${g.max}` + (delta !== null && delta !== 0 ? ` (${delta > 0 ? "+" : ""}${delta})` : "");
      grp.appendChild(el("text", {
        x: 112, y: 13, "text-anchor": "end",
        fill: pct >= 0.85 ? C.pass : C.ink,
        "font-size": 11, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
      }, valStr));
      grp.appendChild(el("rect", { x: 8, y: 21, width: 104, height: 5, fill: C.surface, stroke: C.hairline }));
      grp.appendChild(el("rect", { x: 8, y: 21, width: Math.max(2, 104 * pct), height: 5, fill: pct >= 0.85 ? C.pass : C.vnext }));
      svg.appendChild(grp);
    });
    container.appendChild(svg);
  }

  function renderAtlasDumbbell(container, release, baseline, opts) {
    const { statKey = "median_tv", sortBy = "target", showDelta = true } = opts;
    const baseMap = new Map();
    if (baseline && baseline.atlas) {
      baseline.atlas.targets.forEach((t) => baseMap.set(t.target, t));
    }

    const rows = release.atlas.targets.map((t) => {
      const v004 = t.vnext_eps004 ? t.vnext_eps004[statKey] : null;
      const v010 = t.vnext_eps010 ? t.vnext_eps010[statKey] : null;
      const v02 = t.cascade_v02 ? t.cascade_v02[statKey] : null;
      const gen = t.methods && t.best_general ? (t.methods[t.best_general.method]?.[statKey] ?? t.best_general.median_tv) : null;
      const crown = t.crown_os ? t.crown_os[statKey] : null;
      const primaryVnext = v004 !== null ? v004 : v010;
      const margin = (gen !== null && primaryVnext !== null) ? (gen - primaryVnext) : -999;
      const bRow = baseMap.get(t.target);
      const bVnext = bRow ? ((bRow.vnext_eps004?.[statKey]) ?? (bRow.vnext_eps010?.[statKey]) ?? null) : null;
      return { target: t.target, v004, v010, v02, gen, genMethod: t.best_general?.method, crown, primaryVnext, margin, bVnext };
    });

    if (sortBy === "margin") rows.sort((a, b) => b.margin - a.margin);
    else if (sortBy === "vnext") rows.sort((a, b) => (a.primaryVnext ?? 9) - (b.primaryVnext ?? 9));

    const maxTv = Math.min(0.65, Math.max(0.35, ...rows.flatMap((r) => [r.v004, r.v010, r.v02, r.gen, r.crown, r.bVnext].filter((x) => x !== null && x < 0.8))));
    const rowH = 26;
    const pad = { top: 24, right: 90, bottom: 28, left: 130 };
    const W = 1040;
    const H = pad.top + rows.length * rowH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const xOf = (v) => pad.left + Math.min(1, Math.max(0, v / maxTv)) * plotW;

    const svg = clearAndSvg(container, W, H);

    // Gridlines
    const ticks = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5].filter((t) => t <= maxTv + 0.001);
    ticks.forEach((tk) => {
      const x = xOf(tk);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: H - pad.bottom, stroke: tk === 0.04 ? C.vnext004 : C.hairline, "stroke-dasharray": tk === 0 ? null : "2,3" }));
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", fill: C.muted, "font-size": 10, "font-family": "IBM Plex Mono, monospace" }, tk.toFixed(2)));
    });
    // eps=0.04 reference line
    if (0.04 <= maxTv) {
      const x04 = xOf(0.04);
      svg.appendChild(el("line", { x1: x04, y1: pad.top - 4, x2: x04, y2: H - pad.bottom, stroke: C.vnext004, "stroke-width": 1, "stroke-dasharray": "4,3", opacity: 0.6 }));
      svg.appendChild(el("text", { x: x04, y: pad.top - 8, "text-anchor": "middle", fill: C.vnext004, "font-size": 9, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, "ε=0.04"));
    }

    rows.forEach((r, idx) => {
      const y = pad.top + idx * rowH + rowH / 2;
      if (idx % 2 === 1) {
        svg.appendChild(el("rect", { x: pad.left, y: y - rowH / 2, width: plotW, height: rowH, fill: "#F8FAFC" }));
      }
      svg.appendChild(el("text", { x: pad.left - 10, y: y + 4, "text-anchor": "end", fill: C.ink, "font-size": 11, "font-family": "IBM Plex Mono, monospace", "font-weight": 500 }, r.target));

      const pts = [r.v004, r.v010, r.v02, r.gen, r.crown].filter((x) => x !== null);
      if (pts.length >= 2) {
        svg.appendChild(el("line", { x1: xOf(Math.min(...pts)), y1: y, x2: xOf(Math.max(...pts)), y2: y, stroke: C.hairStrong, "stroke-width": 1.5 }));
      }

      if (showDelta && r.bVnext !== null && r.primaryVnext !== null) {
        const xb = xOf(r.bVnext);
        const xn = xOf(r.primaryVnext);
        svg.appendChild(el("line", { x1: xb, y1: y - 5, x2: xn, y2: y - 5, stroke: r.primaryVnext <= r.bVnext ? C.pass : C.fail, "stroke-width": 2 }));
        svg.appendChild(el("circle", {
          cx: xb, cy: y - 5, r: 3.5, fill: C.surface, stroke: C.muted, "stroke-width": 1.5,
          "data-tip": `${r.target} · baseline vNext\nTV: ${fmt(r.bVnext)}`,
        }));
      }

      if (r.crown !== null) {
        const xc = xOf(r.crown);
        svg.appendChild(el("rect", {
          x: xc - 3.5, y: y - 3.5, width: 7, height: 7, fill: C.oracle,
          "data-tip": `${r.target} · crown_os\nTV: ${fmt(r.crown)}`,
        }));
      }
      if (r.gen !== null) {
        const xg = xOf(r.gen);
        svg.appendChild(el("polygon", {
          points: `${xg},${y - 5} ${xg + 4.5},${y + 3.5} ${xg - 4.5},${y + 3.5}`,
          fill: C.pass,
          "data-tip": `${r.target} · best_general (${r.genMethod})\nTV: ${fmt(r.gen)}`,
        }));
      }
      if (r.v02 !== null) {
        svg.appendChild(el("circle", {
          cx: xOf(r.v02), cy: y, r: 4, fill: C.v02,
          "data-tip": `${r.target} · cascade_v02\nTV: ${fmt(r.v02)}`,
        }));
      }
      if (r.v010 !== null) {
        svg.appendChild(el("circle", {
          cx: xOf(r.v010), cy: y, r: 4.5, fill: C.vnext,
          "data-tip": `${r.target} · vNext (ε=0.10)\nTV: ${fmt(r.v010)}`,
        }));
      }
      if (r.v004 !== null) {
        const xv = xOf(r.v004);
        svg.appendChild(el("polygon", {
          points: `${xv},${y - 6} ${xv + 6},${y} ${xv},${y + 6} ${xv - 6},${y}`,
          fill: C.vnext004, stroke: C.surface, "stroke-width": 1,
          "data-tip": `${r.target} · vNext (ε=0.04)\nTV: ${fmt(r.v004)}`,
        }));
      }

      // Right numeric readout
      const readout = r.primaryVnext !== null ? fmt(r.primaryVnext) : "—";
      const deltaVal = (showDelta && r.bVnext !== null && r.primaryVnext !== null) ? (r.primaryVnext - r.bVnext) : null;
      const txt = deltaVal !== null ? `${readout} (${deltaVal <= 0 ? "" : "+"}${deltaVal.toFixed(3)})` : readout;
      svg.appendChild(el("text", {
        x: W - pad.right + 8, y: y + 4,
        fill: deltaVal !== null && deltaVal < -0.005 ? C.pass : C.ink,
        "font-size": 10, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
      }, txt));
    });
  }

  function heatColor(ratio) {
    if (ratio === null || ratio === undefined) return "#E5E7EB";
    if (ratio <= 1.02) return "#0D7A5F";
    if (ratio <= 1.3) return "#A7F3D0";
    if (ratio <= 1.8) return "#DBEAFE";
    if (ratio <= 2.5) return "#FEF3C7";
    if (ratio <= 4.0) return "#FDBA74";
    return "#FCA5A5";
  }

  function renderAtlasHeatmap(container, release) {
    const methods = release.atlas.methods;
    const targets = release.atlas.targets;
    const cellW = 46;
    const cellH = 22;
    const pad = { top: 88, right: 16, bottom: 16, left: 122 };
    const W = pad.left + methods.length * cellW + pad.right;
    const H = pad.top + targets.length * cellH + pad.bottom;

    const svg = clearAndSvg(container, W, H);

    methods.forEach((m, j) => {
      const x = pad.left + j * cellW + cellW / 2;
      const g = el("g", { transform: `translate(${x}, ${pad.top - 8}) rotate(-45)` });
      const isVnext = m.startsWith("vnext");
      g.appendChild(el("text", {
        x: 0, y: 0, "text-anchor": "start",
        fill: isVnext ? C.vnext004 : C.ink,
        "font-size": 10, "font-family": "IBM Plex Mono, monospace",
        "font-weight": isVnext ? 700 : 500,
      }, m));
      svg.appendChild(g);
    });

    targets.forEach((t, i) => {
      const y = pad.top + i * cellH;
      svg.appendChild(el("text", {
        x: pad.left - 8, y: y + 15, "text-anchor": "end",
        fill: C.ink, "font-size": 10, "font-family": "IBM Plex Mono, monospace", "font-weight": 500,
      }, t.target));

      const vals = methods.map((m) => {
        if (m === "vnext_eps004") return t.vnext_eps004;
        return t.methods[m] || null;
      });
      const validTvs = vals.map((v) => v?.median_tv).filter((x) => x !== null && x !== undefined);
      const minTv = validTvs.length ? Math.min(...validTvs) : 1;
      const sortedTvs = [...validTvs].sort((a, b) => a - b);

      vals.forEach((st, j) => {
        const x = pad.left + j * cellW;
        const tv = st?.median_tv ?? null;
        const ratio = tv !== null && minTv > 0 ? tv / minTv : null;
        const rank = tv !== null ? sortedTvs.indexOf(tv) + 1 : null;
        const bg = heatColor(ratio);
        const textFill = ratio !== null && ratio <= 1.02 ? "#FFFFFF" : C.ink;

        const tip = tv !== null
          ? `${t.target} · ${methods[j]}\nMedian TV: ${fmt(tv)} (rank ${rank}/${sortedTvs.length})\nMean TV: ${fmt(st.mean_tv)} | Fail: ${st.fail_count}/${st.n}\nMedian time: ${st.median_time_s ?? "—"}s`
          : `${t.target} · ${methods[j]}\nno data`;

        svg.appendChild(el("rect", {
          x: x + 1, y: y + 1, width: cellW - 2, height: cellH - 2,
          fill: bg, stroke: methods[j].startsWith("vnext") ? C.vnext004 : "none", "stroke-width": 1,
          "data-tip": tip,
        }));
        svg.appendChild(el("text", {
          x: x + cellW / 2, y: y + 14.5, "text-anchor": "middle",
          fill: textFill, "font-size": 9, "font-family": "IBM Plex Mono, monospace",
          "font-weight": rank === 1 ? 700 : 400,
          "pointer-events": "none",
        }, tv !== null ? tv.toFixed(3).replace(/^0/, "") : "—"));
      });
    });
  }

  function renderHighDBarChart(container, release, baseline, metricKey, sortMode, showDelta) {
    const baseMap = new Map();
    if (baseline && baseline.highd) {
      baseline.highd.targets.forEach((t) => baseMap.set(t.target, t));
    }

    const rows = release.highd.targets.map((t) => ({ ...t, base: baseMap.get(t.target) }));
    if (sortMode === "ess") {
      rows.sort((a, b) => (b.vnext?.median_bias_ess_per_s ?? -1) - (a.vnext?.median_bias_ess_per_s ?? -1));
    } else if (sortMode === "time") {
      rows.sort((a, b) => (a.vnext?.median_time_to_eps_exec_s ?? 1e9) - (b.vnext?.median_time_to_eps_exec_s ?? 1e9));
    }

    const vals = rows.flatMap((r) => [
      r.vnext?.[metricKey],
      r.v02?.[metricKey],
      r.base?.vnext?.[metricKey],
    ]).filter((v) => v !== null && v !== undefined && v > 0);

    const minV = vals.length ? Math.min(...vals) : 0.01;
    const maxV = vals.length ? Math.max(...vals) : 10000;
    const logMin = Math.floor(Math.log10(Math.max(1e-3, minV)));
    const logMax = Math.ceil(Math.log10(Math.max(10, maxV)));

    const rowH = 38;
    const pad = { top: 20, right: 70, bottom: 26, left: 165 };
    const W = 540;
    const H = pad.top + rows.length * rowH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const xOf = (v) => {
      const lv = Math.log10(Math.max(10 ** logMin, v));
      return pad.left + ((lv - logMin) / Math.max(1, logMax - logMin)) * plotW;
    };

    const svg = clearAndSvg(container, W, H);
    for (let e = logMin; e <= logMax; e++) {
      const x = xOf(10 ** e);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: H - pad.bottom, stroke: C.hairline, "stroke-dasharray": "2,3" }));
      const lbl = e >= 0 ? (10 ** e).toLocaleString("en-US") : (10 ** e).toString();
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", fill: C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, lbl));
    }

    rows.forEach((r, idx) => {
      const y = pad.top + idx * rowH;
      svg.appendChild(el("text", { x: pad.left - 8, y: y + 21, "text-anchor": "end", fill: C.ink, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 500 }, r.target));

      const vn = r.vnext?.[metricKey] ?? null;
      const v02 = r.v02?.[metricKey] ?? null;
      const bvn = r.base?.vnext?.[metricKey] ?? null;

      if (vn !== null && vn > 0) {
        const w = Math.max(3, xOf(vn) - pad.left);
        svg.appendChild(el("rect", {
          x: pad.left, y: y + 6, width: w, height: 11, fill: C.vnext,
          "data-tip": `${r.target} · Cascade_vNext\n${metricKey}: ${fmt(vn, 3)}\nroute: ${r.vnext.route}`,
        }));
        svg.appendChild(el("text", { x: pad.left + w + 5, y: y + 15, fill: C.vnext004, "font-size": 9.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, fmt(vn, 2)));
      } else {
        svg.appendChild(el("text", { x: pad.left + 6, y: y + 15, fill: C.fail, "font-size": 9, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, "CENSORED"));
      }

      if (showDelta && bvn !== null && bvn > 0) {
        const xb = xOf(bvn);
        svg.appendChild(el("line", { x1: xb, y1: y + 4, x2: xb, y2: y + 19, stroke: C.ink, "stroke-width": 2 }));
      }

      if (v02 !== null && v02 > 0) {
        const w2 = Math.max(3, xOf(v02) - pad.left);
        svg.appendChild(el("rect", {
          x: pad.left, y: y + 20, width: w2, height: 11, fill: C.v02, opacity: 0.85,
          "data-tip": `${r.target} · Cascade_v02_Rust\n${metricKey}: ${fmt(v02, 3)}`,
        }));
        svg.appendChild(el("text", { x: pad.left + w2 + 5, y: y + 29, fill: C.v02, "font-size": 9.5, "font-family": "IBM Plex Mono, monospace" }, fmt(v02, 2)));
      } else {
        svg.appendChild(el("text", { x: pad.left + 6, y: y + 29, fill: C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, "CENSORED"));
      }
    });
  }

  function renderHighDMatrix(container, release) {
    const rows = release.highd.targets;
    const rowH = 30;
    const W = 1040;
    const H = 30 + rows.length * rowH + 8;
    const svg = clearAndSvg(container, W, H);

    const cols = [
      { label: "Target", x: 10 },
      { label: "Route", x: 195 },
      { label: "vNext ε", x: 300 },
      { label: "v0.2 ε", x: 375 },
      { label: "Status", x: 450 },
      { label: "Divs (vN / v02)", x: 550 },
      { label: "Certificates", x: 675 },
    ];
    cols.forEach((c) => {
      svg.appendChild(el("text", { x: c.x, y: 18, fill: C.muted, "font-size": 10.5, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, c.label));
    });
    svg.appendChild(el("line", { x1: 0, y1: 25, x2: W, y2: 25, stroke: C.hairStrong }));

    rows.forEach((r, i) => {
      const y = 30 + i * rowH;
      if (i % 2 === 1) svg.appendChild(el("rect", { x: 0, y, width: W, height: rowH, fill: "#F8FAFC" }));
      const vn = r.vnext || {};
      const v02 = r.v02 || {};
      const conv = (vn.converged_rate ?? 0) > 0.5;

      svg.appendChild(el("text", { x: 10, y: y + 19, fill: C.ink, "font-size": 11, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, r.target));
      svg.appendChild(el("rect", { x: 195, y: y + 6, width: 92, height: 18, fill: C.well, stroke: C.hairline }));
      svg.appendChild(el("text", { x: 241, y: y + 18, "text-anchor": "middle", fill: C.vnext004, "font-size": 10, "font-family": "IBM Plex Mono, monospace" }, vn.route || "—"));
      svg.appendChild(el("text", { x: 300, y: y + 19, fill: C.ink, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace" }, fmt(vn.median_worst_eps, 3)));
      svg.appendChild(el("text", { x: 375, y: y + 19, fill: C.muted, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace" }, fmt(v02.median_worst_eps, 3)));

      svg.appendChild(el("circle", { cx: 458, cy: y + 15, r: 4.5, fill: conv ? C.pass : C.fail }));
      svg.appendChild(el("text", { x: 468, y: y + 19, fill: conv ? C.pass : C.fail, "font-size": 10, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, conv ? "CONVERGED" : "UNCONV"));

      svg.appendChild(el("text", { x: 550, y: y + 19, fill: C.ink, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace" }, `${vn.total_divergences ?? 0} / ${v02.total_divergences ?? 0}`));

      const certs = (vn.certificates || []).map((c) => c.split(":")[0]).filter((v, idx, a) => a.indexOf(v) === idx);
      certs.forEach((cert, ci) => {
        svg.appendChild(el("rect", { x: 675 + ci * 36, y: y + 6, width: 30, height: 18, fill: "#ECFDF5", stroke: C.pass }));
        svg.appendChild(el("text", { x: 690 + ci * 36, y: y + 18, "text-anchor": "middle", fill: C.pass, "font-size": 10, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, cert));
      });
      if (certs.length === 0) {
        svg.appendChild(el("text", { x: 675, y: y + 19, fill: C.muted, "font-size": 10, "font-family": "IBM Plex Mono, monospace" }, "—"));
      }
    });
  }

  function renderFriendsClassical(container, release, metricKey) {
    const models = release.friends.classical_models;
    const byKey = new Map();
    release.friends.classical.forEach((r) => byKey.set(`${r.model}::${r.method}`, r));

    const vals = release.friends.classical.map((r) => r[metricKey]).filter((v) => v !== null && v > 0);
    const logMin = Math.floor(Math.log10(Math.max(1, Math.min(...vals, 1))));
    const logMax = Math.ceil(Math.log10(Math.max(100, ...vals)));

    const rowH = 46;
    const pad = { top: 20, right: 64, bottom: 26, left: 170 };
    const W = 540;
    const H = pad.top + models.length * rowH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const xOf = (v) => pad.left + ((Math.log10(Math.max(10 ** logMin, v)) - logMin) / Math.max(1, logMax - logMin)) * plotW;

    const svg = clearAndSvg(container, W, H);
    for (let e = logMin; e <= logMax; e++) {
      const x = xOf(10 ** e);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: H - pad.bottom, stroke: C.hairline, "stroke-dasharray": "2,3" }));
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", fill: C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, (10 ** e).toLocaleString("en-US")));
    }

    const methods = [
      { id: "Cascade_vNext", color: C.vnext, dy: 5 },
      { id: "Cascade_v02", color: C.v02, dy: 17 },
      { id: "Plain_NUTS", color: C.nuts, dy: 29 },
    ];

    models.forEach((m, idx) => {
      const y = pad.top + idx * rowH;
      svg.appendChild(el("text", { x: pad.left - 8, y: y + 23, "text-anchor": "end", fill: C.ink, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 500 }, m));
      methods.forEach((mt) => {
        const r = byKey.get(`${m}::${mt.id}`);
        const val = r?.[metricKey] ?? 0;
        if (val > 0) {
          const w = Math.max(3, xOf(val) - pad.left);
          svg.appendChild(el("rect", {
            x: pad.left, y: y + mt.dy, width: w, height: 9, fill: mt.color,
            "data-tip": `${m} · ${mt.id}\nMinESS: ${fmt(r.min_ess, 1)} | ESS/s: ${fmt(r.ess_per_s, 1)}\nRhat: ${fmt(r.max_rhat, 3)} | Divs: ${r.divergences}`,
          }));
          svg.appendChild(el("text", { x: pad.left + w + 5, y: y + mt.dy + 8, fill: mt.color, "font-size": 9, "font-family": "IBM Plex Mono, monospace", "font-weight": 600 }, fmt(val, 1)));
        } else {
          svg.appendChild(el("text", { x: pad.left + 6, y: y + mt.dy + 8, fill: C.fail, "font-size": 8.5, "font-family": "IBM Plex Mono, monospace" }, "0 (FAIL)"));
        }
      });
    });
  }

  function renderFriendsDiag(container, release) {
    const models = release.friends.classical_models;
    const byKey = new Map();
    release.friends.classical.forEach((r) => byKey.set(`${r.model}::${r.method}`, r));

    const rowH = 46;
    const pad = { top: 20, right: 20, bottom: 26, left: 170 };
    const W = 540;
    const H = pad.top + models.length * rowH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const xOf = (rh) => pad.left + Math.min(1, Math.max(0, (rh - 1.0) / 0.25)) * plotW;

    const svg = clearAndSvg(container, W, H);
    [1.0, 1.01, 1.05, 1.1, 1.2].forEach((tk) => {
      const x = xOf(tk);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: H - pad.bottom, stroke: tk === 1.01 ? C.pass : C.hairline, "stroke-dasharray": tk === 1.01 ? "4,2" : "2,3" }));
      svg.appendChild(el("text", { x, y: H - 8, "text-anchor": "middle", fill: tk === 1.01 ? C.pass : C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, tk.toFixed(2)));
    });

    const methods = [
      { id: "Cascade_vNext", color: C.vnext, dy: 10 },
      { id: "Cascade_v02", color: C.v02, dy: 22 },
      { id: "Plain_NUTS", color: C.nuts, dy: 34 },
    ];

    models.forEach((m, idx) => {
      const y = pad.top + idx * rowH;
      svg.appendChild(el("text", { x: pad.left - 8, y: y + 23, "text-anchor": "end", fill: C.ink, "font-size": 10.5, "font-family": "IBM Plex Mono, monospace" }, m));
      methods.forEach((mt) => {
        const r = byKey.get(`${m}::${mt.id}`);
        if (!r) return;
        const rh = r.max_rhat;
        const x = rh !== null ? xOf(rh) : pad.left + plotW;
        svg.appendChild(el("circle", {
          cx: x, cy: y + mt.dy, r: 4.5,
          fill: rh === null ? C.fail : mt.color,
          "data-tip": `${m} · ${mt.id}\nMax Rhat: ${rh ?? "NaN"} | Divergences: ${r.divergences}`,
        }));
        svg.appendChild(el("text", {
          x: Math.min(W - 56, x + 7), y: y + mt.dy + 3,
          fill: C.muted, "font-size": 8.5, "font-family": "IBM Plex Mono, monospace",
        }, `r=${rh !== null ? rh.toFixed(3) : "NaN"} d=${r.divergences}`));
      });
    });
  }

  function renderFriendsBNN(container, release) {
    const rows = release.friends.nn_bnn || [];
    if (!rows.length) {
      const svg = clearAndSvg(container, 900, 80);
      svg.appendChild(el("text", { x: 450, y: 44, "text-anchor": "middle", fill: C.muted, "font-size": 12, "font-family": "IBM Plex Mono, monospace" }, "No real NN/BNN runs recorded in this release (see bcddd967)."));
      return;
    }

    const datasets = ["digits_bnn_64_8_10", "breast_cancer_bnn"];
    const W = 1040;
    const H = 260;
    const svg = clearAndSvg(container, W, H);
    const methodColors = {
      Deep_Ens_5: C.pass,
      LBFGS_MAP: C.vnext,
      Laplace_Diag: C.oracle,
      Cascade_vNext: C.v02,
      Plain_NUTS: C.nuts,
    };

    datasets.forEach((ds, di) => {
      const sub = rows.filter((r) => r.dataset === ds);
      const ox = di * 520;
      const pad = { top: 32, right: 32, bottom: 38, left: 58 };
      const pW = 500 - pad.left - pad.right;
      const pH = H - pad.top - pad.bottom;

      svg.appendChild(el("text", { x: ox + pad.left, y: 18, fill: C.ink, "font-size": 12, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, `${ds} (d=${sub[0]?.dim ?? "?"})`));

      const xOf = (t) => pad.left + ox + ((Math.log10(Math.max(0.02, t)) - Math.log10(0.02)) / (Math.log10(80) - Math.log10(0.02))) * pW;
      const yOf = (acc) => pad.top + (1 - Math.max(0, Math.min(100, acc)) / 100) * pH;

      [0.05, 0.2, 1, 10, 60].forEach((tk) => {
        const x = xOf(tk);
        svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + pH, stroke: tk === 60 ? C.fail : C.hairline, "stroke-dasharray": "2,3" }));
        svg.appendChild(el("text", { x, y: H - 14, "text-anchor": "middle", fill: tk === 60 ? C.fail : C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, `${tk}s`));
      });
      [0, 25, 50, 75, 100].forEach((ak) => {
        const y = yOf(ak);
        svg.appendChild(el("line", { x1: ox + pad.left, y1: y, x2: ox + pad.left + pW, y2: y, stroke: C.hairline, "stroke-dasharray": "2,3" }));
        svg.appendChild(el("text", { x: ox + pad.left - 8, y: y + 3, "text-anchor": "end", fill: C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, `${ak}%`));
      });

      sub.forEach((r) => {
        const x = xOf(r.time_s || 60);
        const y = yOf(r.acc_pct || 0);
        const rad = r.timeout ? 5 : Math.max(5, Math.min(14, 2.2 / ((r.ece ?? 0.5) + 0.12)));
        const col = methodColors[r.method] || C.ink;
        svg.appendChild(el("circle", {
          cx: x, cy: y, r: rad, fill: col, opacity: r.timeout ? 0.5 : 0.85, stroke: C.surface, "stroke-width": 1.5,
          "data-tip": `${ds} · ${r.method}\nAcc: ${r.acc_pct}% | Time: ${r.time_s}s\nECE: ${r.ece} | ELPD: ${r.elpd ?? "-inf"}${r.timeout ? "\nTIMEOUT (60s)" : ""}`,
        }));
        svg.appendChild(el("text", {
          x: r.timeout ? x - 8 : x + rad + 4, y: y + 3,
          "text-anchor": r.timeout ? "end" : "start",
          fill: col, "font-size": 9, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
        }, `${r.method}${r.timeout ? " (TO)" : ""}`));
      });
    });
  }

  const PAPER_METHODS = [
    { id: "Cascade_vNext", short: "vN", color: C.vnext },
    { id: "Plain_NUTS", short: "NUTS", color: C.nuts },
    { id: "Nutpie", short: "Np", color: C.pass },
    { id: "MultiPathfinder", short: "PF", color: C.oracle },
    { id: "TailFlow_SBI", short: "SBI", color: C.v02 },
  ];

  function drawLockIcon(svg, x, y) {
    const g = el("g", { transform: `translate(${x}, ${y})`, "data-tip": "locked_ood (held-out OOD target)" });
    g.appendChild(el("path", {
      d: "M2.5 4.5 V3 a2 2 0 0 1 4 0 v1.5",
      fill: "none", stroke: C.oracle, "stroke-width": 1.3,
    }));
    g.appendChild(el("rect", {
      x: 1, y: 4.5, width: 7, height: 5.5, rx: 1,
      fill: "#F3E8FF", stroke: C.oracle, "stroke-width": 1.2,
    }));
    svg.appendChild(g);
  }

  function renderPaperEmpty(container, release) {
    const svg = clearAndSvg(container, 900, 72);
    svg.appendChild(el("text", {
      x: 450, y: 40, "text-anchor": "middle", fill: C.muted,
      "font-size": 11.5, "font-family": "IBM Plex Mono, monospace",
    }, `No paper_evals.json in ${release.rev} (select 3c665b32).`));
  }

  function renderPaperMetricChart(container, release, metricKey, suiteFilter) {
    const pe = release.paper_evals;
    if (!pe || !pe.targets?.length) {
      renderPaperEmpty(container, release);
      return;
    }

    const rows = suiteFilter === "all"
      ? pe.targets
      : pe.targets.filter((t) => t.suite === suiteFilter);

    if (!rows.length) {
      const svg = clearAndSvg(container, 560, 60);
      svg.appendChild(el("text", { x: 280, y: 34, "text-anchor": "middle", fill: C.muted, "font-size": 11, "font-family": "IBM Plex Mono, monospace" }, "No targets in filter."));
      return;
    }

    const vals = rows.flatMap((t) =>
      PAPER_METHODS.map((m) => t.methods?.[m.id]?.[metricKey]).filter((v) => v !== null && v !== undefined && v > 0)
    );
    const minV = vals.length ? Math.min(...vals) : 0.1;
    const maxV = vals.length ? Math.max(...vals) : 1000;
    const logMin = Math.floor(Math.log10(Math.max(1e-2, minV)));
    const logMax = Math.ceil(Math.log10(Math.max(10, maxV)));

    const pad = { top: 20, right: 56, bottom: 26, left: 235 };
    const W = 600;
    const plotW = W - pad.left - pad.right;

    let totalH = pad.top + pad.bottom;
    const rowMeta = rows.map((t) => {
      const active = PAPER_METHODS.filter((m) => t.methods && t.methods[m.id]);
      const h = Math.max(30, active.length * 10 + 10);
      const y = totalH - pad.bottom;
      totalH += h;
      return { t, active, y, h };
    });

    const svg = clearAndSvg(container, W, totalH);
    const xOf = (v) => {
      const lv = Math.log10(Math.max(10 ** logMin, v));
      return pad.left + ((lv - logMin) / Math.max(1, logMax - logMin)) * plotW;
    };

    for (let e = logMin; e <= logMax; e++) {
      const x = xOf(10 ** e);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: totalH - pad.bottom, stroke: C.hairline, "stroke-dasharray": "2,3" }));
      const lbl = e >= 0 ? (10 ** e).toLocaleString("en-US") : (10 ** e).toString();
      svg.appendChild(el("text", { x, y: totalH - 8, "text-anchor": "middle", fill: C.muted, "font-size": 9, "font-family": "IBM Plex Mono, monospace" }, lbl));
    }

    rowMeta.forEach(({ t, active, y, h }, idx) => {
      if (idx % 2 === 1) {
        svg.appendChild(el("rect", { x: 0, y, width: W, height: h, fill: "#F8FAFC" }));
      }
      if (t.locked_ood) {
        drawLockIcon(svg, 4, y + h / 2 - 5);
      }
      svg.appendChild(el("text", {
        x: pad.left - 8, y: y + h / 2 + 3, "text-anchor": "end",
        fill: C.ink, "font-size": 9.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 500,
      }, `${t.target} (${t.dim}d)`));

      active.forEach((m, mi) => {
        const st = t.methods[m.id];
        const val = st[metricKey];
        const by = y + 5 + mi * 10;
        const tip = `${t.target} (d=${t.dim}) · ${m.id}\nMinESS: ${fmt(st.min_ess, 1)} | ESS/s: ${fmt(st.ess_per_s, 1)}\nRhat: ${fmt(st.max_rhat, 3)} | Time: ${fmt(st.time_s, 2)}s | OK: ${st.ok_count}/${st.total_seeds}`;
        if (val !== null && val !== undefined && val > 0) {
          const x = xOf(val);
          const w = Math.max(2, x - pad.left);
          svg.appendChild(el("rect", {
            x: pad.left, y: by + 1, width: w, height: 6, fill: m.color, opacity: 0.78, "data-tip": tip,
          }));
          svg.appendChild(el("circle", {
            cx: x, cy: by + 4, r: 3.2, fill: m.color, stroke: C.surface, "stroke-width": 0.8, "data-tip": tip,
          }));
          svg.appendChild(el("text", {
            x: x + 6, y: by + 7, fill: m.color, "font-size": 8, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
          }, fmt(val, 1)));
        } else {
          svg.appendChild(el("text", {
            x: pad.left + 4, y: by + 7, fill: C.fail, "font-size": 7.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
            "data-tip": tip,
          }, "TO"));
        }
      });
    });
  }

  function renderPaperRhatStrip(container, release, suiteFilter) {
    const pe = release.paper_evals;
    if (!pe || !pe.targets?.length) {
      renderPaperEmpty(container, release);
      return;
    }

    const rows = suiteFilter === "all"
      ? pe.targets
      : pe.targets.filter((t) => t.suite === suiteFilter);

    const rowH = 26;
    const pad = { top: 28, right: 12, bottom: 22, left: 10 };
    const W = 1040;
    const H = pad.top + rows.length * rowH + pad.bottom;
    const svg = clearAndSvg(container, W, H);

    const rhatX0 = 365;
    const rhatW = 360;
    const okX0 = 750;
    const xOfRhat = (rh) => rhatX0 + Math.min(1, Math.max(0, (rh - 1.0) / 0.25)) * rhatW;

    svg.appendChild(el("text", { x: 18, y: 17, fill: C.muted, "font-size": 10, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, "Target"));
    svg.appendChild(el("text", { x: 255, y: 17, fill: C.muted, "font-size": 10, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, "Suite"));
    svg.appendChild(el("text", { x: rhatX0, y: 17, fill: C.muted, "font-size": 10, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, "MaxRhat (1.00 – 1.25+)"));
    svg.appendChild(el("text", { x: okX0, y: 17, fill: C.muted, "font-size": 10, "font-family": "Space Grotesk, sans-serif", "font-weight": 700 }, "OK Rate (seeds)"));
    svg.appendChild(el("line", { x1: 0, y1: 23, x2: W, y2: 23, stroke: C.hairStrong }));

    [1.0, 1.01, 1.05, 1.1, 1.2, 1.25].forEach((tk) => {
      const x = xOfRhat(tk);
      svg.appendChild(el("line", {
        x1: x, y1: pad.top, x2: x, y2: H - pad.bottom,
        stroke: tk === 1.01 ? C.pass : C.hairline,
        "stroke-dasharray": tk === 1.01 ? "4,2" : "2,3",
      }));
      svg.appendChild(el("text", {
        x, y: H - 6, "text-anchor": "middle",
        fill: tk === 1.01 ? C.pass : C.muted,
        "font-size": 8.5, "font-family": "IBM Plex Mono, monospace",
      }, tk === 1.25 ? "1.25+" : tk.toFixed(2)));
    });

    rows.forEach((t, idx) => {
      const y = pad.top + idx * rowH;
      if (idx % 2 === 1) svg.appendChild(el("rect", { x: 0, y, width: W, height: rowH, fill: "#F8FAFC" }));

      if (t.locked_ood) drawLockIcon(svg, 4, y + 8);
      svg.appendChild(el("text", {
        x: 18, y: y + 17, fill: C.ink, "font-size": 9.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 600,
      }, `${t.target} (${t.dim}d)`));

      svg.appendChild(el("rect", { x: 255, y: y + 5, width: 92, height: 16, fill: t.locked_ood ? "#F3E8FF" : C.well, stroke: t.locked_ood ? C.oracle : C.hairline }));
      svg.appendChild(el("text", {
        x: 301, y: y + 16, "text-anchor": "middle",
        fill: t.locked_ood ? C.oracle : C.muted, "font-size": 8.5, "font-family": "IBM Plex Mono, monospace",
      }, t.suite));

      const active = PAPER_METHODS.filter((m) => t.methods && t.methods[m.id]);
      active.forEach((m, mi) => {
        const st = t.methods[m.id];
        const rh = st.max_rhat;
        const tip = `${t.target} · ${m.id}\nMaxRhat: ${rh !== null ? rh.toFixed(4) : "timeout"} | OK: ${st.ok_count}/${st.total_seeds}\nTime: ${fmt(st.time_s, 2)}s | MinESS: ${fmt(st.min_ess, 1)}`;

        if (rh !== null) {
          const cx = xOfRhat(rh);
          svg.appendChild(el("circle", {
            cx, cy: y + 13 + (mi - (active.length - 1) / 2) * 3, r: 3.8,
            fill: m.color, stroke: C.surface, "stroke-width": 0.9, "data-tip": tip,
          }));
        } else {
          svg.appendChild(el("text", {
            x: rhatX0 + rhatW + 6, y: y + 16, fill: C.fail, "font-size": 8, "font-family": "IBM Plex Mono, monospace",
            "data-tip": tip,
          }, "×"));
        }

        const bx = okX0 + mi * 70;
        const allOk = st.ok_count === st.total_seeds;
        const noneOk = st.ok_count === 0;
        const bg = allOk ? "#ECFDF5" : noneOk ? "#FEF2F2" : "#FFFBEB";
        const fg = allOk ? C.pass : noneOk ? C.fail : C.warn;
        svg.appendChild(el("rect", {
          x: bx, y: y + 5, width: 64, height: 16, fill: bg, stroke: m.color, "stroke-width": 1, "data-tip": tip,
        }));
        svg.appendChild(el("text", {
          x: bx + 32, y: y + 16, "text-anchor": "middle", fill: fg,
          "font-size": 8.5, "font-family": "IBM Plex Mono, monospace", "font-weight": 600, "pointer-events": "none",
        }, `${m.short} ${st.ok_count}/${st.total_seeds}`));
      });
    });
  }

  window.EvalCharts = {
    renderGaugeStrip,
    renderAtlasDumbbell,
    renderAtlasHeatmap,
    renderHighDBarChart,
    renderHighDMatrix,
    renderFriendsClassical,
    renderFriendsDiag,
    renderFriendsBNN,
    renderPaperMetricChart,
    renderPaperRhatStrip,
  };
})();
