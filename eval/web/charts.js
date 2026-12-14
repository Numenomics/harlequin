"use strict";

function EvalCharts({ esc, label, fmt }) {
  const { certified, engineName, measure, standing, sbiStatus } = EvalResults;
  const ink = "var(--ink)",
    green = "var(--green)",
    sub = "var(--sub)",
    rust = "var(--rust)";
  const line = (x, y, x2, y2, color = "var(--fine)", width = 1) =>
    `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}"/>`;
  const text = (x, y, value, anchor = "start", color = sub) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}">${esc(value)}</text>`;
  const mark = (x, y, size, color) =>
    `<path d="M${x} ${y - size}l${size} ${size} -${size} ${size} -${size} -${size}Z" fill="${color}" stroke="var(--paper)" stroke-width=".7"/>`;
  function size(svg, h) {
    const w = svg.clientWidth;
    svg.dataset.width = w;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("height", h);
    return w;
  }

  function strip(svg, rows, ids, key) {
    const ranked = standing(rows, ids, key);
    const step = 14,
      height = step * ids.length + 21,
      w = size(svg, height);
    const gutter = 113,
      left = 190,
      right = w - 198,
      top = 18;
    const values = ranked
      .flatMap((a) => a.cells.filter(certified).map((m) => measure(m, key)))
      .filter((v) => v > 0);
    const start = Math.floor(Math.log10(Math.min(1, ...values)));
    const end = Math.ceil(Math.log10(Math.max(10, ...values)));
    const x = (v) => left + ((Math.log10(v) - start) / (end - start)) * (right - left);
    const cols = [w - 127, w - 47, w - 8];
    const numbers = (y, entries, color) => entries.map((v, i) => text(cols[i], y, v, "end", color)).join("");
    let out =
      `<rect x="${gutter}" y="${top}" width="59" height="${height - top}" fill="var(--wash)"/>` +
      text(4, 13, "Engine") +
      text(gutter + 26, 13, "† / ‡", "middle", rust) +
      text(left - 13, 13, "//", "middle") +
      numbers(13, ["Median", "≥iid@250", "Fail"]);
    for (let d = start; d <= end; d++) {
      const px = x(10 ** d);
      out += line(px, top, px, height, "var(--rule)") + text(px, 13, 10 ** d, "middle");
      if (d < end)
        for (let j = 2; j < 10; j++) {
          const mx = x(j * 10 ** d);
          out += line(mx, top, mx, height, "var(--fine)", 0.65);
        }
    }
    ranked.forEach((a, i) => {
      const y = top + (i + 0.5) * step,
        color = a.id === "numenomics" ? green : ink;
      const missing = a.cells.every((m) => measure(m, key) == null);
      const name = engineName(a.id);
      const q = (v) => fmt(v, key);
      out += `<g class="plot-row"><title>${esc(name)} · ${missing ? "No count" : "IQR " + q(a.q1) + " to " + q(a.q3)} · ${a.abstain} abstentions</title>`;
      if (a.id === "numenomics")
        out += `<rect x="0" y="${y - 7}" width="${w}" height="14" fill="var(--best)" opacity=".55"/>`;
      out +=
        text(4, y + 4, name, "start", color) +
        numbers(y + 4, [missing ? "–" : q(a.median), a.pass250 + "/" + rows.length, a.fail], color) +
        line(left, y, right, y);
      const edge = (v) => (!Number.isFinite(v) ? right + 12 : v <= 0 ? left - 13 : x(v));
      if (missing) out += text(left + 6, y + 4, "No evaluation count");
      else {
        // Zero and infinity have no position on the log scale. Mark those
        // endpoints outside the frame and stop the whisker at the axis break.
        const lo = edge(a.q1),
          hi = edge(a.q3);
        if (hi >= left && lo <= right)
          out += line(Math.max(left, lo), y, Math.min(right, hi), y, "var(--line)", 3);
        out += line(lo, y - 3, lo, y + 3, sub) + line(hi, y - 3, hi, y + 3, sub);
      }
      let failed = 0;
      a.cells.forEach((m, j) => {
        const value = measure(m, key),
          pass = certified(m),
          abstain = m?.reliability === "abstain";
        const title =
          label(rows[j]) +
          " · " +
          (pass ? (missing ? "No count" : q(value)) : abstain ? "Abstained" : "Failed");
        out += "<g><title>" + esc(title) + "</title>";
        if (!pass) {
          const px = gutter + 5 + failed++ * Math.min(4.5, 49 / Math.max(1, a.fail + a.abstain - 1));
          out += abstain
            ? `<circle cx="${px}" cy="${y}" r="2" fill="none" stroke="${rust}"/>`
            : line(px, y - 3.5, px, y + 3.5, rust, 1.4);
        } else if (value > 0) out += line(x(value), y - 4.5, x(value), y + 4.5, color, 1.35);
        out += "</g>";
      });
      if (!missing) out += mark(edge(a.median), y, 5, green);
      out += "</g>";
    });
    svg.innerHTML = out;
  }

  function scatter(svg, row, selected) {
    const points = Object.entries(row.methods)
      .filter(([, m]) => Number.isFinite(m.predictive?.elpd) && Number.isFinite(m.predictive?.ece))
      .map(([id, m]) => ({ id, m, ...m.predictive }))
      .sort((a, b) => a.ece - b.ece);
    const h = 202,
      w = size(svg, h),
      left = 55,
      right = w - 180,
      top = 17,
      bottom = h - 32;
    if (!points.length) {
      svg.innerHTML = text(4, 24, "No held-out predictions.");
      return;
    }
    const scores = points.map((p) => p.elpd),
      lo = Math.min(...scores),
      hi = Math.max(...scores);
    const pad = Math.max(0.02, (hi - lo) * 0.06);
    const max = Math.max(0.001, ...points.map((p) => p.ece)) * 1.07;
    const x = (v) => left + ((right - left) * (v - lo + pad)) / (hi - lo + 2 * pad);
    const y = (v) => top + ((bottom - top) * v) / max;
    let out = text(5, 12, "ECE") + text(right + 26, 12, "Engine");
    for (let i = 0; i <= 12; i++) {
      const v = lo - pad + ((hi - lo + 2 * pad) * i) / 12,
        c = (max * i) / 12;
      const color = i % 3 ? "var(--fine)" : "var(--rule)";
      out += line(x(v), top, x(v), bottom, color) + line(left, y(c), right, y(c), color);
      if (i % 3 === 0)
        out +=
          text(x(v), bottom + 16, v.toFixed(2), "middle") + text(left - 8, y(c) + 4, c.toFixed(3), "end");
    }
    out += text((left + right) / 2, h - 1, "ELPD", "middle");
    // Keep labels outside the data region even for nearly coincident scores.
    points.forEach((p, i) => {
      const px = x(p.elpd),
        py = y(p.ece),
        ly = top + ((i + 0.5) * (bottom - top)) / points.length;
      const color = p.id === selected ? ink : certified(p.m) ? green : rust;
      out += `<g class="point ${p.id === selected ? "pinned" : ""}"><title>${esc(engineName(p.id))} · ELPD ${p.elpd.toFixed(4)} · ECE ${p.ece.toFixed(4)}</title>
        <path d="M${px} ${py}H${right}L${right + 20} ${ly}" stroke="${color}" fill="none" opacity=".48" />
        ${text(right + 25, ly + 4, engineName(p.id) + (certified(p.m) ? "" : " †"), "start", color)}
        ${p.id === "numenomics" ? mark(px, py, 6, color) : `<circle cx="${px}" cy="${py}" r="${p.id === selected ? 5 : 3.7}" fill="${color}" stroke="var(--paper)"/>`}</g>`;
    });
    svg.innerHTML = out;
  }

  function sbiStrip(svg, rows, ids, key) {
    const ranked = standing(rows, ids, key);
    const logScale = key === "energy_score" || key === "infer_ms";
    const step = 14,
      height = step * ids.length + 21,
      w = size(svg, height);
    const gutter = 113,
      left = 190,
      right = w - 198,
      top = 18;
    const rawVals = ranked
      .flatMap((a) => a.cells.filter(certified).map((m) => measure(m, key)))
      .filter((v) => Number.isFinite(v) && (!logScale || v > 0));
    let x, ticks;
    if (logScale) {
      const start = Math.floor(Math.log10(Math.min(0.1, ...(rawVals.length ? rawVals : [0.1]))));
      const end = Math.ceil(Math.log10(Math.max(10, ...(rawVals.length ? rawVals : [10]))));
      x = (v) => left + ((Math.log10(v) - start) / (end - start || 1)) * (right - left);
      ticks = [];
      for (let d = start; d <= end; d++) ticks.push({ v: 10 ** d, label: String(10 ** d), major: true, d, end });
    } else {
      const minV = rawVals.length ? Math.min(...rawVals) : 0;
      const maxV = rawVals.length ? Math.max(...rawVals) : 1;
      const lo = key === "coverage_90" ? 0 : key === "ref_c2st" ? 0.5 : minV - Math.max(0.05, (maxV - minV) * 0.06);
      const hi = key === "coverage_90" || key === "ref_c2st" ? 1 : maxV + Math.max(0.05, (maxV - minV) * 0.06);
      x = (v) => left + ((v - lo) / (hi - lo || 1)) * (right - left);
      ticks = Array.from({ length: 5 }, (_, i) => {
        const v = lo + ((hi - lo) * i) / 4;
        return { v, label: fmt(v, key), major: true };
      });
    }
    const cols = [w - 127, w - 47, w - 8];
    const numbers = (y, entries, color) => entries.map((v, i) => text(cols[i], y, v, "end", color)).join("");
    let out =
      `<rect x="${gutter}" y="${top}" width="59" height="${height - top}" fill="var(--wash)"/>` +
      text(4, 13, "Engine") +
      text(gutter + 26, 13, "† / ‡", "middle", rust) +
      text(left - 13, 13, "//", "middle") +
      numbers(13, ["Median", "Done", "Fail"]);
    for (const t of ticks) {
      const px = x(t.v);
      out += line(px, top, px, height, "var(--rule)") + text(px, 13, t.label, "middle");
      if (logScale && t.d < t.end) {
        for (let j = 2; j < 10; j++) {
          const mx = x(j * 10 ** t.d);
          out += line(mx, top, mx, height, "var(--fine)", 0.65);
        }
      }
    }
    if (key === "coverage_90") {
      const nom = x(0.9);
      out += line(nom, top, nom, height, "var(--num-blue)", 1.2);
    }
    ranked.forEach((a, i) => {
      const y = top + (i + 0.5) * step,
        isHero =
          a.id === "prism" ||
          a.id === "prism_raw" ||
          a.id === "NumenomicsPFN" ||
          a.id === "NumenomicsPFNAuto" ||
          a.id === "NumenomicsPFNDyadic",
        color = a.id.startsWith("prism") ? "var(--num-blue)" : isHero ? green : ink;
      const isPfnInf = (m) =>
        Boolean(m?.pfn && ((key === "joint_nll" && m.joint_nll_infinite) || (key === "excess_nll" && m.excess_nll_infinite)));
      const missing = a.median == null;
      const name = engineName(a.id);
      const q = (v) => fmt(v, key);
      const absent = key === "ref_c2st" && !rawVals.length ? "No ref" : key === "heldout_log_q" ? "No density" : "Unavailable";
      out += `<g class="plot-row" role="button" tabindex="0" data-engine="${esc(a.id)}" aria-label="Show ${esc(name)}">
        <title>${esc(name)} · ${missing ? absent : "IQR " + q(a.q1) + " to " + q(a.q3)} · ${a.abstain} skipped</title>
        <rect x="0" y="${y - 7}" width="${w}" height="14" fill="${isHero ? "var(--sel)" : "transparent"}"/>`;
      out +=
        text(4, y + 4, name, "start", color) +
        numbers(y + 4, [missing ? "–" : q(a.median), a.pass15 + "/" + rows.length, a.fail + a.abstain], color) +
        line(left, y, right, y);
      const edge = (v) =>
        v == null
          ? left - 13
          : !Number.isFinite(v)
            ? v > 0
              ? right + 12
              : left - 13
            : logScale && v <= 0
              ? left - 13
              : Math.max(left - 13, Math.min(right + 12, x(v)));
      if (missing) out += text(left + 6, y + 4, absent);
      else if (a.q1 != null && a.q3 != null) {
        const lo = edge(a.q1),
          hi = edge(a.q3);
        if (hi >= left && lo <= right)
          out += line(Math.max(left, lo), y, Math.min(right, hi), y, "var(--line)", 3);
        out += line(lo, y - 3, lo, y + 3, sub) + line(hi, y - 3, hi, y + 3, sub);
      }
      let failed = 0;
      a.cells.forEach((m, j) => {
        const isInf = isPfnInf(m);
        const value = isInf ? Infinity : measure(m, key),
          pass = certified(m),
          abstain = m?.reliability === "abstain";
        if (!m || m.status === "unavailable") return;
        const statusText = m.pfn
          ? pass
            ? value == null
              ? "No density"
              : q(value)
            : abstain
              ? "Skipped"
              : "Failed / timed out"
          : pass && value != null
            ? q(value)
            : sbiStatus(m, key);
        const title = label(rows[j]) + " · " + statusText;
        out += "<g><title>" + esc(title) + "</title>";
        if (!pass) {
          const px = gutter + 5 + failed++ * Math.min(4.5, 49 / Math.max(1, a.fail + a.abstain - 1));
          out += abstain
            ? `<circle cx="${px}" cy="${y}" r="2" fill="none" stroke="${rust}"/>`
            : line(px, y - 3.5, px, y + 3.5, rust, 1.4);
        } else if (isInf) {
          out += line(right + 12, y - 4.5, right + 12, y + 4.5, rust, 1.35);
        } else if (value != null && (!logScale || value > 0)) {
          const px = Math.max(left, Math.min(right, x(value)));
          out += line(px, y - 4.5, px, y + 4.5, color, 1.35);
        }
        out += "</g>";
      });
      if (!missing) out += mark(edge(a.median), y, 5, color);
      out += "</g>";
    });
    svg.innerHTML = out;
  }
  return { strip, scatter, sbiStrip };
}
