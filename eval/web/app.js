(() => {
  const state = {
    manifest: null,
    cache: new Map(),
    activeRev: null,
    baselineRev: null,
    suite: "atlas",
    atlasStat: "median_tv",
    atlasSort: "target",
    atlasDelta: true,
    highdSort: "default",
    highdDelta: true,
    friendsMetric: "min_ess",
    paperFilter: "all",
  };

  async function loadRelease(rev) {
    if (!rev || rev === "none") return null;
    if (state.cache.has(rev)) return state.cache.get(rev);
    const res = await fetch(`data/releases/${rev}.json`);
    if (!res.ok) throw new Error(`Failed to load release ${rev}`);
    const data = await res.json();
    state.cache.set(rev, data);
    return data;
  }

  function renderAtlasLegend() {
    const host = document.getElementById("atlas-legend");
    const items = [
      { label: "vNext (ε=0.04)", color: "#003A99" },
      { label: "vNext (ε=0.10)", color: "#0052CC" },
      { label: "cascade_v02", color: "#D94E1F" },
      { label: "best_general", color: "#0D7A5F" },
      { label: "crown_os (oracle)", color: "#6B4C9A" },
      { label: "baseline vNext", color: "#525E70" },
    ];
    host.innerHTML = items
      .map(
        (it) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span><span>${it.label}</span></span>`
      )
      .join("");
  }

  function renderPaperLegend() {
    const host = document.getElementById("paper-legend");
    if (!host) return;
    const items = [
      { label: "Cascade_vNext", color: "#0052CC" },
      { label: "Plain_NUTS", color: "#64748B" },
      { label: "Nutpie", color: "#0D7A5F" },
      { label: "MultiPathfinder", color: "#6B4C9A" },
      { label: "TailFlow_SBI", color: "#D94E1F" },
    ];
    host.innerHTML = items
      .map(
        (it) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span><span>${it.label}</span></span>`
      )
      .join("");
  }

  async function renderAll() {
    const release = await loadRelease(state.activeRev);
    const baseline = state.baselineRev !== state.activeRev ? await loadRelease(state.baselineRev) : null;
    if (!release) return;

    document.getElementById("active-rev-badge").textContent = release.rev;
    document.getElementById("hw-badge").textContent = release.hardware_badge || release.hardware;
    document.getElementById("lean-badge").textContent = `Lean 4: ${release.lean_theorems} theorems`;

    window.EvalCharts.renderGaugeStrip(document.getElementById("gauge-strip"), release, baseline);

    if (state.suite === "atlas") {
      renderAtlasLegend();
      window.EvalCharts.renderAtlasDumbbell(document.getElementById("chart-atlas-dumbbell"), release, baseline, {
        statKey: state.atlasStat,
        sortBy: state.atlasSort,
        showDelta: state.atlasDelta,
      });
      window.EvalCharts.renderAtlasHeatmap(document.getElementById("chart-atlas-heatmap"), release);
    } else if (state.suite === "highd") {
      window.EvalCharts.renderHighDBarChart(
        document.getElementById("chart-highd-ess"),
        release,
        baseline,
        "median_bias_ess_per_s",
        state.highdSort,
        state.highdDelta
      );
      window.EvalCharts.renderHighDBarChart(
        document.getElementById("chart-highd-time"),
        release,
        baseline,
        "median_time_to_eps_exec_s",
        state.highdSort,
        state.highdDelta
      );
      window.EvalCharts.renderHighDMatrix(document.getElementById("chart-highd-matrix"), release);
    } else if (state.suite === "friends") {
      window.EvalCharts.renderFriendsClassical(document.getElementById("chart-friends-classical"), release, state.friendsMetric);
      window.EvalCharts.renderFriendsDiag(document.getElementById("chart-friends-diag"), release);
      window.EvalCharts.renderFriendsBNN(document.getElementById("chart-friends-bnn"), release);
    } else if (state.suite === "paper") {
      renderPaperLegend();
      window.EvalCharts.renderPaperMetricChart(document.getElementById("chart-paper-miness"), release, "min_ess", state.paperFilter);
      window.EvalCharts.renderPaperMetricChart(document.getElementById("chart-paper-essps"), release, "ess_per_s", state.paperFilter);
      window.EvalCharts.renderPaperRhatStrip(document.getElementById("chart-paper-rhat"), release, state.paperFilter);
    }
  }

  function wireSegmented(groupId, attr, onSelect) {
    const group = document.getElementById(groupId);
    group.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-" + attr + "]");
      if (!btn) return;
      group.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onSelect(btn.dataset[attr]);
      renderAll();
    });
  }

  function wireTooltip() {
    const tip = document.getElementById("tooltip");
    document.addEventListener("mouseover", (e) => {
      const target = e.target.closest("[data-tip]");
      if (!target) return;
      tip.textContent = target.getAttribute("data-tip");
      tip.classList.add("visible");
      tip.setAttribute("aria-hidden", "false");
    });
    document.addEventListener("mousemove", (e) => {
      if (!tip.classList.contains("visible")) return;
      const x = Math.min(window.innerWidth - tip.offsetWidth - 12, e.clientX + 14);
      const y = Math.min(window.innerHeight - tip.offsetHeight - 12, e.clientY + 14);
      tip.style.left = `${Math.max(8, x)}px`;
      tip.style.top = `${Math.max(8, y)}px`;
    });
    document.addEventListener("mouseout", (e) => {
      if (e.target.closest("[data-tip]")) {
        tip.classList.remove("visible");
        tip.setAttribute("aria-hidden", "true");
      }
    });
  }

  async function init() {
    const res = await fetch("data/releases.json");
    state.manifest = await res.json();
    state.activeRev = state.manifest.default_rev;
    state.baselineRev = state.manifest.baseline_rev;

    const relSel = document.getElementById("release-select");
    const baseSel = document.getElementById("baseline-select");

    state.manifest.releases.forEach((r) => {
      const o1 = document.createElement("option");
      o1.value = r.rev;
      o1.textContent = `${r.rev} (${r.date})`;
      relSel.appendChild(o1);

      const o2 = document.createElement("option");
      o2.value = r.rev;
      o2.textContent = r.rev;
      baseSel.appendChild(o2);
    });

    const noneOpt = document.createElement("option");
    noneOpt.value = "none";
    noneOpt.textContent = "none";
    baseSel.appendChild(noneOpt);

    relSel.value = state.activeRev;
    baseSel.value = state.baselineRev;

    relSel.addEventListener("change", () => {
      state.activeRev = relSel.value;
      renderAll();
    });
    baseSel.addEventListener("change", () => {
      state.baselineRev = baseSel.value;
      renderAll();
    });

    document.querySelectorAll(".suite-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".suite-tab").forEach((t) => {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        document.querySelectorAll(".suite-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");
        state.suite = tab.dataset.suite;
        document.getElementById(`panel-${state.suite}`).classList.add("active");
        renderAll();
      });
    });

    wireSegmented("atlas-stat-toggle", "stat", (v) => { state.atlasStat = v; });
    wireSegmented("atlas-sort-toggle", "sort", (v) => { state.atlasSort = v; });
    wireSegmented("highd-sort-toggle", "sort", (v) => { state.highdSort = v; });
    wireSegmented("friends-metric-toggle", "metric", (v) => { state.friendsMetric = v; });
    wireSegmented("paper-filter-toggle", "filter", (v) => { state.paperFilter = v; });

    document.getElementById("atlas-delta-toggle").addEventListener("change", (e) => {
      state.atlasDelta = e.target.checked;
      renderAll();
    });
    document.getElementById("highd-delta-toggle").addEventListener("change", (e) => {
      state.highdDelta = e.target.checked;
      renderAll();
    });

    wireTooltip();
    await renderAll();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
