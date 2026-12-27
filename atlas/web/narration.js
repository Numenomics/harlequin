// Teaching panel for the latest move. Every sentence, fact, and chart comes
// directly from the sampler's state.
// Format negative numbers with a typographic minus sign.
const records = (s) => s.replace(/(^|[^\p{L}\d])-(?=\d)/gu, "$1−").split("\x1e").map((row) => row.split("\x1f"));

export function narrator(root) {
  const el = (name) => root.querySelector(`[data-move="${name}"]`);
  const canvas = el("chart");
  let shown;

  // `live` hides the words while moves go by too fast to read.
  return function show(state, live, palette) {
    const [[title, what, why], ...facts] = records(state.narration);
    root.classList.toggle("live", live);
    const text = live ? "" : state.narration;
    if (text !== shown) {
      shown = text;
      el("title").textContent = live ? "Running at full speed" : title;
      el("what").textContent = live ? "Pause to inspect a move, or use Walk through to read step by step." : what;
      el("why").textContent = live ? "" : why;
      el("facts").replaceChildren(
        ...(live ? [] : facts).map(([name, value]) => {
          const row = document.createElement("div");
          row.className = "line";
          for (const [tag, v] of [
            ["dt", name],
            ["dd", value],
          ]) {
            const cell = document.createElement(tag);
            cell.textContent = v;
            row.append(cell);
          }
          return row;
        }),
      );
    }
    const caption = chart(canvas, state.chart, palette);
    el("figure").hidden = !caption;
    if (el("caption").textContent !== caption) el("caption").textContent = caption;
  };
}

function chart(canvas, [kind, ...data], palette) {
  const draw = [null, energy, ladder, bands][kind];
  if (!draw || !data.length) return "";
  const W = 300,
    H = 92,
    scale = Math.max(2, window.devicePixelRatio || 1);
  canvas.width = W * scale;
  canvas.height = H * scale;
  const c = canvas.getContext("2d");
  c.scale(scale, scale);
  c.strokeStyle = palette.contour;
  c.beginPath();
  c.moveTo(0, H - 0.5);
  c.lineTo(W, H - 0.5);
  c.stroke();
  return draw(c, data, palette, W, H);
}

function dashed(c, y, W, color) {
  c.setLineDash([4, 3]);
  c.strokeStyle = color;
  c.beginPath();
  c.moveTo(0, y);
  c.lineTo(W, y);
  c.stroke();
  c.setLineDash([]);
}

// Stacked bars, one per leapfrog step: potential energy below, kinetic on top.
// Exact motion would keep every bar at the height of the dashed line.
function energy(c, [start, ...data], palette, W, H) {
  const n = data.length / 2;
  let low = Infinity,
    high = start;
  for (let i = 0; i < n; i++) {
    low = Math.min(low, data[2 * i]);
    high = Math.max(high, data[2 * i] + data[2 * i + 1]);
  }
  const floor = low - 0.12 * (high - low || 1);
  const y = (v) => ((v - floor) / (high - floor)) * (H - 8);
  const step = Math.min(26, W / n),
    width = Math.max(0.75, step - (step > 4 ? 2 : 0));
  for (let i = 0; i < n; i++) {
    const u = y(data[2 * i]),
      total = y(data[2 * i] + data[2 * i + 1]);
    c.fillStyle = palette.moss;
    c.fillRect(i * step, H - u, width, u);
    c.fillStyle = palette.copper;
    c.fillRect(i * step, H - total, width, total - u);
  }
  dashed(c, H - y(start), W, palette.ink);
  return "Energy along the trajectory: potential (green) plus kinetic (copper) against the starting total (dashed).";
}

function ladder(c, data, palette, W, H) {
  const x = (beta) => 5 + beta * (W - 10),
    y = (share) => H - 2 - Math.min(1, share) * (H - 10);
  dashed(c, y(0.5), W, palette.dim);
  c.strokeStyle = palette.plum;
  c.lineWidth = 1.6;
  c.beginPath();
  for (let i = 0; i < data.length; i += 2) c.lineTo(x(data[i]), y(data[i + 1]));
  c.stroke();
  c.fillStyle = palette.plum;
  for (let i = 0; i < data.length; i += 2) {
    c.beginPath();
    c.arc(x(data[i]), y(data[i + 1]), i === data.length - 2 ? 4 : 2.4, 0, 2 * Math.PI);
    c.fill();
  }
  return "Effective sample size fraction from β = 0 to β = 1. The cloud resamples when the curve drops below the dashed line.";
}

function bands(c, data, palette, W, H) {
  const step = W / data.length;
  c.fillStyle = palette.plum;
  data.forEach((v, i) => c.fillRect(i * step, H - v * (H - 6), step - 2, v * (H - 6)));
  return "Visits per energy band from the valley floor (left) to 7 nats up. Adaptive penalties level the histogram.";
}
