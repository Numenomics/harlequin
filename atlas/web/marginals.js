// Midpoint densities per unit viewport. Both discrete integrals are one.
export function exactDensity(mass, total) {
  return mass.map((v) => (v / (total || 1)) * mass.length);
}

// Distribute each bin's mass over its own truncated kernel, including at the edges.
function smoothBins(mass, sigma) {
  const n = mass.length,
    radius = Math.min(n - 1, Math.ceil(4 * sigma)),
    kernel = Array.from({ length: radius + 1 }, (_, i) => Math.exp(-0.5 * (i / sigma) ** 2)),
    out = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    if (!mass[j]) continue;
    const lo = Math.max(0, j - radius),
      hi = Math.min(n - 1, j + radius);
    let sum = 0;
    for (let i = lo; i <= hi; i++) sum += kernel[Math.abs(i - j)];
    for (let i = lo; i <= hi; i++) out[i] += (mass[j] / sum) * kernel[Math.abs(i - j)];
  }
  return out;
}

export function empiricalDensity(hist, count) {
  const n = hist.length,
    total = hist.reduce((a, b) => a + b, 0);
  if (!total) return new Float64Array(n);
  const mass = hist.map((v) => v / total),
    samples = Math.max(1, count ?? total);
  // Gaussian plug-in bandwidth in bins. Estimate integrated squared curvature
  // on a pilot curve so narrow modes get less blur than smooth marginals.
  const floor = Math.max(0.55, (0.18 * n) / samples ** 0.6);
  const mean = mass.reduce((sum, p, i) => sum + p * i, 0);
  const variance = mass.reduce((sum, p, i) => sum + p * (i - mean) ** 2, 0);
  let sigma = Math.max(floor, Math.sqrt(variance) * samples ** -0.2);
  for (let pass = 0; pass < 4; pass++) {
    const pilot = smoothBins(mass, sigma);
    let roughness = 0;
    for (let i = 1; i < n - 1; i++) roughness += (pilot[i - 1] - 2 * pilot[i] + pilot[i + 1]) ** 2;
    sigma = Math.max(floor, Math.min(n / 8, (2 * Math.sqrt(Math.PI) * samples * roughness) ** -0.2));
  }
  return smoothBins(mass, sigma).map((v) => v * n);
}

export function stripScale(exact, empirical = []) {
  let max = 0;
  for (const v of exact) if (v > max) max = v;
  for (const v of empirical) if (v > max) max = v;
  return 1.15 * (max || 1);
}
