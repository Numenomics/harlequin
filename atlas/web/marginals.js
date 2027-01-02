// Midpoint densities per unit viewport. Both discrete integrals are one.
export function exactDensity(mass, total) {
  return mass.map((v) => (v / (total || 1)) * mass.length);
}

// Reusable scratch buffers (zero per-call GC allocations).
let cap = 0;
let massBuf = new Float64Array(0);
let pilotBuf = new Float64Array(0);
let kernelBuf = new Float64Array(0);
let kPrefixBuf = new Float64Array(0);

function ensureScratch(n) {
  if (n <= cap) return;
  cap = n;
  massBuf = new Float64Array(n);
  pilotBuf = new Float64Array(n);
  kernelBuf = new Float64Array(n);
  kPrefixBuf = new Float64Array(n);
}

// Distribute each bin's mass over its exact truncated Gaussian kernel, including
// at the edges, using preallocated scratch buffers and O(1) prefix-sum normalization.
function smoothBinsInto(mass, n, sigma, out) {
  const radius = Math.min(n - 1, Math.ceil(4 * sigma));
  const inv2s2 = -0.5 / (sigma * sigma);
  const kernel = kernelBuf;
  const kPrefix = kPrefixBuf;
  let kp = 0;
  for (let d = 0; d <= radius; d++) {
    const kv = Math.exp(inv2s2 * d * d);
    kernel[d] = kv;
    kp += kv;
    kPrefix[d] = kp;
  }
  out.fill(0, 0, n);
  for (let j = 0; j < n; j++) {
    const mj = mass[j];
    if (!mj) continue;
    const lo = j > radius ? j - radius : 0;
    const hi = j + radius < n ? j + radius : n - 1;
    const sum = kPrefix[hi - j] + kPrefix[j - lo] - 1.0;
    const scale = mj / sum;
    for (let i = lo; i <= j; i++) out[i] += scale * kernel[j - i];
    for (let i = j + 1; i <= hi; i++) out[i] += scale * kernel[i - j];
  }
}

export function empiricalDensity(hist, count) {
  const n = hist.length;
  let total = 0;
  for (let i = 0; i < n; i++) total += hist[i];
  if (!total) return new Float64Array(n);
  ensureScratch(n);
  const mass = massBuf;
  const invTotal = 1 / total;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    const p = hist[i] * invTotal;
    mass[i] = p;
    mean += p * i;
  }
  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = i - mean;
    variance += mass[i] * d * d;
  }
  const samples = Math.max(1, count ?? total);
  // Gaussian plug-in bandwidth in bins. Estimate integrated squared curvature
  // on a pilot curve so narrow modes get less blur than smooth marginals.
  const floor = Math.max(0.55, (0.18 * n) / samples ** 0.6);
  let sigma = Math.max(floor, Math.sqrt(variance) * samples ** -0.2);
  const twoSqrtPi = 2 * Math.sqrt(Math.PI);
  for (let pass = 0; pass < 4; pass++) {
    smoothBinsInto(mass, n, sigma, pilotBuf);
    let roughness = 0;
    for (let i = 1; i < n - 1; i++) {
      const c = pilotBuf[i - 1] - 2 * pilotBuf[i] + pilotBuf[i + 1];
      roughness += c * c;
    }
    sigma = Math.max(floor, Math.min(n / 8, (twoSqrtPi * samples * roughness) ** -0.2));
  }
  const out = new Float64Array(n);
  smoothBinsInto(mass, n, sigma, out);
  for (let i = 0; i < n; i++) out[i] *= n;
  return out;
}

export function stripScale(exact, empirical = []) {
  let max = 0;
  for (let i = 0; i < exact.length; i++) if (exact[i] > max) max = exact[i];
  for (let i = 0; i < empirical.length; i++) if (empirical[i] > max) max = empirical[i];
  return 1.15 * (max || 1);
}
