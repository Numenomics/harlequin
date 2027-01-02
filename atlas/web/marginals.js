// Midpoint densities per unit viewport. Both discrete integrals are one.
export function exactDensity(mass, total) {
  return mass.map((v) => (v / (total || 1)) * mass.length);
}

// Reusable scratch buffers (zero per-call GC allocations).
let cap = 0;
let massBuf = new Float64Array(0);
let pilotBuf = new Float64Array(0);
let tmpBuf = new Float64Array(0);
let prefixBuf = new Float64Array(0);
let kernelBuf = new Float64Array(0);
let kPrefixBuf = new Float64Array(0);

function ensureScratch(n) {
  if (n <= cap) return;
  cap = n;
  massBuf = new Float64Array(n);
  pilotBuf = new Float64Array(n);
  tmpBuf = new Float64Array(n);
  prefixBuf = new Float64Array(n + 1);
  kernelBuf = new Float64Array(n);
  kPrefixBuf = new Float64Array(n);
}

// Single O(n) mass-conserving box pass of radius r: each bin j distributes its
// mass uniformly over [max(0, j - r), min(n - 1, j + r)], conserving total mass
// and boundary symmetry identically to truncated-kernel normalization.
function boxPass(src, dst, n, r) {
  if (r <= 0) {
    for (let i = 0; i < n; i++) dst[i] = src[i];
    return;
  }
  const prefix = prefixBuf;
  prefix[0] = 0;
  let acc = 0;
  for (let j = 0; j < n; j++) {
    const lo = j > r ? j - r : 0;
    const hi = j + r < n ? j + r : n - 1;
    acc += src[j] / (hi - lo + 1);
    prefix[j + 1] = acc;
  }
  for (let i = 0; i < n; i++) {
    const lo = i > r ? i - r : 0;
    const hi = i + r + 1 < n ? i + r + 1 : n;
    dst[i] = prefix[hi] - prefix[lo];
  }
}

// Smooth `mass[0..n]` into `out[0..n]`:
// - Exact Gaussian with O(1) prefix-sum boundary normalization for narrow kernels (sigma <= 3).
// - O(n) 3-pass mass-conserving sliding box filter (Wells/Kovesi) for wider kernels (sigma > 3).
function smoothBinsInto(mass, n, sigma, out) {
  if (sigma <= 3.0) {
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
    return;
  }
  // 3-pass box filter with variance matching sigma^2.
  const wIdeal = Math.sqrt(4 * sigma * sigma + 1);
  let wl = Math.floor(wIdeal);
  if ((wl & 1) === 0) wl--;
  if (wl < 1) wl = 1;
  const wu = wl + 2;
  const m = Math.round((12 * sigma * sigma - 3 * wl * wl - 12 * wl - 9) / (-4 * wl - 4));
  const r0 = ((0 < m ? wl : wu) - 1) >> 1;
  const r1 = ((1 < m ? wl : wu) - 1) >> 1;
  const r2 = ((2 < m ? wl : wu) - 1) >> 1;
  boxPass(mass, out, n, r0);
  boxPass(out, tmpBuf, n, r1);
  boxPass(tmpBuf, out, n, r2);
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
