// Record the inverse transform at the visible intersection of each camera
// ray. Hidden lines must not be drawn over the near side of a peak.
// Cache the dyadic grid spacings used by both axes at every pixel.
const powers = Float64Array.from({ length: 256 }, (_, i) => 2 ** (i - 128));
export function gridLayer(w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(w, h);
  const pixels = image.data;
  let values, n, ratio;
  function reset(grid, size, scale) {
    values = grid;
    n = size;
    ratio = scale;
    coords.fill(NaN);
    fade.fill(0);
    pixels.fill(0);
  }
  const fade = new Uint8Array(w * h);
  const coords = new Float32Array(2 * w * h);
  function sample(pixel, u, v, height) {
    // The grid fades out on the rim, where the density vanishes.
    fade[pixel] = 255 * Math.min(1, Math.max(0, 1 - height) * 4);
    const x = Math.min(n - 1.00001, Math.max(0, u * (n - 1)));
    const y = Math.min(n - 1.00001, Math.max(0, v * (n - 1)));
    const i = Math.floor(x),
      j = Math.floor(y),
      a = x - i,
      b = y - j;
    for (let k = 0; k < 2; k++) {
      const p = 2 * (j * n + i) + k,
        q = p + 2 * n;
      coords[2 * pixel + k] =
        ((1 - a) * values[p] + a * values[p + 2]) * (1 - b) + ((1 - a) * values[q] + a * values[q + 2]) * b;
    }
  }
  // Estimate the distance to the closest grid line in screen pixels. Take
  // the smaller one-sided derivative at silhouettes to ignore depth jumps.
  function coverage(i) {
    const z = coords[i];
    const du = Math.min(Math.abs(coords[i - 2] - z), Math.abs(coords[i + 2] - z));
    const dv = Math.min(Math.abs(coords[i - 2 * w] - z), Math.abs(coords[i + 2 * w] - z));
    const gradient = Math.sqrt(du * du + dv * dv);
    if (!(gradient > 0 && Number.isFinite(gradient))) return 0;
    // At severe warps a uniform lattice either disappears into a single
    // stripe or aliases. Blend nested powers of two so each visible line
    // is still a constant of the fitted coordinate, even during rotation.
    const level = Math.log2(gradient * ratio * 19);
    const exponent = Math.floor(level);
    const step = powers[128 + exponent] ?? 2 ** exponent;
    const line = Math.round(z / step);
    const distance = Math.abs(z - line * step) / gradient;
    const strength = line % 2 === 0 ? 1 : 1 - (level - exponent);
    const width = ratio * (line === 0 ? 0.85 : 0.58);
    return Math.max(0, Math.min(1, width + 0.5 - distance)) * strength;
  }
  function paint(ink) {
    for (let i = w + 1; i < w * (h - 1) - 1; i++) {
      if (!fade[i]) continue;
      const a = (Math.max(coverage(2 * i), coverage(2 * i + 1)) * fade[i]) / 255;
      if (!a) continue;
      pixels[4 * i] = ink[0];
      pixels[4 * i + 1] = ink[1];
      pixels[4 * i + 2] = ink[2];
      pixels[4 * i + 3] = Math.round(128 * a);
    }
    ctx.putImageData(image, 0, 0);
    return canvas;
  }
  return { reset, sample, paint };
}
