import { gridLayer } from "./transport.js";
// Orthographic camera. Both the rasterizer and sampler use the same bilinear
// height field. Coordinates on the plate run from -1 to 1 along each axis.
export function surface(raw, n, equal, log) {
  const [l, r, b, t] = raw.subarray(n * n);
  const span = Math.max(r - l, t - b);
  const dx = equal ? (r - l) / span : 1,
    dy = equal ? (t - b) / span : 1;
  const z = Float32Array.from(raw.subarray(0, n * n), (v) =>
    log ? Math.log1p(1000 * Math.exp(v)) / Math.log1p(1000) : Math.exp(v),
  );
  const gx = n / (2 * dx),
    gy = n / (2 * dy);
  function height(x, y) {
    const a = Math.min(n - 1.001, Math.max(0, (x + dx) * gx - 0.5));
    const b = Math.min(n - 1.001, Math.max(0, (y + dy) * gy - 0.5));
    const i = Math.floor(a),
      j = Math.floor(b),
      k = j * n + i;
    const u = a - i,
      v = b - j;
    return (z[k] + (z[k + 1] - z[k]) * u) * (1 - v) + (z[k + n] + (z[k + n + 1] - z[k + n]) * u) * v;
  }
  const plate = document.createElement("canvas");
  const ctx = plate.getContext("2d");
  const spacing = [(r - l) / n, (t - b) / n];
  const contains = ([a, beta]) => a >= l && a <= r && beta >= b && beta <= t;
  function elevation([a, beta]) {
    if (a < l || a > r || beta < b || beta > t) return 0;
    return height((((a - l) * 2) / (r - l) - 1) * dx, (((beta - b) * 2) / (t - b) - 1) * dy);
  }
  let previous,
    previousGrid,
    previousSamples = null,
    cloud,
    frame,
    texture,
    meshLayer,
    image,
    mask;
  let previousCells = [];
  // Rasterize the partition in parameter coordinates. Each visible surface
  // pixel then samples its own cell, including steep and folded boundaries.
  function partition(cells) {
    if (!cells.length) return null;
    const side = 512;
    if (!texture) {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = side;
      texture = canvas.getContext("2d", { willReadFrequently: true });
    }
    texture.clearRect(0, 0, side, side);
    for (const { v, alpha } of cells) {
      const x = ((v[0] - l) * side) / (r - l),
        y = ((v[1] - b) * side) / (t - b);
      const w = ((v[2] - v[0]) * side) / (r - l),
        h = ((v[3] - v[1]) * side) / (t - b);
      texture.globalAlpha = alpha * 0.72;
      texture.fillRect(x, y, w, h);
      texture.globalAlpha = 0.6;
      texture.strokeRect(x, y, w, h);
    }
    return texture.getImageData(0, 0, side, side);
  }
  return function camera(W, H, yaw, tilt, dark, cells, grid, moving, gpu, opacity, draws, zoom) {
    const samples = gpu && moving && draws?.max > 0 ? draws.samples : null;
    const key = [W, H, yaw, tilt, dark, moving, !!gpu, opacity, zoom.scale, zoom.x, zoom.y].join();
    const sameCells =
      cells === previousCells ||
      (cells.length === previousCells.length &&
        cells.every(
          ({ v, alpha }, i) => alpha === previousCells[i].alpha && v.every((x, j) => x === previousCells[i].v[j]),
        ));
    if (previous === key && previousGrid === grid && previousSamples === samples && sameCells) return frame;
    if (!sameCells) mask = partition(cells);
    previousCells = cells;
    previousGrid = grid;
    previous = key;
    const c = Math.cos(yaw),
      s = Math.sin(yaw),
      u = Math.sin(tilt),
      v = Math.cos(tilt);
    // Fit the whole bounding cylinder, including the peak, at every azimuth.
    const radius = Math.hypot(dx, dy),
      lift = 0.86 * v;
    const scale = zoom.scale * 0.94 * Math.min(W / (2 * radius), H / (2 * radius * u + lift));
    const center = W * (0.5 + zoom.x);
    const base = H * (0.5 + zoom.y) + (scale * lift) / 2;
    const project = ([a, beta], h = elevation([a, beta])) => {
      const x = (((a - l) * 2) / (r - l) - 1) * dx,
        y = (((beta - b) * 2) / (t - b) - 1) * dy;

      return [center + scale * (x * c + y * s), base + scale * ((x * s - y * c) * u - h * lift)];
    };
    if (gpu) {
      if (previousSamples !== samples || frame?.width !== W) {
        previousSamples = samples;
        cloud = null;
        if (samples) {
          const data = new Float32Array((samples.length / 3) * 4);
          let at = 0;
          for (let i = 0; i < samples.length; i += 3) {
            const x = samples[i],
              y = samples[i + 1],
              weight = samples[i + 2];
            if (!(weight > 0) || !contains([x, y])) continue;
            data[at++] = (((x - l) * 2) / (r - l) - 1) * dx;
            data[at++] = (((y - b) * 2) / (t - b) - 1) * dy;
            data[at++] = elevation([x, y]);
            data[at++] = (W < 490 ? 1.65 : 2.4) * (0.4 + 0.6 * Math.sqrt(weight / draws.max));
          }
          cloud = data.subarray(0, at);
        }
      }
      gpu({ z, n, dx, dy, c, s, u, v, base, center, scale, W, H, dark, grid, opacity, moving, cloud, mask });
      frame = { project, elevation, spacing, contains, width: W, cloud };
      return frame;
    }
    // Bound the pixel cost while turning. A stationary camera gets a
    // supersampled raster, reused while the sampler keeps stepping.
    const ratio = moving ? Math.min(1.25, Math.sqrt((grid ? 280000 : 420000) / (W * H))) : Math.min(1.5, 1100 / W);
    const w = Math.round(W * ratio),
      h = Math.round(H * ratio);
    if (plate.width !== w || plate.height !== h) {
      plate.width = w;
      plate.height = h;
      meshLayer = null;
      image = null;
    }
    image ??= ctx.createImageData(w, h);
    const pixels = image.data;
    pixels.fill(0);
    const layer = grid?.length === 2 * n * n ? (meshLayer ??= gridLayer(w, h)) : null;
    layer?.reset(grid, n, ratio);
    const steps = Math.max(n, Math.ceil(2 * radius * scale * ratio * u));
    // Scan front to back in each column. Only paint above the visible horizon.
    for (let i = 0; i < w; i++) {
      const across = (i - center * ratio) / (scale * ratio);
      let edge = h,
        last = 0,
        lastRow = 0;
      for (let j = 0; j <= steps; j++) {
        const depth = radius * (1 - (2 * j) / steps);
        const x = across * c + depth * s,
          y = across * s - depth * c;
        if (Math.abs(x) > dx || Math.abs(y) > dy) continue;
        const z0 = height(x, y);
        const floor = (base + scale * depth * u) * ratio;
        const exactRow = floor - scale * ratio * lift * z0;
        const row = Math.max(0, Math.round(exactRow));
        if (row < edge) {
          const ax = (height(x + 1 / gx, y) - z0) * gx,
            ay = (height(x, y + 1 / gy) - z0) * gy;
          const light = (0.8 + 0.53 * (ax * c + ay * s) + 0.3 * (ax * s - ay * c)) / Math.sqrt(1 + ax * ax + ay * ay);
          const shade = 0.79 + 0.3 * light;
          const first = edge === h;
          const end = first ? Math.min(h, Math.round(floor) + 1) : edge;
          for (let k = row; k < end; k++) {
            const fraction = first ? 0 : Math.min(1, Math.max(0, (k + 0.5 - exactRow) / (lastRow - exactRow)));
            const q = z0 + (last - z0) * fraction;
            if (layer) {
              const d = (fraction * 2 * radius) / steps;
              layer.sample(k * w + i, ((x + d * s) / dx + 1) / 2, ((y - d * c) / dy + 1) / 2, q);
            }
            const band = q > 0.03 && Math.abs(q * 10 - Math.round(q * 10)) < 0.055;
            const ink = shade * (band ? 0.65 : 1),
              p = 4 * (k * w + i);
            const m = Math.sqrt(q);
            pixels[p] = (dark ? 42 + 78 * m : 211 - 198 * m) * ink;
            pixels[p + 1] = (dark ? 82 + 136 * m : 231 - 126 * m) * ink;
            pixels[p + 2] = (dark ? 75 + 109 * m : 219 - 130 * m) * ink;
            pixels[p + 3] = 255;
            if (mask) {
              const u0 = Math.min(mask.width - 1, Math.floor(((x / dx + 1) * mask.width) / 2));
              const v0 = Math.min(mask.height - 1, Math.floor(((y / dy + 1) * mask.height) / 2));
              const a = mask.data[4 * (v0 * mask.width + u0) + 3] / 255;
              pixels[p] += (225 - pixels[p]) * a;
              pixels[p + 1] += (153 - pixels[p + 1]) * a;
              pixels[p + 2] += (44 - pixels[p + 2]) * a;
            }
          }
          edge = row;
        }
        lastRow = exactRow;
        last = z0;
      }
    }
    const mesh = layer?.paint(dark);
    ctx.putImageData(image, 0, 0);
    frame = { plate, mesh, project, elevation, spacing, contains };
    return frame;
  };
}
