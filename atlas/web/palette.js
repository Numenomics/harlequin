// The plot palette. styles.css holds every colour. This module resolves the
// active theme's values for the 2D canvases, the raster and the WebGL shader.
const probe = document.createElement("canvas").getContext("2d");

export function readPalette() {
  const style = getComputedStyle(document.documentElement);
  // A canvas turns any opaque CSS colour into #rrggbb, so callers can append an alpha byte.
  const hex = (name) => {
    probe.fillStyle = style.getPropertyValue(name).trim();
    return probe.fillStyle;
  };
  const rgb = (color) => [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
  const paper = hex("--num-sheet"),
    ink = hex("--num-ink"),
    dim = hex("--num-muted"),
    plum = hex("--num-plum"),
    moss = hex("--num-moss"),
    copper = hex("--num-copper"),
    clay = hex("--num-clay");
  return {
    paper,
    ink,
    dim,
    plum,
    moss,
    copper,
    clay,
    contour: hex("--plot-contour"),
    hpd: {
      0.99: hex("--plot-hpd-99"),
      0.95: hex("--plot-hpd-95"),
      0.8: hex("--plot-hpd-80"),
      0.5: hex("--plot-hpd-50"),
    },
    // One entry per Ink in rust/src/scene.rs: primary, secondary, ghost,
    // accept, reject, focus, frame, field. The Geometry key covers the last two.
    scene: [clay, ink, dim, moss, clay, copper, ink, ink],
    // RGB triplets, 0 to 255, for the 3D surface and what is drawn on it.
    surface: {
      low: rgb(hex("--plot-low")),
      high: rgb(hex("--plot-high")),
      shadow: rgb(hex("--plot-shadow")),
      grid: rgb(ink),
      cell: rgb(copper),
      draw: rgb(plum),
      paper: rgb(paper),
    },
  };
}
