import { RELIEF } from "./geometry.js";
// The mesh and inverse transport stay on the GPU between frames. The camera
// uses the same orthographic projection as the sampler's canvas overlay.
const vertex = `#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec2 slope;
layout(location=2) in vec2 latent;
uniform vec4 camera;
uniform float offsetX;
uniform vec4 viewport;
uniform bool dots;
out float height;
out float shade;
out vec2 grid;
uniform vec2 extent;
out vec2 uv;
void main(){
  vec2 right=camera.xy, front=vec2(right.y,-right.x);
  float depth=dot(position.xy,front);
  height=position.z;
  grid=latent;
  uv=.5+.5*position.xy/extent;
  float y=depth*camera.z - ${RELIEF}*height*camera.w;
  float distanceToEye=depth*camera.w + ${RELIEF}*height*camera.z;
  gl_Position=vec4(offsetX+dot(position.xy,right)*viewport.x,viewport.z-y*viewport.y,-distanceToEye/4.,1.);
  if(dots){
    gl_PointSize=2.*(slope.x*viewport.w+1.);
    shade=gl_PointSize;
    return;
  }
  vec3 normal=normalize(vec3(slope,1.));
  shade=.79+.3*dot(normal,vec3(.53*right+.3*front,.8));
}`;

const fragment = `#version 300 es
precision highp float;
in float height;
in float shade;
in vec2 grid;
in vec2 uv;
uniform sampler2D partitionMap;
uniform bool cells;
// Colours are 0 to 255, set from the active palette.
uniform vec3 low;
uniform vec3 high;
uniform vec3 shadow;
uniform vec3 lines;
uniform vec3 cell;
uniform vec3 draw;
uniform vec3 paper;
uniform bool dots;
uniform bool showGrid;
uniform bool rim;
uniform float rimCut;
uniform vec4 viewport;
uniform float opacity;
out vec4 color;
float coverage(float z) {
  float slope=length(vec2(dFdx(z),dFdy(z)));
  float level=log2(max(1e-12,slope*viewport.w*19.));
  float stepSize=exp2(floor(level));
  float nearest=round(z/stepSize);
  float d=abs(z-nearest*stepSize)/max(slope,1e-12);
  float strength=mod(nearest,2.)==0.?1.:1.-fract(level);
  return clamp(viewport.w*(nearest==0.?.85:.58)+.5-d,0.,1.)*strength;
}
void main(){
  if(dots){
    float edge=(length(gl_PointCoord-.5)-.5)*shade+1.;
    float a=.69*(1.-smoothstep(-.25,.85,edge));
    color=vec4(mix(draw,paper,smoothstep(-.85,.1,edge))*a/255.,a);
    return;
  }
  // Look through the near walls and the near rim, onto the valley floor.
  if(rim!=(height>rimCut) || !gl_FrontFacing)discard;
  // Deep ground takes the strong tint. The rim fades to paper.
  float m=clamp(1.-height,0.,1.);
  vec3 base=mix(low,high,m);
  // One contour per nat of energy (or per 10% density step), with a constant width in pixels.
  float delta=abs(height*10.-round(height*10.))/max(1e-5,fwidth(height*10.));
  float ends=smoothstep(.03,.05,height)*(1.-smoothstep(.9,.96,height));
  float band=1.-.3*ends*(1.-smoothstep(.5*viewport.w,.5*viewport.w+1.,delta));
  float edgeFade=smoothstep(0.,.06,min(min(uv.x,1.-uv.x),min(uv.y,1.-uv.y)));
  float gridFade=rimCut>.96?edgeFade:min(1.,m*4.);
  float a=showGrid?max(coverage(grid.x),coverage(grid.y))*gridFade*.5:0.;
  // The same tint as the raster in surface.js.
  vec3 surface=mix(shadow,base,clamp((shade-.55)/.45,0.,1.))*band;
  if(cells)surface=mix(surface,cell,texture(partitionMap,uv).a);
  color=vec4(mix(surface*opacity,lines,a)/255.,a+(1.-a)*opacity);
}`;

function program(gl) {
  const result = gl.createProgram();
  for (const [type, source] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(result, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(result);
  if (!gl.getProgramParameter(result, gl.LINK_STATUS)) {
    console.warn("Atlas terrain shader", gl.getProgramInfoLog(result));
    return null;
  }
  gl.useProgram(result);
  return (name) => gl.getUniformLocation(result, name);
}

// Keep extra rows and columns around narrow peaks. Using the same cuts
// along an entire axis keeps adjacent triangles watertight.
export function meshIndices(z, n, moving) {
  const stride = moving ? Math.ceil(n / 100) : 1;
  const cuts = () => Uint8Array.from({ length: n }, (_, i) => +(i % stride === 0 || i === n - 1));
  const rows = cuts(),
    cols = cuts();
  if (stride > 1) {
    for (let j = 1; j < n - 1; j++)
      for (let i = 1; i < n - 1; i++) {
        const k = j * n + i;
        if (Math.abs(z[k - 1] + z[k + 1] - 2 * z[k]) > 0.015) cols[i] = 1;
        if (Math.abs(z[k - n] + z[k + n] - 2 * z[k]) > 0.015) rows[j] = 1;
      }
  }
  const axes = (cuts) => Array.from(cuts.keys()).filter((i) => cuts[i]);
  const xs = axes(cols),
    ys = axes(rows);
  const faces = new Uint32Array(6 * (xs.length - 1) * (ys.length - 1));
  let at = 0;
  for (let j = 1; j < ys.length; j++)
    for (let i = 1; i < xs.length; i++) {
      const k = ys[j - 1] * n + xs[i - 1],
        right = xs[i] - xs[i - 1],
        down = (ys[j] - ys[j - 1]) * n;
      faces[at++] = k;
      faces[at++] = k + right;
      faces[at++] = k + down;
      faces[at++] = k + right;
      faces[at++] = k + down + right;
      faces[at++] = k + down;
    }
  return faces;
}

// Pixels per CSS pixel while the camera moves. A software renderer or a weak
// GPU cannot fill a Retina plot 60 times a second, so give up resolution until
// the motion is smooth. A still camera always gets the full `best`.
export function pacer(slow = 26, floor = 0.75) {
  let share = 1,
    last = 0,
    gaps = [];
  return function ratio(best, moving, now) {
    if (!moving) {
      last = 0;
      gaps = [];
      return best;
    }
    if (last) gaps.push(now - last);
    last = now;
    // The median ignores a lone hitch, such as a new posterior or a hidden tab.
    if (gaps.length === 7) {
      if (gaps.sort((a, b) => a - b)[3] > slow) share *= 0.7;
      gaps = [];
    }
    return Math.max(Math.min(best, floor), best * share);
  };
}

export function terrainGL(canvas, onLoss) {
  const gl = canvas.getContext("webgl2", { failIfMajorPerformanceCaveat: true, antialias: true });
  if (!gl) return null;
  const uniform = program(gl);
  if (!uniform) return null;
  canvas.addEventListener("webglcontextlost", onLoss);
  // Draw all particles in one pass above the surface. Keep their buffers
  // separate so rotation only changes the camera uniforms.
  const particles = gl.createVertexArray(),
    samplesBuffer = gl.createBuffer();
  const dots = uniform("dots");
  gl.bindVertexArray(particles);
  gl.bindBuffer(gl.ARRAY_BUFFER, samplesBuffer);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
  gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
  gl.enableVertexAttribArray(0);
  gl.enableVertexAttribArray(1);
  gl.bindVertexArray(null);
  const cells = uniform("cells"),
    extent = uniform("extent");
  const map = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, map);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  let previousMask;
  const position = gl.createBuffer(),
    latent = gl.createBuffer(),
    // One index buffer for the still camera and one for the moving camera, so
    // starting or stopping a turn never rebuilds the mesh.
    meshes = [gl.createBuffer(), gl.createBuffer()],
    counts = [0, 0];
  gl.bindBuffer(gl.ARRAY_BUFFER, position);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
  gl.enableVertexAttribArray(0);
  gl.enableVertexAttribArray(1);
  gl.bindBuffer(gl.ARRAY_BUFFER, latent);
  gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
  gl.enable(gl.DEPTH_TEST);
  const offsetX = uniform("offsetX"),
    camera = uniform("camera"),
    viewport = uniform("viewport"),
    inks = [
      ["low", "low"],
      ["high", "high"],
      ["shadow", "shadow"],
      ["grid", "lines"],
      ["cell", "cell"],
      ["draw", "draw"],
      ["paper", "paper"],
    ].map(([key, name]) => [key, uniform(name)]),
    alpha = uniform("opacity"),
    showGrid = uniform("showGrid"),
    rim = uniform("rim"),
    rimCut = uniform("rimCut");
  const pace = pacer();
  let previous, previousGrid, previousCloud, pointCount;
  return function paint({
    z,
    n,
    dx,
    dy,
    c,
    s,
    u,
    v,
    base,
    center,
    scale,
    W,
    H,
    colors,
    grid,
    opacity,
    moving,
    cloud,
    mask,
    density,
  }) {
    if (mask && mask !== previousMask) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, mask);
      previousMask = mask;
    }
    gl.uniform1i(cells, !!mask);
    gl.uniform2f(extent, dx, dy);
    if (previous !== z) {
      const data = new Float32Array(5 * n * n);
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const k = j * n + i;
          data[5 * k] = dx * ((2 * (i + 0.5)) / n - 1);
          data[5 * k + 1] = dy * ((2 * (j + 0.5)) / n - 1);
          data[5 * k + 2] = z[k];
          data[5 * k + 3] = ((z[k + (i < n - 1 ? 1 : 0)] - z[k - (i ? 1 : 0)]) * n) / (4 * dx);
          data[5 * k + 4] = ((z[k + (j < n - 1 ? n : 0)] - z[k - (j ? n : 0)]) * n) / (4 * dy);
        }
      gl.bindBuffer(gl.ARRAY_BUFFER, position);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    }
    if (previous !== z) {
      counts.fill(0);
      previous = z;
    }
    const mesh = +moving;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, meshes[mesh]);
    if (!counts[mesh]) {
      const faces = meshIndices(z, n, moving);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
      counts[mesh] = faces.length;
    }
    const show = grid?.length === n * n * 2;
    if (show && previousGrid !== grid) {
      // Inverse maps live at vertices. Heights live at cell centres.
      const uv = new Float32Array(grid.length);
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const a = ((i + 0.5) * (n - 1)) / n,
            b = ((j + 0.5) * (n - 1)) / n;
          const x = Math.floor(a),
            y = Math.floor(b),
            f = a - x,
            g = b - y;
          for (let axis = 0; axis < 2; axis++) {
            const k = 2 * (x + y * n) + axis,
              q = k + 2 * n;
            uv[2 * (i + j * n) + axis] =
              ((1 - f) * grid[k] + f * grid[k + 2]) * (1 - g) + ((1 - f) * grid[q] + f * grid[q + 2]) * g;
          }
        }
      gl.bindBuffer(gl.ARRAY_BUFFER, latent);
      gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
      previousGrid = grid;
    }
    if (show) gl.enableVertexAttribArray(2);
    else gl.disableVertexAttribArray(2);
    const ratio = pace(Math.min(2, window.devicePixelRatio || 1), moving, performance.now());
    const width = Math.round(W * ratio),
      height = Math.round(H * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      canvas.style.height = H + "px";
      gl.viewport(0, 0, width, height);
    }
    gl.uniform1f(offsetX, (2 * center) / W - 1);
    gl.uniform4f(camera, c, s, u, v);
    gl.uniform4f(viewport, (2 * scale) / W, (2 * scale) / H, 1 - (2 * base) / H, ratio);
    for (const [name, at] of inks) gl.uniform3fv(at, colors[name]);
    gl.uniform1i(showGrid, show);
    gl.uniform1f(alpha, opacity);
    gl.uniform1f(rimCut, density ? 0.999 : 0.93);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    // The rim goes first and leaves no depth, so the valleys draw over it.
    for (const pass of [1, 0]) {
      gl.uniform1i(rim, pass);
      gl.depthMask(!pass);
      gl.drawElements(gl.TRIANGLES, counts[mesh], gl.UNSIGNED_INT, 0);
    }
    if (!cloud) return;
    gl.bindVertexArray(particles);
    if (previousCloud !== cloud) {
      gl.bindBuffer(gl.ARRAY_BUFFER, samplesBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, cloud, gl.DYNAMIC_DRAW);
      pointCount = cloud.length / 4;
      previousCloud = cloud;
    }
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform1i(dots, true);
    gl.drawArrays(gl.POINTS, 0, pointCount);
    gl.uniform1i(dots, false);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.bindVertexArray(null);
  };
}
