/*
 * Metal: a polished, slowly flowing liquid metal drawn into any shape, with WebGL2.
 * Adapted from RefreshUI Metal Button (https://refreshui.com/metal-button/).
 * Every metal element on a page shares one WebGL2 context and one frame loop;
 * off-screen and hidden-tab elements draw nothing.
 */

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const BLUR = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uSize;
uniform vec2 uDir;
uniform float uSigma;
uniform int uAlpha;
out vec4 outColor;
void main() {
  vec2 uv = gl_FragCoord.xy / uSize;
  float r = ceil(uSigma * 2.5);
  float acc = 0.0, sum = 0.0;
  for (float i = -40.0; i <= 40.0; i += 1.0) {
    if (abs(i) > r) continue;
    float w = exp(-0.5 * i * i / (uSigma * uSigma));
    vec4 t = texture(uTex, uv + uDir * i / uSize);
    acc += (uAlpha == 1 ? t.a : t.r) * w;
    sum += w;
  }
  outColor = vec4(acc / sum, 0.0, 0.0, 1.0);
}`;

const MATERIAL = `#version 300 es
precision highp float;
uniform sampler2D uMask;
uniform sampler2D uSoft;
uniform vec2 uSize;
uniform float uTime;
uniform vec2 uTilt;
uniform vec3 uSky;
uniform vec3 uGround;
uniform float uBands;
uniform float uFlow;
uniform float uSplit;
uniform float uRelief;
uniform float uLift;
uniform float uEdge;
out vec4 outColor;

float hash(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}
float field(vec2 p) {
  return 0.62 * noise(p) + 0.28 * noise(p * 2.07 + 5.3) + 0.1 * noise(p * 4.13 + 1.7);
}

vec2 studio(float x, float aa) {
  x = fract(x);
  float v = mix(0.98, 0.8, smoothstep(0.0, 0.4, x));
  float floorOf = smoothstep(0.4 - aa, 0.4 + aa, x) * (1.0 - smoothstep(0.88 - aa, 0.88 + aa, x));
  v = mix(v, 0.08, smoothstep(0.4 - aa, 0.4 + aa, x));
  v = mix(v, mix(0.16, 0.62, smoothstep(0.43, 0.6, x)), smoothstep(0.425 - aa, 0.425 + aa, x));
  v = mix(v, 0.3, smoothstep(0.6, 0.8, x));
  float strip = smoothstep(0.8 - aa, 0.8 + aa, x) * (1.0 - smoothstep(0.835 - aa, 0.835 + aa, x));
  v = mix(v, 0.95, strip);
  v = mix(v, 0.98, smoothstep(0.84, 1.0, x));
  return vec2(v, floorOf * (1.0 - strip));
}

vec3 lit(float x, float aa) {
  vec2 s = studio(x, aa);
  vec3 tint = mix(uSky, uGround, s.y);
  vec3 c = tint * s.x * 1.12;
  return mix(c, vec3(1.0), smoothstep(0.86, 1.0, s.x) * 0.55);
}

void main() {
  vec2 px = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y);
  vec2 uv = px / uSize;
  float cover = texture(uMask, uv).a;
  if (cover <= 0.001) {
    outColor = vec4(0.0);
    return;
  }
  vec2 e = 1.0 / uSize;
  float h = texture(uSoft, uv).r;
  float hx = texture(uSoft, uv + vec2(e.x, 0.0)).r - texture(uSoft, uv - vec2(e.x, 0.0)).r;
  float hy = texture(uSoft, uv + vec2(0.0, e.y)).r - texture(uSoft, uv - vec2(0.0, e.y)).r;
  vec3 n = normalize(vec3(-hx * uRelief, hy * uRelief, 1.0));

  vec2 p = vec2(px.x / uSize.y, uv.y);
  float flow = (field(p * 1.7 + vec2(uTime * 0.16, -uTime * 0.1)) - 0.5) * uFlow;
  float bend = 1.0 - 0.75 * uEdge;
  float x = (uv.y + (uv.x - 0.5) * uTilt.x * 0.22) * 0.55 + (n.x * 0.16 - n.y * 0.42) * bend + flow + uTilt.y * 0.12 - uTime * 0.035 + 0.18;
  x *= uBands;
  float aa = fwidth(x) * 0.7 + 0.0015;
  float split = uSplit * (0.004 + 0.05 * length(n.xy));
  vec3 c = vec3(lit(x + split, aa).r, lit(x, aa).g, lit(x - split, aa).b);

  c = mix(c, 0.6 + 0.38 * c, uLift);
  c = max(c, uEdge * 0.26 * mix(uSky, vec3(1.0), 0.35));
  c += uEdge * 0.1 * smoothstep(0.6, 1.0, uv.y) * mix(uGround, vec3(1.0), 0.5);

  vec3 l = normalize(vec3(uTilt.x * 0.9, -uTilt.y * 0.9, 1.0));
  float glint = pow(max(dot(n, l), 0.0), 40.0) * smoothstep(0.08, 0.5, length(n.xy));
  c += glint * 0.5;

  c *= mix(mix(0.6, 0.74, uEdge), 1.0, smoothstep(0.3, 0.8, h));
  c = clamp(c, 0.0, 1.0) + (hash(px + uTime) - 0.5) / 255.0;
  outColor = vec4(c * cover, cover);
}`;

interface ProgramHandle {
  p: WebGLProgram;
  u: (name: string) => WebGLUniformLocation | null;
}

interface RenderTargetHandle {
  tex: WebGLTexture;
  fb: WebGLFramebuffer;
  w: number;
  h: number;
}

interface MetalInstance {
  tick: (dt: number) => boolean;
  drop: () => void;
  refresh: () => void;
}

let gl: WebGL2RenderingContext | null | undefined;
let glCanvas: HTMLCanvasElement | undefined;
let lost = false;
let programs: { blur: ProgramHandle; metal: ProgramHandle } | undefined;
let quad: WebGLBuffer | null = null;
let floats = false;
const instances = new Set<MetalInstance>();
let loop = 0;
let last = 0;

function compile(ctx: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = ctx.createShader(type);
  if (!shader) throw new Error('metal: createShader failed');
  ctx.shaderSource(shader, source);
  ctx.compileShader(shader);
  if (!ctx.getShaderParameter(shader, ctx.COMPILE_STATUS)) {
    throw new Error(ctx.getShaderInfoLog(shader) || 'metal: shader compile error');
  }
  return shader;
}

function link(ctx: WebGL2RenderingContext, fragment: string): ProgramHandle {
  const p = ctx.createProgram();
  if (!p) throw new Error('metal: createProgram failed');
  ctx.attachShader(p, compile(ctx, ctx.VERTEX_SHADER, VERT));
  ctx.attachShader(p, compile(ctx, ctx.FRAGMENT_SHADER, fragment));
  ctx.bindAttribLocation(p, 0, 'aPos');
  ctx.linkProgram(p);
  if (!ctx.getProgramParameter(p, ctx.LINK_STATUS)) {
    throw new Error(ctx.getProgramInfoLog(p) || 'metal: program link error');
  }
  const at = new Map<string, WebGLUniformLocation | null>();
  return {
    p,
    u: (name: string) => {
      if (at.has(name)) return at.get(name) ?? null;
      const loc = ctx.getUniformLocation(p, name);
      at.set(name, loc);
      return loc;
    },
  };
}

function context(): WebGL2RenderingContext | null {
  if (gl !== undefined && !lost) return gl;
  if (!glCanvas) {
    glCanvas = document.createElement('canvas');
    glCanvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      lost = true;
      for (const i of instances) i.drop();
    });
    glCanvas.addEventListener('webglcontextrestored', () => {
      lost = false;
      gl = undefined;
      for (const i of instances) i.refresh();
    });
  }
  gl =
    (glCanvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
    }) as WebGL2RenderingContext | null) || null;
  if (!gl) return null;
  try {
    programs = { blur: link(gl, BLUR), metal: link(gl, MATERIAL) };
  } catch {
    gl = null;
    return null;
  }
  floats = Boolean(
    gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
  );
  quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  return gl;
}

function createTexture(ctx: WebGL2RenderingContext, w: number, h: number, soft: boolean): WebGLTexture {
  const t = ctx.createTexture();
  if (!t) throw new Error('metal: createTexture failed');
  ctx.bindTexture(ctx.TEXTURE_2D, t);
  if (soft && floats) {
    ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA16F, w, h, 0, ctx.RGBA, ctx.HALF_FLOAT, null);
  } else {
    ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA, w, h, 0, ctx.RGBA, ctx.UNSIGNED_BYTE, null);
  }
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, ctx.LINEAR);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MAG_FILTER, ctx.LINEAR);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  return t;
}

function createTarget(ctx: WebGL2RenderingContext, w: number, h: number): RenderTargetHandle {
  const tex = createTexture(ctx, w, h, true);
  const fb = ctx.createFramebuffer();
  if (!fb) throw new Error('metal: createFramebuffer failed');
  ctx.bindFramebuffer(ctx.FRAMEBUFFER, fb);
  ctx.framebufferTexture2D(ctx.FRAMEBUFFER, ctx.COLOR_ATTACHMENT0, ctx.TEXTURE_2D, tex, 0);
  return { tex, fb, w, h };
}

function freeTarget(ctx: WebGL2RenderingContext | null | undefined, t: RenderTargetHandle | null) {
  if (!t || !ctx) return;
  ctx.deleteTexture(t.tex);
  ctx.deleteFramebuffer(t.fb);
}

function drawQuad(ctx: WebGL2RenderingContext, program: ProgramHandle) {
  ctx.useProgram(program.p);
  ctx.bindBuffer(ctx.ARRAY_BUFFER, quad);
  ctx.enableVertexAttribArray(0);
  ctx.vertexAttribPointer(0, 2, ctx.FLOAT, false, 0, 0);
  ctx.drawArrays(ctx.TRIANGLE_STRIP, 0, 4);
}

let probe: CanvasRenderingContext2D | null = null;
function rgb(colour: string): [number, number, number] {
  probe ??= document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  if (!probe) return [0.9, 0.9, 0.9];
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = '#000';
  probe.fillStyle = colour || '#000';
  probe.fillRect(0, 0, 1, 1);
  const d = probe.getImageData(0, 0, 1, 1).data;
  return [d[0] / 255, d[1] / 255, d[2] / 255];
}

function frame(now: number) {
  loop = 0;
  const dt = Math.min(0.064, (now - last) / 1000);
  last = now;
  let again = false;
  for (const i of instances) again = i.tick(dt) || again;
  if (again) loop = requestAnimationFrame(frame);
}

function wake() {
  if (loop) return;
  last = performance.now();
  loop = requestAnimationFrame(frame);
}

interface MetalSurfaceOptions {
  prefix: string;
  shape: (ctx: CanvasRenderingContext2D, scale: number) => void;
  bevel: () => number;
  lift?: () => number;
  edge?: () => number;
  quiet?: () => boolean;
  pose?: number;
}

export function attachMetalSurface(
  root: HTMLElement,
  canvas: HTMLCanvasElement,
  {
    prefix,
    shape,
    bevel,
    lift = () => 0,
    edge = () => 0,
    quiet = () => false,
    pose = 2.4,
  }: MetalSurfaceOptions
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return {
      refresh() {},
      lean() {},
      destroy() {},
    };
  }

  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const abort = new AbortController();
  const on: AddEventListenerOptions = { signal: abort.signal, passive: true };
  const mask = document.createElement('canvas');

  let maskTex: WebGLTexture | null = null;
  let soft: RenderTargetHandle | null = null;
  let pass: RenderTargetHandle | null = null;
  let shaped = false;
  let w = 0;
  let h = 0;
  let s = {
    sky: [0.9, 0.91, 0.92] as [number, number, number],
    ground: [0.55, 0.57, 0.61] as [number, number, number],
    bands: 1,
    flow: 0.35,
    split: 0,
    relief: 1,
    speed: 1,
    lift: 0,
    edge: 1,
  };
  let t = pose;
  let seen = true;
  let dirty = true;
  const tilt = { x: 0, y: 0, tx: 0, ty: 0 };

  function read() {
    const cs = getComputedStyle(root);
    const num = (name: string, fallback: number) => {
      const v = parseFloat(cs.getPropertyValue(`--${prefix}-${name}`));
      return Number.isFinite(v) ? v : fallback;
    };
    s = {
      sky: rgb(cs.getPropertyValue(`--${prefix}-sky`).trim()),
      ground: rgb(cs.getPropertyValue(`--${prefix}-ground`).trim()),
      bands: num('bands', 1),
      flow: num('flow', 0.35),
      split: num('split', 0),
      relief: num('relief', 1),
      speed: num('speed', 1),
      lift: lift(),
      edge: edge(),
    };
  }

  function fit() {
    const box = canvas.getBoundingClientRect();
    const cssW = canvas.offsetWidth;
    const cssH = canvas.offsetHeight;
    const scale = Math.min(3, Math.max(1, (cssW ? box.width / cssW : 1) * (devicePixelRatio || 1)));
    const nw = Math.max(1, Math.round(cssW * scale));
    const nh = Math.max(1, Math.round(cssH * scale));
    if (nw !== w || nh !== h) {
      w = canvas.width = mask.width = nw;
      h = canvas.height = mask.height = nh;
      shaped = false;
    }
    return scale;
  }

  const sigma = (scale: number) => Math.min(16, Math.max(0.6, bevel() * scale));

  function reshape(g: WebGL2RenderingContext) {
    if (!programs) return;
    const scale = fit();
    const m = mask.getContext('2d');
    if (!m) return;
    m.setTransform(1, 0, 0, 1, 0, 0);
    m.clearRect(0, 0, w, h);
    m.setTransform(scale, 0, 0, scale, 0, 0);
    m.fillStyle = '#fff';
    m.strokeStyle = '#fff';
    shape(m, scale);
    if (!maskTex) maskTex = g.createTexture();
    g.bindTexture(g.TEXTURE_2D, maskTex);
    g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, mask);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
    if (!soft || soft.w !== w || soft.h !== h) {
      freeTarget(g, soft);
      freeTarget(g, pass);
      soft = createTarget(g, w, h);
      pass = createTarget(g, w, h);
    }
    if (!pass || !soft) return;
    const b = programs.blur;
    g.useProgram(b.p);
    g.uniform1f(b.u('uSigma'), sigma(scale));
    g.uniform2f(b.u('uSize'), w, h);
    g.activeTexture(g.TEXTURE0);
    g.uniform1i(b.u('uTex'), 0);
    g.disable(g.BLEND);
    g.viewport(0, 0, w, h);
    g.bindFramebuffer(g.FRAMEBUFFER, pass.fb);
    g.bindTexture(g.TEXTURE_2D, maskTex);
    g.uniform1i(b.u('uAlpha'), 1);
    g.uniform2f(b.u('uDir'), 1, 0);
    drawQuad(g, b);
    g.bindFramebuffer(g.FRAMEBUFFER, soft.fb);
    g.bindTexture(g.TEXTURE_2D, pass.tex);
    g.uniform1i(b.u('uAlpha'), 0);
    g.uniform2f(b.u('uDir'), 0, 1);
    drawQuad(g, b);
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    shaped = true;
  }

  function render(): boolean {
    const g = context();
    if (!g || !programs || !glCanvas || !ctx) return false;
    if (!shaped) reshape(g);
    if (!soft) return false;
    if (glCanvas.width < w || glCanvas.height < h) {
      glCanvas.width = Math.max(glCanvas.width, w);
      glCanvas.height = Math.max(glCanvas.height, h);
    }
    const m = programs.metal;
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    g.viewport(0, 0, w, h);
    g.disable(g.BLEND);
    g.useProgram(m.p);
    g.activeTexture(g.TEXTURE0);
    g.bindTexture(g.TEXTURE_2D, maskTex);
    g.uniform1i(m.u('uMask'), 0);
    g.activeTexture(g.TEXTURE1);
    g.bindTexture(g.TEXTURE_2D, soft.tex);
    g.uniform1i(m.u('uSoft'), 1);
    g.uniform2f(m.u('uSize'), w, h);
    g.uniform1f(m.u('uTime'), t);
    g.uniform2f(m.u('uTilt'), tilt.x, tilt.y);
    g.uniform3f(m.u('uSky'), s.sky[0], s.sky[1], s.sky[2]);
    g.uniform3f(m.u('uGround'), s.ground[0], s.ground[1], s.ground[2]);
    g.uniform1f(m.u('uBands'), s.bands);
    g.uniform1f(m.u('uFlow'), s.flow);
    g.uniform1f(m.u('uSplit'), s.split);
    g.uniform1f(m.u('uRelief'), s.relief * sigma(w / Math.max(1, canvas.offsetWidth)) * 1.6);
    g.uniform1f(m.u('uLift'), s.lift);
    g.uniform1f(m.u('uEdge'), s.edge);
    drawQuad(g, m);
    ctx.globalCompositeOperation = 'copy';
    ctx.drawImage(glCanvas, 0, glCanvas.height - h, w, h, 0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';
    if (!root.hasAttribute('data-live')) root.setAttribute('data-live', '');
    return true;
  }

  const moving = () => seen && !still.matches && !document.hidden;
  const self: MetalInstance = {
    tick(dt: number) {
      if (!seen) return false;
      if (moving()) t += dt * s.speed;
      const ease = still.matches ? 1 : 1 - Math.exp(-dt / 0.09);
      tilt.x += (tilt.tx - tilt.x) * ease;
      tilt.y += (tilt.ty - tilt.y) * ease;
      const easing = Math.abs(tilt.tx - tilt.x) + Math.abs(tilt.ty - tilt.y) > 0.001;
      if (!easing) {
        tilt.x = tilt.tx;
        tilt.y = tilt.ty;
      }
      if (moving() || easing || dirty) {
        dirty = false;
        if (!render()) return false;
      }
      return moving() || easing;
    },
    drop() {
      maskTex = soft = pass = null;
      shaped = false;
      root.removeAttribute('data-live');
    },
    refresh() {
      read();
      shaped = false;
      dirty = true;
      wake();
    },
  };

  function aim(e: PointerEvent) {
    if (quiet()) {
      rest();
      return;
    }
    const r = root.getBoundingClientRect();
    tilt.tx = Math.max(-1, Math.min(1, ((e.clientX - r.left) / Math.max(1, r.width)) * 2 - 1));
    tilt.ty = Math.max(-1, Math.min(1, ((e.clientY - r.top) / Math.max(1, r.height)) * 2 - 1));
    dirty = true;
    wake();
  }

  function rest() {
    tilt.tx = tilt.ty = 0;
    wake();
  }

  root.addEventListener('pointermove', aim, on);
  root.addEventListener('pointerenter', aim, on);
  root.addEventListener('pointerleave', rest, on);
  root.addEventListener('pointercancel', rest, on);
  document.addEventListener('visibilitychange', wake, on);
  still.addEventListener('change', wake, on);

  const watch = new IntersectionObserver(([entry]) => {
    seen = entry.isIntersecting;
    if (seen) {
      dirty = true;
      wake();
    }
  });
  watch.observe(root);

  const resize = new ResizeObserver(() => {
    shaped = false;
    dirty = true;
    wake();
  });
  resize.observe(canvas);

  instances.add(self);
  self.refresh();

  return {
    refresh: self.refresh,
    lean(x = 0, y = 0) {
      tilt.tx = x;
      tilt.ty = y;
      wake();
    },
    destroy() {
      instances.delete(self);
      abort.abort();
      watch.disconnect();
      resize.disconnect();
      if (gl && !lost) {
        if (maskTex) gl.deleteTexture(maskTex);
        freeTarget(gl, soft);
        freeTarget(gl, pass);
      }
      root.removeAttribute('data-live');
    },
  };
}

export function attachMetalButton(button: HTMLButtonElement) {
  const canvas = button.querySelector<HTMLCanvasElement>('.metal-button__metal');
  if (!canvas) {
    return {
      refresh() {},
      destroy() {},
    };
  }

  const solid = () => button.dataset.fill === 'solid';
  const ring = () =>
    parseFloat(getComputedStyle(button).getPropertyValue('--metal-button-ring')) || 2.5;

  const surface = attachMetalSurface(button, canvas, {
    prefix: 'metal-button',
    shape(ctx) {
      const w = canvas.offsetWidth;
      const h = canvas.offsetHeight;
      const r = Math.min(
        parseFloat(getComputedStyle(button).borderTopLeftRadius) || 0,
        w / 2,
        h / 2
      );
      const width = ring();
      ctx.beginPath();
      ctx.roundRect(0, 0, w, h, r);
      if (!solid()) {
        ctx.roundRect(width, width, w - 2 * width, h - 2 * width, Math.max(0, r - width));
      }
      ctx.fill('evenodd');
    },
    bevel: () => (solid() ? 3.2 : Math.max(0.6, ring() * 0.55)),
    lift: () => (solid() ? 1 : 0),
    edge: () => (solid() ? 0 : 1),
    quiet: () => button.disabled,
  });

  const abort = new AbortController();
  const on = { signal: abort.signal };

  button.addEventListener(
    'focus',
    () => {
      if (button.matches(':focus-visible')) surface.lean(0.45, -0.5);
    },
    on
  );
  button.addEventListener('blur', () => surface.lean(), on);
  button.addEventListener(
    'pointerdown',
    (e) => {
      if (e.isPrimary && e.button === 0 && !button.disabled) {
        button.setAttribute('data-contact', '');
      }
    },
    on
  );
  for (const type of ['pointerup', 'pointercancel', 'pointerleave']) {
    button.addEventListener(type, () => button.removeAttribute('data-contact'), on);
  }

  return {
    ...surface,
    destroy() {
      abort.abort();
      button.removeAttribute('data-contact');
      surface.destroy();
    },
  };
}
