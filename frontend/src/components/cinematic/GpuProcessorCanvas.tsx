import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { GammaCorrectionShader } from 'three/examples/jsm/shaders/GammaCorrectionShader.js';
import { CopyShader } from 'three/examples/jsm/shaders/CopyShader.js';
import { GpuProcessorFallback, GpuVisualMode } from './GpuProcessorFallback';

export interface GpuProcessorCanvasProps {
  mode: GpuVisualMode;
  mouseRef: React.MutableRefObject<{ x: number; y: number }>;
  spinDegRef: React.MutableRefObject<number>;
  blowUpRef?: React.MutableRefObject<number>;
  reducedMotion: boolean;
}

const LAYERS = {
  NONE: 0,
  TORUS_SCENE: 1,
  BLOOM_SCENE: 2,
  ENTIRE_SCENE: 3,
} as const;

interface PalettePreset {
  bgColor: THREE.Vector3;
  flameA: THREE.Vector3;
  flameB: THREE.Vector3;
  flameAmt: number;
  atmoColor: THREE.Vector3;
  coreColor: THREE.Vector3;
  midColor: THREE.Vector3;
  rimColor: THREE.Vector3;
  brightness: number;
}

function hexToVec3(hex: string): THREE.Vector3 {
  const n = parseInt(hex.slice(1), 16);
  return new THREE.Vector3(
    ((n >> 16) & 255) / 255,
    ((n >> 8) & 255) / 255,
    (n & 255) / 255
  );
}

const PALETTES: Record<GpuVisualMode, PalettePreset> = {
  cuda_core: {
    bgColor: hexToVec3('#080A0D'),
    flameA: hexToVec3('#00C8A0'),
    flameB: hexToVec3('#AEB7C2'),
    flameAmt: 0.04,
    atmoColor: hexToVec3('#AEB7C2'),
    coreColor: hexToVec3('#171C22'),
    midColor: hexToVec3('#AEB7C2'),
    rimColor: hexToVec3('#E5E7EB'),
    brightness: 0.82,
  },
  tensor_core: {
    bgColor: hexToVec3('#080A0D'),
    flameA: hexToVec3('#00C8A0'),
    flameB: hexToVec3('#E5E7EB'),
    flameAmt: 0.06,
    atmoColor: hexToVec3('#00C8A0'),
    coreColor: hexToVec3('#0C2B26'),
    midColor: hexToVec3('#00C8A0'),
    rimColor: hexToVec3('#E5E7EB'),
    brightness: 0.94,
  },
};

const STORM_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uSize;
  uniform float uBlowUp;
  uniform vec3 uCursor;
  uniform float uRepelRadius;
  uniform float uRepelStrength;
  uniform float uActivity;
  uniform vec3 uCore;
  uniform vec3 uMid;
  uniform vec3 uRim;
  attribute float aScale;
  attribute float aNoise;
  attribute float aRadialPush;
  attribute float aMix;
  varying vec3 vColor;
  varying float vBlowUp;

  void main() {
    vec3 pos = position;

    // Per-particle in/out breathing wobble
    float t = uTime * 1.4 + aNoise * 6.2831;
    float wobble = sin(t) * 0.1 * aRadialPush;
    pos *= 1.0 + wobble;

    // Slow secondary swirl on xz
    float swirlAngle = uTime * 0.05 + aNoise * 6.2831;
    mat2 swirl = mat2(cos(swirlAngle), -sin(swirlAngle), sin(swirlAngle), cos(swirlAngle));
    pos.xz = swirl * pos.xz;

    // Blow-up — radial expansion with squared falloff
    vec3 outward = normalize(pos + vec3(0.0001));
    float blow = uBlowUp * uBlowUp;
    pos += outward * blow * (10.0 + aNoise * 18.0) * aRadialPush;

    vec4 modelPosition = modelMatrix * vec4(pos, 1.0);

    vec3 toParticle = modelPosition.xyz - uCursor;
    float dist = length(toParticle);
    float falloff = smoothstep(uRepelRadius, 0.0, dist);
    modelPosition.xyz += normalize(toParticle + vec3(0.0001)) * falloff * uRepelStrength * uActivity;

    vec4 viewPosition = viewMatrix * modelPosition;
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = uSize * aScale;
    gl_PointSize *= (1.0 / max(0.35, -viewPosition.z));

    // Three-stop radial gradient (aMix = biased radius 0..1)
    float t1 = smoothstep(0.25, 0.85, aMix);
    vec3 mix1 = mix(uCore, uMid, t1);
    float t2 = clamp((aMix - 0.7) * 3.0, 0.0, 1.0);
    vColor = mix(mix1, uRim, t2);
    vBlowUp = uBlowUp;
  }
`;

const STORM_FRAGMENT_SHADER = /* glsl */ `
  uniform float uOpacity;
  uniform float uBrightness;
  varying vec3 vColor;
  varying float vBlowUp;

  void main() {
    vec2 uv = gl_PointCoord - 0.5;
    float d = length(uv);
    if (d > 0.5) discard;
    float strength = pow(1.0 - d * 2.0, 4.5);
    vec3 color = mix(vec3(0.0), vColor, strength);
    float blowFade = 1.0 - smoothstep(0.15, 1.0, vBlowUp);
    gl_FragColor = vec4(color * uBrightness, strength * uOpacity * blowFade);
  }
`;

const ATMO_VERTEX_SHADER = /* glsl */ `
  attribute float size;
  attribute float seed;
  uniform float uTime;
  uniform vec2 uRes;
  varying float vA;

  vec3 warp(vec3 p, float t) {
    float c = 0.9, a = 1.9, b = 0.02, s = 0.05;
    p *= 2.0;
    p.x += c * sin(s * t + a * p.y) + t * b;
    p.y += c * cos(s * t + a * p.x);
    p.y += c * sin(s * t + a * p.z) + t * b;
    p.z += c * cos(s * t + a * p.y);
    p.z += c * sin(s * t + a * p.x) + t * b;
    p.x += c * cos(s * t + a * p.z);
    return cos(p + vec3(1.0, 2.0, 4.0));
  }

  void main() {
    vec3 v = position * 4.0 + warp(position + seed * 0.15, uTime) * 1.2;
    vec4 mv = modelViewMatrix * vec4(v, 1.0);
    float r = length(v);
    float farF = 1.0 - smoothstep(5.0, 6.5, r);
    float nearF = smoothstep(0.0, 0.5, -mv.z);
    vA = farF * nearF;
    gl_PointSize = size * uRes.y / 900.0 / max(0.35, -mv.z);
    gl_PointSize = max(gl_PointSize, 1.0);
    gl_Position = projectionMatrix * mv;
  }
`;

const ATMO_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColor;
  varying float vA;

  void main() {
    vec2 p = gl_PointCoord - 0.5;
    float l = length(p);
    if (l > 0.5) discard;
    float tex = smoothstep(0.5, 0.0, l);
    gl_FragColor = vec4(uColor * tex, tex * vA * 0.6);
  }
`;

const FINAL_PASS_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position, 1.0);
  }
`;

const FINAL_PASS_FRAGMENT_SHADER = /* glsl */ `
  uniform float iTime;
  uniform sampler2D tDiffuse;
  uniform sampler2D bloomTexture;
  uniform sampler2D torusTexture;
  uniform sampler2D haloTexture;
  uniform vec3 uBg;
  uniform vec3 uFlameA;
  uniform vec3 uFlameB;
  uniform float uFlameAmt;
  varying vec2 vUv;

  vec3 warp3d(vec3 pos, float t) {
    float curv = 0.8, a = 1.9, b = 0.7;
    pos *= 2.0;
    pos.x += curv * sin(t + a * pos.y) + t * b;
    pos.y += curv * cos(t + a * pos.x);
    pos.y += curv * sin(t + a * pos.z) + t * b;
    pos.z += curv * cos(t + a * pos.y);
    pos.z += curv * sin(t + a * pos.x) + t * b;
    pos.x += curv * cos(t + a * pos.z);
    return 0.5 + 0.5 * cos(pos.xyz + vec3(1.0, 2.0, 4.0));
  }

  void main() {
    vec2 uv = 2.0 * vUv - 1.0;
    vec3 w = pow(warp3d(vec3(uv.x, sin(uv.y), uv.y), iTime * 1.5), vec3(1.5));
    vec3 flame = 1.5 * uFlameA * w.x;
    flame *= w.y;
    flame += uFlameB * w.z;
    flame *= smoothstep(0.25, 1.0, abs(uv.y));
    float md = smoothstep(-0.7, 1.0, -uv.y * uv.x);
    flame *= md * md;
    vec3 bg = uBg * (1.0 - 0.4 * length(uv));
    vec3 halo = texture2D(haloTexture, vUv).xyz;
    gl_FragColor = vec4(
      bg +
        flame * uFlameAmt +
        texture2D(bloomTexture, vUv).xyz +
        texture2D(torusTexture, vUv).xyz +
        texture2D(tDiffuse, vUv).xyz +
        halo,
      1.0
    );
  }
`;

function hasWebGLSupport(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    return Boolean(
      window.WebGLRenderingContext &&
        (canvas.getContext('webgl2') || canvas.getContext('webgl'))
    );
  } catch {
    return false;
  }
}

export const GpuProcessorCanvas: React.FC<GpuProcessorCanvasProps> = ({
  mode,
  mouseRef,
  spinDegRef,
  blowUpRef,
  reducedMotion,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const modeRef = useRef<GpuVisualMode>(mode);
  const reducedMotionRef = useRef<boolean>(reducedMotion);
  const renderOnceRef = useRef<(() => void) | null>(null);
  const [webglReady, setWebglReady] = useState<boolean>(() => hasWebGLSupport());

  useEffect(() => {
    modeRef.current = mode;
    if (reducedMotionRef.current && renderOnceRef.current) {
      renderOnceRef.current();
    }
  }, [mode]);

  useEffect(() => {
    reducedMotionRef.current = reducedMotion;
    if (reducedMotion && renderOnceRef.current) {
      renderOnceRef.current();
    }
  }, [reducedMotion]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !webglReady) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglReady(false);
      return;
    }

    const isCompactViewport = window.innerWidth < 768;
    const initWidth = Math.max(container.clientWidth || window.innerWidth, 300);
    const initHeight = Math.max(container.clientHeight || window.innerHeight, 300);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, isCompactViewport ? 1.5 : 2);

    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(initWidth, initHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.VSMShadowMap;
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    scene.fog = new THREE.Fog(0x000000, 0, 15);

    const camera = new THREE.PerspectiveCamera(45, initWidth / initHeight, 0.1, 80);
    camera.position.set(0, 0, 7);
    camera.layers.enable(LAYERS.TORUS_SCENE);
    camera.layers.enable(LAYERS.BLOOM_SCENE);
    camera.layers.enable(LAYERS.ENTIRE_SCENE);
    scene.add(camera);

    // -------------------------------------------------------------------------
    // 1. Refined Subtle Titanium Particle Sphere (14,000 desktop / 7,500 mobile)
    // -------------------------------------------------------------------------
    const count = isCompactViewport ? 7500 : 14000;
    const radius = 2.65;
    const positions = new Float32Array(count * 3);
    const scales = new Float32Array(count);
    const noises = new Float32Array(count);
    const radialPush = new Float32Array(count);
    const mixv = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      let u = 0;
      let v = 0;
      let s = 0;
      do {
        u = Math.random() * 2 - 1;
        v = Math.random() * 2 - 1;
        s = u * u + v * v;
      } while (s >= 1 || s === 0);
      const factor = 2 * Math.sqrt(1 - s);
      const dx = u * factor;
      const dy = v * factor;
      const dz = 1 - 2 * s;
      const rN = Math.pow(Math.random(), 0.4);
      const r = radius * (0.55 + rN * 0.45);
      positions[i3] = dx * r;
      positions[i3 + 1] = dy * r;
      positions[i3 + 2] = dz * r;
      mixv[i] = rN;
      scales[i] = 0.45 + Math.random() * 0.8;
      noises[i] = Math.random();
      radialPush[i] = 0.4 + rN * 1.1;
    }

    const stormGeo = new THREE.BufferGeometry();
    stormGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    stormGeo.setAttribute('aScale', new THREE.Float32BufferAttribute(scales, 1));
    stormGeo.setAttribute('aNoise', new THREE.Float32BufferAttribute(noises, 1));
    stormGeo.setAttribute('aRadialPush', new THREE.Float32BufferAttribute(radialPush, 1));
    stormGeo.setAttribute('aMix', new THREE.Float32BufferAttribute(mixv, 1));

    const initPalette = PALETTES[modeRef.current];
    const stormUniforms = {
      uTime: { value: 0 },
      uSize: { value: isCompactViewport ? 28 : 36 },
      uOpacity: { value: reducedMotionRef.current ? 0.52 : 0 },
      uBlowUp: { value: 0 },
      uCursor: { value: new THREE.Vector3() },
      uRepelRadius: { value: 1.35 },
      uRepelStrength: { value: 3.2 },
      uActivity: { value: 0 },
      uCore: { value: initPalette.coreColor.clone() },
      uMid: { value: initPalette.midColor.clone() },
      uRim: { value: initPalette.rimColor.clone() },
      uBrightness: { value: initPalette.brightness },
    };

    const stormMat = new THREE.ShaderMaterial({
      uniforms: stormUniforms,
      vertexShader: STORM_VERTEX_SHADER,
      fragmentShader: STORM_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const stormPoints = new THREE.Points(stormGeo, stormMat);
    stormPoints.layers.enable(LAYERS.ENTIRE_SCENE);
    stormPoints.layers.enable(LAYERS.BLOOM_SCENE);

    const stormGroup = new THREE.Group();
    stormGroup.add(stormPoints);
    scene.add(stormGroup);

    // -------------------------------------------------------------------------
    // 2. Ambient Atmosphere Motes (110 Subtle Drifting Points Following Camera)
    // -------------------------------------------------------------------------
    const atmoCount = 110;
    const atmoPos = new Float32Array(atmoCount * 3);
    const atmoSizes = new Float32Array(atmoCount);
    const atmoSeeds = new Float32Array(atmoCount);

    for (let i = 0; i < atmoCount; i++) {
      atmoPos[i * 3] = 2 * Math.random() - 1;
      atmoPos[i * 3 + 1] = 2 * Math.random() - 1;
      atmoPos[i * 3 + 2] = 2 * Math.random() - 1;
      atmoSizes[i] = 15 * (0.4 + Math.random());
      atmoSeeds[i] = Math.random();
    }

    const atmoGeo = new THREE.BufferGeometry();
    atmoGeo.setAttribute('position', new THREE.Float32BufferAttribute(atmoPos, 3));
    atmoGeo.setAttribute('size', new THREE.Float32BufferAttribute(atmoSizes, 1));
    atmoGeo.setAttribute('seed', new THREE.Float32BufferAttribute(atmoSeeds, 1));

    const atmoUniforms = {
      uTime: { value: 0 },
      uColor: { value: initPalette.atmoColor.clone() },
      uRes: { value: new THREE.Vector2(initWidth * pixelRatio, initHeight * pixelRatio) },
    };

    const atmoMat = new THREE.ShaderMaterial({
      uniforms: atmoUniforms,
      vertexShader: ATMO_VERTEX_SHADER,
      fragmentShader: ATMO_FRAGMENT_SHADER,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: false,
    });

    const atmoPoints = new THREE.Points(atmoGeo, atmoMat);
    atmoPoints.frustumCulled = false;
    atmoPoints.layers.enable(LAYERS.ENTIRE_SCENE);
    scene.add(atmoPoints);

    // -------------------------------------------------------------------------
    // 3. Postprocessing: Three Composers + Composite FinalPass
    // -------------------------------------------------------------------------
    const renderScene = new RenderPass(scene, camera);

    const torusComposer = new EffectComposer(renderer);
    torusComposer.renderToScreen = false;
    const torusGamma = new ShaderPass(GammaCorrectionShader);
    const torusBloom = new UnrealBloomPass(
      new THREE.Vector2(initWidth, initHeight),
      0.22,
      0.2,
      0
    );
    const torusCopy = new ShaderPass(CopyShader);
    torusComposer.addPass(renderScene);
    torusComposer.addPass(torusGamma);
    torusComposer.addPass(torusBloom);
    torusComposer.addPass(torusCopy);

    const bloomComposer = new EffectComposer(renderer);
    bloomComposer.renderToScreen = false;
    const mainBloom = new UnrealBloomPass(
      new THREE.Vector2(initWidth, initHeight),
      0.14,
      0.38,
      0
    );
    const bloomGamma = new ShaderPass(GammaCorrectionShader);
    bloomComposer.addPass(renderScene);
    bloomComposer.addPass(mainBloom);
    bloomComposer.addPass(bloomGamma);

    const zeroHaloTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1);
    zeroHaloTex.needsUpdate = true;

    const finalPass = new ShaderPass({
      uniforms: {
        iTime: { value: 0 },
        tDiffuse: { value: null },
        torusTexture: { value: torusComposer.readBuffer.texture },
        bloomTexture: { value: bloomComposer.readBuffer.texture },
        haloTexture: { value: zeroHaloTex },
        uBg: { value: initPalette.bgColor.clone() },
        uFlameA: { value: initPalette.flameA.clone() },
        uFlameB: { value: initPalette.flameB.clone() },
        uFlameAmt: { value: initPalette.flameAmt },
      },
      vertexShader: FINAL_PASS_VERTEX_SHADER,
      fragmentShader: FINAL_PASS_FRAGMENT_SHADER,
    });

    const finalComposer = new EffectComposer(renderer);
    finalComposer.addPass(renderScene);
    finalComposer.addPass(finalPass);

    atmoPoints.onBeforeRender = () => {
      const t = performance.now() / 1000;
      atmoUniforms.uTime.value = t * 1.0 * 8.0;
      atmoPoints.position.copy(camera.position);
      finalPass.uniforms.iTime.value = t;
    };

    // -------------------------------------------------------------------------
    // 4. Interaction State (Double-Damped Scroll Dive + World Cursor Void)
    // -------------------------------------------------------------------------
    const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
    const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

    let scrollTarget = 0;
    let scrollSmooth = 0;
    let scrollCurrent = 0;
    const mouseSmooth = { x: 0, y: 0 };

    const updateScroll = () => {
      const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
      scrollTarget = clamp(window.scrollY / maxScroll, 0, 1);
    };
    window.addEventListener('scroll', updateScroll, { passive: true });
    updateScroll();

    const pointer = {
      ndc: new THREE.Vector2(0, 0),
      world: new THREE.Vector3(),
      activity: 0,
      active: false,
      lastMove: performance.now(),
    };

    const onPointerMove = (e: MouseEvent) => {
      pointer.ndc.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.ndc.y = -((e.clientY / window.innerHeight) * 2 - 1);
      pointer.active = true;
      pointer.lastMove = performance.now();
    };
    const onPointerOut = () => {
      pointer.active = false;
    };
    window.addEventListener('mousemove', onPointerMove, { passive: true });
    window.addEventListener('mouseout', onPointerOut, { passive: true });

    const ndcScratch = new THREE.Vector3();
    const dirScratch = new THREE.Vector3();
    const targetScratch = new THREE.Vector3();

    const updatePointer = () => {
      targetScratch.set(0, 0, 0);
      if (pointer.active) {
        ndcScratch.set(pointer.ndc.x, pointer.ndc.y, 0.5).unproject(camera);
        dirScratch.copy(ndcScratch).sub(camera.position).normalize();
        const denom = dirScratch.z;
        if (Math.abs(denom) > 1e-4) {
          const hitT = -camera.position.z / denom;
          if (hitT > 0 && Number.isFinite(hitT)) {
            targetScratch.copy(camera.position).addScaledVector(dirScratch, hitT);
          }
        }
      }
      pointer.world.lerp(targetScratch, 0.12);
      const idleSec = (performance.now() - pointer.lastMove) / 1000;
      const want = pointer.active && idleSec < 3 ? 1 : 0;
      pointer.activity += (want - pointer.activity) * 0.06;
    };

    // -------------------------------------------------------------------------
    // 5. Render Frame & Pause Guards
    // -------------------------------------------------------------------------
    const appearStart = performance.now();
    let t0 = performance.now() / 1000;
    let rafId = 0;
    let isVisible = true;
    let isMounted = true;
    let prevSpinDeg = spinDegRef.current;

    const renderFrame = () => {
      if (!isMounted) return;
      const nowMs = performance.now();
      const t = nowMs / 1000;
      const dt = Math.min(0.05, Math.max(0, t - t0));
      t0 = t;

      const isReduced = reducedMotionRef.current;
      const targetPal = PALETTES[modeRef.current];

      if (isReduced) {
        stormUniforms.uCore.value.copy(targetPal.coreColor);
        stormUniforms.uMid.value.copy(targetPal.midColor);
        stormUniforms.uRim.value.copy(targetPal.rimColor);
        stormUniforms.uBrightness = stormUniforms.uBrightness || { value: targetPal.brightness };
        stormUniforms.uBrightness.value = targetPal.brightness;
        atmoUniforms.uColor.value.copy(targetPal.atmoColor);
        finalPass.uniforms.uBg.value.copy(targetPal.bgColor);
        finalPass.uniforms.uFlameA.value.copy(targetPal.flameA);
        finalPass.uniforms.uFlameB.value.copy(targetPal.flameB);
        finalPass.uniforms.uFlameAmt.value = targetPal.flameAmt;
        stormUniforms.uOpacity.value = 0.52;
        stormUniforms.uTime.value = 1.2;
        camera.position.set(0, 0, 7.6);
        camera.lookAt(0, 0, 0);
      } else {
        scrollSmooth = lerp(scrollSmooth, scrollTarget, 0.1);
        scrollCurrent = lerp(scrollCurrent, scrollSmooth, 0.06);
        const mx = Math.abs(mouseRef.current.x) > 0.001 ? mouseRef.current.x * 2 : pointer.ndc.x;
        const my = Math.abs(mouseRef.current.y) > 0.001 ? -mouseRef.current.y * 2 : pointer.ndc.y;
        mouseSmooth.x = lerp(mouseSmooth.x, mx, 0.06);
        mouseSmooth.y = lerp(mouseSmooth.y, my, 0.06);
        updatePointer();

        // Smooth color transition between CUDA Core and Tensor Core modes
        stormUniforms.uCore.value.lerp(targetPal.coreColor, 0.06);
        stormUniforms.uMid.value.lerp(targetPal.midColor, 0.06);
        stormUniforms.uRim.value.lerp(targetPal.rimColor, 0.06);
        stormUniforms.uBrightness.value = lerp(stormUniforms.uBrightness.value, targetPal.brightness, 0.06);
        atmoUniforms.uColor.value.lerp(targetPal.atmoColor, 0.06);
        finalPass.uniforms.uBg.value.lerp(targetPal.bgColor, 0.06);
        finalPass.uniforms.uFlameA.value.lerp(targetPal.flameA, 0.06);
        finalPass.uniforms.uFlameB.value.lerp(targetPal.flameB, 0.06);
        finalPass.uniforms.uFlameAmt.value = lerp(finalPass.uniforms.uFlameAmt.value, targetPal.flameAmt, 0.06);

        stormUniforms.uTime.value = t;
        // Subtle site-wide camera drift & gentle scale across full page scroll
        camera.position.set(mouseSmooth.x * 0.55, mouseSmooth.y * 0.45, 7.6 - scrollCurrent * 1.4);
        camera.lookAt(0, 0, 0);
        stormGroup.scale.setScalar(1 + scrollCurrent * 0.18);

        const elapsed = nowMs - appearStart;
        const fade = Math.max(0, Math.min(1, (elapsed - 250) / 1200));
        // Taper particle opacity smoothly below hero so data tables & charts stay razor-sharp
        const depthOpacity = 0.58 - scrollCurrent * 0.22;
        stormUniforms.uOpacity.value = fade * depthOpacity;
        stormUniforms.uBlowUp.value = blowUpRef ? blowUpRef.current : 0;
        stormUniforms.uCursor.value.copy(pointer.world);
        stormUniforms.uActivity.value = pointer.activity;

        // Incorporate external 720-degree mode switch spin delta safely
        const spinDeltaRad = THREE.MathUtils.degToRad(spinDegRef.current - prevSpinDeg);
        prevSpinDeg = spinDegRef.current;

        stormGroup.rotation.y += dt * (0.024 + scrollCurrent * 0.18) + spinDeltaRad;
        stormGroup.rotation.x += dt * 0.02 * 0.33;
      }

      camera.layers.set(LAYERS.TORUS_SCENE);
      torusComposer.render();
      camera.layers.set(LAYERS.BLOOM_SCENE);
      bloomComposer.render();
      camera.layers.set(LAYERS.ENTIRE_SCENE);

      finalPass.uniforms.torusTexture.value = torusComposer.readBuffer.texture;
      finalPass.uniforms.bloomTexture.value = bloomComposer.readBuffer.texture;
      finalComposer.render();
    };

    renderOnceRef.current = renderFrame;

    const tick = () => {
      rafId = 0;
      if (!isMounted || !isVisible || document.hidden || reducedMotionRef.current) return;
      renderFrame();
      rafId = requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (reducedMotionRef.current) {
        renderFrame();
        return;
      }
      if (!rafId && isMounted && isVisible && !document.hidden) {
        t0 = performance.now() / 1000;
        rafId = requestAnimationFrame(tick);
      }
    };

    const stopLoop = () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    const io = new IntersectionObserver(
      ([entry]) => {
        isVisible = entry.isIntersecting;
        if (isVisible) startLoop();
        else stopLoop();
      },
      { threshold: 0.02 }
    );
    io.observe(container);

    const onVisibilityChange = () => {
      if (document.hidden) stopLoop();
      else startLoop();
    };
    document.addEventListener('visibilitychange', onVisibilityChange);

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(entry.contentRect.width, 1);
      const h = Math.max(entry.contentRect.height, 1);
      const pr = Math.min(window.devicePixelRatio || 1, w < 768 ? 1.5 : 2);

      camera.aspect = w / h;
      camera.updateProjectionMatrix();

      renderer.setPixelRatio(pr);
      renderer.setSize(w, h);

      torusComposer.setPixelRatio(pr);
      torusComposer.setSize(w, h);
      bloomComposer.setPixelRatio(pr);
      bloomComposer.setSize(w, h);
      finalComposer.setPixelRatio(pr);
      finalComposer.setSize(w, h);

      atmoUniforms.uRes.value.set(w * pr, h * pr);
      updateScroll();

      if (reducedMotionRef.current) renderFrame();
    });
    ro.observe(container);

    startLoop();

    return () => {
      isMounted = false;
      renderOnceRef.current = null;
      stopLoop();
      io.disconnect();
      ro.disconnect();
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('scroll', updateScroll);
      window.removeEventListener('mousemove', onPointerMove);
      window.removeEventListener('mouseout', onPointerOut);

      stormGeo.dispose();
      stormMat.dispose();
      atmoGeo.dispose();
      atmoMat.dispose();
      zeroHaloTex.dispose();

      torusComposer.dispose();
      bloomComposer.dispose();
      finalComposer.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [webglReady, mouseRef, spinDegRef, blowUpRef]);

  if (!webglReady) {
    return <GpuProcessorFallback mode={mode} />;
  }

  return (
    <div
      ref={containerRef}
      className="w-full h-full pointer-events-none select-none"
      aria-hidden="true"
    />
  );
};

export default GpuProcessorCanvas;
