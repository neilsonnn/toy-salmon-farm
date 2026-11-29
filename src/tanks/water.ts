import {
  Color, Matrix4, Mesh, PlaneGeometry, ShaderMaterial, Vector2, Vector3, Vector4,
  type Texture,
} from 'three'
import {
  MAX_REFRACTION_PIXELS, MURKINESS, REFRACTION_STRENGTH, SILT_DEPTH_GRADIENT, WATER_EXTINCTION,
} from './optics'

const RIPPLE_COUNT = 24
const RIPPLE_LIFETIME = 5
const MAIN_WAVE_COMPONENTS = [[1.37, 0.71, 0.83, 0.009], [-0.67, 2.19, -0.63, 0.006]] as const
export const MAX_WAVE_HEIGHT = MAIN_WAVE_COMPONENTS[0][3] + MAIN_WAVE_COMPONENTS[1][3]
const SPLASH_COUNT = 16
const SPLASH_LIFETIME = 1

export interface WaterWaveUniforms {
  uWaveTime: { value: number }
  uWaveHeight: { value: number }
}

export function sampleRenderedWaterHeight(x: number, z: number, { uWaveTime, uWaveHeight }: WaterWaveUniforms) {
  const cellX = Math.floor(x), cellZ = Math.floor(z)
  const acrossX = x - cellX, acrossZ = z - cellZ
  const far = acrossX + acrossZ >= 1 ? 1 : 0
  const east = far ? 1 - acrossZ : acrossX, south = far ? 1 - acrossX : acrossZ
  let height = 0
  for (const [waveX, waveZ, speed, amplitude] of MAIN_WAVE_COMPONENTS) {
    const phase = waveX * cellX + waveZ * cellZ + uWaveTime.value * speed
    height += amplitude * ((1 - east - south) * Math.sin(phase + far * (waveX + waveZ))
      + east * Math.sin(phase + waveX) + south * Math.sin(phase + waveZ))
  }
  return height * uWaveHeight.value
}

const MAIN_WAVES = /* glsl */ `
  const vec2 firstWaveDirection = vec2(${MAIN_WAVE_COMPONENTS[0].slice(0, 2).join(', ')});
  const vec2 secondWaveDirection = vec2(${MAIN_WAVE_COMPONENTS[1].slice(0, 2).join(', ')});
  const vec2 waveHeights = vec2(${MAIN_WAVE_COMPONENTS.map(wave => wave[3]).join(', ')});
  vec2 mainWavePhase(vec2 p) {
    return vec2(dot(p, firstWaveDirection), dot(p, secondWaveDirection)) + uWaveTime * vec2(${MAIN_WAVE_COMPONENTS.map(wave => wave[2]).join(', ')});
  }
  float mainWaveHeight(vec2 p) {
    return uWaveHeight * dot(sin(mainWavePhase(p)), waveHeights);
  }
`

export const WATER_SURFACE_SAMPLE = /* glsl */ `
  uniform float uWaveTime;
  uniform float uWaveHeight;
  ${MAIN_WAVES}
  float renderedWaterHeight(vec2 p) {
    // Interpolate the three vertices of the one-meter surface triangle under p.
    vec2 cell = floor(p), f = fract(p);
    float farTriangle = step(1.0, f.x + f.y);
    vec2 cornerWeight = mix(f, 1.0 - f.yx, farTriangle);
    return (1.0 - cornerWeight.x - cornerWeight.y) * mainWaveHeight(cell + farTriangle)
      + cornerWeight.x * mainWaveHeight(cell + vec2(1.0, 0.0))
      + cornerWeight.y * mainWaveHeight(cell + vec2(0.0, 1.0));
  }
`

export const WATER_VERTEX = /* glsl */ `
  uniform float uWaveTime;
  uniform float uWaveHeight;
  uniform mat4 uReflectionMatrix;
  varying vec3 vWorld;
  varying vec4 vProjected;
  varying vec4 vReflection;
  ${MAIN_WAVES}
  void main() {
    vec3 p = position;
    vec4 world = modelMatrix * vec4(p, 1.0);
    world.y += mainWaveHeight(world.xz);
    vWorld = world.xyz;
    vReflection = uReflectionMatrix * world;
    vProjected = projectionMatrix * viewMatrix * world;
    gl_Position = vProjected;
  }
`

export const WATER_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform float uWaveTime;
  uniform float uWaveHeight;
  uniform float uFineRippleStrength;
  uniform float uFineRippleSize;
  uniform float uSkyReflection;
  uniform float uReflectionStrength;
  uniform vec3 uWaterTint;
  uniform float uMurk;
  uniform float uNear;
  uniform float uFar;
  uniform sampler2D uRefraction;
  uniform sampler2D uDepth;
  uniform sampler2D uReflection;
  uniform sampler2D uReflectionDepth;
  uniform sampler2D uEnvironment;
  uniform mat4 uReflectionMatrix;
  uniform vec2 uResolution;
  uniform int uRippleCount;
  uniform vec4 uRipples[${RIPPLE_COUNT}];
  uniform int uSplashCount;
  uniform vec4 uSplashes[${SPLASH_COUNT}];
  varying vec3 vWorld;
  varying vec4 vProjected;
  varying vec4 vReflection;
  const float PI = 3.14159265359;
  ${MAIN_WAVES}

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
  }
  vec4 surfaceGrit(vec2 p, vec2 fleckPoint) {
    float footprint = max(length(dFdx(p)), length(dFdy(p)));
    float coarse = noise(p * 1.6);
    float detail = mix(noise(p * 8.1), 0.5, smoothstep(0.035, 0.14, footprint));
    float patches = coarse * 0.72 + detail * 0.28;
    float gritDensity = smoothstep(0.38, 0.73, patches);
    float film = 0.10 * smoothstep(0.49, 0.76, patches) * (1.0 - smoothstep(0.18, 0.55, footprint));
    vec2 grid = fleckPoint * 105.0;
    float pixelWidth = max(length(dFdx(grid)), length(dFdy(grid)));
    if (pixelWidth >= 1.45) return vec4(0.0, 0.0, 0.0, film);

    vec2 cell = floor(grid);
    vec3 seed = fract(cell.xyx * vec3(0.1031, 0.1030, 0.0973));
    seed += dot(seed, seed.yxz + 33.33);
    seed = fract((seed.xxy + seed.yzz) * seed.zyx);
    if (seed.z > mix(0.045, 0.155, gritDensity)) return vec4(0.0, 0.0, 0.0, film);

    vec2 offset = fract(grid) - (0.34 + 0.32 * seed.xy);
    vec2 axis = normalize(vec2(seed.x - 0.5, seed.y + 0.05));
    float across = dot(offset, vec2(-axis.y, axis.x));
    float distanceToGrain = length(vec2(dot(offset, axis), across * mix(1.15, 1.65, seed.y)));
    float radius = mix(0.10, 0.25, seed.x * seed.x);
    float filterWidth = clamp(0.5 * pixelWidth, 0.015, 0.24);
    float outer = radius + filterWidth;
    float coverage = 1.0 - smoothstep(max(0.0, radius - filterWidth), outer, distanceToGrain);
    // Preserve the grain's small area as it approaches the size of a pixel.
    coverage *= (radius * radius) / (outer * outer) * (1.0 - smoothstep(0.65, 1.45, pixelWidth));
    vec3 gritColor = mix(vec3(-0.105, -0.100, -0.074), vec3(0.128, 0.100, 0.059), seed.y);
    return vec4(gritColor * coverage, film);
  }
  float linearDepth(float depth) { return uNear * uFar / (uFar - depth * (uFar - uNear)); }
  vec2 surfaceGradient(float height, vec2 dx, vec2 dy) {
    float dhdx = dFdx(height), dhdy = dFdy(height);
    float area = dx.x * dy.y - dx.y * dy.x;
    vec2 gradient = vec2(dhdx * dy.y - dhdy * dx.y, dx.x * dhdy - dy.x * dhdx)
      * (sign(area) / max(0.00000001, abs(area)));
    return gradient * min(1.0, 0.12 / max(0.00001, length(gradient)));
  }
  // Attenuate the water column at the refracted pixel without spatial diffusion.
  vec3 submergedSample(vec2 uv, float surfaceDepth, float verticalView, float density, vec3 scattering) {
    uv = clamp(uv, vec2(0.002), vec2(0.998));
    float depth = linearDepth(texture2D(uDepth, uv).x);
    float thickness = clamp((depth - surfaceDepth) * verticalView, 0.025, 8.0);
    float opticalDepth = thickness * (1.0 + ${SILT_DEPTH_GRADIENT.toFixed(2)} * thickness) * density;
    vec3 absorption = exp(-vec3(${WATER_EXTINCTION.map(value => value.toFixed(2)).join(', ')}) * opticalDepth);
    return texture2D(uRefraction, uv).rgb * absorption + scattering * (1.0 - absorption);
  }
  vec2 environmentUv(vec3 direction) {
    return vec2(atan(direction.z, direction.x) / (2.0 * PI) + 0.5, asin(clamp(direction.y, -1.0, 1.0)) / PI + 0.5);
  }
  vec3 waveNoiseCorner(vec2 cell, vec2 offset) {
    float angle = 2.0 * PI * hash(cell);
    vec2 gradient = vec2(cos(angle), sin(angle));
    float ramp = dot(gradient, offset);
    float weight = max(0.5 - dot(offset, offset), 0.0);
    // Height and its analytic gradient for one corner of the simplex.
    return vec3(weight * ramp, weight * gradient - 8.0 * ramp * offset) * weight * weight * weight;
  }
  vec3 waveNoise(vec2 p) {
    const float skew = 0.3660254;
    const float unskew = 0.2113249;
    vec2 cell = floor(p + dot(p, vec2(skew)));
    vec2 first = p - cell + dot(cell, vec2(unskew));
    float side = step(first.y, first.x);
    vec2 middle = vec2(side, 1.0 - side);
    return 70.0 * (waveNoiseCorner(cell, first)
      + waveNoiseCorner(cell + middle, first - middle + unskew)
      + waveNoiseCorner(cell + 1.0, first - 1.0 + 2.0 * unskew));
  }
  vec3 fineRippleHeightAndSlope(vec2 p) {
    if (uFineRippleStrength == 0.0) return vec3(0.0);
    float scale = 0.082 * uFineRippleSize;
    // Both waves travel against the prevailing wind.
    const vec2 againstWind = -normalize(vec2(2.1, 1.3));
    const vec2 acrossWind = vec2(-againstWind.y, againstWind.x);
    const vec2 firstWave = 2.0 * PI * againstWind;
    const vec2 crossWave = 2.0 * PI * 1.26 * (0.8 * againstWind + 0.6 * acrossWind);
    vec2 wavePoint = (p - againstWind * (0.0314 * uWaveTime)) / scale;
    vec3 bend = waveNoise(0.52 * wavePoint + vec2(0.017, -0.024) * uWaveTime);
    float firstPhase = dot(firstWave, wavePoint) + 1.85 * bend.x;
    float crossPhase = dot(crossWave, wavePoint) - 1.35 * bend.x - uWaveTime * 0.32;
    vec2 firstSlope = (firstWave + (1.85 * 0.52) * bend.yz) / scale;
    vec2 crossSlope = (crossWave - (1.35 * 0.52) * bend.yz) / scale;
    float firstHeight = 0.00024 * (1.0 - smoothstep(0.7, 2.4, fwidth(firstPhase)));
    float crossHeight = 0.00010 * (1.0 - smoothstep(0.7, 2.4, fwidth(crossPhase)));
    return uFineRippleStrength * (firstHeight * vec3(sin(firstPhase), cos(firstPhase) * firstSlope)
      + crossHeight * vec3(sin(crossPhase), cos(crossPhase) * crossSlope));
  }
  vec2 slope(vec2 p, vec2 mainCrests, out vec2 fleckDisplacement) {
    vec2 n = firstWaveDirection * (mainCrests.x * waveHeights.x)
      + secondWaveDirection * (mainCrests.y * waveHeights.y);
    n += vec2(5.1, -3.7) * cos(dot(p, vec2(5.1, -3.7)) + uWaveTime * 1.08) * 0.0025;
    n += vec2(11.3, 7.1) * cos(dot(p, vec2(11.3, 7.1)) - uWaveTime * 1.67) * 0.00075;
    n += vec2(-18.7, 13.4) * cos(dot(p, vec2(-18.7, 13.4)) + uWaveTime * 2.1) * 0.00032;
    vec2 drift = vec2(uWaveTime * 0.026, -uWaveTime * 0.013);
    n += vec2(noise(p * 3.8 + drift), noise(p * 4.2 - drift + 41.7)) * 0.017 - 0.0085;
    n *= uWaveHeight;
    fleckDisplacement = vec2(0.0);
    for (int i = 0; i < ${RIPPLE_COUNT}; i++) {
      if (i >= uRippleCount) break;
      vec4 r = uRipples[i];
      float age = uTime - r.z;
      vec2 delta = p - r.xy;
      float distanceToRipple = length(delta);
      float behind = age * 0.9 - distanceToRipple;
      if (behind <= 0.0 || behind >= 0.52) continue;
      // Only disturb the water that the advancing front has reached.
      float trailing = 1.0 - smoothstep(0.16, 0.52, behind);
      float strength = trailing * exp(-age * 0.68) * r.w;
      float phase = behind * 23.0;
      n += delta / max(0.022, distanceToRipple) * cos(phase) * strength * smoothstep(0.0, 0.045, behind) * 0.085;
      fleckDisplacement += delta / max(0.07, distanceToRipple) * strength
        * smoothstep(0.0, 0.14, behind) * (0.086 + 0.024 * sin(phase * 0.58));
    }
    fleckDisplacement *= min(1.0, 0.14 / max(0.00001, length(fleckDisplacement)));
    for (int i = 0; i < ${SPLASH_COUNT}; i++) {
      if (i >= uSplashCount) break;
      vec4 source = uSplashes[i];
      vec2 delta = p - source.xy;
      float radius = length(delta);
      float age = uTime - source.z;
      float behind = age * 0.74 - radius;
      if (behind <= 0.0 || behind >= 0.20) continue;
      float envelope = smoothstep(0.0, 0.028, behind) * (1.0 - smoothstep(0.07, 0.20, behind));
      float strength = envelope * exp(-3.4 * age) * source.w;
      vec2 outward = delta / max(0.02, radius);
      n += outward * cos(behind * 42.0) * strength * 0.27;
      fleckDisplacement += outward * strength * 0.10;
    }
    return n;
  }
  void main() {
    vec2 mainCrests = cos(mainWavePhase(vWorld.xz));
    vec2 fleckDisplacement;
    vec2 normalSlope = slope(vWorld.xz, mainCrests, fleckDisplacement);
    vec3 fineRipple = fineRippleHeightAndSlope(vWorld.xz);
    vec2 screen = vProjected.xy / vProjected.w * 0.5 + 0.5;
    vec2 surfaceDx = dFdx(vWorld.xz), surfaceDy = dFdy(vWorld.xz);
    float pixelWidth = max(length(surfaceDx), length(surfaceDy));
    vec3 viewDirection = normalize(cameraPosition - vWorld);
    float baseDepth = linearDepth(gl_FragCoord.z);
    // Float coverage is stored in the alpha of the existing linear refraction pass.
    float floatCoverage = 1.0 - texture2D(uRefraction, screen).a;
    float waterGap = (linearDepth(texture2D(uDepth, screen).r) - baseDepth) * max(0.25, viewDirection.y);
    float surfaceContact = floatCoverage * smoothstep(-0.024, -0.002, waterGap);
    float lift = 0.006 * surfaceContact * (1.0 - smoothstep(0.0, 0.079, waterGap));
    float contactRim = surfaceContact * smoothstep(-0.005, 0.013, waterGap) * (1.0 - smoothstep(0.025, 0.069, waterGap));
    vec2 localSlope = fineRipple.yz + surfaceGradient(lift, surfaceDx, surfaceDy);
    vec2 detailSlope = normalSlope + localSlope;
    vec3 detailNormal = normalize(vec3(-detailSlope.x, 1.0, -detailSlope.y));
    float detailHeight = fineRipple.x + lift;
    viewDirection = normalize(cameraPosition - vWorld - vec3(0.0, detailHeight, 0.0));
    float surfaceDepth = baseDepth - viewMatrix[1].z * detailHeight;
    // Do not use foreground depth to move the sampling UV: the sharp depth jump
    // at a fish edge otherwise maps that fish into two different screen positions.
    vec2 shift = detailSlope * ${REFRACTION_STRENGTH.toFixed(3)} * uResolution;
    shift *= min(1.0, ${MAX_REFRACTION_PIXELS.toFixed(2)} / max(0.00001, length(shift)));
    vec2 refractionUv = clamp(screen + shift / uResolution, vec2(0.002), vec2(0.998));
    float verticalView = max(0.25, viewDirection.y);
    float sediment = noise(vWorld.xz * 0.29 + uTime * 0.009) * 0.65 + noise(vWorld.xz * 0.71) * 0.35;
    float density = uMurk * (0.85 + sediment * 0.4);
    vec3 scattering = mix(vec3(0.033, 0.043, 0.035), vec3(0.073, 0.081, 0.064), sediment) * uWaterTint;
    vec3 transmitted = submergedSample(refractionUv, surfaceDepth, verticalView, density, scattering);
    // Sample the sky and mirrored scene using the fine crests as well as the large waves.
    vec2 fineReflectionSlope = 0.78 * localSlope;
    vec2 reflectionSlope = normalSlope + fineReflectionSlope;
    vec3 reflectionNormal = normalize(vec3(-reflectionSlope.x, 1.0, -reflectionSlope.y));
    vec3 reflectedRay = reflect(-viewDirection, reflectionNormal);
    vec3 environment = texture2D(uEnvironment, environmentUv(reflectedRay)).rgb;
    vec2 reflectionNdc = vReflection.xy / vReflection.w;
    vec2 reflectionUv = reflectionNdc * 0.5 + 0.5;
    vec3 broadNormal = normalize(vec3(-normalSlope.x, 1.0, -normalSlope.y));
    vec3 broadRay = reflect(-viewDirection, broadNormal);
    vec4 mirrorDeflection = uReflectionMatrix * vec4(reflectedRay - broadRay, 0.0);
    vec2 fineShift = (mirrorDeflection.xy - reflectionNdc * mirrorDeflection.w) * (0.22 * uResolution);
    // Keep the dock displacement shorter than one crest, including when zoomed out.
    float shiftLimit = min(6.0, (0.035 * uFineRippleSize) / max(0.00001, pixelWidth));
    fineShift *= min(1.0, shiftLimit / max(0.00001, length(fineShift)));
    reflectionUv = clamp(reflectionUv + normalSlope * 0.16 + fineShift / uResolution, vec2(0.003), vec2(0.997));
    vec3 planar = texture2D(uReflection, reflectionUv).rgb;
    // The sky leaves the mirror depth at its clear value. Dock geometry masks the extra sky sample.
    float skyVisible = step(0.999999, texture2D(uReflectionDepth, reflectionUv).r);
    vec3 reflected = planar * 0.73 + environment * (0.26 * uSkyReflection) * (0.27 * skyVisible);
    float facing = max(0.0, dot(detailNormal, viewDirection));
    // Schlick's approximation for the air/water boundary (IOR 1.333).
    float fresnel = 0.0204 + 0.9796 * pow(1.0 - facing, 5.0);
    vec3 color = mix(transmitted, reflected * 0.8, min(1.0, (fresnel + 0.084 * contactRim) * uReflectionStrength));
    // Broad, restrained overcast glints, with no hard tropical sun disc.
    vec3 lightDirection = normalize(vec3(-0.4, 0.9, -0.35));
    float glint = pow(max(dot(reflect(-lightDirection, detailNormal), viewDirection), 0.0), 160.0) * skyVisible;
    color += vec3(0.63, 0.65, 0.57) * glint * 0.19 * min(1.0, uReflectionStrength);
    color += vec3(0.48, 0.54, 0.50) * contactRim * (0.014 + 0.094 * glint) * min(1.0, uReflectionStrength);
    // Floating flecks follow the horizontal part of the same waves that lift the surface.
    vec2 surfaceOrbit = uWaveHeight * (
      normalize(firstWaveDirection) * (2.0 * waveHeights.x * mainCrests.x)
      - normalize(secondWaveDirection) * (2.0 * waveHeights.y * mainCrests.y)
    );
    vec2 surfaceSample = vWorld.xz + surfaceOrbit + uWaveTime * vec2(0.006, -0.003);
    vec2 fleckSample = surfaceSample + surfaceOrbit * 0.7 - fleckDisplacement;
    vec4 grit = surfaceGrit(surfaceSample, fleckSample);
    color = mix(color, color * 0.66 + vec3(0.054, 0.057, 0.031), grit.a);
    gl_FragColor = vec4(max(vec3(0.0), color + grit.rgb), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`

export function createWater(refraction: Texture, depth: Texture, reflection: Texture, reflectionDepth: Texture, environment: Texture) {
  const ripples = Array.from({ length: RIPPLE_COUNT }, () => new Vector4())
  const rippleCount = { value: 0 }
  const waveUniforms: WaterWaveUniforms = { uWaveTime: { value: 0 }, uWaveHeight: { value: 1 } }
  const splashes = Array.from({ length: SPLASH_COUNT }, () => new Vector4())
  const splashCount = { value: 0 }
  let waveSpeed = 1
  const material = new ShaderMaterial({
    name: 'TanksWater',
    vertexShader: WATER_VERTEX, fragmentShader: WATER_FRAGMENT,
    uniforms: {
      uTime: { value: 0 }, ...waveUniforms,
      uFineRippleStrength: { value: 0 }, uFineRippleSize: { value: 1 },
      uSkyReflection: { value: 1 }, uReflectionStrength: { value: 1 }, uWaterTint: { value: new Vector3(1, 1, 1) },
      uMurk: { value: MURKINESS.default }, uNear: { value: 0.1 }, uFar: { value: 150 },
      uRefraction: { value: refraction }, uDepth: { value: depth }, uReflection: { value: reflection },
      uReflectionDepth: { value: reflectionDepth }, uEnvironment: { value: environment },
      uReflectionMatrix: { value: new Matrix4() },
      uResolution: { value: new Vector2(1, 1) },
      uRipples: { value: ripples }, uRippleCount: rippleCount,
      uSplashes: { value: splashes }, uSplashCount: splashCount,
    },
  })
  const geometry = new PlaneGeometry(180, 180, 180, 180)
  geometry.rotateX(-Math.PI / 2)
  const mesh = new Mesh(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 1
  function update(time: number) {
    waveUniforms.uWaveTime.value += (time - material.uniforms.uTime.value) * waveSpeed
    material.uniforms.uTime.value = time
    let expired = 0
    while (expired < rippleCount.value && time - ripples[expired].z >= RIPPLE_LIFETIME) expired++
    if (expired) {
      rippleCount.value -= expired
      for (let i = 0; i < rippleCount.value; i++) ripples[i].copy(ripples[i + expired])
    }
    expired = 0
    while (expired < splashCount.value && time - splashes[expired].z >= SPLASH_LIFETIME) expired++
    if (expired) {
      splashCount.value -= expired
      for (let i = 0; i < splashCount.value; i++) splashes[i].copy(splashes[i + expired])
    }
  }
  function addRipple(x: number, z: number, time: number, strength: number) {
    update(time)
    if (rippleCount.value < ripples.length) ripples[rippleCount.value++].set(x, z, time, strength)
  }
  function addSplash(x: number, z: number, time: number, strength: number) {
    if (splashCount.value < SPLASH_COUNT) splashes[splashCount.value++].set(x, z, time, strength)
  }
  return { mesh, material, waveUniforms, addRipple, addSplash, update, setWaveSpeed: (speed: number) => { waveSpeed = speed } }
}

/** A local fallback keeps the scene available if an HDR file cannot be decoded. */
export function fallbackSkyPixels() {
  const width = 256, height = 128
  const data = new Uint8Array(width * height * 4)
  const sky = new Color('#bac2ba'), ground = new Color('#263c2e'), color = new Color()
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const horizon = height * (0.46 + Math.sin(x * 0.041) * 0.05 + Math.sin(x * 0.17) * 0.04)
    const tree = Math.max(0, Math.min(1, (y - horizon) / 7))
    color.copy(sky).lerp(ground, tree).multiplyScalar(0.85 + Math.sin(x * 0.11 + y * 0.04) * 0.12)
    const offset = (y * width + x) * 4
    data[offset] = color.r * 255; data[offset + 1] = color.g * 255; data[offset + 2] = color.b * 255; data[offset + 3] = 255
  }
  return { data, width, height }
}
