import {
  BufferGeometry, Color, DataTexture, DynamicDrawUsage, Float32BufferAttribute, FloatType, GLSL3, NearestFilter, RGBAFormat,
  Camera, InstancedBufferAttribute, InstancedBufferGeometry, InstancedMesh, Mesh, MeshStandardMaterial, PlaneGeometry,
  Ray, Scene, ShaderMaterial, SphereGeometry, Vector3, WebGLRenderTarget, type Texture, type WebGLRenderer,
} from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { seededRandom, type FishSchool } from './simulation'
import { FISH_HEAD, FISH_LENGTH, FISH_TAIL, fishSection, SPINE_LINKS } from './locomotion'
import type { FishMeshDetail } from './renderQuality'
import { STROKE_BALANCE, STROKE_PHASE_LAG, STROKE_REGIONS, type StrokeBalance } from './strokeBalance'

const SPINE_TEXELS = Math.ceil(SPINE_LINKS / 2)
export const FISH_POSE_TEXELS = SPINE_TEXELS + 1
const FIN_ROOT = (FISH_HEAD - 0.20) / FISH_LENGTH * SPINE_LINKS
const SPINE_SHADER = /* glsl */ `
  uniform highp sampler2D uFoidPose;
  uniform int uFoidPoseColumns;
  attribute float finRole;
  attribute float foidOrange;
  vec4 foidPoseTexel(int column) {
    #ifdef TANKS_GPU_FISH
      ivec2 cell = foidSchoolCell();
      return texelFetch(uFoidPose, ivec2(cell.x * ${FISH_POSE_TEXELS} + column, cell.y), 0);
    #else
      if (uFoidPoseColumns == 1) return texelFetch(uFoidPose, ivec2(column, gl_InstanceID), 0);
      ivec2 cell = ivec2(gl_InstanceID % uFoidPoseColumns, gl_InstanceID / uFoidPoseColumns);
      return texelFetch(uFoidPose, ivec2(cell.x * ${FISH_POSE_TEXELS} + column, cell.y), 0);
    #endif
  }
  vec3 foidFinPosition(vec3 p, out mat3 rotation) {
    if (finRole == 0.0) {
      rotation = mat3(1.0);
      return p;
    }
    vec4 finPose = foidPoseTexel(${SPINE_TEXELS});
    float sideIndex = step(0.0, finRole);
    float sweep = mix(finPose.x, finPose.y, sideIndex) * abs(finRole);
    float pitch = mix(finPose.z, finPose.w, sideIndex) * abs(finRole);
    float cs = cos(sweep), ss = sin(sweep), cp = cos(pitch), sp = sin(pitch);
    // Feather about the span axis, then row about the physical root.
    rotation = mat3(cs * cp, sp, ss * cp, -cs * sp, cp, -ss * sp, -ss, 0.0, cs);
    vec3 pivot = vec3(0.20, -0.018, finRole * 0.06);
    return pivot + rotation * (p - pivot);
  }
  vec2 foidPoint(float index) {
    if (index < 0.5) return vec2(0.0);
    int point = int(index) - 1;
    vec4 joints = foidPoseTexel(point / 2);
    return point % 2 == 0 ? joints.xy : joints.zw;
  }
  // Hermite interpolation keeps the skin smooth between the physical, fixed-length links.
  vec2 foidFrame(float x, out vec2 forward) {
    float along = clamp((${FISH_HEAD.toFixed(3)} - x) / ${FISH_LENGTH.toFixed(3)}, 0.0, 1.0) * ${SPINE_LINKS.toFixed(1)};
    float segment = min(floor(along), ${(SPINE_LINKS - 1).toFixed(1)});
    float t = along - segment;
    vec2 a = foidPoint(segment), b = foidPoint(segment + 1.0);
    vec2 previous = segment < 0.5 ? a * 2.0 - b : foidPoint(segment - 1.0);
    vec2 next = segment > ${(SPINE_LINKS - 1.5).toFixed(1)} ? b * 2.0 - a : foidPoint(segment + 2.0);
    vec2 ma = (b - previous) * 0.5, mb = (next - a) * 0.5;
    float t2 = t * t, t3 = t2 * t;
    vec2 center = (2.0 * t3 - 3.0 * t2 + 1.0) * a + (t3 - 2.0 * t2 + t) * ma
      + (-2.0 * t3 + 3.0 * t2) * b + (t3 - t2) * mb;
    vec2 derivative = (6.0 * t2 - 6.0 * t) * a + (3.0 * t2 - 4.0 * t + 1.0) * ma
      + (-6.0 * t2 + 6.0 * t) * b + (3.0 * t2 - 2.0 * t) * mb;
    forward = -normalize(derivative + vec2(-0.000001, 0.0));
    return center;
  }
`

function colorGeometry(geometry: BufferGeometry, color: Color) {
  const positions = geometry.getAttribute('position')
  const colors = new Float32Array(positions.count * 3)
  for (let i = 0; i < positions.count; i++) color.toArray(colors, i * 3)
  geometry.setAttribute('color', new Float32BufferAttribute(colors, 3))
  if (!geometry.hasAttribute('finRole')) geometry.setAttribute('finRole', new Float32BufferAttribute(new Float32Array(positions.count), 1))
  return geometry
}

/** A tapered body and forked tail with a shared surface from snout to tip. */
export function createFishGeometry(rings = 28, sides = 14) {
  const positions: number[] = [], colors: number[] = [], indices: number[] = []
  const dorsal = new Color('#827e36'), flank = new Color('#d1b952'), belly = new Color('#b9b58a')
  const color = new Color()
  const halfSides = Math.max(2, Math.ceil(sides / 2)), ringSize = halfSides * 2
  const quarter = Math.floor(halfSides / 2)
  const section = Array.from({ length: ringSize }, (_, s) => {
    const mirror = Math.min(s, ringSize - s)
    // Sample top, bottom, and both sides so the fork rim includes its notch.
    const angle = Math.PI * 0.5 * (mirror <= quarter ? mirror / quarter : 1 + (mirror - quarter) / (halfSides - quarter))
    return { y: Math.cos(angle), z: Math.sin(angle) * (s <= halfSides ? 1 : -1) }
  })
  const connectRings = (back: number[], front: number[]) => {
    for (let s = 0; s < ringSize; s++) {
      const next = (s + 1) % ringSize
      indices.push(back[s], back[next], front[s], back[next], front[next], front[s])
    }
  }
  const tailBaseX = -0.45
  const tailBaseRing = section.map((_, s) => s)
  let previousRing = tailBaseRing
  for (let r = 0; r <= rings; r++) {
    const t = r / rings, x = tailBaseX + t * (FISH_HEAD - tailBaseX)
    const { width, height } = fishSection(x)
    const ring = section.map((axis, s) => {
      const index = positions.length / 3
      const y = axis.y * height
      positions.push(x, y, axis.z * width)
      color.copy(flank).lerp(y > 0 ? dorsal : belly, Math.abs(y) / (height + 0.001) * (y > 0 ? 0.62 : 0.7))
      const scales = 1 + Math.sin(t * 195 + s % 2 * 2) * 0.055 + Math.sin(s * 19.3 + t * 73) * 0.025
      color.multiplyScalar(scales)
      if (Math.abs(axis.y - 0.05) < 0.19 && t > 0.17 && t < 0.86) color.multiplyScalar(0.77)
      colors.push(color.r, color.g, color.b)
      return index
    })
    if (r > 0) connectRings(previousRing, ring)
    previousRing = ring
  }

  // Loft the tail from the body's last cross section. Both sides meet at the
  // same indexed fork rim, with thickness in the membrane ahead of it.
  const tailBase = fishSection(tailBaseX)
  const tailShade = flank.clone().lerp(new Color('#a39246'), 0.22)
  const tailRings = 4
  previousRing = tailBaseRing
  for (let r = 1; r <= tailRings; r++) {
    const t = r / tailRings
    const edge = r === tailRings
    const width = tailBase.width * (1 - t) + 0.01 * Math.sin(Math.PI * t)
    const spread = t ** 1.55
    const ring: number[] = []
    for (let s = 0; s < ringSize; s++) {
      if (edge && s > halfSides) {
        ring.push(ring[ringSize - s])
        continue
      }
      const axis = section[s]
      const edgeX = -0.62 + (FISH_TAIL + 0.62) * Math.abs(axis.y)
      const height = tailBase.height + ((axis.y > 0 ? 0.15 : 0.14) - tailBase.height) * spread
      ring.push(positions.length / 3)
      positions.push(tailBaseX + (edgeX - tailBaseX) * t, axis.y * height, edge ? 0 : axis.z * width)
      color.fromArray(colors, s * 3).lerp(tailShade, t * 0.65)
      colors.push(color.r, color.g, color.b)
    }
    connectRings(ring, previousRing)
    previousRing = ring
  }
  const body = new BufferGeometry()
  body.setAttribute('position', new Float32BufferAttribute(positions, 3))
  body.setAttribute('color', new Float32BufferAttribute(colors, 3))
  body.setAttribute('finRole', new Float32BufferAttribute(new Float32Array(positions.length / 3), 1))
  body.setIndex(indices)
  body.computeVertexNormals()
  const finPositions: number[] = [], finRoles: number[] = [], finIndices: number[] = []
  const triangle = (a: number[], b: number[], c: number[], role = 0) => {
    finPositions.push(...a, ...b, ...c, ...c, ...b, ...a)
    for (let vertex = 0; vertex < 6; vertex++) {
      finIndices.push(finRoles.length)
      finRoles.push(role)
    }
  }
  triangle([0.18, 0.07, 0], [-0.12, 0.18, 0], [-0.28, 0.055, 0])
  for (const sign of [-1, 1]) {
    triangle([0.2, -0.018, 0.06 * sign], [-0.1, -0.045, 0.21 * sign], [0.01, -0.03, 0.05 * sign], sign)
    triangle([-0.07, -0.065, 0.04 * sign], [-0.25, -0.11, 0.1 * sign], [-0.16, -0.06, 0.035 * sign])
  }
  const fins = new BufferGeometry()
  fins.setAttribute('position', new Float32BufferAttribute(finPositions, 3))
  fins.setAttribute('finRole', new Float32BufferAttribute(finRoles, 1))
  fins.setIndex(finIndices)
  fins.computeVertexNormals()
  colorGeometry(fins, new Color('#a39246'))

  // Seat the smaller eyes on the actual body facets at each mesh resolution.
  const eyeX = 0.345, eyeY = 0.024
  const ray = new Ray(new Vector3(eyeX, eyeY, 1), new Vector3(0, 0, -1))
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3()
  const ring = Math.floor(rings * (eyeX - tailBaseX) / (FISH_HEAD - tailBaseX))
  const facesPerRing = ringSize * 6
  let eyeZ = 0
  for (let face = ring * facesPerRing; face < (ring + 1) * facesPerRing; face += 3) {
    if (ray.intersectTriangle(a.fromArray(positions, indices[face] * 3), b.fromArray(positions, indices[face + 1] * 3),
      c.fromArray(positions, indices[face + 2] * 3), false, hit)) eyeZ = Math.max(eyeZ, hit.z)
  }
  const eyeColor = new Color('#161e13')
  const eyes = [-1, 1].map(sign => {
    const eye = new SphereGeometry(0.011, 6, 4).scale(1.1, 1.05, 0.52).translate(eyeX, eyeY, sign * (eyeZ - 0.001))
    eye.deleteAttribute('uv')
    return colorGeometry(eye, eyeColor)
  })
  const parts = [body, fins, ...eyes]
  const merged = mergeGeometries(parts, false)!
  parts.forEach(part => part.dispose())
  return merged
}

const FISH_MESH_RESOLUTION = {
  full: [28, 14],
  medium: [14, 8],
  low: [8, 6],
} as const

function createFishDetailGeometry(detail: FishMeshDetail, orange: InstancedBufferAttribute) {
  const [rings, sides] = FISH_MESH_RESOLUTION[detail]
  return createFishGeometry(rings, sides).setAttribute('foidOrange', orange)
}

function fishOrange(count: number) {
  const random = seededRandom(611), orangeShare = 0.28
  return new InstancedBufferAttribute(Float32Array.from({ length: count }, () => {
    const sample = random()
    return sample < orangeShare ? 0.3 + 0.7 * sample / orangeShare : 0
  }), 1)
}

function meshDetailControl(mesh: Mesh, initialDetail: FishMeshDetail, createGeometry: (detail: FishMeshDetail) => BufferGeometry) {
  let currentDetail = initialDetail
  return (detail: FishMeshDetail) => {
    if (currentDetail === detail) return
    const previous = mesh.geometry
    mesh.geometry = createGeometry(detail)
    currentDetail = detail
    previous.dispose()
  }
}

export function createFishMesh(school: FishSchool, maxTextureSize = school.count, detail: FishMeshDetail = 'full') {
  const orange = fishOrange(school.count)
  const createGeometry = (quality: FishMeshDetail) => createFishDetailGeometry(quality, orange)
  // Instanced matrices/colors and Three's own inputs also consume locations.
  // Tile the pose texture when the device can't fit one row per fish.
  const columns = Math.ceil(school.count / maxTextureSize)
  const width = FISH_POSE_TEXELS * columns, height = Math.ceil(school.count / columns)
  const poseData = new Float32Array(width * height * 4)
  const poseTexture = new DataTexture(poseData, width, height, RGBAFormat, FloatType)
  poseTexture.name = 'TanksFishPose'
  poseTexture.minFilter = NearestFilter; poseTexture.magFilter = NearestFilter
  poseTexture.generateMipmaps = false
  const updatePose = () => {
    for (let i = 0; i < school.count; i++) {
      let at = i * FISH_POSE_TEXELS * 4
      for (const packed of school.spines.packed) {
        for (let k = 0; k < 4; k++) poseData[at++] = packed[i * 4 + k]
      }
      for (let k = 0; k < 4; k++) poseData[at++] = school.spines.fins[i * 4 + k]
    }
    poseTexture.needsUpdate = true
  }
  updatePose()
  const material = fishMaterial({ value: poseTexture }, columns)
  const mesh = new InstancedMesh(createGeometry(detail), material, school.count)
  mesh.instanceMatrix.setUsage(DynamicDrawUsage)
  mesh.frustumCulled = false
  return { mesh, poseTexture, updatePose, setDetail: meshDetailControl(mesh, detail, createGeometry) }
}

type GpuFishUniforms = {
  uSchoolPosition: { value: Texture }
  uSchoolTraits: { value: Texture }
  uSchoolOrientation?: { value: Texture }
  uSchoolWidth: { value: number }
}

const GPU_FISH_SHADER = /* glsl */ `
  #define TANKS_GPU_FISH
  uniform highp sampler2D uSchoolPosition;
  uniform highp sampler2D uSchoolTraits;
  uniform highp sampler2D uSchoolOrientation;
  uniform int uSchoolWidth;

  ivec2 foidSchoolCell() {
    return ivec2(gl_InstanceID % uSchoolWidth, gl_InstanceID / uSchoolWidth);
  }

  vec2 foidRotate(vec2 value, vec2 heading) {
    return vec2(value.x * heading.x - value.y * heading.y, value.x * heading.y + value.y * heading.x);
  }
`

function fishMaterial(poseTexture: { value: Texture }, poseColumns: number, gpu?: GpuFishUniforms, hasRoll = false) {
  const hasPitch = gpu?.uSchoolOrientation !== undefined
  const material = new MeshStandardMaterial({
    name: 'TanksFish',
    color: '#e6e6e6', vertexColors: true, roughness: 0.39, metalness: 0.18, envMapIntensity: 0.8,
  })
  material.onBeforeCompile = shader => {
    shader.uniforms.uFoidPose = poseTexture
    shader.uniforms.uFoidPoseColumns = { value: poseColumns }
    if (gpu) Object.assign(shader.uniforms, gpu)
    shader.vertexShader = `${gpu ? GPU_FISH_SHADER : ''}\n${SPINE_SHADER}\n${shader.vertexShader}`
      .replace('#include <color_vertex>', `
        #include <color_vertex>
        vColor.rgb *= mix(vec3(1.0), vec3(1.0, 0.55, 0.58), foidOrange);
      `)
      .replace('#include <beginnormal_vertex>', `
        #include <beginnormal_vertex>
        mat3 foidFinRotation;
        vec3 foidLocal = foidFinPosition(position, foidFinRotation);
        vec2 foidForward;
        vec2 foidCenter = foidFrame(foidLocal.x, foidForward);
        if (abs(finRole) > 0.5) {
          vec2 rootA = foidPoint(${Math.floor(FIN_ROOT).toFixed(1)}), rootB = foidPoint(${(Math.floor(FIN_ROOT) + 1).toFixed(1)});
          foidCenter = mix(rootA, rootB, ${FIN_ROOT - Math.floor(FIN_ROOT)});
          foidForward = -normalize(rootB - rootA);
        }
        objectNormal = foidFinRotation * objectNormal;
        objectNormal.xz = vec2(
          objectNormal.x * foidForward.x - objectNormal.z * foidForward.y,
          objectNormal.x * foidForward.y + objectNormal.z * foidForward.x
        );
        ${gpu ? `
          ivec2 fishCell = foidSchoolCell();
          vec4 schoolPose = texelFetch(uSchoolPosition, fishCell, 0);
          float schoolScale = texelFetch(uSchoolTraits, fishCell, 0).x;
          vec2 schoolHeading = vec2(cos(schoolPose.w), sin(schoolPose.w));
          ${hasPitch ? `
            vec4 orientation = texelFetch(uSchoolOrientation, fishCell, 0);
            ${hasRoll ? `
              vec2 rollRotation = vec2(cos(orientation.g), sin(orientation.g));
              objectNormal.yz = foidRotate(objectNormal.yz, rollRotation);
            ` : ''}
            vec2 pitchRotation = vec2(cos(orientation.r), sin(orientation.r));
            objectNormal.xy = foidRotate(objectNormal.xy, pitchRotation);
          ` : ''}
          objectNormal.xz = foidRotate(objectNormal.xz, schoolHeading);
        ` : ''}
      `)
      .replace('#include <begin_vertex>', `
        #include <begin_vertex>
        transformed.xz = foidCenter + foidForward * (abs(finRole) * (foidLocal.x - 0.20))
          + vec2(-foidForward.y, foidForward.x) * foidLocal.z;
        transformed.y = foidLocal.y;
        ${gpu ? `
          ${hasRoll ? 'transformed.yz = foidRotate(transformed.yz, rollRotation);' : ''}
          ${hasPitch ? 'transformed.xy = foidRotate(transformed.xy, pitchRotation);' : ''}
          transformed.xz = schoolPose.xy + foidRotate(transformed.xz * schoolScale, schoolHeading);
          transformed.y = transformed.y * schoolScale - schoolPose.z;
        ` : ''}
      `)
  }
  material.customProgramCacheKey = () => gpu ? `tanks-gpu-fish-pose-v7-${hasPitch}-${hasRoll}` : 'tanks-cpu-fish-pose-v7'
  return material
}

export interface GpuFishRenderState {
  readonly position: Texture
  readonly motion?: Texture
  readonly pose?: Texture
  /** Pitch in radians about the local Z axis, with positive values climbing. */
  readonly pitch?: Texture
  /** Pitch (red) and roll about local +X (green), in radians. Applied roll, pitch, then heading. */
  readonly orientation?: Texture
  readonly traits: Texture
  readonly width: number
}

const GPU_POSE_FRAGMENT = /* glsl */ `
  uniform highp sampler2D uSchoolMotion;
  uniform highp sampler2D uSchoolTraits;
  uniform vec3 uStrokeBalance;
  uniform float uStrokeAmplitude;
  out vec4 packedPose;

  void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);
    int column = texel.x % ${FISH_POSE_TEXELS};
    ivec2 cell = ivec2(texel.x / ${FISH_POSE_TEXELS}, texel.y);
    vec4 motion = texelFetch(uSchoolMotion, cell, 0);
    vec4 traits = texelFetch(uSchoolTraits, cell, 0);
    float speed = motion.x, phase = motion.y;
    float turn = clamp(motion.z * traits.x * ${FISH_LENGTH.toFixed(4)} / max(speed, 0.22), -0.75, 0.75);
    if (column == ${SPINE_TEXELS}) {
      float sweep = 0.11 * sin(phase) + 0.1 * turn;
      float feather = 0.09 * cos(phase);
      packedPose = vec4(sweep, -sweep, feather, -feather);
      return;
    }
    vec2 point = vec2(0.0);
    int first = column * 2;
    packedPose = vec4(0.0);
    for (int k = 0; k < ${SPINE_LINKS}; ++k) {
      float t = (float(k) + 0.5) / ${SPINE_LINKS.toFixed(1)};
      float head = 1.0 - smoothstep(${STROKE_REGIONS.headStart}, ${STROKE_REGIONS.headEnd}, t);
      float tail = smoothstep(${STROKE_REGIONS.tailStart}, ${STROKE_REGIONS.tailEnd}, t);
      float stroke = 1.0 + dot(vec3(head, 1.0 - head - tail, tail), uStrokeBalance - vec3(1.0));
      float amp = (0.16 + 0.34 * min(speed, 0.85)) * smoothstep(0.12, 1.0, t) * stroke * uStrokeAmplitude;
      float bend = amp * sin(phase - ${STROKE_PHASE_LAG} * t) - 0.68 * turn * t * mix(1.0, uStrokeBalance.x, head);
      // Integrate unit directions so the FK chain conserves each link's length.
      point -= ${String(FISH_LENGTH / SPINE_LINKS)} * vec2(cos(bend), sin(bend));
      if (k == first) packedPose.xy = point;
      if (k == first + 1) {
        packedPose.zw = point;
        break;
      }
    }
  }
`

function createGpuFishGeometry(detail: FishMeshDetail, count: number, orange: InstancedBufferAttribute) {
  const base = createFishDetailGeometry(detail, orange)
  const geometry = new InstancedBufferGeometry()
  geometry.setIndex(base.getIndex())
  for (const [name, attribute] of Object.entries(base.attributes)) geometry.setAttribute(name, attribute)
  geometry.instanceCount = count
  return geometry
}

function createGpuPosePass(count: number, state: GpuFishRenderState, motion: Texture) {
  // Pack each fish's pose horizontally into the same grid as the school state.
  const pose = new WebGLRenderTarget(FISH_POSE_TEXELS * state.width, Math.ceil(count / state.width), {
    type: FloatType, format: RGBAFormat, minFilter: NearestFilter, magFilter: NearestFilter,
    depthBuffer: false, generateMipmaps: false,
  })
  pose.texture.name = 'TanksGpuFishPose'
  const passMaterial = new ShaderMaterial({
    glslVersion: GLSL3, toneMapped: false, depthTest: false, depthWrite: false,
    uniforms: {
      uSchoolMotion: { value: motion }, uSchoolTraits: { value: state.traits },
      uStrokeBalance: { value: new Vector3(STROKE_BALANCE.headSway, STROKE_BALANCE.bodyFlex, STROKE_BALANCE.tailDrive) },
      uStrokeAmplitude: { value: STROKE_BALANCE.amplitude },
    },
    vertexShader: 'void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: GPU_POSE_FRAGMENT,
  })
  const passGeometry = new PlaneGeometry(2, 2), passScene = new Scene(), passCamera = new Camera()
  const quad = new Mesh(passGeometry, passMaterial)
  quad.frustumCulled = false
  passScene.add(quad)

  return {
    texture: pose.texture,
    setStrokeBalance(profile: Readonly<StrokeBalance>) {
      passMaterial.uniforms.uStrokeBalance.value.set(profile.headSway, profile.bodyFlex, profile.tailDrive)
      passMaterial.uniforms.uStrokeAmplitude.value = profile.amplitude * Math.sqrt(profile.resistance)
    },
    update(renderer: WebGLRenderer) {
      passMaterial.uniforms.uSchoolMotion.value = state.motion ?? motion
      const previousTarget = renderer.getRenderTarget()
      renderer.setRenderTarget(pose)
      try { renderer.render(passScene, passCamera) }
      finally { renderer.setRenderTarget(previousTarget) }
    },
    dispose() { pose.dispose(); passMaterial.dispose(); passGeometry.dispose() },
  }
}

export function createGpuFishMesh(school: FishSchool, state: GpuFishRenderState, detail: FishMeshDetail = 'full') {
  const motion = state.motion
  const pass = !state.pose && motion ? createGpuPosePass(school.count, state, motion) : null
  const texture = state.pose ?? pass?.texture
  if (!texture) throw new Error('GPU fish need a pose texture or motion for pose generation.')

  const count = school.count
  const orange = fishOrange(count)
  const createGeometry = (quality: FishMeshDetail) => createGpuFishGeometry(quality, count, orange)
  const pose = { value: texture }
  const hasRoll = state.orientation !== undefined
  const orientation = state.orientation ?? state.pitch
  const binding: GpuFishUniforms = {
    uSchoolPosition: { value: state.position },
    uSchoolTraits: { value: state.traits },
    ...(orientation ? { uSchoolOrientation: { value: orientation } } : {}),
    uSchoolWidth: { value: state.width },
  }
  const material = fishMaterial(pose, state.width, binding, hasRoll)
  const mesh = new Mesh(createGeometry(detail), material)
  mesh.frustumCulled = false

  return {
    mesh,
    setDetail: meshDetailControl(mesh, detail, createGeometry),
    setStrokeBalance(profile: Readonly<StrokeBalance>) { pass?.setStrokeBalance(profile) },
    updatePose(renderer: WebGLRenderer) {
      pose.value = state.pose ?? texture
      binding.uSchoolPosition.value = state.position
      const nextOrientation = hasRoll ? state.orientation : state.pitch
      if (binding.uSchoolOrientation && nextOrientation) binding.uSchoolOrientation.value = nextOrientation
      pass?.update(renderer)
    },
    dispose() { pass?.dispose() },
  }
}
