import {
  BufferGeometry, Camera, DataTexture, Float32BufferAttribute, FloatType, GLSL3,
  Mesh, NearestFilter, NoBlending, RawShaderMaterial, RGBAFormat, Scene, Vector4,
  WebGLRenderTarget, type Texture, type WebGLRenderer,
} from 'three'
import { FISH_DEPTH, FISH_PITCH } from './depth'
import { FISH_LENGTH } from './locomotion'
import { FEED_RESPONSE, FISH_ROAM_ROUTE, FISH_WALL_LOOKAHEAD, PENS, type Disturbance, type FishSchool } from './simulation'
import { GLSL_SWIM_PERSONALITY, SWIM_PERSONALITY, type SwimPersonality } from './swimPersonality'
import { BREAD_SURFACE_DEPTH, MAX_BREAD_TARGETS, readPackedBreadFishPose, type BreadFishPose, type BreadTarget } from './breadTargets'

const MAX_DISTURBANCES = 8

const vertexShader = `
  precision highp float;
  in vec3 position;
  void main() { gl_Position = vec4(position, 1.0); }
`

const fragmentShader = `
  precision highp float;
  precision highp int;
  precision highp sampler2D;

  uniform sampler2D uPosition, uMotion, uAuxiliary, uTravel, uTraits;
  uniform int uWidth, uCount, uTick, uDisturbanceCount;
  uniform float uDt, uTime, uMaxDepth;
  uniform vec4 uSwimPersonality;
  uniform float uPaceForLoad;
  uniform ivec2 uPenRanges[${PENS.length}];
  uniform vec4 uPenBounds[${PENS.length}];
  uniform vec4 uDisturbances[${MAX_DISTURBANCES}];
  uniform int uBreadCount;
  uniform vec4 uBread[${MAX_BREAD_TARGETS}];
  layout(location = 0) out vec4 nextPosition;
  layout(location = 1) out vec4 nextMotion;
  layout(location = 2) out vec4 nextAuxiliary;
  layout(location = 3) out vec4 nextTravel;

  const float PI = 3.141592653589793;
  const float TAU = 2.0 * PI;
  const float SURFACE = ${FISH_DEPTH.surfaceClearance.toFixed(4)};
  const float BODY_LENGTH = ${FISH_LENGTH.toFixed(4)};

  float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }
  float wrapAngle(float angle) { return mod(angle + PI, TAU) - PI; }
  float extentOf(vec2 p) { vec2 p2 = p * p; return sqrt(sqrt(dot(p2, p2))); }
  vec2 direction(float angle) { return vec2(cos(angle), sin(angle)); }
  ivec2 texel(int id) { return ivec2(id % uWidth, id / uWidth); }

  uint hash(uint value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    return value ^ (value >> 16u);
  }

  ${GLSL_SWIM_PERSONALITY}

  void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    int id = at.y * uWidth + at.x;
    if (id >= uCount) {
      nextPosition = vec4(0.0);
      nextMotion = vec4(0.0);
      nextAuxiliary = vec4(0.0, -1.0, 0.0, 0.0);
      nextTravel = vec4(0.0);
      return;
    }

    vec4 position = texelFetch(uPosition, at, 0);
    vec4 motion = texelFetch(uMotion, at, 0);
    vec4 auxiliary = texelFetch(uAuxiliary, at, 0);
    vec4 travel = texelFetch(uTravel, at, 0);
    vec4 traits = texelFetch(uTraits, at, 0);
    int pen = 0;
    for (int i = 1; i < ${PENS.length}; i++) {
      if (id >= uPenRanges[i].x) pen = i;
      else break;
    }
    ivec2 range = uPenRanges[pen];
    vec2 center = uPenBounds[pen].xy;
    vec2 halfSize = uPenBounds[pen].zw;
    vec2 local = position.xy - center;
    vec2 along = direction(position.w);
    vec2 normalized = local / halfSize;
    vec2 normal = normalized * normalized * normalized / halfSize;
    // Use the tangent and curvature of a rounded rectangle to fill the pen.
    float extent = extentOf(normalized);
    float roam = sin(uTime * (0.09 + traits.z * 0.07) + traits.z * 30.0);
    vec2 personality = sampleSwimPersonality(traits.z, uTime, uSwimPersonality);
    float swimDirection = personality.y;
    float preferredReach = 0.5 + (motion.w - 0.5) * ${FISH_ROAM_ROUTE.spread};
    float edgeReach = ${FISH_ROAM_ROUTE.outerReach} * smoothstep(${FISH_ROAM_ROUTE.outerStart}, ${FISH_ROAM_ROUTE.outerFull}, motion.w);
    float preferredExtent = clamp(preferredReach + edgeReach + ${FISH_ROAM_ROUTE.fastExcursion} * roam,
      ${FISH_ROAM_ROUTE.min}, ${FISH_ROAM_ROUTE.max});
    float tangent = extent > 0.035 ? atan(normal.x, -normal.y) + (swimDirection < 0.0 ? PI : 0.0) : position.w;
    float correction = clamp((extent - preferredExtent) * 2.4, -0.65, 0.72) * swimDirection;
    vec2 contourBend = normalized * normal.yx / halfSize;
    float normalSquared = dot(normal, normal);
    float curvature = min(3.0, 3.0 * dot(contourBend, contourBend)
      / max(0.000001, normalSquared * sqrt(normalSquared)));
    float requestedTurn = swimDirection * curvature * motion.x
      + 2.5 * wrapAngle(tangent + correction - position.w);

    float column = uMaxDepth - SURFACE;
    float currentLane = clamp((position.z - SURFACE) / column, 0.0, 1.0);
    if (auxiliary.y < 0.0 && uTime >= travel.z) {
      float trip = sampleSwimTrip(traits.z, uTime, uSwimPersonality, uMaxDepth);
      if (trip >= 0.0 && auxiliary.y != -2.0 - trip) {
        auxiliary.y = trip;
        auxiliary.zw = swimTripTarget(local, halfSize, position.w, traits.z, trip);
        travel.x = swimTripDepth(currentLane, traits.z, trip);
        travel.z = uTime + (mod(trip, 2.0) == 0.0 ? 25.0 : 13.0);
      }
    }

    vec2 goalOffset = auxiliary.zw - local;
    float goalDistance = length(goalOffset);
    if (auxiliary.y >= 0.0) {
      bool isCrossing = mod(auxiliary.y, 2.0) == 0.0;
      bool canceled = isCrossing ? uSwimPersonality.w <= 0.0 : uSwimPersonality.y <= 0.0;
      if (goalDistance < 0.38 || uTime >= travel.z || canceled) {
        auxiliary.y = -2.0 - auxiliary.y;
        travel.y = currentLane;
        travel.z = uTime + 2.2;
      } else {
        float goalTurn = 2.5 * wrapAngle(atan(goalOffset.y, goalOffset.x) - position.w);
        requestedTurn = mix(requestedTurn, goalTurn, 0.92);
      }
    }

    float bodyLength = traits.x * BODY_LENGTH;
    float crowdTurn = 0.0, braking = 0.0, verticalAvoidance = 0.0;
    // Sample a bounded number of same-pen fish. Keeping a sample for several
    // ticks trades exact neighbor choice for coherent steering at high counts.
    uint sampleSeed = uint(id) * 27449u + uint(uTick / 8) * 747796405u;
    for (int k = 0; k < 8; k++) {
      int otherId = range.x + int(hash(sampleSeed + uint(k) * 1597334677u) % uint(range.y));
      if (otherId == id) continue;
      vec3 other = texelFetch(uPosition, texel(otherId), 0).xyz;
      float depthOffset = other.z - position.z;
      if (abs(depthOffset) > 0.35) continue;
      vec2 offset = other.xy - position.xy;
      if (dot(offset, offset) > bodyLength * bodyLength * 1.7) continue;
      float forward = dot(along, offset);
      float side = cross2(along, offset);
      float closeness = max(0.0, 1.0 - abs(forward) / (bodyLength * 1.15)
        - abs(side) / (bodyLength * 0.48) - abs(depthOffset) * 2.6);
      float sideSign = abs(side) > 0.005 ? sign(side) : (otherId < id ? -1.0 : 1.0);
      crowdTurn -= sideSign * closeness * 1.25;
      if (forward > 0.0) braking = max(braking, closeness);
      verticalAvoidance -= sign(depthOffset) * closeness * 0.06;
    }

    float alarm = 0.0, feeding = 0.0;
    for (int i = 0; i < ${MAX_DISTURBANCES}; i++) {
      if (i >= uDisturbanceCount) break;
      vec4 event = uDisturbances[i];
      vec2 offset = event.xy - position.xy;
      float distance = length(offset) + 0.001;
      if (distance > 3.0) continue;
      float side = cross2(along, offset) / distance;
      if (event.w > 0.0) {
        float proximity = max(0.0, 1.0 - length(vec2(distance, position.z * ${FEED_RESPONSE.depthWeight})) / ${FEED_RESPONSE.radius});
        float attraction = proximity * event.w * min(1.0, event.z * 0.8)
          * clamp((${FEED_RESPONSE.lifetime.toFixed(1)} - event.z) / ${FEED_RESPONSE.fade}, 0.0, 1.0);
        requestedTurn += side * attraction * 1.35;
        feeding = max(feeding, attraction);
      } else {
        float pressure = exp(-distance * 1.25 - event.z * 1.4) * -event.w * 3.2;
        requestedTurn -= side * pressure * 2.0;
        alarm = max(alarm, pressure);
      }
    }

    vec2 ahead = local + along * (bodyLength * ${FISH_WALL_LOOKAHEAD.probeBody} + motion.x * ${FISH_WALL_LOOKAHEAD.probeSpeed});
    vec2 intrusion = max(abs(ahead) - halfSize + ${FISH_WALL_LOOKAHEAD.noseClearance}, vec2(0.0));
    vec2 inward = -sign(ahead) * intrusion;
    float wallTurn = cross2(along, inward) * 7.0;
    if (abs(wallTurn) < 0.2) wallTurn += length(intrusion);
    requestedTurn += wallTurn + clamp(crowdTurn, -0.8, 0.8);

    float strikeSpeed = 0.0;
    float returnDepth = -1.0;
    for (int i = 0; i < uBreadCount; i++) {
      vec4 target = uBread[i];
      if (int(target.z) != id) continue;
      if (target.w >= 0.0) {
        returnDepth = clamp(target.w, SURFACE, uMaxDepth);
        break;
      }
      vec2 offset = target.xy - position.xy;
      float aim = wrapAngle(atan(offset.y, offset.x) - position.w);
      requestedTurn = 3.2 * aim + wallTurn + clamp(crowdTurn * 0.25, -0.2, 0.2);
      strikeSpeed = clamp(0.26 + length(offset) * 1.42, 0.26, 1.23) * (0.64 + 0.36 * max(0.0, cos(aim)));
      break;
    }
    bool diving = returnDepth >= 0.0;

    float turn = mix(motion.z, clamp(requestedTurn, -2.8, 2.8), min(1.0, uDt * 8.0));
    float heading = wrapAngle(position.w + turn * uDt);
    float desiredSpeed = traits.w * (0.76 + 0.19 * roam + alarm * 0.25) * personality.x;
    desiredSpeed *= (1.0 - braking * 0.36) * uPaceForLoad;
    if (strikeSpeed > 0.0) desiredSpeed = strikeSpeed;
    if (diving) desiredSpeed = max(desiredSpeed, 0.95 * clamp((returnDepth - position.z) / 0.36, 0.0, 1.0));
    float speed = mix(motion.x, max(0.15, desiredSpeed), min(1.0, uDt * 3.5));
    vec2 proposed = local + direction(position.w + turn * uDt * 0.5) * speed * uDt;
    // Position is the head. Allow for the trailing body, tail stroke and fins.
    vec2 tailOffset = -direction(heading) * bodyLength;
    vec2 clearance = vec2(0.062 + bodyLength * 0.205);
    vec2 bounded = clamp(proposed, -halfSize + clearance - min(tailOffset, vec2(0.0)),
      halfSize - clearance - max(tailOffset, vec2(0.0)));
    vec2 contact = bounded - proposed;
    turn += clamp(cross2(along, contact) * 14.0, -0.35, 0.35);

    bool traveling = auxiliary.y >= 0.0;
    float targetDepth = SURFACE + (traveling ? travel.x : travel.y) * column
      + clamp(verticalAvoidance, -0.10, 0.10) - feeding * 0.42;
    vec2 displacement = bounded - local;
    float moved = length(displacement);
    float planarSpeed = moved / max(uDt, 0.000001);
    float alignment = traveling ? max(0.0, dot(displacement, goalOffset) / max(moved * goalDistance, 0.000001)) : 1.0;
    float depth = advanceSwimDepth(position.z, targetDepth, planarSpeed, traveling ? max(0.48, goalDistance - 0.32) : 0.65,
      alignment, uMaxDepth, uDt);
    if (strikeSpeed > 0.0) {
      depth = max(${BREAD_SURFACE_DEPTH}, position.z - uDt * clamp((position.z - ${BREAD_SURFACE_DEPTH}) * 2.6, 0.16, 1.02));
    }
    float targetPitch = atan(position.z - depth, max(planarSpeed, ${FISH_PITCH.minSpeed}) * max(uDt, 0.000001));
    if (diving) {
      float drop = returnDepth - position.z;
      float downSpeed = mix(travel.w, clamp(drop * 5.4, -0.7, 1.30), 1.0 - exp(-uDt * 10.0));
      depth = clamp(position.z + uDt * downSpeed, min(position.z, ${BREAD_SURFACE_DEPTH}), max(position.z, uMaxDepth));
      targetPitch = -0.76 * smoothstep(0.0, 0.28, drop);
    }
    travel.w = (depth - position.z) / max(uDt, 0.000001);
    float pitchLimit = diving ? 0.76 : ${FISH_PITCH.max};
    float pitch = mix(auxiliary.x, clamp(targetPitch, -pitchLimit, pitchLimit), min(1.0, uDt * (diving ? 10.0 : ${FISH_PITCH.response.toFixed(1)})));
    float divingLimit = diving ? asin(clamp((depth - ${BREAD_SURFACE_DEPTH}) / bodyLength, 0.0, 1.0))
      : clamp((depth - ${FISH_PITCH.surfaceMargin}) / bodyLength, 0.0, ${FISH_PITCH.max});
    auxiliary.x = max(-divingLimit, pitch);
    float frequency = clamp(0.7 + 2.3 * speed / bodyLength, 0.7, 4.2);
    float phase = mod(motion.y + uDt * frequency * TAU, TAU);
    nextPosition = vec4(bounded + center, depth, heading);
    nextMotion = vec4(speed, phase, turn, motion.w);
    nextAuxiliary = auxiliary;
    nextTravel = travel;
  }
`

/** Approximate large schools directly in the renderer's WebGL2 context.
 * Position stores head x/z, positive depth, and heading in radians. Motion stores
 * speed, phase, turning rate in radians per second, and seeded route extent.
 * Auxiliary stores pitch, trip event status, and the pen-local target x/z.
 * Travel stores the target and settled depths as column fractions, plus the deadline.
 */
export class GpuFishSchool {
  readonly width: number
  readonly height: number
  readonly traits: DataTexture
  private readonly initialPosition: DataTexture
  private readonly initialMotion: DataTexture
  private readonly initialAuxiliary: DataTexture
  private readonly initialTravel: DataTexture
  private readonly targets: [WebGLRenderTarget, WebGLRenderTarget]
  private readonly geometry = new BufferGeometry()
  private readonly material: RawShaderMaterial
  private readonly compute = new Scene()
  private readonly camera = new Camera()
  private readonly events = Array.from({ length: MAX_DISTURBANCES }, () => new Vector4())
  private readonly bread = Array.from({ length: MAX_BREAD_TARGETS }, () => new Vector4())
  private breadPositions?: Float32Array
  private breadPoseReady = false
  private breadReadPending = false
  private breadReadTime = -Infinity
  private targetIndex = -1
  private tick = 0
  private time = 0

  constructor(private readonly renderer: WebGLRenderer, school: FishSchool) {
    const gl = renderer.getContext() as WebGL2RenderingContext
    if (!renderer.extensions.has('EXT_color_buffer_float') || gl.getParameter(gl.MAX_DRAW_BUFFERS) < 4
      || gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) < 4) {
      throw new Error('GPU schooling requires WebGL2 with four floating-point color attachments.')
    }
    const limit = renderer.capabilities.maxTextureSize
    this.width = Math.min(limit, 256, Math.ceil(Math.sqrt(school.count)))
    this.height = Math.ceil(school.count / this.width)
    if (school.count < 1 || this.height > limit) throw new Error('The GPU school exceeds the available texture size.')

    const allocate = () => new Float32Array(this.width * this.height * 4)
    const positions = allocate(), motions = allocate(), auxiliary = allocate(), travel = allocate(), traits = allocate()
    const { settledLane } = school.getNavigationSeed()
    for (let i = 0; i < school.count; i++) {
      const at = i * 4, pen = PENS[school.penIndex[i]]
      const x = (school.x[i] - pen.x) / pen.halfWidth, z = (school.z[i] - pen.z) / pen.halfLength
      positions.set([school.x[i], school.z[i], school.depth[i], school.heading[i]], at)
      motions.set([school.speed[i], school.phase[i], school.turn[i], (x ** 4 + z ** 4) ** 0.25], at)
      auxiliary[at + 1] = -1
      travel[at + 1] = settledLane[i]
      traits.set([school.length[i], school.depth[i], school.individuality[i], school.cruiseSpeed[i]], at)
    }
    this.initialPosition = this.texture(positions)
    this.initialMotion = this.texture(motions)
    this.initialAuxiliary = this.texture(auxiliary)
    this.initialTravel = this.texture(travel)
    this.traits = this.texture(traits)
    const target = () => new WebGLRenderTarget(this.width, this.height, {
      count: 4, type: FloatType, format: RGBAFormat, minFilter: NearestFilter,
      magFilter: NearestFilter, depthBuffer: false, stencilBuffer: false, generateMipmaps: false,
    })
    this.targets = [target(), target()]
    const ranges = new Int32Array(PENS.length * 2)
    let start = 0
    const bounds = PENS.map((pen, index) => {
      const count = index === 0 ? school.mainPopulation : pen.population
      ranges.set([start, count], index * 2)
      start += count
      return new Vector4(pen.x, pen.z, pen.halfWidth, pen.halfLength)
    })
    this.material = new RawShaderMaterial({
      glslVersion: GLSL3, vertexShader, fragmentShader,
      depthTest: false, depthWrite: false, toneMapped: false, blending: NoBlending,
      uniforms: {
        uPosition: { value: this.initialPosition }, uMotion: { value: this.initialMotion },
        uAuxiliary: { value: this.initialAuxiliary }, uTravel: { value: this.initialTravel }, uTraits: { value: this.traits },
        uWidth: { value: this.width }, uCount: { value: school.count }, uTick: { value: 0 },
        uDt: { value: 0 }, uTime: { value: 0 }, uMaxDepth: { value: school.getMaxDepth() },
        uPaceForLoad: { value: 1 },
        uSwimPersonality: { value: new Vector4(SWIM_PERSONALITY.bursts, SWIM_PERSONALITY.restlessness,
          SWIM_PERSONALITY.turns, SWIM_PERSONALITY.crossings) },
        uPenRanges: { value: ranges }, uPenBounds: { value: bounds },
        uDisturbanceCount: { value: 0 }, uDisturbances: { value: this.events },
        uBreadCount: { value: 0 }, uBread: { value: this.bread },
      },
    })
    this.geometry.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3))
    const triangle = new Mesh(this.geometry, this.material)
    triangle.frustumCulled = false
    this.compute.add(triangle)

    const previousTarget = renderer.getRenderTarget()
    const face = renderer.getActiveCubeFace(), level = renderer.getActiveMipmapLevel()
    try {
      for (const renderTarget of this.targets) {
        renderer.setRenderTarget(renderTarget)
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error('The GPU could not allocate the fish simulation targets.')
        }
      }
      this.validateShader()
    } catch (error) {
      this.dispose()
      throw error
    } finally {
      renderer.setRenderTarget(previousTarget, face, level)
    }
  }

  private texture(data: Float32Array): DataTexture {
    const texture = new DataTexture(data, this.width, this.height, RGBAFormat, FloatType)
    texture.needsUpdate = true
    return texture
  }

  get position(): Texture { return this.targetIndex < 0 ? this.initialPosition : this.targets[this.targetIndex].textures[0] }
  get motion(): Texture { return this.targetIndex < 0 ? this.initialMotion : this.targets[this.targetIndex].textures[1] }
  get pitch(): Texture { return this.targetIndex < 0 ? this.initialAuxiliary : this.targets[this.targetIndex].textures[2] }
  private get travel(): Texture { return this.targetIndex < 0 ? this.initialTravel : this.targets[this.targetIndex].textures[3] }

  setSwimPersonality(profile: Readonly<SwimPersonality>) {
    this.material.uniforms.uSwimPersonality.value.set(profile.bursts, profile.restlessness, profile.turns, profile.crossings)
  }
  setSwimResistance(resistance: number) {
    this.material.uniforms.uPaceForLoad.value = 1 / Math.sqrt(resistance)
  }

  private validateShader() {
    const { debug } = this.renderer
    const { checkShaderErrors, onShaderError } = debug
    debug.checkShaderErrors = true
    debug.onShaderError = (gl, program, vertex, fragment) => {
      const details = [gl.getProgramInfoLog(program), gl.getShaderInfoLog(vertex), gl.getShaderInfoLog(fragment)]
        .filter(Boolean).join('\n')
      throw new Error(`The GPU could not compile the fish simulation shader. ${details}`)
    }
    try {
      // The first draw compiles the shader. Leave the public state on the seeded textures.
      this.renderStep(0)
    } finally {
      debug.checkShaderErrors = checkShaderErrors
      debug.onShaderError = onShaderError
    }
  }

  readBreadFishPose(fish: number, pose: BreadFishPose) {
    if (this.targetIndex < 0) return readPackedBreadFishPose(this.initialPosition.image.data, fish, pose)
    return this.breadPoseReady && this.breadPositions !== undefined && readPackedBreadFishPose(this.breadPositions, fish, pose)
  }

  refreshBreadFishPoses() {
    if (this.targetIndex < 0 || this.breadReadPending || this.time - this.breadReadTime < 0.08) return
    const positions = this.breadPositions ??= new Float32Array(this.width * this.height * 4)
    this.breadReadPending = true
    this.breadReadTime = this.time
    void this.renderer.readRenderTargetPixelsAsync(this.targets[this.targetIndex], 0, 0, this.width, this.height, positions, undefined, 0)
      .then(() => { this.breadPoseReady = true }, () => { this.breadPoseReady = false })
      .finally(() => { this.breadReadPending = false })
  }

  step(dt: number, maxDepth: number, disturbances: readonly Disturbance[], breadTargets: readonly BreadTarget[] = []) {
    if (!(dt > 0) || !Number.isFinite(dt)) return
    const elapsed = Math.min(dt, 0.05)
    this.time += elapsed
    const count = Math.min(disturbances.length, MAX_DISTURBANCES)
    for (let i = 0; i < count; i++) {
      const event = disturbances[i]
      this.events[i].set(event.x, event.z, event.age, event.kind === 'food' ? event.strength : -event.strength)
    }
    const { uniforms } = this.material
    uniforms.uPosition.value = this.position
    uniforms.uMotion.value = this.motion
    uniforms.uAuxiliary.value = this.pitch
    uniforms.uTravel.value = this.travel
    uniforms.uDt.value = elapsed
    uniforms.uTime.value = this.time
    uniforms.uTick.value = this.tick++
    uniforms.uMaxDepth.value = Number.isFinite(maxDepth)
      ? Math.min(FISH_DEPTH.max, Math.max(FISH_DEPTH.min, maxDepth)) : FISH_DEPTH.default
    uniforms.uDisturbanceCount.value = count
    const breadCount = Math.min(breadTargets.length, MAX_BREAD_TARGETS)
    for (let i = 0; i < breadCount; i++) {
      const bread = breadTargets[i]
      if (bread.returnDepth === undefined) this.bread[i].set(bread.x, bread.z, bread.fish, -1)
      else this.bread[i].set(0, 0, bread.fish, bread.returnDepth)
    }
    uniforms.uBreadCount.value = breadCount

    const next = this.targetIndex === 0 ? 1 : 0
    this.renderStep(next)
    this.targetIndex = next
  }

  private renderStep(targetIndex: number) {
    const { renderer } = this
    const previousTarget = renderer.getRenderTarget()
    const face = renderer.getActiveCubeFace(), level = renderer.getActiveMipmapLevel()
    const autoClear = renderer.autoClear
    try {
      renderer.autoClear = false
      renderer.setRenderTarget(this.targets[targetIndex])
      renderer.render(this.compute, this.camera)
    } finally {
      renderer.setRenderTarget(previousTarget, face, level)
      renderer.autoClear = autoClear
    }
  }

  dispose() {
    this.initialPosition.dispose()
    this.initialMotion.dispose()
    this.initialAuxiliary.dispose()
    this.initialTravel.dispose()
    this.traits.dispose()
    this.targets.forEach(target => target.dispose())
    this.material.dispose()
    this.geometry.dispose()
  }
}
