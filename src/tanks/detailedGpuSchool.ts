import { DataTexture, FloatType, RGFormat, RGBAFormat } from 'three'
import { FISH_POSE_TEXELS } from './fish'
import { articulatedStrokeGains, DETAILED_STATE_FLOATS, FISH_LENGTH, SPINE_LINKS } from './locomotion'
import { PENS, type Disturbance, type FishSchool } from './simulation'
import { DETAILED_MECHANICS_SHADER, DETAILED_MECHANICS_WORKGROUP } from './detailedMechanicsShader'
import { createDetailedGpuNavigation, NAV_COMMAND_STRIDE, NAV_HISTORY_ROWS, NAV_POSE_STRIDE } from './detailedGpuNavigation'
import { TanksSceneError } from './errors'
import type { StrokeBalance } from './strokeBalance'
import { SWIM_PERSONALITY, type SwimPersonality } from './swimPersonality'
import { readPackedBreadFishPose, type BreadFishPose, type BreadTarget } from './breadTargets'

const STEP = 1 / 60
const SNAPSHOT_GROUP_SIZE = 64
const MECHANICS_STROKE_OFFSET = 8 + PENS.length * 4

function mechanicsStrokeGains(profile: Readonly<StrokeBalance>) {
  const gains = new Float32Array(SPINE_LINKS * 4)
  for (let k = 0; k < SPINE_LINKS; k++) {
    gains.set(articulatedStrokeGains(k, profile), k * 4)
    gains[k * 4 + 3] = profile.resistance
  }
  return gains
}

const SNAPSHOT_SHADER = /* wgsl */ `
  struct Settings { count: u32, paddedCount: u32, tick: u32, unused: u32 }
  struct Snapshot { failed: atomic<u32>, values: array<f32> }
  @group(0) @binding(0) var<uniform> settings: Settings;
  @group(0) @binding(1) var<storage, read> mechanics: array<array<f32, ${DETAILED_STATE_FLOATS}>>;
  @group(0) @binding(2) var<storage, read> poses: array<array<f32, ${NAV_POSE_STRIDE}>>;
  @group(0) @binding(3) var<storage, read_write> history: array<vec2f>;
  @group(0) @binding(4) var<storage, read_write> snapshot: Snapshot;

  @compute @workgroup_size(${SNAPSHOT_GROUP_SIZE})
  fn snapshotMain(@builtin(global_invocation_id) index: vec3u) {
    let fish = index.x;
    if (fish >= settings.count) { return; }
    let pose = poses[fish];
    if (pose[14] < 0.0) { atomicMax(&snapshot.failed, fish + 1u); }
    history[(settings.tick % ${NAV_HISTORY_ROWS}u) * settings.count + fish] = vec2f(pose[2], pose[3]);
    let surface = fish * 4u;
    snapshot.values[surface] = pose[0];
    snapshot.values[surface + 1u] = pose[1];
    snapshot.values[surface + 2u] = pose[9];
    snapshot.values[surface + 3u] = pose[6];
    let angle = vec2f(cos(pose[6]), sin(pose[6]));
    let side = vec2f(-angle.y, angle.x);
    let base = settings.paddedCount * 4u + fish * ${FISH_POSE_TEXELS * 4}u;
    var point = vec2f(0.0);
    for (var joint = 0u; joint < ${SPINE_LINKS}u; joint++) {
      let yaw = mechanics[fish][joint];
      point -= ${FISH_LENGTH / SPINE_LINKS} * vec2f(cos(yaw), sin(yaw));
      snapshot.values[base + joint * 2u] = dot(point, angle);
      snapshot.values[base + joint * 2u + 1u] = dot(point, side);
    }
    for (var fin = 0u; fin < 4u; fin++) {
      snapshot.values[base + ${SPINE_LINKS * 2}u + fin] = mechanics[fish][54u + fin];
    }
    let orientation = settings.paddedCount * ${4 + FISH_POSE_TEXELS * 4}u + fish * 2u;
    snapshot.values[orientation] = pose[16];
    snapshot.values[orientation + 1u] = pose[19];
  }
`

async function computePipeline(device: GPUDevice, code: string, entryPoint: string) {
  const module = device.createShaderModule({ code, label: entryPoint })
  const info = await module.getCompilationInfo()
  const failures = info.messages.filter(message => message.type === 'error')
  if (failures.length) throw new Error(failures.map(message => `${entryPoint}:${message.lineNum} ${message.message}`).join('\n'))
  return device.createComputePipelineAsync({ label: entryPoint, layout: 'auto', compute: { module, entryPoint } })
}

function createTexture(data: Float32Array<ArrayBuffer>, width: number, height: number) {
  const texture = new DataTexture(data, width, height, RGBAFormat, FloatType)
  texture.needsUpdate = true
  return texture
}

/** Full WebGPU simulation. Transfer only the presentation snapshot to the WebGL scene. */
export class DetailedGpuSchool {
  readonly width: number
  readonly position: DataTexture
  readonly traits: DataTexture
  readonly pose: DataTexture
  readonly orientation: DataTexture
  private readonly positionData: Float32Array<ArrayBuffer>
  private readonly poseData: Float32Array<ArrayBuffer>
  private readonly orientationData: Float32Array<ArrayBuffer>
  private readonly resources: GPUBuffer[] = []
  private readonly staging: { buffer: GPUBuffer; pending: boolean }[]
  private readonly snapshot: GPUBuffer
  private readonly snapshotSettings: GPUBuffer
  private readonly mechanicsState: GPUBuffer
  private readonly poses: GPUBuffer
  private readonly commands: GPUBuffer
  private readonly mechanicsSettings: GPUBuffer
  private readonly settings = new Uint32Array(4)
  private readonly byteLength: number
  private readonly count: number
  private navigation?: Awaited<ReturnType<typeof createDetailedGpuNavigation>>
  private mechanics!: GPUComputePipeline
  private mechanicsBindings!: GPUBindGroup
  private snapshotPipeline!: GPUComputePipeline
  private snapshotBindings!: GPUBindGroup
  private submitted = 0
  private published = 0
  private disposed = false
  private failed = false

  static async create(school: FishSchool, onError: (error: Error) => void) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new TanksSceneError('gpu-unavailable', 'The detailed GPU simulation requires a WebGPU-capable browser.')
    const device = await adapter.requestDevice()
    let simulation: DetailedGpuSchool | undefined
    try {
      simulation = new DetailedGpuSchool(device, school, onError)
      await simulation.initialize(school)
      return simulation
    } catch (error) {
      if (simulation) simulation.dispose()
      else device.destroy()
      throw error
    }
  }

  private constructor(private readonly device: GPUDevice, school: FishSchool, private readonly onError: (error: Error) => void) {
    this.count = school.count
    this.width = Math.ceil(Math.sqrt(school.count))
    const height = Math.ceil(school.count / this.width)
    const paddedCount = this.width * height
    this.settings.set([school.count, paddedCount, 0, 0])
    this.positionData = new Float32Array(paddedCount * 4)
    this.poseData = new Float32Array(paddedCount * FISH_POSE_TEXELS * 4)
    this.orientationData = new Float32Array(paddedCount * 2)
    const traits = new Float32Array(paddedCount * 4)
    const initial = new Float32Array(school.count * NAV_POSE_STRIDE)
    const { flowCenterX, flowCenterZ } = school.getNavigationSeed()
    for (let i = 0; i < school.count; i++) {
      this.positionData.set([school.x[i], school.z[i], school.depth[i], school.heading[i]], i * 4)
      traits[i * 4] = school.length[i]
      initial.set([
        school.x[i], school.z[i], school.spines.centerX[i], school.spines.centerZ[i],
        school.spines.velocityX[i], school.spines.velocityZ[i], school.heading[i], school.speed[i],
        school.turn[i], school.depth[i], flowCenterX[i], flowCenterZ[i], school.length[i], school.penIndex[i], 0, 0,
      ], i * NAV_POSE_STRIDE)
      const dataOffset = i * FISH_POSE_TEXELS * 4
      for (let texel = 0; texel < school.spines.packed.length; texel++) {
        this.poseData.set(school.spines.packed[texel].subarray(i * 4, i * 4 + 4), dataOffset + texel * 4)
      }
      this.poseData.set(school.spines.fins.subarray(i * 4, i * 4 + 4), dataOffset + SPINE_LINKS * 2)
      this.orientationData[i * 2] = school.pitch[i]
      this.orientationData[i * 2 + 1] = school.roll[i]
      initial[i * NAV_POSE_STRIDE + 16] = school.pitch[i]
      initial[i * NAV_POSE_STRIDE + 19] = school.roll[i]
      initial[i * NAV_POSE_STRIDE + 21] = school.depth[i]
    }
    this.position = createTexture(this.positionData, this.width, height)
    this.traits = createTexture(traits, this.width, height)
    this.pose = createTexture(this.poseData, this.width * FISH_POSE_TEXELS, height)
    this.orientation = new DataTexture(this.orientationData, this.width, height, RGFormat, FloatType)
    this.orientation.needsUpdate = true
    this.poses = this.buffer('Detailed poses', initial.byteLength, GPUBufferUsage.STORAGE, initial)
    const mechanics = school.spines.packDetailedGpuState()
    this.mechanicsState = this.buffer('Articulated fish state', mechanics.byteLength, GPUBufferUsage.STORAGE, mechanics)
    this.commands = this.buffer('Fish motor commands', school.count * NAV_COMMAND_STRIDE * 4, GPUBufferUsage.STORAGE)
    const mechanicsGains = mechanicsStrokeGains(school.spines.getStrokeBalance())
    const mechanicsSettings = new Float32Array(MECHANICS_STROKE_OFFSET + mechanicsGains.length)
    new Uint32Array(mechanicsSettings.buffer)[0] = school.count
    mechanicsSettings[1] = STEP
    mechanicsSettings.set([1, 1, 1, 1], 4)
    for (const [index, pen] of PENS.entries()) {
      mechanicsSettings.set([pen.x - pen.halfWidth, pen.x + pen.halfWidth, pen.z - pen.halfLength, pen.z + pen.halfLength], 8 + index * 4)
    }
    mechanicsSettings.set(mechanicsGains, MECHANICS_STROKE_OFFSET)
    this.mechanicsSettings = this.buffer('Mechanical solver settings', mechanicsSettings.byteLength,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, mechanicsSettings)
    this.byteLength = 4 + this.positionData.byteLength + this.poseData.byteLength + this.orientationData.byteLength
    this.snapshot = this.buffer('Fish render snapshot', this.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    this.snapshotSettings = this.buffer('Snapshot settings', this.settings.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    this.staging = Array.from({ length: import.meta.env.DEV ? 8 : 3 }, () => ({
      buffer: this.buffer('Render snapshot readback', this.byteLength, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      pending: false,
    }))
  }

  private buffer(label: string, size: number, usage: GPUBufferUsageFlags, seed?: Float32Array) {
    const buffer = this.device.createBuffer({ size, usage, label, mappedAtCreation: seed !== undefined })
    if (seed) {
      new Float32Array(buffer.getMappedRange()).set(seed)
      buffer.unmap()
    }
    this.resources.push(buffer)
    return buffer
  }

  private async initialize(school: FishSchool) {
    const { device } = this
    device.pushErrorScope('validation')
    try {
      this.navigation = await createDetailedGpuNavigation(device, school, this.poses, this.commands)
      const [mechanics, snapshot] = await Promise.all([
        computePipeline(device, DETAILED_MECHANICS_SHADER, 'mechanicsMain'),
        computePipeline(device, SNAPSHOT_SHADER, 'snapshotMain'),
      ])
      this.mechanics = mechanics
      this.snapshotPipeline = snapshot
      this.mechanicsBindings = device.createBindGroup({
        layout: mechanics.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.mechanicsState } },
          { binding: 1, resource: { buffer: this.commands } },
          { binding: 2, resource: { buffer: this.poses } },
          { binding: 3, resource: { buffer: this.mechanicsSettings } },
        ],
      })
      this.snapshotBindings = device.createBindGroup({
        layout: snapshot.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.snapshotSettings } },
          { binding: 1, resource: { buffer: this.mechanicsState } },
          { binding: 2, resource: { buffer: this.poses } },
          { binding: 3, resource: { buffer: this.navigation.history } },
          { binding: 4, resource: { buffer: this.snapshot } },
        ],
      })
    } finally {
      const error = await device.popErrorScope()
      if (error) throw new Error(error.message)
    }
    void device.lost.then(reason => this.fail(new Error(reason.message || 'The detailed GPU device was lost.')))
    device.addEventListener('uncapturederror', event => this.fail(new Error(event.error.message)))
  }

  get canStep() { return !this.disposed && !this.failed && this.staging.some(slot => !slot.pending) }
  get completedSteps() { return this.published }

  setStrokeBalance(profile: Readonly<StrokeBalance>) {
    if (this.disposed || this.failed) return
    this.device.queue.writeBuffer(this.mechanicsSettings, MECHANICS_STROKE_OFFSET * Float32Array.BYTES_PER_ELEMENT,
      mechanicsStrokeGains(profile))
  }

  readBreadFishPose(fish: number, pose: BreadFishPose) { return readPackedBreadFishPose(this.positionData, fish, pose) }

  step(time: number, maxDepth: number, disturbances: readonly Disturbance[], personality: Readonly<SwimPersonality> = SWIM_PERSONALITY,
    breadTargets: readonly BreadTarget[] = []) {
    const slot = this.staging.find(candidate => !candidate.pending)
    if (!slot || this.disposed || this.failed || !this.navigation) return
    const tick = ++this.submitted
    slot.pending = true
    const { device } = this
    const encoder = device.createCommandEncoder({ label: 'Detailed fish tick' })
    this.settings[2] = tick
    device.queue.writeBuffer(this.snapshotSettings, 0, this.settings)
    this.navigation.encode(encoder, STEP, time, maxDepth, disturbances, tick, personality, breadTargets)
    encoder.clearBuffer(this.snapshot, 0, 4)
    const pass = encoder.beginComputePass({ label: 'Swim and pack articulated fish' })
    pass.setPipeline(this.mechanics)
    pass.setBindGroup(0, this.mechanicsBindings)
    pass.dispatchWorkgroups(Math.ceil(this.count / DETAILED_MECHANICS_WORKGROUP))
    pass.setPipeline(this.snapshotPipeline)
    pass.setBindGroup(0, this.snapshotBindings)
    pass.dispatchWorkgroups(Math.ceil(this.count / SNAPSHOT_GROUP_SIZE))
    pass.end()
    encoder.copyBufferToBuffer(this.snapshot, 0, slot.buffer, 0, this.byteLength)
    device.queue.submit([encoder.finish()])
    void slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
      if (this.disposed) return
      try {
        const mapped = slot.buffer.getMappedRange()
        const failed = new Uint32Array(mapped, 0, 1)[0]
        if (failed) {
          this.fail(new Error(`Detailed mechanical solve did not converge for fish ${failed - 1} on step ${tick}.`))
          return
        }
        if (tick <= this.published || this.failed) return
        this.positionData.set(new Float32Array(mapped, 4, this.positionData.length))
        this.poseData.set(new Float32Array(mapped, 4 + this.positionData.byteLength, this.poseData.length))
        this.orientationData.set(new Float32Array(mapped, 4 + this.positionData.byteLength + this.poseData.byteLength, this.orientationData.length))
        this.position.needsUpdate = true
        this.pose.needsUpdate = true
        this.orientation.needsUpdate = true
        this.published = tick
      } finally {
        slot.buffer.unmap()
      }
    }).catch(error => this.fail(error)).finally(() => { slot.pending = false })
  }

  private fail(error: Error) {
    if (this.disposed || this.failed) return
    this.failed = true
    this.onError(error)
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    this.navigation?.dispose()
    this.resources.forEach(buffer => buffer.destroy())
    this.position.dispose(); this.pose.dispose(); this.orientation.dispose(); this.traits.dispose()
    this.device.destroy()
  }
}
