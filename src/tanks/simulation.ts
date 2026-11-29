import { angleDelta, FISH_LENGTH, FoidSpines, SPINE_LINKS, SPINE_POINTS, type SwimCommand } from './locomotion'
import { clampMaxDepth, FISH_DEPTH, SWIM_DEPTH_REFERENCE } from './depth'
import { FISH_TRAITS, normalizeFishTraits, type FishTraits } from './fishTraits'
import { BREAD_SURFACE_DEPTH, type BreadTarget } from './breadTargets'
import {
  sampleSwimPersonality, sampleSwimTrip, SWIM_PERSONALITY, swimTripDepth, swimTripTarget, type SwimPersonality,
} from './swimPersonality'

export interface Pen { x: number; z: number; halfWidth: number; halfLength: number; columns: number; rows: number; population: number }
export const MAIN_TANK_FISH_COUNT = 576
const PEN_HALF_SIZE = 2.6, DOCK_WIDTH = 0.6
const PEN_PITCH = PEN_HALF_SIZE * 2 + DOCK_WIDTH + 0.1
export const TANK_LAYOUT = { halfWidth: PEN_HALF_SIZE, halfLength: PEN_HALF_SIZE, pitchX: PEN_PITCH, pitchZ: PEN_PITCH, dockWidth: DOCK_WIDTH } as const
// Matching letters share one enclosure. The center pen remains first for both solvers.
const ENCLOSURES = ['ABCDE', 'AFGHH', 'IF@JK', 'LRMSK', 'NOPQQ'] as const
const TILE_POPULATIONS = [
  [12, 12, 12, 12, 12],
  [12, 16, 32, 24, 12],
  [12, 48, MAIN_TANK_FISH_COUNT, 56, 12],
  [12, 24, 32, 24, 12],
  [12, 12, 12, 12, 12],
]

function createPens(): Pen[] {
  const groups = new Map<string, { column: number; row: number; lastColumn: number; lastRow: number; population: number }>()
  for (const [row, strip] of ENCLOSURES.entries()) for (let column = 0; column < strip.length; column++) {
    const id = strip[column], population = TILE_POPULATIONS[row][column]
    const group = groups.get(id)
    if (group) {
      group.lastColumn = Math.max(group.lastColumn, column)
      group.lastRow = row
      group.population += population
    } else groups.set(id, { column, row, lastColumn: column, lastRow: row, population })
  }
  const center = groups.get('@')!
  groups.delete('@')
  return [center, ...groups.values()].map(({ column, row, lastColumn, lastRow, population }) => {
    const columns = lastColumn - column + 1, rows = lastRow - row + 1
    return { x: ((column + lastColumn) / 2 - 2) * PEN_PITCH, z: ((row + lastRow) / 2 - 2) * PEN_PITCH,
      halfWidth: PEN_HALF_SIZE + (columns - 1) * PEN_PITCH / 2,
      halfLength: PEN_HALF_SIZE + (rows - 1) * PEN_PITCH / 2, columns, rows, population }
  })
}
export const PENS: readonly Pen[] = createPens()
export const FISH_COUNT = PENS.reduce((sum, pen) => sum + pen.population, 0)
export const MAX_BODY_CURVATURE = 2.5
/** Limit on the navigation request, not a clamp on physical angular velocity. */
export const MAX_TURN_RATE = 2.4
export const MIN_SWIM_SPEED = 0.16
export const CRUISE_SPEED = { min: FISH_TRAITS.minSpeed, max: FISH_TRAITS.maxSpeed } as const
export const FISH_SIZE = { min: FISH_TRAITS.minSize, max: FISH_TRAITS.maxSize } as const
const COHORT_SIZE_RANGE = { min: 0.44, max: 0.80 } as const
// Bounds for the preferred rounded-rectangle route. Actual net clearance still
// comes from the wall look-ahead and the body's contact model.
export const FISH_ROAM_ROUTE = {
  min: 0.04, max: 1.12, spread: 1.45, excursion: 0.58, fastExcursion: 0.203,
  outerStart: 0.62, outerFull: 0.92, outerReach: 0.14, articulatedOuterReach: 0.09,
  correctionGain: 2.2, maxCorrection: 0.72,
} as const
export const FISH_WALL_LOOKAHEAD = {
  noseClearance: 0.06, bodyClearance: 0.11, margin: 0.035,
  probeAngle: 0.20, probeBody: 0.40, probeSpeed: 0.65,
  horizonBody: 0.83, horizonSpeed: 0.88, articulatedNoseRoom: 0.065,
} as const
export interface Disturbance { x: number; z: number; age: number; strength: number; kind: 'ripple' | 'food' }
export const FEED_RESPONSE = { radius: 0.9, depthWeight: 0.65, strength: 0.7, lifetime: 6, fade: 2.4 } as const

export function seededRandom(seed: number) {
  let value = seed >>> 0
  const next = () => {
    // Keep the Mulberry stream modulo 2³², even after millions of draws.
    value = (value + 0x6d2b79f5) >>> 0
    let result = Math.imul(value ^ (value >>> 15), 1 | value)
    result ^= result + Math.imul(result ^ (result >>> 7), 61 | result)
    return ((result ^ (result >>> 14)) >>> 0) / 4294967296
  }
  return Object.assign(next, { cursor: () => value >>> 0 })
}
const TAU = Math.PI * 2
const START_DEPTH_BLEND = 0.52
const CELL = 0.9
const COLS = Math.ceil(2 * Math.max(...PENS.map(pen => pen.halfWidth)) / CELL)
const ROWS = Math.ceil(2 * Math.max(...PENS.map(pen => pen.halfLength)) / CELL)
const CELLS = COLS * ROWS
export const PEN_SEARCH_GRID = { cellSize: CELL, columns: COLS, rows: ROWS }
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** The CPU and GPU schools share the clock and water-event lifetime. */
export class SchoolClock {
  readonly disturbances: Disturbance[] = []
  time = 0

  constructor(readonly count: number) {}

  disturb(x: number, z: number, kind: Disturbance['kind'] = 'ripple') {
    if (!PENS.some(p => Math.abs(x - p.x) < p.halfWidth && Math.abs(z - p.z) < p.halfLength)) return false
    if (this.disturbances.length >= 8) this.disturbances.shift()
    this.disturbances.push({ x, z, age: 0, strength: kind === 'food' ? FEED_RESPONSE.strength : 0.9, kind })
    return true
  }

  advanceClock(dt: number) {
    this.time += dt
    for (let d = this.disturbances.length - 1; d >= 0; d--) {
      this.disturbances[d].age += dt
      if (this.disturbances[d].age > (this.disturbances[d].kind === 'food' ? FEED_RESPONSE.lifetime : 5)) this.disturbances.splice(d, 1)
    }
  }
}

/**
 * Foids: selective, predictive fish following coupled to body and fin actuators.
 * Steering and speed are distinct controls. A pen-relative heading encourages broad routes.
 * A fish attends to its frontal leader and the nearest salient neighbor on each side;
 * body-space looming, headway and wall anticipation can override that social decision.
 */
export class FishSchool extends SchoolClock {
  private readonly breadTargets = new Map<number, BreadTarget>()

  setBreadTargets(targets: readonly BreadTarget[]) {
    this.breadTargets.clear()
    for (const target of targets) this.breadTargets.set(target.fish, target)
  }

  readonly mainPopulation: number
  readonly realtime: boolean
  readonly x: Float32Array
  readonly z: Float32Array
  readonly depth: Float32Array
  readonly pitch: Float32Array
  readonly roll: Float32Array
  /** Mass-weighted orientation of the actual articulated body. */
  readonly heading: Float32Array
  readonly speed: Float32Array
  readonly turn: Float32Array
  /** Navigation request, passed to muscles; it never directly changes pose. */
  readonly curvature: Float32Array
  readonly length: Float32Array
  readonly phase: Float32Array
  readonly frequency: Float32Array
  readonly effort: Float32Array
  readonly motorGain: Float32Array
  readonly individuality: Float32Array
  readonly cruiseSpeed: Float32Array
  readonly penIndex: Uint8Array
  readonly attention: Int32Array
  readonly spines: FoidSpines
  private readonly command: SwimCommand = { turn: 0, effort: 0, frequency: 1, phase: 0, gain: 1, brake: 0 }
  private readonly bounds = PENS.map(p => ({ minX: p.x - p.halfWidth, maxX: p.x + p.halfWidth, minZ: p.z - p.halfLength, maxZ: p.z + p.halfLength }))
  private readonly random: ReturnType<typeof seededRandom>
  private readonly headCommand: Float32Array
  private readonly bendMemory: Float32Array
  private readonly flowCenterX: Float32Array
  private readonly flowCenterZ: Float32Array
  private readonly nextFlowX: Float32Array
  private readonly nextFlowZ: Float32Array
  private readonly speedRequest: Float32Array
  private readonly decisionClock: Float32Array
  private readonly burstClock: Float32Array
  private readonly burstPeriod: Float32Array
  private readonly burstFraction: Float32Array
  private readonly roamPhase: Float32Array
  private readonly roamRate: Float32Array
  private readonly roamAmplitude: Float32Array
  private readonly roamExtent: Float32Array
  private readonly tripToken: Int32Array
  private readonly tripX: Float32Array
  private readonly tripZ: Float32Array
  private readonly tripGoalLane: Float32Array
  private readonly settledLane: Float32Array
  private readonly tripDeadline: Float32Array
  private readonly tripDistance: Float32Array
  private readonly tripAlignment: Float32Array
  private readonly bodyDepth: Float64Array
  private readonly downSpeed: Float64Array
  private readonly pitchRate: Float64Array
  private readonly rollRate: Float64Array
  private readonly brake: Float32Array
  private readonly alarm: Float32Array
  private readonly feeding: Float32Array
  private readonly verticalRequest: Float32Array
  private readonly nextCurvature: Float32Array
  private readonly heads = new Int32Array(PENS.length * CELLS)
  private readonly next: Int32Array
  private readonly senseX: Float64Array
  private readonly senseZ: Float64Array
  private readonly senseDepth: Float32Array
  private maxDepth: number
  private personality = SWIM_PERSONALITY
  private sensingParity = 0
  readonly fishTraits: Readonly<FishTraits>
  readonly emergeFromDepth: boolean
  constructor(readonly seed = 81571, private readonly activePenMask = (1 << PENS.length) - 1,
    options: { mainPopulation?: number; realtime?: boolean; fishTraits?: Readonly<FishTraits>; maxDepth?: number; emergeFromDepth?: boolean } = {}) {
    const mainPopulation = options.mainPopulation ?? MAIN_TANK_FISH_COUNT
    super(FISH_COUNT - MAIN_TANK_FISH_COUNT + mainPopulation)
    this.mainPopulation = mainPopulation
    this.realtime = options.realtime ?? false
    this.emergeFromDepth = options.emergeFromDepth ?? false
    this.maxDepth = clampMaxDepth(options.maxDepth)
    this.fishTraits = options.fishTraits ? normalizeFishTraits(options.fishTraits) : FISH_TRAITS
    this.x = new Float32Array(this.count)
    this.z = new Float32Array(this.count)
    this.depth = new Float32Array(this.count)
    this.pitch = new Float32Array(this.count)
    this.roll = new Float32Array(this.count)
    this.heading = new Float32Array(this.count)
    this.speed = new Float32Array(this.count)
    this.turn = new Float32Array(this.count)
    this.curvature = new Float32Array(this.count)
    this.length = new Float32Array(this.count)
    this.phase = new Float32Array(this.count)
    this.frequency = new Float32Array(this.count)
    this.effort = new Float32Array(this.count)
    this.motorGain = new Float32Array(this.count).fill(1)
    this.individuality = new Float32Array(this.count)
    this.cruiseSpeed = new Float32Array(this.count)
    this.penIndex = new Uint8Array(this.count)
    this.attention = new Int32Array(this.count * 3).fill(-1)
    this.spines = new FoidSpines(this.count)
    this.headCommand = new Float32Array(this.count)
    this.bendMemory = new Float32Array(this.count)
    this.flowCenterX = new Float32Array(this.count)
    this.flowCenterZ = new Float32Array(this.count)
    this.nextFlowX = new Float32Array(this.count)
    this.nextFlowZ = new Float32Array(this.count)
    this.speedRequest = new Float32Array(this.count)
    this.decisionClock = new Float32Array(this.count)
    this.burstClock = new Float32Array(this.count)
    this.burstPeriod = new Float32Array(this.count)
    this.burstFraction = new Float32Array(this.count)
    this.roamPhase = new Float32Array(this.count)
    this.roamRate = new Float32Array(this.count)
    this.roamAmplitude = new Float32Array(this.count)
    this.roamExtent = new Float32Array(this.count)
    this.tripToken = new Int32Array(this.count).fill(-1)
    this.tripX = new Float32Array(this.count)
    this.tripZ = new Float32Array(this.count)
    this.tripGoalLane = new Float32Array(this.count)
    this.settledLane = new Float32Array(this.count)
    this.tripDeadline = new Float32Array(this.count)
    this.tripDistance = new Float32Array(this.count)
    this.tripAlignment = new Float32Array(this.count)
    this.bodyDepth = new Float64Array(this.count).fill(NaN)
    this.downSpeed = new Float64Array(this.count)
    this.pitchRate = new Float64Array(this.count)
    this.rollRate = new Float64Array(this.count)
    this.brake = new Float32Array(this.count)
    this.alarm = new Float32Array(this.count)
    this.feeding = new Float32Array(this.count)
    this.verticalRequest = new Float32Array(this.count)
    this.nextCurvature = new Float32Array(this.count)
    this.next = new Int32Array(this.count)
    this.senseX = new Float64Array(this.count)
    this.senseZ = new Float64Array(this.count)
    this.senseDepth = new Float32Array(this.count)
    const random = this.random = seededRandom(seed)
    const { minSize, maxSize, minSpeed, maxSpeed } = this.fishTraits
    const waterColumn = this.maxDepth - FISH_DEPTH.surfaceClearance
    const referenceColumn = SWIM_DEPTH_REFERENCE - FISH_DEPTH.surfaceClearance
    const depthBlend = this.emergeFromDepth ? START_DEPTH_BLEND : 0
    const sizeScale = (maxSize - minSize) / (COHORT_SIZE_RANGE.max - COHORT_SIZE_RANGE.min)
    const sizeOffset = minSize - COHORT_SIZE_RANGE.min * sizeScale
    let i = 0
    PENS.forEach((pen, p) => {
      const population = p === 0 ? this.mainPopulation : pen.population
      for (let j = 0; j < population; j++, i++) {
        // Initial circulation is a starting condition, not a per-frame steering field.
        const theta = j * 2.399963229728653 + (random() - 0.5) * 0.12
        // Mixed age cohorts, not a small jitter around one adult size.
        const age = random()
        const cohortSize = age < 0.24 ? COHORT_SIZE_RANGE.min + random() * 0.1
          : age < 0.82 ? 0.54 + random() ** 1.2 * 0.14
            : 0.69 + random() * (COHORT_SIZE_RANGE.max - 0.69)
        this.length[i] = cohortSize * sizeScale + sizeOffset
        const inner = 0.08 + this.length[i] * 0.18
        const radialSample = (j * 0.414213562373095 + random() * 0.28) % 1
        const extent = inner + (0.94 - inner) * radialSample ** 0.8
        const directionX = Math.cos(theta), directionZ = Math.sin(theta)
        // A rounded rectangle reaches closer to the corners than an ellipse.
        const radius = extent / (directionX ** 4 + directionZ ** 4) ** 0.25
        this.roamExtent[i] = extent
        this.x[i] = pen.x + directionX * pen.halfWidth * radius
        this.z[i] = pen.z + directionZ * pen.halfLength * radius
        this.heading[i] = Math.atan2(directionX ** 3 / pen.halfWidth, -(directionZ ** 3) / pen.halfLength) + (random() - 0.5) * 0.13
        const cruisingDepth = 0.2 + random() ** 1.1 * 1.08
        const lane = (cruisingDepth - FISH_DEPTH.surfaceClearance) / referenceColumn
        this.settledLane[i] = lane
        // Begin below the cruising lane so the school swims up into view.
        this.depth[i] = FISH_DEPTH.surfaceClearance + (lane + (1 - lane) * depthBlend) * waterColumn
        this.cruiseSpeed[i] = minSpeed + random() ** 1.15 * (maxSpeed - minSpeed)
        this.speed[i] = Math.max(MIN_SWIM_SPEED, this.cruiseSpeed[i] * (0.8 + random() * 0.2))
        this.speedRequest[i] = this.speed[i]
        this.phase[i] = random() * TAU
        this.frequency[i] = clamp(0.7 + 2.3 * this.cruiseSpeed[i] / (this.length[i] * FISH_LENGTH), 0.7, 4.2)
        this.effort[i] = 0.55 + random() * 0.35
        this.individuality[i] = random()
        // A persistent turning tendency, seeded from the initial mill and learned locally.
        // It stores curvature, never an orbit center, radius target or desired position.
        const a = pen.halfWidth * radius, b = pen.halfLength * radius
        this.bendMemory[i] = a * b / ((a * Math.sin(theta)) ** 2 + (b * Math.cos(theta)) ** 2) ** 1.5
        this.headCommand[i] = this.bendMemory[i]
        this.curvature[i] = Math.min(this.bendMemory[i], MAX_BODY_CURVATURE / (this.length[i] * FISH_LENGTH))
        // An osculating-center estimate is local turning memory. Neighbor consensus
        // will reconcile these initially different estimates; no global center is read.
        this.flowCenterX[i] = this.x[i] - Math.sin(this.heading[i]) / this.bendMemory[i]
        this.flowCenterZ[i] = this.z[i] + Math.cos(this.heading[i]) / this.bendMemory[i]
        this.penIndex[i] = p
        this.decisionClock[i] = random() * 0.26
        const bodyPace = this.cruiseSpeed[i] / (this.length[i] * FISH_LENGTH)
        this.burstPeriod[i] = (0.75 + random() * 1.8) / (0.5 + Math.sqrt(bodyPace))
        this.burstFraction[i] = clamp(0.25 + bodyPace * 0.32, 0.28, 0.8)
        this.burstClock[i] = random() * this.burstPeriod[i]
        this.roamPhase[i] = random() * TAU
        this.roamRate[i] = 0.07 + random() * 0.11
        this.roamAmplitude[i] = 0.18 + random() * 0.42
        this.spines.initialize(i, this.heading[i], this.length[i], this.x[i], this.z[i], this.speed[i])
        const oldX = this.x[i], oldZ = this.z[i]
        this.placeInsidePen(i)
        this.flowCenterX[i] += this.x[i] - oldX; this.flowCenterZ[i] += this.z[i] - oldZ
        this.spines.initialize(i, this.heading[i], this.length[i], this.x[i], this.z[i], this.speed[i])
        this.flowCenterX[i] += this.spines.centroidX[i]; this.flowCenterZ[i] += this.spines.centroidZ[i]
        this.nextFlowX[i] = this.flowCenterX[i]; this.nextFlowZ[i] = this.flowCenterZ[i]
        this.nextCurvature[i] = this.curvature[i]
      }
    })
  }

  getMaxDepth() { return this.maxDepth }
  setMaxDepth(depth: number) {
    if (Number.isFinite(depth)) this.maxDepth = clampMaxDepth(depth)
  }

  getSwimPersonality() { return this.personality }
  setSwimPersonality(personality: Readonly<SwimPersonality>) { this.personality = personality }

  /** Existing CPU-initialized traits and clocks seed the GPU without resampling fish. */
  getNavigationSeed() {
    return {
      randomCursor: this.random.cursor(),
      attention: this.attention,
      headCommand: this.headCommand,
      bendMemory: this.bendMemory,
      decisionClock: this.decisionClock,
      cruiseSpeed: this.cruiseSpeed,
      motorGain: this.motorGain,
      individuality: this.individuality,
      roamExtent: this.roamExtent,
      roamPhase: this.roamPhase,
      roamRate: this.roamRate,
      roamAmplitude: this.roamAmplitude,
      curvature: this.curvature,
      burstClock: this.burstClock,
      burstPeriod: this.burstPeriod,
      burstFraction: this.burstFraction,
      phase: this.phase,
      frequency: this.frequency,
      effort: this.effort,
      settledLane: this.settledLane,
      flowCenterX: this.flowCenterX,
      flowCenterZ: this.flowCenterZ,
    }
  }

  private cellX(x: number, pen: Pen) { return clamp(Math.floor((x - pen.x + pen.halfWidth) / CELL), 0, COLS - 1) }
  private cellZ(z: number, pen: Pen) { return clamp(Math.floor((z - pen.z + pen.halfLength) / CELL), 0, ROWS - 1) }

  step(dt: number) {
    dt = clamp(dt, 0, 1 / 30)
    if (dt === 0) return
    const steps = Math.ceil(dt * 60)
    for (let step = 0; step < steps; step++) this.advance(dt / steps)
  }

  private advance(dt: number) {
    this.advanceClock(dt)
    this.heads.fill(-1)
    for (let i = 0; i < this.count; i++) {
      const p = this.penIndex[i], pen = PENS[p]
      if (!(this.activePenMask & (1 << p))) continue
      const x = this.senseX[i] = this.x[i] + this.spines.centroidX[i]
      const z = this.senseZ[i] = this.z[i] + this.spines.centroidZ[i]
      this.senseDepth[i] = Number.isFinite(this.bodyDepth[i]) ? this.bodyDepth[i] : this.depth[i]
      const cell = p * CELLS + this.cellZ(z, pen) * COLS + this.cellX(x, pen)
      this.next[i] = this.heads[cell]; this.heads[cell] = i
    }
    // Fish sense only their own pen. Advance the shared random sequence for inactive
    // pens too, so a worker assigned a subset takes the same decisions as a full school.
    const stride = this.realtime ? 2 : 1
    const senseInterval = dt * stride
    for (let i = this.sensingParity; i < this.count; i += stride) {
      if (this.activePenMask & (1 << this.penIndex[i])) this.sense(i, senseInterval)
      else if (this.beginDecision(i, senseInterval)) this.random()
    }
    if (this.realtime) this.sensingParity ^= 1
    this.spines.beginStep(this.time)
    for (let i = 0; i < this.count; i++) if (this.activePenMask & (1 << this.penIndex[i])) this.swim(i, dt)
  }

  private beginDecision(i: number, dt: number) {
    this.decisionClock[i] -= dt
    if (this.decisionClock[i] > 0) return false
    this.decisionClock[i] = 0.17 + this.random() * 0.15
    return true
  }

  private sense(i: number, dt: number) {
    const p = this.penIndex[i], pen = PENS[p]
    const x = this.senseX[i], z = this.senseZ[i], depth = this.senseDepth[i], heading = this.heading[i], speed = this.speed[i]
    const fx = Math.cos(heading), fz = Math.sin(heading)
    const velocityX = this.spines.velocityX[i], velocityZ = this.spines.velocityZ[i]
    const course = speed > 0.06 ? Math.atan2(velocityZ, velocityX) : heading
    const bodyLength = this.length[i] * FISH_LENGTH
    const sensorRange = Math.max(1.25, bodyLength * 2.65), sensorRange2 = sensorRange ** 2
    const cx = this.cellX(x, pen), cz = this.cellZ(z, pen)
    const minX = Math.max(cx - 2, this.cellX(x - sensorRange, pen))
    const maxX = Math.min(cx + 2, this.cellX(x + sensorRange, pen))
    const minZ = Math.max(cz - 2, this.cellZ(z - sensorRange, pen))
    const maxZ = Math.min(cz + 2, this.cellZ(z + sensorRange, pen))
    const leadMin = bodyLength * 0.5, leadWidth = bodyLength * 0.8, sideMin = -bodyLength * 0.45
    const brakeReach = bodyLength * 1.7, desiredGap = 0.035 + speed * 0.12
    const previousLeader = this.attention[i * 3]
    let front = -1, left = -1, right = -1
    let frontScore = Infinity, leftScore = Infinity, rightScore = Infinity
    let strongestPressure = 0, avoid = 0, brake = 0, depthPressure = 0
    const personality = sampleSwimPersonality(this.individuality[i], this.time, this.personality)
    const paceVariation = 0.92 + Math.sin(this.time * (0.16 + this.individuality[i] * 0.07) + this.roamPhase[i]) * 0.25
      + Math.sin(this.time * 0.83 + this.roamPhase[i] * 2.3) * 0.09
    let speedCap = this.cruiseSpeed[i] * paceVariation * personality.speedMultiplier
    // The short-range pressure field approximates near-field/lateral-line sensing;
    // social attention is forward-biased and topologically limited to three fish.
    for (let gz = minZ; gz <= maxZ; gz++) {
      const row = p * CELLS + gz * COLS
      for (let gx = minX; gx <= maxX; gx++) {
        for (let j = this.heads[row + gx]; j !== -1; j = this.next[j]) {
          if (j === i) continue
          const dy = this.senseDepth[j] - depth
          if (Math.abs(dy) > 0.52) continue
          const dx = this.senseX[j] - x, dz = this.senseZ[j] - z
          const distance2 = dx * dx + dz * dz
          if (distance2 > sensorRange2 || distance2 < 0.000001) continue
          const along = dx * fx + dz * fz, lateral = -dx * fz + dz * fx
          const sideDistance = Math.abs(lateral)
          const combinedLength = bodyLength + this.length[j] * FISH_LENGTH
          const longSpace = combinedLength * 0.48
          const sideSpace = combinedLength * 0.145
          // Looming: assess the closest predicted body-space approach, not just distance now.
          const depthExclusion = (dy / 0.19) ** 2
          if (depthExclusion < 1.35) {
            const rvx = this.spines.velocityX[j] - velocityX
            const rvz = this.spines.velocityZ[j] - velocityZ
            const approachTime = clamp(-(dx * rvx + dz * rvz) / (rvx * rvx + rvz * rvz + 0.015), 0, 0.65)
            const predictedAlong = along + (rvx * fx + rvz * fz) * approachTime
            const predictedSide = lateral + (-rvx * fz + rvz * fx) * approachTime
            const exclusion = (predictedAlong / longSpace) ** 2 + (predictedSide / sideSpace) ** 2 + depthExclusion
            const pressure = Math.max(0, 1.35 - exclusion) * (1 - approachTime * 0.42)
            if (pressure > strongestPressure) {
              strongestPressure = pressure
              // Choose a side; a frontal obstruction primarily requests braking.
              const side = sideDistance < 0.005 ? (i < j ? -1 : 1) : -Math.sign(lateral)
              avoid = side * pressure * (0.75 + Math.max(0, 0.4 - along) * 0.5)
            }
            if (exclusion < 1.1 && Math.abs(dy) > 0.018) depthPressure -= Math.sign(dy) * (1.1 - exclusion) * 0.09
          }
          // Full vertical weight is an optimistic bound on salience. Distant or
          // incompatible fish that cannot win a slot do not need an exponential.
          const bestScore = distance2 / 1.3 + sideDistance * 0.45
          const leaderWeight = previousLeader === j ? 0.65 : 1
          const canLead = along > leadMin && sideDistance < leadWidth && (bestScore + sideDistance * 0.8) * leaderWeight < frontScore
          const canFollowSide = along > sideMin && lateral !== 0 && bestScore < (lateral > 0 ? leftScore : rightScore)
          const canBrake = along > 0 && along < brakeReach && sideDistance < sideSpace * 0.95
          if (!canLead && !canFollowSide && !canBrake) continue
          const verticalWeight = Math.exp(-dy * dy / 0.058)
          if (canBrake) {
            const gap = along - longSpace
            const closing = Math.max(0, speed - this.speed[j])
            const obstruction = clamp((desiredGap - gap) / (bodyLength * 0.7), 0, 1) * verticalWeight
            brake = Math.max(brake, obstruction * (0.7 + closing))
            speedCap = Math.min(speedCap, this.speed[j] + Math.max(-0.15, gap - desiredGap) * verticalWeight * 0.7 + (1 - verticalWeight) * bodyLength)
          }
          // Apparent size and frontal position determine salience, with no global averaging.
          const score = distance2 / (0.3 + verticalWeight) + sideDistance * 0.45
          if (canLead) {
            const compatibility = Math.cos(this.heading[j] - heading)
            const leaderScore = (score + (1 - compatibility) * bodyLength * 3 + sideDistance * 0.8) * leaderWeight
            if (compatibility > 0.35 && leaderScore < frontScore) { front = j; frontScore = leaderScore }
          }
          if (canFollowSide) {
            if (lateral > 0 && score < leftScore) { left = j; leftScore = score }
            if (lateral < 0 && score < rightScore) { right = j; rightScore = score }
          }
        }
      }
    }
    this.attention[i * 3] = front; this.attention[i * 3 + 1] = left; this.attention[i * 3 + 2] = right
    // Distributed flow observer: share the turning memory only with attended fish.
    // It communicates curvature geometry, not a prescribed orbit or radial lane.
    let centerX = this.flowCenterX[i] * 2, centerZ = this.flowCenterZ[i] * 2, centerWeight = 2
    for (let k = 0; k < 3; k++) {
      const j = this.attention[i * 3 + k]
      if (j < 0 || (k > 0 && j === front)) continue
      const weight = k === 0 ? 1.4 : 0.75
      centerX += this.flowCenterX[j] * weight; centerZ += this.flowCenterZ[j] * weight
      centerWeight += weight
    }
    this.nextFlowX[i] = this.flowCenterX[i] + (centerX / centerWeight - this.flowCenterX[i]) * dt * 2.4
    this.nextFlowZ[i] = this.flowCenterZ[i] + (centerZ / centerWeight - this.flowCenterZ[i]) * dt * 2.4
    const decide = this.beginDecision(i, dt)
    const tripHeading = this.updateTrip(i, pen, x, z, course, decide)
    if (decide) {
      // Use the learned local flow as a prediction; a neighbor's trail corrects it.
      const flowX = x - this.flowCenterX[i], flowZ = z - this.flowCenterZ[i]
      const flowRadius = Math.max(bodyLength * 1.1, Math.hypot(flowX, flowZ))
      // Slow, independent excursions carry fish across the radius instead of
      // locking everyone to the same annulus. The spine still executes every turn.
      let excursion = Math.sin(this.time * this.roamRate[i] + this.roamPhase[i]) * this.roamAmplitude[i]
      if (front >= 0 && this.cruiseSpeed[i] > this.speed[front] + 0.14
        && Math.hypot(this.x[front] + this.spines.centroidX[front] - x, this.z[front] + this.spines.centroidZ[front] - z) < bodyLength * 1.8) {
        excursion += (leftScore > rightScore ? 1 : -1) * 0.18
      }
      // Blend the learned turn with the tangent of the pen's rounded rectangle.
      // Each fish's preferred distance from the edge drifts as it swims.
      const penX = (x - pen.x) / pen.halfWidth, penZ = (z - pen.z) / pen.halfLength
      const penExtent = (penX ** 4 + penZ ** 4) ** 0.25
      const preferredReach = 0.5 + (this.roamExtent[i] - 0.5) * FISH_ROAM_ROUTE.spread
      const outer = clamp((this.roamExtent[i] - FISH_ROAM_ROUTE.outerStart) / (FISH_ROAM_ROUTE.outerFull - FISH_ROAM_ROUTE.outerStart), 0, 1)
      const edgeReach = (this.realtime ? FISH_ROAM_ROUTE.outerReach : FISH_ROAM_ROUTE.articulatedOuterReach) * outer * outer * (3 - 2 * outer)
      const reach = clamp(preferredReach + edgeReach + excursion * FISH_ROAM_ROUTE.excursion, FISH_ROAM_ROUTE.min, FISH_ROAM_ROUTE.max)
      const edgeCorrection = clamp((penExtent - reach) * FISH_ROAM_ROUTE.correctionGain, -FISH_ROAM_ROUTE.maxCorrection, FISH_ROAM_ROUTE.maxCorrection)
      const normalX = penX ** 3 / pen.halfWidth, normalZ = penZ ** 3 / pen.halfLength
      const reverse = personality.direction < 0 ? Math.PI : 0
      const perimeterHeading = Math.atan2(normalX, -normalZ) + reverse + personality.direction * edgeCorrection
      const localHeading = Math.atan2(flowX, -flowZ) + reverse
      const flowHeading = localHeading + angleDelta(perimeterHeading, localHeading) * (this.realtime ? 0.93 : 0.74) + excursion * 0.4
      // Curvature of the rounded contour is low along its sides and rises at the turns.
      const contourBend = this.realtime
        ? Math.min(2.2 / bodyLength, (3 * (penX * normalZ / pen.halfWidth) ** 2 + 3 * (penZ * normalX / pen.halfLength) ** 2)
          / Math.max(1e-6, Math.hypot(normalX, normalZ) ** 3))
        : 0.3 / flowRadius + this.bendMemory[i] * 0.22
      const flowCurvature = personality.direction * contourBend
        + clamp(angleDelta(flowHeading, course), -1.1, 1.1) * (this.realtime ? 1.9 : 1.15) / bodyLength
      let curvature = flowCurvature
      if (front !== -1) {
        const lookAhead = bodyLength * 0.72
        const preferredHeadway = (bodyLength + this.length[front] * FISH_LENGTH) * 0.5 + 0.12
        const age = clamp((preferredHeadway - lookAhead) / Math.max(0.2, this.speed[front]), 0, 0.8)
        const trailX = this.spines.trailX(front, age), trailZ = this.spines.trailZ(front, age)
        const dx = trailX - x, dz = trailZ - z
        const bearing = Math.atan2(dz, dx)
        const turnToTrail = clamp(angleDelta(bearing, course), -0.85, 0.85)
        const pursuit = 2 * Math.sin(turnToTrail) / Math.max(bodyLength * 0.55, Math.hypot(dx, dz))
        const influence = clamp(this.speed[front] / Math.max(0.15, this.speed[i]), 0.82, 1.1)
        curvature = flowCurvature * 0.9 + pursuit * 0.1 * influence
        const observedBend = this.turn[front] / Math.max(MIN_SWIM_SPEED, this.speed[front])
        if (observedBend > 0.08 && observedBend < 1.4 / bodyLength) {
          this.bendMemory[i] += (observedBend - this.bendMemory[i]) * 0.025
        }
        // A slow neighbor weakens only social pursuit, never the fish's own turn.
      } else {
        // Regain contact with one salient lateral neighbor when the frontal path is empty.
        const companion = leftScore < rightScore ? left : right
        if (companion !== -1) {
          const dx = this.x[companion] + this.spines.centroidX[companion] - x
          const dz = this.z[companion] + this.spines.centroidZ[companion] - z
          const side = -dx * fz + dz * fx
          const distance = Math.hypot(dx, dz)
          curvature += Math.sign(side) * Math.max(0, distance / bodyLength - 1.15) * 0.22 / bodyLength
        }
      }
      if (tripHeading !== null) {
        const tripBend = clamp(angleDelta(tripHeading, course) * 1.8, -1.45, 1.45) / bodyLength
        curvature = tripBend * 0.94 + curvature * 0.06
      }
      curvature += (this.random() - 0.5) * 0.1 / bodyLength
      this.headCommand[i] = clamp(curvature, -2.8 / bodyLength, 2.8 / bodyLength)
    }
    // Three nose probes anticipate the enclosure; a turn begins before contact.
    const reach = bodyLength * FISH_WALL_LOOKAHEAD.probeBody + this.speed[i] * FISH_WALL_LOOKAHEAD.probeSpeed
    let wallTurn = 0, wallPressure = 0
    for (let probe = -1; probe <= 1; probe++) {
      const angle = heading + probe * FISH_WALL_LOOKAHEAD.probeAngle
      const probeX = this.x[i] - pen.x + Math.cos(angle) * reach
      const probeZ = this.z[i] - pen.z + Math.sin(angle) * reach
      const inwardX = -Math.sign(probeX) * Math.max(0, Math.abs(probeX) - pen.halfWidth + FISH_WALL_LOOKAHEAD.noseClearance)
      const inwardZ = -Math.sign(probeZ) * Math.max(0, Math.abs(probeZ) - pen.halfLength + FISH_WALL_LOOKAHEAD.noseClearance)
      const pressure = Math.hypot(inwardX, inwardZ)
      wallTurn += (-inwardX * fz + inwardZ * fx) * 2.1
      wallPressure = Math.max(wallPressure, pressure)
    }
    if (wallPressure > 0.12 && Math.abs(wallTurn) < 0.15) wallTurn += Math.sign(this.bendMemory[i]) * wallPressure
    wallTurn = clamp(wallTurn, -1.4, 1.4)
    let disturbanceTurn = 0, alarm = 0, feeding = 0
    for (const event of this.disturbances) {
      const dx = event.x - x, dz = event.z - z, distance = Math.hypot(dx, dz) + 0.001
      if (distance > 3) continue
      const lateral = -dx * fz + dz * fx
      if (event.kind === 'food') {
        const proximity = Math.max(0, 1 - Math.hypot(distance, depth * FEED_RESPONSE.depthWeight) / FEED_RESPONSE.radius)
        const attraction = proximity * event.strength * Math.min(1, event.age * 0.8)
          * clamp((FEED_RESPONSE.lifetime - event.age) / FEED_RESPONSE.fade, 0, 1)
        disturbanceTurn += clamp(lateral / distance, -1, 1) * attraction * 1.45
        feeding = Math.max(feeding, attraction)
      } else {
        const pressure = Math.exp(-distance * 1.25 - event.age * 1.4) * event.strength * 3.2
        disturbanceTurn -= lateral / distance * pressure * 2.4
        alarm = Math.max(alarm, pressure)
      }
    }
    // Navigation requests a route, then muscle/fin execution supplies the yaw.
    let curvatureRequest = this.headCommand[i]
      + (wallTurn + avoid * 0.32 + disturbanceTurn) / Math.max(0.35, this.speed[i])
    const bread = this.breadTargets.get(i)
    if (bread && bread.returnDepth === undefined) {
      const dx = bread.x - this.x[i], dz = bread.z - this.z[i]
      const aim = angleDelta(Math.atan2(dz, dx), heading)
      const distance = Math.hypot(dx, dz)
      curvatureRequest = (3.2 * aim + wallTurn + avoid * 0.22) / Math.max(0.25, this.speed[i])
      speedCap = clamp(0.26 + distance * 1.42, 0.26, 1.23) * (0.64 + 0.36 * Math.max(0, Math.cos(aim)))
      brake *= 0.38
    } else if (bread) {
      const drop = Math.max(0, bread.returnDepth - this.depth[i])
      speedCap = Math.max(speedCap, 0.95 * clamp(drop / 0.36, 0, 1))
    }
    curvatureRequest = clamp(curvatureRequest, -MAX_BODY_CURVATURE / bodyLength, MAX_BODY_CURVATURE / bodyLength)
    curvatureRequest = this.anticipateWall(i, curvatureRequest)
    // Wall/collision reflexes remain live between the asynchronous social decisions.
    this.verticalRequest[i] = clamp(depthPressure, -0.12, 0.12)
    this.brake[i] = clamp(brake + wallPressure * 0.2, 0, 1.2)
    // Keep one slow leader from stalling a crowded real-time pen.
    const minimumPace = this.realtime ? Math.max(MIN_SWIM_SPEED, this.cruiseSpeed[i] * 0.54)
      : MIN_SWIM_SPEED * (1 - Math.min(0.8, this.brake[i] * 0.7))
    this.speedRequest[i] = clamp(speedCap * (1 + alarm * 0.3), minimumPace, bodyLength * (2.2 + alarm * 0.2))
    this.alarm[i] = alarm; this.feeding[i] = feeding
    // Reuse a dedicated next-state value rather than altering another fish's sensed pose.
    this.nextCurvature[i] = clamp(curvatureRequest, -MAX_BODY_CURVATURE / bodyLength, MAX_BODY_CURVATURE / bodyLength)
  }

  private updateTrip(i: number, pen: Pen, x: number, z: number, course: number, decide: boolean) {
    const localX = x - pen.x, localZ = z - pen.z
    const currentLane = clamp((this.depth[i] - FISH_DEPTH.surfaceClearance) / (this.maxDepth - FISH_DEPTH.surfaceClearance), 0, 1)
    let token = this.tripToken[i]
    if (token >= 0) {
      const enabled = (token % 2 === 0 ? this.personality.crossings : this.personality.restlessness) > 0
      const distance = Math.hypot(this.tripX[i] - localX, this.tripZ[i] - localZ)
      if (!enabled || distance < 0.38 || this.time >= this.tripDeadline[i]) {
        this.settledLane[i] = currentLane
        this.tripToken[i] = token = -2 - token
        this.tripDeadline[i] = this.time + 2.2
      }
    }
    if (token < 0 && decide && this.time >= this.tripDeadline[i]) {
      const next = sampleSwimTrip(this.individuality[i], this.time, this.personality, this.maxDepth)
      if (next >= 0 && token !== -2 - next) {
        const target = swimTripTarget(localX, localZ, pen.halfWidth, pen.halfLength, course, this.individuality[i], next)
        this.tripX[i] = target.x
        this.tripZ[i] = target.z
        this.tripGoalLane[i] = swimTripDepth(currentLane, this.individuality[i], next)
        this.tripToken[i] = token = next
        this.tripDeadline[i] = this.time + (next % 2 === 0 ? 25 : 13)
      }
    }
    if (token < 0) {
      this.tripDistance[i] = 0.65
      this.tripAlignment[i] = 1
      return null
    }
    const dx = this.tripX[i] - localX, dz = this.tripZ[i] - localZ
    const heading = Math.atan2(dz, dx)
    // Finish the climb or dive as the fish eases back into the school.
    this.tripDistance[i] = Math.max(0.48, Math.hypot(dx, dz) - 0.32)
    this.tripAlignment[i] = Math.max(0, Math.cos(heading - course))
    return heading
  }

  private swim(i: number, dt: number) {
    const bodyLength = this.length[i] * FISH_LENGTH
    const bread = this.breadTargets.get(i)
    const bendRate = clamp((this.nextCurvature[i] - this.curvature[i]) / 0.12, -10 / bodyLength, 10 / bodyLength)
    this.curvature[i] += bendRate * dt
    this.flowCenterX[i] = this.nextFlowX[i]; this.flowCenterZ[i] = this.nextFlowZ[i]
    this.burstClock[i] += dt
    if (this.burstClock[i] >= this.burstPeriod[i]) this.burstClock[i] -= this.burstPeriod[i]
    const cycle = this.burstClock[i] / this.burstPeriod[i]
    const duty = this.burstFraction[i]
    const kick = cycle < duty ? Math.sin(Math.PI * cycle / duty) ** 0.6 : 0
    const forwardVelocity = this.spines.velocityX[i] * Math.cos(this.heading[i]) + this.spines.velocityZ[i] * Math.sin(this.heading[i])
    const speedError = (this.speedRequest[i] - forwardVelocity) / bodyLength
    const requestedPace = this.speedRequest[i] / bodyLength
    const drive = clamp(0.34 + requestedPace * 0.78 + speedError * 1.4 + this.alarm[i] * 0.22, 0.14, 1.35)
    const restartEffort = forwardVelocity < MIN_SWIM_SPEED ? 0.4 + Math.max(0, speedError) * 0.8 : 0
    const targetEffort = Math.max((0.1 + Math.max(kick, bread ? 0.58 : 0) * 0.96) * drive, restartEffort)
      * (1 - this.brake[i] * 0.5) * this.motorGain[i]
    this.effort[i] += (targetEffort - this.effort[i]) * (1 - Math.exp(-dt / 0.09))
    const targetFrequency = clamp((0.7 + requestedPace * 2.3 + Math.max(0, speedError) * 0.8 + this.alarm[i] * 0.3)
      * (0.68 / this.length[i]) ** 0.12, 0.7, 4.2)
    this.frequency[i] += (targetFrequency - this.frequency[i]) * (1 - Math.exp(-dt / 0.22))
    this.phase[i] = (this.phase[i] + dt * this.frequency[i] * TAU) % TAU
    const command = this.command
    const forwardSpeed = Math.max(0, forwardVelocity)
    command.turn = clamp(this.curvature[i] * forwardSpeed, -MAX_TURN_RATE, MAX_TURN_RATE)
    command.effort = this.effort[i]; command.frequency = this.frequency[i]
    command.phase = this.phase[i]; command.gain = this.motorGain[i]
    command.power = clamp(Math.max(0, speedError) * 0.9 + this.alarm[i] * 0.5 + (bread ? 0.24 : 0), 0, 1)
    command.brake = clamp(this.brake[i] + Math.max(0, -speedError) + Math.max(0, -forwardVelocity / bodyLength) * 0.5, 0, 1.5)
    const lane = this.tripToken[i] >= 0 ? this.tripGoalLane[i] : this.settledLane[i]
    const targetDepth = bread ? bread.returnDepth ?? BREAD_SURFACE_DEPTH : FISH_DEPTH.surfaceClearance + lane * (this.maxDepth - FISH_DEPTH.surfaceClearance)
      + this.verticalRequest[i] - this.feeding[i] * 0.42
    const depth = Number.isFinite(this.bodyDepth[i]) ? this.bodyDepth[i] : this.depth[i]
    const bounds = this.bounds[this.penIndex[i]]
    const spatial = this.spines.advanceSpatial(i, this.length[i], command, {
      depth,
      downSpeed: this.downSpeed[i],
      pitch: this.pitch[i],
      pitchRate: this.pitchRate[i],
      roll: this.roll[i],
      rollRate: this.rollRate[i],
    }, {
      targetDepth, maxDepth: this.maxDepth, distance: bread ? 0.48 : this.tripDistance[i] || 0.65,
      alignment: bread ? 1 : this.tripToken[i] >= 0 ? this.tripAlignment[i] : 1,
      feedingManeuver: bread ? bread.returnDepth === undefined ? 1 : -1 : 0,
      priorCourseRate: this.turn[i],
    }, dt, bounds, this.realtime ? this.speedRequest[i] : undefined)
    this.bodyDepth[i] = spatial.depth
    this.downSpeed[i] = spatial.downSpeed
    this.pitch[i] = spatial.pitch
    this.pitchRate[i] = spatial.pitchRate
    this.roll[i] = spatial.roll
    this.rollRate[i] = spatial.rollRate
    this.x[i] = this.spines.headX[i]; this.z[i] = this.spines.headZ[i]
    this.depth[i] = this.spines.headDepth[i]
    this.heading[i] = this.spines.heading[i]
    this.turn[i] = this.spines.filteredCourseRate[i]
    this.speed[i] = Math.hypot(this.spines.velocityX[i], this.spines.velocityZ[i])
    this.spines.record(i, this.spines.centerX[i], this.spines.centerZ[i])
  }

  private anticipateWall(i: number, requested: number) {
    const pen = PENS[this.penIndex[i]], length = this.length[i] * FISH_LENGTH
    const horizon = length * FISH_WALL_LOOKAHEAD.horizonBody + this.speed[i] * FISH_WALL_LOOKAHEAD.horizonSpeed
    if (Math.min(pen.halfWidth - Math.abs(this.x[i] - pen.x), pen.halfLength - Math.abs(this.z[i] - pen.z)) > horizon + 0.4) return requested
    const clearance = this.length[i] * FISH_WALL_LOOKAHEAD.bodyClearance + FISH_WALL_LOOKAHEAD.margin
    // Muscle-driven turns need more lead time when traveling toward the net.
    const noseReach = length / SPINE_LINKS + (this.realtime ? 0 : FISH_WALL_LOOKAHEAD.articulatedNoseRoom)
    const score = (target: number) => {
      let x = this.x[i] - pen.x, z = this.z[i] - pen.z, heading = this.heading[i], curvature = this.curvature[i], worst = 0
      const distance = horizon / 8
      const response = 1 - Math.exp(-distance / (0.28 * Math.max(0.12, this.speed[i])))
      for (let probe = 0; probe < 8; probe++) {
        curvature += (target - curvature) * response
        const change = curvature * distance
        const dx = Math.cos(heading + change * 0.5), dz = Math.sin(heading + change * 0.5)
        x += dx * distance; z += dz * distance
        heading += change
        // The nose only needs extra room in the direction of travel.
        worst = Math.max(worst, Math.abs(x) - pen.halfWidth + clearance + Math.abs(dx) * noseReach,
          Math.abs(z) - pen.halfLength + clearance + Math.abs(dz) * noseReach)
      }
      return worst
    }
    const original = score(requested)
    if (original <= 0) return requested
    const left = MAX_BODY_CURVATURE / length, right = -left
    const leftRisk = score(left), rightRisk = score(right)
    if (Math.min(leftRisk, rightRisk) >= original) return requested
    const safest = leftRisk <= rightRisk ? left : right
    if (Math.min(leftRisk, rightRisk) > 0) return safest
    // Use the smallest safe correction, preserving outer routes and overtaking
    // room instead of committing to the tightest possible turn near every net.
    let unsafe = 0, safe = 1
    for (let probe = 0; probe < 5; probe++) {
      const mix = (unsafe + safe) * 0.5
      if (score(requested + (safest - requested) * mix) > 0) unsafe = mix
      else safe = mix
    }
    return requested + (safest - requested) * safe
  }

  private placeInsidePen(i: number) {
    const pen = PENS[this.penIndex[i]]
    // Initialization only. Live contact acts through forces in the body solver.
    let minX = 0, maxX = 0, minZ = 0, maxZ = 0
    const base = i * SPINE_POINTS
    for (let k = 1; k < SPINE_POINTS; k++) {
      minX = Math.min(minX, this.spines.offsetX[base + k]); maxX = Math.max(maxX, this.spines.offsetX[base + k])
      minZ = Math.min(minZ, this.spines.offsetZ[base + k]); maxZ = Math.max(maxZ, this.spines.offsetZ[base + k])
    }
    const clearance = this.length[i] * 0.22 + 0.045
    const headClearance = clearance + this.length[i] * FISH_LENGTH / SPINE_LINKS
    this.x[i] = clamp(this.x[i], pen.x - pen.halfWidth + Math.max(headClearance, clearance - minX), pen.x + pen.halfWidth - Math.max(headClearance, clearance + maxX))
    this.z[i] = clamp(this.z[i], pen.z - pen.halfLength + Math.max(headClearance, clearance - minZ), pen.z + pen.halfLength - Math.max(headClearance, clearance + maxZ))
  }
}

/** Order parameters used to check that local decisions retain a moving mill. */
export function measureSchool(school: FishSchool, penIndex = 0) {
  let count = 0, rotation = 0, polarizationX = 0, polarizationZ = 0, speed = 0, radius = 0
  const speeds: number[] = [], radii: number[] = [], sizes: number[] = []
  const pen = PENS[penIndex]
  for (let i = 0; i < school.count; i++) {
    if (school.penIndex[i] !== penIndex) continue
    const dx = school.x[i] + school.spines.centroidX[i] - pen.x
    const dz = school.z[i] + school.spines.centroidZ[i] - pen.z, r = Math.hypot(dx, dz) || 1
    const pace = Math.hypot(school.spines.velocityX[i], school.spines.velocityZ[i])
    const vx = pace > 0.001 ? school.spines.velocityX[i] / pace : 0
    const vz = pace > 0.001 ? school.spines.velocityZ[i] / pace : 0
    rotation += (dx * vz - dz * vx) / r
    polarizationX += vx; polarizationZ += vz
    speed += school.speed[i]
    const normalizedRadius = Math.hypot(dx / pen.halfWidth, dz / pen.halfLength)
    radius += normalizedRadius
    speeds.push(school.speed[i]); radii.push(normalizedRadius); sizes.push(school.length[i])
    count++
  }
  speeds.sort((a, b) => a - b); radii.sort((a, b) => a - b); sizes.sort((a, b) => a - b)
  const quantile = (values: number[], fraction: number) => values[Math.floor((values.length - 1) * fraction)]
  return { rotation: Math.abs(rotation / count), polarization: Math.hypot(polarizationX, polarizationZ) / count,
    meanSpeed: speed / count, meanRadius: radius / count,
    speedP10: quantile(speeds, 0.1), speedP90: quantile(speeds, 0.9),
    radiusP10: quantile(radii, 0.1), radiusP90: quantile(radii, 0.9),
    sizeP10: quantile(sizes, 0.1), sizeP90: quantile(sizes, 0.9) }
}
