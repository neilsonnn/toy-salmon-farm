import { FishSchool, PENS, type Disturbance } from './simulation'
import { readFishState, type PhysicsRequest, type PhysicsResponse } from './physicsProtocol'
import type { SwimPersonality } from './swimPersonality'
import type { StrokeBalance } from './strokeBalance'
import type { BreadTarget } from './breadTargets'
interface Shard { worker: Worker; start: number; end: number; ready: boolean; inFlight: number; queued: number; completed: number }

/** Independent pens share a clock and seed; two workers keep mechanics off the render thread. */
export class FishPhysicsRunner {
  private shards: Shard[] = []
  private suspended = false
  private disposed = false
  private synchronousSteps = 0
  private breadTargets: readonly BreadTarget[] = []
  constructor(private readonly school: FishSchool, private readonly onError: (message: string) => void) {
    if (typeof Worker === 'undefined') return
    try {
      const main = school.mainPopulation
      for (const range of [{ start: 0, end: main, mask: 1 }, { start: main, end: school.count, mask: ((1 << PENS.length) - 1) ^ 1 }]) {
        if (range.start === range.end) continue
        const worker = new Worker(new URL('./physics.worker.ts', import.meta.url), { type: 'module' })
        const shard: Shard = { worker, start: range.start, end: range.end, ready: false, inFlight: 0, queued: 0, completed: 0 }
        this.shards.push(shard)
        worker.onmessage = ({ data }: MessageEvent<PhysicsResponse>) => {
          if (this.disposed) return
          if (data.type === 'error') { this.fail(data.message); return }
          if (data.type === 'ready') shard.ready = true
          else {
            readFishState(school, shard.start, shard.end, new Float32Array(data.buffer))
            this.send(shard, { type: 'recycle', buffer: data.buffer }, [data.buffer])
            shard.completed += shard.inFlight
            shard.inFlight = 0
          }
          this.dispatch(shard)
        }
        worker.onerror = event => this.fail(event.message || 'The fish simulation worker was interrupted.')
        this.send(shard, { type: 'init', seed: school.seed, mask: range.mask, start: range.start, end: range.end,
          mainPopulation: main, realtime: school.realtime, personality: school.getSwimPersonality(), fishTraits: school.fishTraits,
          strokeBalance: school.spines.getStrokeBalance(), maxDepth: school.getMaxDepth(), emergeFromDepth: school.emergeFromDepth })
      }
    } catch {
      // Worker construction can be unavailable under an embedding policy. At this
      // point the school is still at its initial state, so synchronous fallback is exact.
      this.shards.forEach(shard => shard.worker.terminate()); this.shards = []
    }
  }
  private send(shard: Shard, data: PhysicsRequest, transfer: Transferable[] = []) { shard.worker.postMessage(data, transfer) }
  get completedSteps() {
    return this.shards.length ? Math.min(...this.shards.map(shard => shard.completed)) : this.synchronousSteps
  }
  get poseVersion() {
    return this.shards.reduce((total, shard) => total + shard.completed, this.synchronousSteps)
  }
  private dispatch(shard: Shard) {
    if (this.suspended || !shard.ready || shard.inFlight || shard.queued === 0) return
    const frames = Math.min(2, shard.queued)
    shard.queued -= frames; shard.inFlight = frames
    this.send(shard, { type: 'step', dt: frames / 60, breadTargets: this.breadTargets })
  }
  step(dt: number) {
    if (this.disposed || this.suspended) return false
    if (this.shards.length === 0) {
      this.school.step(dt)
      this.synchronousSteps += Math.ceil(Math.max(0, Math.min(1 / 30, dt)) * 60)
      return true
    }
    const frames = Math.max(0, Math.min(2, Math.round(dt * 60)))
    // Reject the whole tick when either pen worker is full. Advancing only
    // the clock or dropping ticks per worker would skew the simulated time.
    if (frames === 0 || this.shards.some(shard => !shard.ready || shard.queued + frames > 8)) return false
    this.school.advanceClock(frames / 60)
    for (const shard of this.shards) {
      shard.queued += frames
      this.dispatch(shard)
    }
    return true
  }
  disturb(x: number, z: number, kind: Disturbance['kind'] = 'ripple') {
    if (!this.school.disturb(x, z, kind)) return false
    this.shards.forEach(shard => this.send(shard, { type: 'disturb', x, z, kind }))
    return true
  }
  setBreadTargets(targets: readonly BreadTarget[]) {
    this.breadTargets = targets
    if (this.shards.length === 0) this.school.setBreadTargets(targets)
  }
  setMaxDepth(depth: number) {
    this.school.setMaxDepth(depth)
    this.shards.forEach(shard => this.send(shard, { type: 'max-depth', depth }))
  }
  setSwimPersonality(personality: Readonly<SwimPersonality>) {
    this.school.setSwimPersonality(personality)
    this.shards.forEach(shard => this.send(shard, { type: 'swim-personality', personality }))
  }
  setStrokeBalance(profile: Readonly<StrokeBalance>) {
    this.school.spines.setStrokeBalance(profile)
    this.shards.forEach(shard => this.send(shard, { type: 'stroke-balance', profile }))
  }
  suspend(value: boolean) {
    this.suspended = value
    if (!value) this.shards.forEach(shard => this.dispatch(shard))
  }
  private fail(message: string) {
    if (this.disposed) return
    this.dispose(); this.onError(message)
  }
  dispose() {
    this.disposed = true
    this.shards.forEach(shard => shard.worker.terminate()); this.shards = []
  }
}
