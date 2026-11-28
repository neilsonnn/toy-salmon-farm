import { SPINE_LINKS } from './locomotion'
import type { Disturbance, FishSchool } from './simulation'
import type { SwimPersonality } from './swimPersonality'
import type { FishTraits } from './fishTraits'
import type { StrokeBalance } from './strokeBalance'
import type { BreadTarget } from './breadTargets'
export const STATE_STRIDE = 12 + SPINE_LINKS * 2
export type PhysicsRequest =
  | { type: 'init'; seed: number; mask: number; start: number; end: number; mainPopulation: number;
      realtime: boolean; personality: Readonly<SwimPersonality>; fishTraits: Readonly<FishTraits>; strokeBalance: Readonly<StrokeBalance>;
      maxDepth: number; emergeFromDepth: boolean }
  | { type: 'step'; dt: number; breadTargets?: readonly BreadTarget[] }
  | { type: 'disturb'; x: number; z: number; kind: Disturbance['kind'] }
  | { type: 'max-depth'; depth: number }
  | { type: 'swim-personality'; personality: Readonly<SwimPersonality> }
  | { type: 'stroke-balance'; profile: Readonly<StrokeBalance> }
  | { type: 'recycle'; buffer: ArrayBuffer }
export type PhysicsResponse = { type: 'ready' } | { type: 'state'; buffer: ArrayBuffer } | { type: 'error'; message: string }

export function writeFishState(school: FishSchool, start: number, end: number, state: Float32Array) {
  for (let i = start; i < end; i++) {
    let at = (i - start) * STATE_STRIDE
    state[at++] = school.x[i]; state[at++] = school.z[i]; state[at++] = school.depth[i]
    state[at++] = school.heading[i]; state[at++] = school.speed[i]; state[at++] = school.phase[i]
    state[at++] = school.pitch[i]
    state[at++] = school.roll[i]
    for (let k = 0; k < 4; k++) state[at++] = school.spines.fins[i * 4 + k]
    for (const packed of school.spines.packed) for (let k = 0; k < 4; k++) state[at++] = packed[i * 4 + k]
  }
}
export function readFishState(school: FishSchool, start: number, end: number, state: Float32Array) {
  for (let i = start; i < end; i++) {
    let at = (i - start) * STATE_STRIDE
    school.x[i] = state[at++]; school.z[i] = state[at++]; school.depth[i] = state[at++]
    school.heading[i] = state[at++]; school.speed[i] = state[at++]; school.phase[i] = state[at++]
    school.pitch[i] = state[at++]
    school.roll[i] = state[at++]
    for (let k = 0; k < 4; k++) school.spines.fins[i * 4 + k] = state[at++]
    for (const packed of school.spines.packed) for (let k = 0; k < 4; k++) packed[i * 4 + k] = state[at++]
  }
}
