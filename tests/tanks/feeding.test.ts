import { expect, it } from 'vitest'
import type { BreadFishPose } from '../../src/tanks/breadTargets'
import { createFeeding } from '../../src/tanks/feeding'
import { stepSpatialFish } from '../../src/tanks/spatialSwim'

it('clears the crumb target when a chase expires or a fish gets a bite', () => {
  const poses: BreadFishPose[] = [
    { x: -0.5, z: 0, heading: 0, depth: 0.6 },
    { x: 0, z: 0, heading: 0, depth: 0.5 },
  ]
  let secondFishReady = false
  const feeding = createFeeding({ uWaveTime: { value: 0 }, uWaveHeight: { value: 0 } }, new Uint8Array(2),
    (fish, pose) => {
      if (fish === 1 && !secondFishReady) return false
      Object.assign(pose, poses[fish])
      return true
    }, () => {})
  feeding.start(0, 0, 0)
  expect(feeding.mesh.count).toBe(16)
  feeding.update(0.15)
  expect(feeding.targets).toEqual([expect.objectContaining({ fish: 0, x: expect.any(Number) })])

  secondFishReady = true
  feeding.update(4.1)
  expect(feeding.targets).toEqual([
    expect.objectContaining({ fish: 0, returnDepth: 0.6 }),
    expect.objectContaining({ fish: 1, x: expect.any(Number) }),
  ])
  const nextTarget = feeding.targets[1]
  if (nextTarget.returnDepth !== undefined) throw new Error('Expected fish 1 to be chasing a crumb')
  Object.assign(poses[1], { x: nextTarget.x, z: nextTarget.z, depth: 0.04 })
  feeding.update(4.12)
  expect(feeding.targets).toEqual([
    expect.objectContaining({ fish: 0, returnDepth: 0.6 }),
    expect.objectContaining({ fish: 1, returnDepth: 0.5 }),
  ])
  expect(feeding.mesh.count).toBe(15)
})

it('carries upward momentum through the bite before turning into a steep dive', () => {
  const drive = {
    targetDepth: 0.75, maxDepth: 1.5, alignment: 1, distance: 0.48,
    forwardSpeed: 0.55, forwardDrive: 0.8, yawRate: 0, effort: 0.6, gain: 0.9,
    bodyLength: 0.36, finFeather: 0, waterResistance: 1, feedingManeuver: -1,
  }
  const dt = 1 / 60
  let state = stepSpatialFish({ depth: 0.12, downSpeed: -0.35, pitch: 0.25, pitchRate: 0.8, roll: 0, rollRate: 0 }, drive, dt)
  expect(state.downSpeed).toBeLessThan(0)
  expect(state.pitch).toBeGreaterThan(0.2)
  let steepest = state.pitch
  for (let i = 1; i < 100; i++) {
    state = stepSpatialFish(state, drive, dt)
    steepest = Math.min(steepest, state.pitch)
  }
  expect(steepest).toBeLessThan(-0.45)
  expect(state.depth).toBeGreaterThan(0.69)
})
