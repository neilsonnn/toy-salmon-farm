import { FISH_DEPTH } from './depth'
import { BREAD_SURFACE_DEPTH } from './breadTargets'

export interface SpatialState {
  depth: number
  downSpeed: number
  pitch: number
  pitchRate: number
  roll: number
  rollRate: number
}

export interface SpatialDrive {
  targetDepth: number
  maxDepth: number
  alignment: number
  distance: number
  forwardSpeed: number
  forwardDrive: number
  yawRate: number
  effort: number
  gain: number
  bodyLength: number
  finFeather: number
  waterResistance: number
  feedingManeuver?: number
}

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value))
const SURFACE = FISH_DEPTH.surfaceClearance
const MAX_PITCH = 0.46
const MAX_ROLL = 0.42
const BODY_REACH = 0.64
const BODY_HALF_WIDTH = 0.07

// Reduced vertical/rotational dynamics at unit tissue mass. The lateral
// articulated solve supplies the axial force. Water-relative incidence,
// moving fins and passive damping determine the spatial root response.
// This is a separate integration block, using two half steps per school tick.
export function stepSpatialFish(state: SpatialState, drive: SpatialDrive, dt: number): SpatialState {
  let { depth, downSpeed, pitch, pitchRate, roll, rollRate } = state
  const { maxDepth, distance, alignment, bodyLength } = drive
  const step = dt * 0.5
  const speed = Math.max(0, drive.forwardSpeed)
  const gain = clamp(drive.gain, 0, 1)
  const effort = clamp(drive.effort, 0, 1.4) * gain
  const water = Math.max(0, drive.waterResistance)
  const flow = speed * speed * water
  const finFlow = flow + 0.11 * effort * effort * water
  const pitchInertia = 0.018 + 0.09 * bodyLength * bodyLength
  const rollInertia = 0.006 + 0.028 * bodyLength * bodyLength
  const maneuver = drive.feedingManeuver ?? 0
  const diving = maneuver < 0, bite = Math.max(0, maneuver)
  const pitchLimit = Math.min(diving ? 0.76 : MAX_PITCH, Math.asin(clamp((maxDepth - SURFACE - 0.04) / (2 * BODY_REACH * bodyLength), 0, 1)))
  const bankAim = clamp(Math.atan2(drive.yawRate * speed, 1.35), -MAX_ROLL, MAX_ROLL)
  const surface = SURFACE + (BREAD_SURFACE_DEPTH - SURFACE) * bite
  const targetDepth = clamp(drive.targetDepth, surface, maxDepth)
  const finEfficiency = 0.82 + 0.18 * Math.cos(drive.finFeather)

  for (let substep = 0; substep < 2; substep++) {
    const error = targetDepth - depth
    if (diving && error > 0.03) downSpeed = Math.max(0, downSpeed)
    const recovery = depth > maxDepth ? 1 : alignment
    const desiredDown = clamp(error / Math.max(distance, 0.48), -0.42 - 0.23 * bite, 0.42) * speed * recovery
    const flightPitch = Math.atan2(-desiredDown, Math.max(0.08, speed))
    const pitchAim = diving ? -pitchLimit * clamp(error / 0.27, 0, 1)
      : clamp(flightPitch + (downSpeed - desiredDown) * 1.7, -pitchLimit, pitchLimit)
    const elevator = gain * clamp((pitchAim - pitch) * 4.6 - pitchRate * 0.85, -0.65, 0.65)
    const aileron = gain * clamp((bankAim - roll) * 3.8 - rollRate * 0.8, -0.60, 0.60)
    const finLift = 7.0 * finFlow * elevator * finEfficiency
    const differentialLift = 4.8 * finFlow * aileron * finEfficiency
    const angleOfAttack = clamp(pitch - Math.atan2(-downSpeed, Math.max(0.08, speed)), -0.75, 0.75)
    const bodyLift = 3.5 * flow * angleOfAttack
    const thrustUp = clamp(drive.forwardDrive, 0, 3.8) * Math.sin(pitch)
    const pitchTorque = finLift * bodyLength * 0.26
    const rollTorque = differentialLift * bodyLength * 0.18
    pitchRate += (pitchTorque / pitchInertia - ((1.5 + speed) * pitchRate + 0.55 * pitch) * water) * step
    if (diving) pitchRate += ((pitchAim - pitch) * 58 - pitchRate * 9) * step
    rollRate += (rollTorque / rollInertia - ((1.7 + speed) * rollRate + 0.8 * roll) * water) * step
    pitch = clamp(pitch + pitchRate * step, -pitchLimit, pitchLimit)
    roll = clamp(roll + rollRate * step, -MAX_ROLL, MAX_ROLL)
    if (Math.abs(pitch) >= pitchLimit && pitchRate * pitch > 0) pitchRate = 0
    if (Math.abs(roll) >= MAX_ROLL && rollRate * roll > 0) rollRate = 0

    // Retain enough vertical clearance for the tilted body. If the user
    // lowers the depth limit, the force brings the fish up over time.
    const support = bodyLength * (BODY_REACH * Math.abs(Math.sin(pitch)) + BODY_HALF_WIDTH * Math.abs(Math.sin(roll)))
    const top = surface + support
    const bottom = Math.max(top, maxDepth - support)
    const topPressure = Math.max(0, top + 0.025 - depth)
    const bottomPressure = Math.max(0, depth - bottom + 0.025)
    const pressure = (topPressure - bottomPressure) * 13
    const activeContact = topPressure > 0 || bottomPressure > 0 ? 3.4 : 0
    const drag = ((0.4 + 0.8 * speed + 2.1 * Math.abs(downSpeed)) * water + activeContact) * downSpeed
    const rise = bite * clamp(-error * 5.2 + downSpeed * 2.3, 0, 3.4)
    const diveDrive = diving ? clamp(error * 15 - downSpeed * 5.3, -4, 6.4) : 0
    downSpeed += (pressure - drag - thrustUp - (bodyLift + finLift) * Math.cos(roll) - rise + diveDrive) * step
    const next = depth + downSpeed * step
    const upperLimit = diving ? Math.min(depth, top) : bite === 0 && depth < SURFACE ? depth : top
    const lowerLimit = diving ? Math.min(bottom, targetDepth) : bottom
    if (next < upperLimit) {
      depth = upperLimit
      downSpeed = Math.max(0, downSpeed)
    } else if (next > lowerLimit && depth <= lowerLimit) {
      depth = lowerLimit
      downSpeed = Math.min(0, downSpeed)
    } else depth = next
  }
  return { depth, downSpeed, pitch, pitchRate, roll, rollRate }
}

// Rotate around the center of mass, using the renderer's YZX order.
export function spatialHeadOffset(x: number, z: number, heading: number, pitch: number, roll: number) {
  const c = Math.cos(heading), s = Math.sin(heading)
  const forward = x * c + z * s, side = -x * s + z * c
  const rolledY = -side * Math.sin(roll), rolledZ = side * Math.cos(roll)
  const tiltedX = forward * Math.cos(pitch) - rolledY * Math.sin(pitch)
  const tiltedY = forward * Math.sin(pitch) + rolledY * Math.cos(pitch)
  return { x: tiltedX * c - rolledZ * s, y: tiltedY, z: tiltedX * s + rolledZ * c }
}

export const SPATIAL_SWIM_WGSL = /* wgsl */ `
  const SPATIAL_SURFACE = ${SURFACE};
  const SPATIAL_MAX_PITCH = ${MAX_PITCH};
  const SPATIAL_MAX_ROLL = ${MAX_ROLL};
  const SPATIAL_BODY_REACH = ${BODY_REACH};
  const SPATIAL_BODY_HALF_WIDTH = ${BODY_HALF_WIDTH};

  struct SpatialState {
    depth: f32, downSpeed: f32, pitch: f32, pitchRate: f32, roll: f32, rollRate: f32,
  }
  struct SpatialDrive {
    targetDepth: f32, maxDepth: f32, alignment: f32, distance: f32, forwardSpeed: f32,
    forwardDrive: f32, yawRate: f32, effort: f32, gain: f32, bodyLength: f32, finFeather: f32, waterResistance: f32, feedingManeuver: f32,
  }

  fn stepSpatialFish(state: SpatialState, drive: SpatialDrive, dt: f32) -> SpatialState {
    var root = state;
    let step = dt * 0.5;
    let speed = max(0.0, drive.forwardSpeed);
    let gain = clamp(drive.gain, 0.0, 1.0);
    let effort = clamp(drive.effort, 0.0, 1.4) * gain;
    let water = max(0.0, drive.waterResistance);
    let flow = speed * speed * water;
    let finFlow = flow + 0.11 * effort * effort * water;
    let length = drive.bodyLength;
    let pitchInertia = 0.018 + 0.09 * length * length;
    let rollInertia = 0.006 + 0.028 * length * length;
    let diving = drive.feedingManeuver < 0.0;
    let bite = max(0.0, drive.feedingManeuver);
    let pitchLimit = min(select(SPATIAL_MAX_PITCH, 0.76, diving), asin(clamp((drive.maxDepth - SPATIAL_SURFACE - 0.04) / (2.0 * SPATIAL_BODY_REACH * length), 0.0, 1.0)));
    let bankAim = clamp(atan2(drive.yawRate * speed, 1.35), -SPATIAL_MAX_ROLL, SPATIAL_MAX_ROLL);
    let surface = mix(SPATIAL_SURFACE, ${BREAD_SURFACE_DEPTH}, bite);
    let targetDepth = clamp(drive.targetDepth, surface, drive.maxDepth);
    let finEfficiency = 0.82 + 0.18 * cos(drive.finFeather);

    for (var substep = 0; substep < 2; substep++) {
      let error = targetDepth - root.depth;
      if (diving && error > 0.03) { root.downSpeed = max(0.0, root.downSpeed); }
      let recovery = select(drive.alignment, 1.0, root.depth > drive.maxDepth);
      let desiredDown = clamp(error / max(drive.distance, 0.48), -0.42 - 0.23 * bite, 0.42) * speed * recovery;
      let flightPitch = atan2(-desiredDown, max(0.08, speed));
      let pitchAim = select(clamp(flightPitch + (root.downSpeed - desiredDown) * 1.7, -pitchLimit, pitchLimit),
        -pitchLimit * clamp(error / 0.27, 0.0, 1.0), diving);
      let elevator = gain * clamp((pitchAim - root.pitch) * 4.6 - root.pitchRate * 0.85, -0.65, 0.65);
      let aileron = gain * clamp((bankAim - root.roll) * 3.8 - root.rollRate * 0.8, -0.60, 0.60);
      let finLift = 7.0 * finFlow * elevator * finEfficiency;
      let differentialLift = 4.8 * finFlow * aileron * finEfficiency;
      let angleOfAttack = clamp(root.pitch - atan2(-root.downSpeed, max(0.08, speed)), -0.75, 0.75);
      let bodyLift = 3.5 * flow * angleOfAttack;
      let thrustUp = clamp(drive.forwardDrive, 0.0, 3.8) * sin(root.pitch);
      let pitchTorque = finLift * length * 0.26;
      let rollTorque = differentialLift * length * 0.18;
      root.pitchRate += (pitchTorque / pitchInertia - ((1.5 + speed) * root.pitchRate + 0.55 * root.pitch) * water) * step;
      if (diving) { root.pitchRate += ((pitchAim - root.pitch) * 58.0 - root.pitchRate * 9.0) * step; }
      root.rollRate += (rollTorque / rollInertia - ((1.7 + speed) * root.rollRate + 0.8 * root.roll) * water) * step;
      root.pitch = clamp(root.pitch + root.pitchRate * step, -pitchLimit, pitchLimit);
      root.roll = clamp(root.roll + root.rollRate * step, -SPATIAL_MAX_ROLL, SPATIAL_MAX_ROLL);
      if (abs(root.pitch) >= pitchLimit && root.pitchRate * root.pitch > 0.0) { root.pitchRate = 0.0; }
      if (abs(root.roll) >= SPATIAL_MAX_ROLL && root.rollRate * root.roll > 0.0) { root.rollRate = 0.0; }

      let support = length * (SPATIAL_BODY_REACH * abs(sin(root.pitch)) + SPATIAL_BODY_HALF_WIDTH * abs(sin(root.roll)));
      let top = surface + support;
      let bottom = max(top, drive.maxDepth - support);
      let topPressure = max(0.0, top + 0.025 - root.depth);
      let bottomPressure = max(0.0, root.depth - bottom + 0.025);
      let pressure = (topPressure - bottomPressure) * 13.0;
      let activeContact = select(0.0, 3.4, topPressure > 0.0 || bottomPressure > 0.0);
      let drag = ((0.4 + 0.8 * speed + 2.1 * abs(root.downSpeed)) * water + activeContact) * root.downSpeed;
      let rise = bite * clamp(-error * 5.2 + root.downSpeed * 2.3, 0.0, 3.4);
      let diveDrive = select(0.0, clamp(error * 15.0 - root.downSpeed * 5.3, -4.0, 6.4), diving);
      root.downSpeed += (pressure - drag - thrustUp - (bodyLift + finLift) * cos(root.roll) - rise + diveDrive) * step;
      let next = root.depth + root.downSpeed * step;
      let untilSubmerged = select(top, root.depth, bite == 0.0 && root.depth < SPATIAL_SURFACE);
      let upperLimit = select(untilSubmerged, min(root.depth, top), diving);
      let lowerLimit = select(bottom, min(bottom, targetDepth), diving);
      if (next < upperLimit) {
        root.depth = upperLimit;
        root.downSpeed = max(0.0, root.downSpeed);
      } else if (next > lowerLimit && root.depth <= lowerLimit) {
        root.depth = lowerLimit;
        root.downSpeed = min(0.0, root.downSpeed);
      } else { root.depth = next; }
    }
    return root;
  }

  fn spatialHeadOffset(offset: vec2f, heading: f32, pitch: f32, roll: f32) -> vec3f {
    let c = cos(heading);
    let s = sin(heading);
    let forward = offset.x * c + offset.y * s;
    let side = -offset.x * s + offset.y * c;
    let rolledY = -side * sin(roll);
    let rolledZ = side * cos(roll);
    let tiltedX = forward * cos(pitch) - rolledY * sin(pitch);
    let tiltedY = forward * sin(pitch) + rolledY * cos(pitch);
    return vec3f(tiltedX * c - rolledZ * s, tiltedY, tiltedX * s + rolledZ * c);
  }
`
