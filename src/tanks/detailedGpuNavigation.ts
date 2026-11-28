import { FISH_DEPTH } from './depth'
import { SWIM_PERSONALITY, WGSL_SWIM_PERSONALITY, type SwimPersonality } from './swimPersonality'
import { FISH_LENGTH, SPINE_LINKS } from './locomotion'
import { BREAD_SURFACE_DEPTH, MAX_BREAD_TARGETS, type BreadTarget } from './breadTargets'
import {
  FEED_RESPONSE, FISH_ROAM_ROUTE, FISH_WALL_LOOKAHEAD, MAX_BODY_CURVATURE, MAX_TURN_RATE, MIN_SWIM_SPEED, PENS, PEN_SEARCH_GRID,
  type Disturbance, type FishSchool,
} from './simulation'

export const NAV_WORKGROUP_SIZE = 64
export const NAV_POSE_STRIDE = 24
export const NAV_COMMAND_STRIDE = 16
export const NAV_HISTORY_ROWS = 96
const STATE_STRIDE = 28
const { columns: GRID_COLUMNS, rows: GRID_ROWS, cellSize: GRID_CELL_SIZE } = PEN_SEARCH_GRID
const GRID_HEAD_COUNT = PENS.length * GRID_COLUMNS * GRID_ROWS
const MAX_DISTURBANCES = 8

// Port of FishSchool.sense and the motor command in FishSchool.swim. Navigation
// reads a complete pose snapshot; mechanics publishes the next snapshot after it.
export const DETAILED_NAVIGATION_WGSL = /* wgsl */ `
${WGSL_SWIM_PERSONALITY}
struct Settings {
  count: u32,
  tick: u32,
  eventCount: u32,
  breadCount: u32,
  dt: f32,
  time: f32,
  maxDepth: f32,
  _pad1: f32,
  events: array<vec4f, ${MAX_DISTURBANCES}>,
  personality: vec4f,
  bread: array<vec4f, ${MAX_BREAD_TARGETS}>,
}

struct Pose {
  head: vec2f,
  center: vec2f,
  velocity: vec2f,
  heading: f32,
  speed: f32,
  turn: f32,
  depth: f32,
  flow: vec2f,
  scale: f32,
  pen: f32,
  residual: f32,
  substeps: f32,
  pitch: f32,
  downSpeed: f32,
  pitchRate: f32,
  roll: f32,
  rollRate: f32,
  centerDepth: f32,
  _pad: vec2f,
}

struct Navigation {
  attention: vec4i,
  _unused: f32,
  headCommand: f32,
  bendMemory: f32,
  decisionClock: f32,
  cruiseSpeed: f32,
  motorGain: f32,
  individuality: f32,
  roamExtent: f32,
  roamPhase: f32,
  roamRate: f32,
  roamAmplitude: f32,
  curvature: f32,
  burstClock: f32,
  burstPeriod: f32,
  burstFraction: f32,
  phase: f32,
  frequency: f32,
  effort: f32,
  tripTarget: vec2f,
  tripToken: f32,
  tripGoalLane: f32,
  settledLane: f32,
  tripDeadline: f32,
}

struct Command {
  turn: f32,
  effort: f32,
  frequency: f32,
  phase: f32,
  gain: f32,
  power: f32,
  brake: f32,
  depth: f32,
  flow: vec2f,
  finActivity: f32,
  bodyActivity: f32,
  maxDepth: f32,
  alignment: f32,
  approachDistance: f32,
  feedingManeuver: f32,
}

struct GridLink {
  next: i32,
  decisionRank: u32,
}

struct DecisionSequence {
  current: u32,
  next: u32,
  groupCounts: array<u32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> poses: array<Pose>;
@group(0) @binding(2) var<storage, read_write> navigation: array<Navigation>;
@group(0) @binding(3) var<storage, read_write> cellHeads: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> links: array<GridLink>;
@group(0) @binding(5) var<storage, read_write> sequence: DecisionSequence;
@group(0) @binding(6) var<storage, read> history: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> commands: array<Command>;

const PEN_BOUNDS = array(
  ${PENS.map(pen => `vec4f(${pen.x}, ${pen.z}, ${pen.halfWidth}, ${pen.halfLength})`).join(',\n  ')},
);
const COLS = ${GRID_COLUMNS};
const ROWS = ${GRID_ROWS};
const CELLS = COLS * ROWS;
const CELL = ${GRID_CELL_SIZE};
const N = ${NAV_WORKGROUP_SIZE}u;
const HISTORY_ROWS = ${NAV_HISTORY_ROWS}u;
const LENGTH = ${FISH_LENGTH};
const LINKS = ${SPINE_LINKS}.0;
const MIN_SWIM_SPEED = ${MIN_SWIM_SPEED};
const MAX_BODY_CURVATURE = ${MAX_BODY_CURVATURE};
const MAX_TURN_RATE = ${MAX_TURN_RATE};
const PI = 3.141592653589793;
const TAU = 2.0 * PI;
const RANDOM_STEP = 0x6d2b79f5u;
var<workgroup> ranks: array<u32, N>;

fn square(value: f32) -> f32 { return value * value; }
fn direction(angle: f32) -> vec2f { return vec2f(cos(angle), sin(angle)); }
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn angleDelta(a: f32, b: f32) -> f32 { return atan2(sin(a - b), cos(a - b)); }

fn cellAt(position: vec2f, pen: vec4f) -> vec2i {
  return clamp(vec2i(floor((position - pen.xy + pen.zw) / CELL)), vec2i(0), vec2i(COLS - 1, ROWS - 1));
}

fn nextRandom(cursor: u32) -> f32 {
  var hash = (cursor ^ (cursor >> 15u)) * (1u | cursor);
  hash = hash ^ (hash + (hash ^ (hash >> 7u)) * (61u | hash));
  return f32(hash ^ (hash >> 14u)) / 4294967296.0;
}

@compute @workgroup_size(N)
fn navClear(@builtin(global_invocation_id) global: vec3u) {
  let index = global.x;
  if (index < arrayLength(&cellHeads)) { atomicStore(&cellHeads[index], -1); }
  if (index == 0u) { sequence.current = sequence.next; }
}

@compute @workgroup_size(N)
fn navBuildGrid(
  @builtin(global_invocation_id) global: vec3u,
  @builtin(local_invocation_index) lane: u32,
  @builtin(workgroup_id) group: vec3u,
) {
  let index = global.x;
  var due = 0u;
  if (index < settings.count) {
    let pose = poses[index];
    let penIndex = i32(pose.pen);
    let cell = cellAt(pose.center, PEN_BOUNDS[penIndex]);
    links[index].next = atomicExchange(&cellHeads[penIndex * CELLS + cell.y * COLS + cell.x], i32(index));
    due = select(0u, 1u, navigation[index].decisionClock <= settings.dt);
  }
  ranks[lane] = due;
  workgroupBarrier();
  // Prefix rank reproduces the CPU's seeded draw order across all pens.
  if (lane == 0u) {
    var total = 0u;
    for (var k = 0u; k < N; k++) {
      let flag = ranks[k];
      ranks[k] = total;
      total += flag;
    }
    sequence.groupCounts[group.x] = total;
  }
  workgroupBarrier();
  if (index < settings.count) { links[index].decisionRank = ranks[lane]; }
}

fn sampleTrail(index: u32, age: f32) -> vec2f {
  let samplesAgo = age / settings.dt;
  let newer = u32(floor(samplesAgo));
  let priorRow = (settings.tick - 1u) % HISTORY_ROWS;
  let rowA = (priorRow + HISTORY_ROWS - newer) % HISTORY_ROWS;
  let rowB = (rowA + HISTORY_ROWS - 1u) % HISTORY_ROWS;
  let a = history[rowA * settings.count + index];
  let b = history[rowB * settings.count + index];
  return mix(a, b, fract(samplesAgo));
}

fn wallRisk(pose: Pose, pen: vec4f, curvature: f32, desired: f32, clearance: f32, noseReach: f32, distance: f32, response: f32) -> f32 {
  var location = pose.head - pen.xy;
  var heading = pose.heading;
  var bend = curvature;
  var worst = 0.0;
  for (var probe = 0; probe < 8; probe++) {
    bend += (desired - bend) * response;
    let change = bend * distance;
    let forward = direction(heading + change * 0.5);
    location += forward * distance;
    heading += change;
    let penetration = abs(location) - pen.zw + clearance + abs(forward) * noseReach;
    worst = max(worst, max(penetration.x, penetration.y));
  }
  return worst;
}

fn anticipateWall(pose: Pose, pen: vec4f, curvature: f32, requested: f32, bodyLength: f32) -> f32 {
  let horizon = bodyLength * ${FISH_WALL_LOOKAHEAD.horizonBody} + pose.speed * ${FISH_WALL_LOOKAHEAD.horizonSpeed};
  let margins = pen.zw - abs(pose.head - pen.xy);
  if (min(margins.x, margins.y) > horizon + 0.4) { return requested; }
  let clearance = pose.scale * ${FISH_WALL_LOOKAHEAD.bodyClearance} + ${FISH_WALL_LOOKAHEAD.margin};
  let noseReach = bodyLength / LINKS + ${FISH_WALL_LOOKAHEAD.articulatedNoseRoom};
  let distance = horizon / 8.0;
  let response = 1.0 - exp(-distance / (0.28 * max(0.12, pose.speed)));
  let original = wallRisk(pose, pen, curvature, requested, clearance, noseReach, distance, response);
  if (original <= 0.0) { return requested; }
  let left = MAX_BODY_CURVATURE / bodyLength;
  let right = -left;
  let leftRisk = wallRisk(pose, pen, curvature, left, clearance, noseReach, distance, response);
  let rightRisk = wallRisk(pose, pen, curvature, right, clearance, noseReach, distance, response);
  if (min(leftRisk, rightRisk) >= original) { return requested; }
  let safest = select(right, left, leftRisk <= rightRisk);
  if (min(leftRisk, rightRisk) > 0.0) { return safest; }
  var unsafeFraction = 0.0;
  var safeFraction = 1.0;
  for (var probe = 0; probe < 5; probe++) {
    let fraction = (unsafeFraction + safeFraction) * 0.5;
    let risk = wallRisk(pose, pen, curvature, mix(requested, safest, fraction), clearance, noseReach, distance, response);
    if (risk > 0.0) { unsafeFraction = fraction; }
    else { safeFraction = fraction; }
  }
  return mix(requested, safest, safeFraction);
}

@compute @workgroup_size(N)
fn navSense(@builtin(global_invocation_id) global: vec3u, @builtin(workgroup_id) group: vec3u) {
  let index = global.x;
  if (index >= settings.count) { return; }
  if (index == 0u) {
    var decisions = 0u;
    for (var k = 0u; k < arrayLength(&sequence.groupCounts); k++) { decisions += sequence.groupCounts[k]; }
    sequence.next = sequence.current + RANDOM_STEP * 2u * decisions;
  }
  let dt = settings.dt;
  let time = settings.time;
  let pose = poses[index];
  var state = navigation[index];
  let penIndex = i32(pose.pen);
  let pen = PEN_BOUNDS[penIndex];
  let position = pose.center;
  let forward = direction(pose.heading);
  let course = select(pose.heading, atan2(pose.velocity.y, pose.velocity.x), pose.speed > 0.06);
  let bodyLength = pose.scale * LENGTH;
  let sensorRange = max(1.25, bodyLength * 2.65);
  let range2 = square(sensorRange);
  let cell = cellAt(position, pen);
  let cellMin = max(cell - 2, cellAt(position - sensorRange, pen));
  let cellMax = min(cell + 2, cellAt(position + sensorRange, pen));
  let leadMin = bodyLength * 0.5;
  let leadWidth = bodyLength * 0.8;
  let sideMin = -bodyLength * 0.45;
  let brakeReach = bodyLength * 1.7;
  let desiredGap = 0.035 + pose.speed * 0.12;
  var attention = vec3i(-1);
  var scores = vec3f(3.402823e38);
  var strongestPressure = 0.0;
  var avoid = 0.0;
  var brake = 0.0;
  var depthPressure = 0.0;
  let paceVariation = 0.92 + sin(time * (0.16 + state.individuality * 0.07) + state.roamPhase) * 0.25
    + sin(time * 0.83 + state.roamPhase * 2.3) * 0.09;
  let personality = sampleSwimPersonality(state.individuality, time, settings.personality);
  var speedCap = state.cruiseSpeed * paceVariation * personality.x;

  // Keep every candidate in the same spatial search radius as the CPU.
  for (var row = cellMin.y; row <= cellMax.y; row++) {
    for (var col = cellMin.x; col <= cellMax.x; col++) {
      let first = atomicLoad(&cellHeads[penIndex * CELLS + row * COLS + col]);
      for (var j = first; j >= 0; j = links[j].next) {
        if (u32(j) == index) { continue; }
        let other = poses[j];
        let dy = other.centerDepth - pose.centerDepth;
        if (abs(dy) > 0.52) { continue; }
        let offset = other.center - position;
        let distance2 = dot(offset, offset);
        if (distance2 > range2 || distance2 < 0.000001) { continue; }
        let along = dot(offset, forward);
        let lateral = cross2(forward, offset);
        let sideDistance = abs(lateral);
        let combinedLength = bodyLength + other.scale * LENGTH;
        let longSpace = combinedLength * 0.48;
        let sideSpace = combinedLength * 0.145;
        let depthExclusion = square(dy / 0.19);
        if (depthExclusion < 1.35) {
          let relativeVelocity = other.velocity - pose.velocity;
          let approachTime = clamp(-dot(offset, relativeVelocity) / (dot(relativeVelocity, relativeVelocity) + 0.015), 0.0, 0.65);
          let predictedAlong = along + dot(relativeVelocity, forward) * approachTime;
          let predictedSide = lateral + cross2(forward, relativeVelocity) * approachTime;
          let exclusion = square(predictedAlong / longSpace) + square(predictedSide / sideSpace) + depthExclusion;
          let pressure = max(0.0, 1.35 - exclusion) * (1.0 - approachTime * 0.42);
          if (pressure > strongestPressure) {
            strongestPressure = pressure;
            let centeredSide = select(1.0, -1.0, index < u32(j));
            let side = select(-sign(lateral), centeredSide, sideDistance < 0.005);
            avoid = side * pressure * (0.75 + max(0.0, 0.4 - along) * 0.5);
          }
          if (exclusion < 1.1 && abs(dy) > 0.018) { depthPressure -= sign(dy) * (1.1 - exclusion) * 0.09; }
        }
        let bestScore = distance2 / 1.3 + sideDistance * 0.45;
        let leaderWeight = select(1.0, 0.65, state.attention.x == j);
        let canLead = along > leadMin && sideDistance < leadWidth && (bestScore + sideDistance * 0.8) * leaderWeight < scores.x;
        let canFollowSide = along > sideMin && lateral != 0.0 && bestScore < select(scores.z, scores.y, lateral > 0.0);
        let canBrake = along > 0.0 && along < brakeReach && sideDistance < sideSpace * 0.95;
        if (!canLead && !canFollowSide && !canBrake) { continue; }
        let verticalWeight = exp(-dy * dy / 0.058);
        if (canBrake) {
          let gap = along - longSpace;
          let closing = max(0.0, pose.speed - other.speed);
          let obstruction = clamp((desiredGap - gap) / (bodyLength * 0.7), 0.0, 1.0) * verticalWeight;
          brake = max(brake, obstruction * (0.7 + closing));
          speedCap = min(speedCap, other.speed + max(-0.15, gap - desiredGap) * verticalWeight * 0.7
            + (1.0 - verticalWeight) * bodyLength);
        }
        let score = distance2 / (0.3 + verticalWeight) + sideDistance * 0.45;
        if (canLead) {
          let compatibility = cos(other.heading - pose.heading);
          let leaderScore = (score + (1.0 - compatibility) * bodyLength * 3.0 + sideDistance * 0.8) * leaderWeight;
          if (compatibility > 0.35 && leaderScore < scores.x) { attention.x = j; scores.x = leaderScore; }
        }
        if (canFollowSide) {
          if (lateral > 0.0 && score < scores.y) { attention.y = j; scores.y = score; }
          if (lateral < 0.0 && score < scores.z) { attention.z = j; scores.z = score; }
        }
      }
    }
  }

  state.attention = vec4i(attention, -1);
  var flow = pose.flow * 2.0;
  var centerWeight = 2.0;
  for (var k = 0; k < 3; k++) {
    let j = attention[k];
    if (j < 0 || (k > 0 && j == attention.x)) { continue; }
    let weight = select(0.75, 1.4, k == 0);
    flow += poses[j].flow * weight;
    centerWeight += weight;
  }
  let nextFlow = pose.flow + (flow / centerWeight - pose.flow) * dt * 2.4;

  state.decisionClock -= dt;
  let decide = state.decisionClock <= 0.0;
  let surface = ${FISH_DEPTH.surfaceClearance};
  let column = settings.maxDepth - surface;
  let currentLane = clamp((pose.centerDepth - surface) / column, 0.0, 1.0);
  let penPosition = position - pen.xy;
  if (state.tripToken >= 0.0) {
    let enabled = select(settings.personality.y, settings.personality.w, fract(state.tripToken * 0.5) == 0.0) > 0.0;
    if (!enabled || distance(state.tripTarget, penPosition) < 0.38 || time >= state.tripDeadline) {
      state.settledLane = currentLane;
      state.tripToken = -2.0 - state.tripToken;
      state.tripDeadline = time + 2.2;
    }
  }
  if (state.tripToken < 0.0 && decide && time >= state.tripDeadline) {
    let next = sampleSwimTrip(state.individuality, time, settings.personality, settings.maxDepth);
    if (next >= 0.0 && state.tripToken != -2.0 - next) {
      state.tripTarget = swimTripTarget(penPosition, pen.zw, course, state.individuality, next);
      state.tripGoalLane = swimTripDepth(currentLane, state.individuality, next);
      state.tripToken = next;
      state.tripDeadline = time + select(13.0, 25.0, fract(next * 0.5) == 0.0);
    }
  }
  let traveling = state.tripToken >= 0.0;
  let tripOffset = state.tripTarget - penPosition;
  if (decide) {
    var rank = links[index].decisionRank;
    for (var k = 0u; k < group.x; k++) { rank += sequence.groupCounts[k]; }
    let cursor = sequence.current + RANDOM_STEP * (rank * 2u + 1u);
    state.decisionClock = 0.17 + nextRandom(cursor) * 0.15;
    let local = position - pose.flow;
    let radius = max(bodyLength * 1.1, length(local));
    var excursion = sin(time * state.roamRate + state.roamPhase) * state.roamAmplitude;
    if (attention.x >= 0) {
      let leader = poses[attention.x];
      if (state.cruiseSpeed > leader.speed + 0.14 && distance(leader.center, position) < bodyLength * 1.8) {
        excursion += select(-1.0, 1.0, scores.y > scores.z) * 0.18;
      }
    }
    let penLocal = (position - pen.xy) / pen.zw;
    let penSquared = penLocal * penLocal;
    let penExtent = sqrt(sqrt(dot(penSquared, penSquared)));
    let preferredReach = 0.5 + (state.roamExtent - 0.5) * ${FISH_ROAM_ROUTE.spread};
    let edgeReach = ${FISH_ROAM_ROUTE.articulatedOuterReach} * smoothstep(${FISH_ROAM_ROUTE.outerStart}, ${FISH_ROAM_ROUTE.outerFull}, state.roamExtent);
    let reach = clamp(preferredReach + edgeReach + excursion * ${FISH_ROAM_ROUTE.excursion}, ${FISH_ROAM_ROUTE.min}, ${FISH_ROAM_ROUTE.max});
    let edgeCorrection = clamp((penExtent - reach) * ${FISH_ROAM_ROUTE.correctionGain}, -${FISH_ROAM_ROUTE.maxCorrection}, ${FISH_ROAM_ROUTE.maxCorrection});
    let normal = penSquared * penLocal / pen.zw;
    let reverse = select(0.0, PI, personality.y < 0.0);
    let perimeterHeading = atan2(normal.x, -normal.y) + reverse + personality.y * edgeCorrection;
    let localHeading = atan2(local.x, -local.y) + reverse;
    let flowHeading = localHeading + angleDelta(perimeterHeading, localHeading) * 0.74 + excursion * 0.4;
    let flowCurvature = personality.y * (0.3 / radius + state.bendMemory * 0.22)
      + clamp(angleDelta(flowHeading, course), -1.1, 1.1) * 1.15 / bodyLength;
    var curvature = flowCurvature;
    if (attention.x >= 0) {
      let leader = poses[attention.x];
      let lookAhead = bodyLength * 0.72;
      let preferredHeadway = (bodyLength + leader.scale * LENGTH) * 0.5 + 0.12;
      let age = clamp((preferredHeadway - lookAhead) / max(0.2, leader.speed), 0.0, 0.8);
      let offset = sampleTrail(u32(attention.x), age) - position;
      let bearing = atan2(offset.y, offset.x);
      let turnToTrail = clamp(angleDelta(bearing, course), -0.85, 0.85);
      let pursuit = 2.0 * sin(turnToTrail) / max(bodyLength * 0.55, length(offset));
      let influence = clamp(leader.speed / max(0.15, pose.speed), 0.82, 1.1);
      curvature = flowCurvature * 0.9 + pursuit * 0.1 * influence;
      let observedBend = leader.turn / max(MIN_SWIM_SPEED, leader.speed);
      if (observedBend > 0.08 && observedBend < 1.4 / bodyLength) {
        state.bendMemory += (observedBend - state.bendMemory) * 0.025;
      }
    } else {
      let companion = select(attention.z, attention.y, scores.y < scores.z);
      if (companion >= 0) {
        let offset = poses[companion].center - position;
        let side = cross2(forward, offset);
        curvature += sign(side) * max(0.0, length(offset) / bodyLength - 1.15) * 0.22 / bodyLength;
      }
    }
    if (traveling) {
      let tripBend = clamp(angleDelta(atan2(tripOffset.y, tripOffset.x), course) * 1.8, -1.45, 1.45) / bodyLength;
      curvature = tripBend * 0.94 + curvature * 0.06;
    }
    curvature += (nextRandom(cursor + RANDOM_STEP) - 0.5) * 0.1 / bodyLength;
    state.headCommand = clamp(curvature, -2.8 / bodyLength, 2.8 / bodyLength);
  }

  let reach = bodyLength * ${FISH_WALL_LOOKAHEAD.probeBody} + pose.speed * ${FISH_WALL_LOOKAHEAD.probeSpeed};
  var wallTurn = 0.0;
  var wallPressure = 0.0;
  for (var k = -1; k <= 1; k++) {
    let probe = pose.head - pen.xy + direction(pose.heading + f32(k) * ${FISH_WALL_LOOKAHEAD.probeAngle}) * reach;
    let inward = -sign(probe) * max(vec2f(0.0), abs(probe) - pen.zw + ${FISH_WALL_LOOKAHEAD.noseClearance});
    wallTurn += cross2(forward, inward) * 2.1;
    wallPressure = max(wallPressure, length(inward));
  }
  if (wallPressure > 0.12 && abs(wallTurn) < 0.15) { wallTurn += sign(state.bendMemory) * wallPressure; }
  wallTurn = clamp(wallTurn, -1.4, 1.4);
  var disturbanceTurn = 0.0;
  var alarm = 0.0;
  var feeding = 0.0;
  for (var k = 0u; k < settings.eventCount; k++) {
    let event = settings.events[k];
    let offset = event.xy - position;
    let separation = length(offset) + 0.001;
    if (separation > 3.0) { continue; }
    let lateral = cross2(forward, offset);
    if (event.w > 0.0) {
      let proximity = max(0.0, 1.0 - length(vec2f(separation, pose.centerDepth * ${FEED_RESPONSE.depthWeight})) / ${FEED_RESPONSE.radius});
      let attraction = proximity * event.w * min(1.0, event.z * 0.8)
        * clamp((${FEED_RESPONSE.lifetime.toFixed(1)} - event.z) / ${FEED_RESPONSE.fade}, 0.0, 1.0);
      disturbanceTurn += clamp(lateral / separation, -1.0, 1.0) * attraction * 1.45;
      feeding = max(feeding, attraction);
    } else {
      let pressure = exp(-separation * 1.25 - event.z * 1.4) * -event.w * 3.2;
      disturbanceTurn -= lateral / separation * pressure * 2.4;
      alarm = max(alarm, pressure);
    }
  }

  var surfaceBite = 0.0;
  var returnDepth = -1.0;
  var steering = state.headCommand + (wallTurn + avoid * 0.32 + disturbanceTurn) / max(0.35, pose.speed);
  for (var k = 0u; k < settings.breadCount; k++) {
    let crumb = settings.bread[k];
    if (u32(crumb.z) != index) { continue; }
    if (crumb.w >= 0.0) {
      returnDepth = crumb.w;
      speedCap = max(speedCap, 0.95 * clamp((returnDepth - pose.depth) / 0.36, 0.0, 1.0));
      break;
    }
    let offset = crumb.xy - pose.head;
    let aim = angleDelta(atan2(offset.y, offset.x), pose.heading);
    steering = (3.2 * aim + wallTurn + avoid * 0.22) / max(0.25, pose.speed);
    speedCap = clamp(0.26 + length(offset) * 1.42, 0.26, 1.23) * (0.64 + 0.36 * max(0.0, cos(aim)));
    brake *= 0.38;
    surfaceBite = 1.0;
    break;
  }
  let diving = returnDepth >= 0.0;
  let motorAssist = select(surfaceBite, 1.0, diving);
  let curvatureLimit = MAX_BODY_CURVATURE / bodyLength;
  let requested = clamp(steering, -curvatureLimit, curvatureLimit);
  let nextCurvature = clamp(anticipateWall(pose, pen, state.curvature, requested, bodyLength), -curvatureLimit, curvatureLimit);
  let bendRate = clamp((nextCurvature - state.curvature) / 0.12, -10.0 / bodyLength, 10.0 / bodyLength);
  state.curvature += bendRate * dt;

  let verticalRequest = clamp(depthPressure, -0.12, 0.12);
  brake = clamp(brake + wallPressure * 0.2, 0.0, 1.2);
  let minimumPace = MIN_SWIM_SPEED * (1.0 - min(0.8, brake * 0.7));
  let speedRequest = clamp(speedCap * (1.0 + alarm * 0.3), minimumPace, bodyLength * (2.2 + alarm * 0.2));
  state.burstClock += dt;
  if (state.burstClock >= state.burstPeriod) { state.burstClock -= state.burstPeriod; }
  let cycle = state.burstClock / state.burstPeriod;
  var kick = 0.0;
  if (cycle < state.burstFraction) {
    kick = pow(max(0.0, sin(PI * cycle / state.burstFraction)), 0.6);
  }
  let forwardVelocity = dot(pose.velocity, forward);
  let speedError = (speedRequest - forwardVelocity) / bodyLength;
  let requestedPace = speedRequest / bodyLength;
  let drive = clamp(0.34 + requestedPace * 0.78 + speedError * 1.4 + alarm * 0.22, 0.14, 1.35);
  let restartEffort = select(0.0, 0.4 + max(0.0, speedError) * 0.8, forwardVelocity < MIN_SWIM_SPEED);
  let desiredEffort = max((0.1 + max(kick, motorAssist * 0.58) * 0.96) * drive, restartEffort) * (1.0 - brake * 0.5) * state.motorGain;
  state.effort += (desiredEffort - state.effort) * (1.0 - exp(-dt / 0.09));
  let desiredFrequency = clamp((0.7 + requestedPace * 2.3 + max(0.0, speedError) * 0.8 + alarm * 0.3)
    * pow(0.68 / pose.scale, 0.12), 0.7, 4.2);
  state.frequency += (desiredFrequency - state.frequency) * (1.0 - exp(-dt / 0.22));
  state.phase = (state.phase + dt * state.frequency * TAU) % TAU;
  let turn = clamp(state.curvature * max(0.0, forwardVelocity), -MAX_TURN_RATE, MAX_TURN_RATE);
  let power = clamp(max(0.0, speedError) * 0.9 + alarm * 0.5 + motorAssist * 0.24, 0.0, 1.0);
  let brakeCommand = clamp(brake + max(0.0, -speedError) + max(0.0, -forwardVelocity / bodyLength) * 0.5, 0.0, 1.5);
  let lane = select(state.settledLane, state.tripGoalLane, traveling);
  let desiredDepth = select(mix(surface + lane * column + verticalRequest - feeding * 0.42, ${BREAD_SURFACE_DEPTH}, surfaceBite), returnDepth, diving);
  let tripDistance = length(tripOffset);
  let alignment = select(1.0, max(0.0, dot(direction(course), tripOffset) / max(tripDistance, 0.001)), traveling);
  let approachDistance = select(0.65, max(0.48, tripDistance - 0.32), traveling);
  navigation[index] = state;
  commands[index] = Command(turn, state.effort, state.frequency, state.phase, state.motorGain,
    power, brakeCommand, desiredDepth, nextFlow, 1.0, 1.0, settings.maxDepth,
    mix(alignment, 1.0, motorAssist), mix(approachDistance, 0.48, motorAssist), select(surfaceBite, -1.0, diving));
}
`

export function buildNavigationSeed(school: FishSchool) {
  const seed = school.getNavigationSeed()
  const state = new Float32Array(school.count * STATE_STRIDE)
  const attention = new Int32Array(state.buffer)
  const histories = new Float32Array(NAV_HISTORY_ROWS * school.count * 2)
  const fields = [
    seed.headCommand, seed.bendMemory, seed.decisionClock,
    seed.cruiseSpeed, seed.motorGain, seed.individuality, seed.roamExtent,
    seed.roamPhase, seed.roamRate, seed.roamAmplitude, seed.curvature,
    seed.burstClock, seed.burstPeriod, seed.burstFraction, seed.phase,
    seed.frequency, seed.effort,
  ]
  for (let index = 0; index < school.count; index++) {
    const offset = index * STATE_STRIDE
    attention.set(seed.attention.subarray(index * 3, index * 3 + 3), offset)
    attention[offset + 3] = -1
    for (let k = 0; k < fields.length; k++) state[offset + 5 + k] = fields[k][index]
    state[offset + 24] = -1
    state[offset + 26] = seed.settledLane[index]
    histories[index * 2] = school.spines.centerX[index]
    histories[index * 2 + 1] = school.spines.centerZ[index]
  }
  const rowSize = school.count * 2
  for (let row = 1; row < NAV_HISTORY_ROWS; row++) histories.copyWithin(row * rowSize, 0, rowSize)
  const decisionSequence = new Uint32Array(2 + Math.ceil(school.count / NAV_WORKGROUP_SIZE))
  decisionSequence[0] = decisionSequence[1] = seed.randomCursor
  return { state, histories, decisionSequence }
}

export async function createDetailedGpuNavigation(device: GPUDevice, school: FishSchool, poses: GPUBuffer, commands: GPUBuffer) {
  const module = device.createShaderModule({ label: 'Detailed schooling', code: DETAILED_NAVIGATION_WGSL })
  const messages = (await module.getCompilationInfo()).messages.filter(message => message.type === 'error')
  if (messages.length > 0) {
    throw new Error(messages.map(message => `${message.lineNum}:${message.linePos} ${message.message}`).join('\n'))
  }
  const personalityOffset = 8 + MAX_DISTURBANCES * 4
  const breadOffset = personalityOffset + 4
  const params = new ArrayBuffer((breadOffset + MAX_BREAD_TARGETS * 4) * 4)
  const integers = new Uint32Array(params), scalars = new Float32Array(params)
  const paramsStride = Math.ceil(params.byteLength / device.limits.minUniformBufferOffsetAlignment)
    * device.limits.minUniformBufferOffsetAlignment
  // Each catch-up step encoded in one submission needs its own uniform range.
  const paramsSlots = 8
  const bufferType: GPUBufferBindingType[] = [
    'uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage', 'read-only-storage', 'storage',
  ]
  const groupLayout = device.createBindGroupLayout({
    entries: bufferType.map((type, binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE,
      buffer: { type, hasDynamicOffset: binding === 0, minBindingSize: binding === 0 ? params.byteLength : 0 },
    })),
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] })
  const passes = [
    { entryPoint: 'navClear', groups: Math.ceil(GRID_HEAD_COUNT / NAV_WORKGROUP_SIZE) },
    { entryPoint: 'navBuildGrid', groups: Math.ceil(school.count / NAV_WORKGROUP_SIZE) },
    { entryPoint: 'navSense', groups: Math.ceil(school.count / NAV_WORKGROUP_SIZE) },
  ]
  const pipelines = await Promise.all(passes.map(({ entryPoint }) => device.createComputePipelineAsync({
    label: entryPoint, layout, compute: { module, entryPoint },
  })))
  const seed = buildNavigationSeed(school)
  const owned: GPUBuffer[] = []
  const createBuffer = (label: string, usage: GPUBufferUsageFlags, data: ArrayBufferView<ArrayBuffer> | number) => {
    const initialized = typeof data !== 'number'
    const buffer = device.createBuffer({ label, usage, size: initialized ? data.byteLength : data, mappedAtCreation: initialized })
    owned.push(buffer)
    if (initialized) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
      buffer.unmap()
    }
    return buffer
  }
  const { STORAGE, COPY_DST, COPY_SRC, UNIFORM } = GPUBufferUsage
  const count = school.count
  try {
    const uniforms = createBuffer('Schooling settings', UNIFORM | COPY_DST, paramsStride * paramsSlots)
    const navState = createBuffer('Schooling state', STORAGE | COPY_SRC, seed.state)
    const heads = createBuffer('Schooling cell heads', STORAGE, GRID_HEAD_COUNT * 4)
    const links = createBuffer('Schooling cell links and decision ranks', STORAGE, count * 8)
    const sequence = createBuffer('Schooling decision sequence', STORAGE | COPY_SRC, seed.decisionSequence)
    const history = createBuffer('Schooling leader trails', STORAGE | COPY_SRC, seed.histories)
    const bindGroup = device.createBindGroup({
      layout: groupLayout,
      entries: [uniforms, poses, navState, heads, links, sequence, history, commands].map((buffer, binding) => ({
        binding, resource: { buffer, size: binding === 0 ? params.byteLength : undefined },
      })),
    })
    return {
      history,
      encode(encoder: GPUCommandEncoder, dt: number, time: number, maxDepth: number, disturbances: readonly Disturbance[], tick: number,
        personality: Readonly<SwimPersonality> = SWIM_PERSONALITY, breadTargets: readonly BreadTarget[] = []) {
        const offset = (tick % paramsSlots) * paramsStride
        const events = Math.min(disturbances.length, MAX_DISTURBANCES)
        integers[0] = count
        integers[1] = tick
        integers[2] = events
        integers[3] = Math.min(breadTargets.length, MAX_BREAD_TARGETS)
        scalars[4] = dt
        scalars[5] = time
        scalars[6] = maxDepth
        scalars[personalityOffset] = personality.bursts
        scalars[personalityOffset + 1] = personality.restlessness
        scalars[personalityOffset + 2] = personality.turns
        scalars[personalityOffset + 3] = personality.crossings
        for (let k = 0; k < events; k++) {
          const { kind, x, z, age, strength } = disturbances[k]
          scalars.set([x, z, age, kind === 'food' ? strength : -strength], 8 + k * 4)
        }
        for (let k = 0; k < integers[3]; k++) {
          const bread = breadTargets[k]
          const packed = bread.returnDepth === undefined ? [bread.x, bread.z, bread.fish, -1] : [0, 0, bread.fish, bread.returnDepth]
          scalars.set(packed, breadOffset + k * 4)
        }
        device.queue.writeBuffer(uniforms, offset, params)
        const pass = encoder.beginComputePass({ label: 'Schooling spatial search and control' })
        pass.setBindGroup(0, bindGroup, [offset])
        for (let k = 0; k < passes.length; k++) {
          pass.setPipeline(pipelines[k])
          pass.dispatchWorkgroups(passes[k].groups)
        }
        pass.end()
      },
      dispose() { owned.forEach(buffer => buffer.destroy()) },
    }
  } catch (error) {
    owned.forEach(buffer => buffer.destroy())
    throw error
  }
}
