import { BODY_MASS, DETAILED_BODY, FISH_HEAD, FISH_LENGTH, PHYSICS_STEP, SPINE_LINKS } from './locomotion'
import { NAV_COMMAND_STRIDE, NAV_POSE_STRIDE } from './detailedGpuNavigation'
import { SPATIAL_SWIM_WGSL } from './spatialSwim'
import { STROKE_PHASE_LAG } from './strokeBalance'
import { PENS } from './simulation'

export const DETAILED_MECHANICS_WORKGROUP = 32

const coefficients = (name: string, values: Float64Array) =>
  'const ' + name + ' = array<f32, ' + SPINE_LINKS + '>('
  + Array.from(values, value => Math.fround(value).toPrecision(10)).join(', ') + ');\n'

const sharedCoefficients = [
  coefficients('BODY_MASS', BODY_MASS),
  coefficients('LINK_WIDTH', DETAILED_BODY.width),
  coefficients('LINK_HEIGHT', DETAILED_BODY.height),
  coefficients('LINK_CENTER', DETAILED_BODY.center),
  coefficients('ADDED_T', DETAILED_BODY.addedT),
  coefficients('ADDED_N', DETAILED_BODY.addedN),
  coefficients('DRAG_T', DETAILED_BODY.dragT),
  coefficients('DRAG_N', DETAILED_BODY.dragN),
  coefficients('INERTIA', DETAILED_BODY.inertia),
  'const FISH_LENGTH = ' + FISH_LENGTH.toPrecision(12) + ';\n',
  'const BODY_VOLUME = ' + DETAILED_BODY.volume.toPrecision(12) + ';\n',
  'const CONTACT_REACH = ' + DETAILED_BODY.contactReach.toPrecision(12) + ';\n',
  'const MAX_H = ' + PHYSICS_STEP.toPrecision(12) + ';\n',
  'const FIN_ROOT = ' + ((FISH_HEAD - 0.20) / FISH_LENGTH * SPINE_LINKS).toPrecision(12) + ';\n',
  'const WORKGROUP_SIZE = ' + DETAILED_MECHANICS_WORKGROUP + ';\n',
].join('')

/** Full articulated midpoint integrator, with the same coefficients and controls as FoidSpines. */
export const DETAILED_MECHANICS_SHADER = sharedCoefficients + SPATIAL_SWIM_WGSL + /* wgsl */ `
const N = 12u;
const D = 14u;
const SEG = 1.0 / 12.0;
const TAU = 6.283185307179586;
const YAW = 0u;
const VELOCITY = 12u;
const ACCELERATION = 26u;
const ACTIVATION = 40u;
const CENTER = 52u;
const FINS = 54u;
const STEERING = 58u;
const INTEGRAL = 59u;
const MEAN_TURN = 60u;
const FIN_PHASE = 61u;
const RECRUITMENT = 62u;
const COURSE_RATE = 63u;

alias BodyState = array<f32, 64>;
alias Command = array<f32, ${NAV_COMMAND_STRIDE}>;
alias SchoolPose = array<f32, ${NAV_POSE_STRIDE}>;
alias DofValues = array<f32, 14>;

struct Config {
  count: u32,
  dt: f32,
  padding: vec2f,
  // Added mass, resistance, caudal circulation, and contact enabled.
  fluid: vec4f,
  bounds: array<vec4f, ${PENS.length}>,
  // Wave strength, steering bias, and joint damping for each link.
  // Active wave, steering bend, joint damping, and forward resistance.
  stroke: array<vec4f, ${SPINE_LINKS}>,
}
@group(0) @binding(0) var<storage, read_write> mechanics: array<BodyState>;
@group(0) @binding(1) var<storage, read> commands: array<Command>;
@group(0) @binding(2) var<storage, read_write> poses: array<SchoolPose>;
@group(0) @binding(3) var<uniform> config: Config;

// Private scratch stays with the invocation. Only accepted states are written
// to the shared storage buffers.
var<private> body: BodyState;
var<private> command: Command;
var<private> forceJacobian: array<f32, 196>;
var<private> rhs: DofValues;
var<private> oldVelocity: DofValues;
var<private> velocity: DofValues;
var<private> guess: DofValues;
var<private> tangent: array<vec2f, 12>;
var<private> jacobian: array<vec2f, 14>;
var<private> pointPosition: vec2f;
var<private> pointBias: vec2f;
var<private> rebuild: bool;
var<private> spatialForward: vec2f;
var<private> spatialPitchCos: f32;
var<private> spatialForwardForce: f32;

fn rotate90(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }
fn unit(angle: f32) -> vec2f { return vec2f(cos(angle), sin(angle)); }
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }
fn angleDelta(a: f32, b: f32) -> f32 { return atan2(sin(a - b), cos(a - b)); }
fn headingVector() -> vec2f {
  var direction = vec2f(0.0);
  for (var k = 0u; k < N; k++) { direction += BODY_MASS[k] * unit(body[YAW + k]); }
  return normalize(direction);
}

// Turn the forward fluid impulse with the body. The horizontal projection
// enters the articulated solve; the vertical projection enters the root solve.
fn projectFluidSurge(force: vec2f) -> vec2f {
  let forward = max(0.0, dot(force, spatialForward));
  spatialForwardForce += forward;
  return force + spatialForward * ((spatialPitchCos - 1.0) * forward);
}

fn point(link: u32, along: f32, evaluateBias: bool) {
  jacobian[0] = vec2f(1.0, 0.0);
  jacobian[1] = vec2f(0.0, 1.0);
  pointPosition = vec2f(0.0);
  pointBias = vec2f(0.0);
  for (var j = 0u; j < N; j++) {
    let traveled = select(select(0.0, along, j == link), 1.0, j < link);
    let offset = SEG * (LINK_CENTER[j] - traveled) * tangent[j];
    jacobian[j + 2u] = rotate90(offset);
    pointPosition += offset;
    if (evaluateBias) { pointBias -= offset * velocity[j + 2u] * velocity[j + 2u]; }
  }
}

fn pointVelocity() -> vec2f {
  var result = vec2f(0.0);
  for (var a = 0u; a < D; a++) { result += jacobian[a] * velocity[a]; }
  return result;
}

fn addSymmetric(a: u32, b: u32, value: f32) {
  forceJacobian[a * D + b] += value;
}

struct FluidDrag { force: vec2f, derivative: mat2x2f }

fn dragAtPoint(axis: vec2f, coefficient: vec2f, v: vec2f, dt: f32) -> FluidDrag {
  let perpendicular = rotate90(axis);
  let local = vec2f(dot(v, axis), dot(v, perpendicular));
  let drag = -coefficient * (abs(local) + 0.012) * local;
  let force = drag.x * axis + drag.y * perpendicular;
  if (!rebuild) { return FluidDrag(force, mat2x2f()); }
  let slope = coefficient * (2.0 * abs(local) + 0.012);
  let xx = slope.x * axis.x * axis.x + slope.y * axis.y * axis.y;
  let xz = (slope.x - slope.y) * axis.x * axis.y;
  let zz = slope.x * axis.y * axis.y + slope.y * axis.x * axis.x;
  return FluidDrag(force, dt * 0.5 * mat2x2f(xx, xz, xz, zz));
}

fn resistance(axis: vec2f, coefficient: vec2f, v: vec2f, dt: f32) {
  let drag = dragAtPoint(axis, coefficient, v, dt);
  for (var a = 0u; a < D; a++) {
    let j = jacobian[a];
    rhs[a] += dt * dot(j, drag.force);
    if (rebuild) {
      let derivative = drag.derivative * j;
      for (var b = 0u; b <= a; b++) { addSymmetric(a, b, dot(derivative, jacobian[b])); }
    }
  }
}

fn wall(gap: f32, inward: vec2f, dt: f32) {
  const thickness = 0.008;
  if (gap >= thickness) { return; }
  let speed = dot(pointVelocity(), inward);
  let distance = thickness - gap;
  let weight = min(1.0, distance / (2.0 * thickness));
  let penetration = select(distance * distance / (4.0 * thickness), -gap, gap < -thickness);
  let spring = 1600.0;
  let damping = select(0.0, 32.0 * weight, speed < 0.0);
  let force = spring * penetration - damping * speed;
  let derivative = dt * spring * weight * 0.25 + damping * 0.5;
  for (var a = 0u; a < D; a++) {
    let ja = dot(jacobian[a], inward);
    rhs[a] += dt * force * ja;
    if (rebuild) {
      for (var b = 0u; b <= a; b++) { addSymmetric(a, b, dt * derivative * ja * dot(jacobian[b], inward)); }
    }
  }
}

fn solve() {
  // Modified Newton reuses an LU factorization between residual evaluations.
  // The caudal circulation derivative makes this matrix nonsymmetric.
  if (rebuild) {
    // Accumulate symmetric terms in the lower triangle and circulation in
    // the upper triangle, then materialize the full Jacobian once.
    for (var row = 1u; row < D; row++) {
      for (var column = 0u; column < row; column++) {
        let lower = row * D + column;
        let upper = column * D + row;
        let symmetric = forceJacobian[lower];
        let circulation = forceJacobian[upper];
        forceJacobian[lower] = symmetric - circulation;
        forceJacobian[upper] = symmetric + circulation;
      }
    }
    for (var i = 0u; i < D; i++) {
      for (var j = i + 1u; j < D; j++) {
        let multiplier = forceJacobian[j * D + i] / forceJacobian[i * D + i];
        forceJacobian[j * D + i] = multiplier;
        for (var k = i + 1u; k < D; k++) {
          forceJacobian[j * D + k] -= multiplier * forceJacobian[i * D + k];
        }
      }
    }
  }
  for (var i = 0u; i < D; i++) {
    for (var j = 0u; j < i; j++) { rhs[i] -= forceJacobian[i * D + j] * rhs[j]; }
  }
  for (var i = D; i > 0u; i--) {
    let row = i - 1u;
    var value = rhs[row];
    for (var j = i; j < D; j++) { value -= forceJacobian[row * D + j] * rhs[j]; }
    rhs[row] = value / forceJacobian[row * D + row];
  }
}

fn updateSteering(bodyLength: f32, cadence: f32, dt: f32) {
  let direction = headingVector();
  let travel = vec2f(oldVelocity[0], oldVelocity[1]) * bodyLength;
  let forward = dot(travel, direction);
  let across = dot(travel, rotate90(direction));
  let confidence = clamp((max(0.0, forward) / bodyLength - 0.12) / 0.13, 0.0, 1.0);
  let observerGain = confidence * (1.0 - exp(-dt * cadence / 0.65));
  body[MEAN_TURN] += (body[COURSE_RATE] - body[MEAN_TURN]) * observerGain;
  if (confidence < 0.05) { body[MEAN_TURN] *= exp(-dt / 0.2); }
  let flowAlignment = select(0.0, atan2(across, forward), forward > bodyLength * 0.1);
  let error = command[0] - body[MEAN_TURN];
  let release = select(select(0.04, 2.0, confidence < 0.2), 8.0, command[4] == 0.0);
  body[INTEGRAL] = clamp(body[INTEGRAL] + error * dt * confidence, -0.65, 0.65) * exp(-dt * release);
  let cadenceScale = cadence / 2.3;
  let routeBend = command[0] / max(0.18, forward / bodyLength);
  let demand = clamp(routeBend * 1.05 + error * 0.85 / cadenceScale + body[INTEGRAL] + flowAlignment * 0.7, -1.0, 1.0)
    * command[4];
  let previous = body[STEERING];
  body[STEERING] += (demand - previous) * (1.0 - exp(-dt / 0.065));
  let power = clamp(max(max(command[5], abs(demand - previous) * 1.4), abs(error) * 0.55 / cadenceScale), 0.0, 1.0) * command[4];
  let powerResponse = select(0.20, 0.045, power > body[RECRUITMENT]);
  body[RECRUITMENT] += (power - body[RECRUITMENT]) * (1.0 - exp(-dt / powerResponse));

  // The exact serial-conduction update only reads earlier cells. Walk backward
  // so every contributing cell still holds its previous value.
  let upstream = (previous + body[STEERING]) * 0.5;
  let ratio = dt / 0.012;
  let decay = exp(-ratio);
  for (var k = N; k > 0u; k--) {
    let cell = k - 1u;
    var sum = 0.0;
    var weight = 1.0;
    for (var j = 0u; j <= cell; j++) {
      sum += weight * (body[ACTIVATION + cell - j] - upstream);
      weight *= ratio / f32(j + 1u);
    }
    body[ACTIVATION + cell] = upstream + decay * sum;
  }
  body[FIN_PHASE] += dt * TAU * min(2.2, 0.45 + cadence * 0.3 + abs(body[STEERING]) * 0.6);
}

fn addInertia(dt: f32) {
  for (var k = 0u; k < N; k++) {
    point(k, 0.5, true);
    let axis = tangent[k];
    let crossAxis = rotate90(axis);
    let v = pointVelocity();
    let mt = BODY_MASS[k] + ADDED_T[k] * config.fluid.x;
    let mn = BODY_MASS[k] + ADDED_N[k] * config.fluid.x;
    let xx = mt * axis.x * axis.x + mn * axis.y * axis.y;
    let xz = (mt - mn) * axis.x * axis.y;
    let zz = mt * axis.y * axis.y + mn * axis.x * axis.x;
    let tensor = mat2x2f(xx, xz, xz, zz);
    let vt = dot(v, axis);
    let vn = dot(v, crossAxis);
    let spinBias = (mt - mn) * velocity[k + 2u] * (crossAxis * vt + axis * vn);
    var dv = vec2f(0.0);
    for (var a = 0u; a < D; a++) { dv += jacobian[a] * (guess[a] - oldVelocity[a]); }
    let inertialChange = tensor * dv + dt * (tensor * pointBias + spinBias);
    for (var a = 0u; a < D; a++) {
      rhs[a] -= dot(jacobian[a], inertialChange);
      if (rebuild) {
        let massDerivative = tensor * jacobian[a];
        for (var b = 0u; b <= a; b++) { addSymmetric(a, b, dot(massDerivative, jacobian[b])); }
      }
    }
    let spinInertia = INERTIA[k] + config.fluid.x * ADDED_N[k] * SEG * SEG / 12.0;
    let angular = k + 2u;
    rhs[angular] += dt * (mt - mn) * vt * vn - spinInertia * (guess[angular] - oldVelocity[angular]);
    if (rebuild) { forceJacobian[angular * D + angular] += spinInertia; }
  }
}

fn addMuscles(phase: f32, effort: f32, cadence: f32, dt: f32) {
  let coactivation = 0.49 + max(0.0, cadence * cadence - 0.49) * clamp(command[4], 0.0, 1.0);
  let muscleCadence = sqrt(coactivation);
  var previousWave = 0.0;
  var previousBias = 0.0;
  for (var k = 1u; k < N; k++) {
    let s = f32(k) / f32(N - 1u);
    let stroke = config.stroke[k];
    let exponent = 3.6 - body[RECRUITMENT] * 2.4;
    let envelope = s / (0.82 + 0.18 * s * s * s);
    let wave = 0.62 * pow(envelope, exponent) * sin(phase - dt * cadence * TAU * 0.5 - ${STROKE_PHASE_LAG} * s)
      * effort * command[11] * stroke.x;
    let peduncle = min(1.0, s / 0.82);
    let bendExponent = 3.0 - body[RECRUITMENT] * 1.5;
    let bias = -body[ACTIVATION + k] * 1.05 * pow(peduncle, bendExponent) * command[11] * stroke.y;
    let restAngle = select(wave - previousWave + bias - previousBias, 0.0, k == 1u);
    previousWave = wave;
    previousBias = bias;
    let a = k + 1u;
    let b = k + 2u;
    let relativeRate = velocity[b] - velocity[a];
    let angle = angleDelta(body[YAW + k], body[YAW + k - 1u]) + dt * 0.5 * relativeRate;
    let finSupport = max(0.0, (s - 0.78) / 0.22);
    let stiffness = select(
      2.78352 * f32(N) / 8.0 * (1.0 - s * 0.75 + finSupport * 0.45) * coactivation / (2.3 * 2.3),
      2.8 * f32(N) / 8.0, k == 1u);
    let damping = select(0.014 * f32(N) / 8.0 * (1.0 - s * 0.7 + finSupport * 0.25) * muscleCadence / 2.3,
      0.09, k == 1u) * stroke.z;
    let excess = max(0.0, abs(angle) - select(0.50 * 8.0 / f32(N), 0.025, k == 1u));
    let limit = select(0.0, 6.0, excess > 0.0);
    let torque = stiffness * (restAngle - angle) - damping * relativeRate - sign(angle) * excess * limit;
    rhs[a] -= dt * torque;
    rhs[b] += dt * torque;
    if (rebuild) {
      let derivative = dt * damping * 0.5 + dt * dt * (stiffness + limit) * 0.25;
      forceJacobian[a * D + a] += derivative;
      forceJacobian[b * D + b] += derivative;
      addSymmetric(b, a, -derivative);
    }
  }
}

fn addBodyDrag(dt: f32) {
  for (var k = 0u; k < N; k++) {
    let axis = tangent[k];
    let joint = k + 2u;
    let across = rotate90(axis);
    let coefficient = vec2f(DRAG_T[k] * config.stroke[k].w, DRAG_N[k]) * (0.5 * config.fluid.y);
    // Both Gauss samples are retained. Only this link's Jacobian coordinate
    // varies between them, so combine the tensors before the matrix updates
    // and correct the single row/column affected by the sample spacing.
    const firstSample = 0.2113248654;
    const secondSample = 0.7886751346;
    point(k, firstSample, false);
    let delta = -SEG * (secondSample - firstSample) * across;
    let firstVelocity = pointVelocity();
    let secondVelocity = firstVelocity + delta * velocity[joint];
    let first = dragAtPoint(axis, coefficient, firstVelocity, dt);
    let second = dragAtPoint(axis, coefficient, secondVelocity, dt);
    var firstGamma = 0.0;
    var secondGamma = 0.0;
    let caudal = k >= N * 3u / 4u;
    if (caudal) {
      let aspect = 2.0 * LINK_HEIGHT[k] / SEG;
      let lift = (TAU * 0.5) * (LINK_HEIGHT[k] * SEG) / BODY_VOLUME * aspect / (aspect + 2.0) * config.fluid.z;
      firstGamma = lift * dot(firstVelocity, axis) * dot(firstVelocity, across)
        / sqrt(dot(firstVelocity, firstVelocity) + 0.0001);
      secondGamma = lift * dot(secondVelocity, axis) * dot(secondVelocity, across)
        / sqrt(dot(secondVelocity, secondVelocity) + 0.0001);
    }
    let firstForce = projectFluidSurge(first.force - firstGamma * rotate90(firstVelocity));
    let secondForce = projectFluidSurge(second.force - secondGamma * rotate90(secondVelocity));
    let force = firstForce + secondForce;
    let derivative = first.derivative + second.derivative;
    let skew = dt * 0.5 * (firstGamma + secondGamma);
    let skewCorrection = dt * 0.5 * secondGamma;
    for (var a = 0u; a < D; a++) {
      let jac = jacobian[a];
      let deltaA = select(vec2f(0.0), delta, a == joint);
      rhs[a] += dt * (dot(jac, force) + dot(deltaA, secondForce));
      if (rebuild) {
        let massDerivative = derivative * jac + second.derivative * deltaA;
        let correctedSecond = second.derivative * (jac + deltaA);
        for (var b = 0u; b <= a; b++) {
          let prior = jacobian[b];
          let deltaB = select(vec2f(0.0), delta, b == joint);
          addSymmetric(a, b, dot(massDerivative, prior) + dot(correctedSecond, deltaB));
          if (caudal && b != a) {
            forceJacobian[b * D + a] += skew * cross2(jac, prior)
              + skewCorrection * (cross2(jac, deltaB) + cross2(deltaA, prior));
          }
        }
      }
    }
  }
}

fn addFinDrag(previous: vec4f, effort: f32, steer: f32, brake: f32, dt: f32) {
  let k = u32(FIN_ROOT);
  let angle = body[YAW + k] + velocity[k + 2u] * dt * 0.5;
  let fixedAxis = tangent[k];
  let phase = body[FIN_PHASE];
  let response = 1.0 - exp(-dt / 0.025);
  for (var index = 0u; index < 2u; index++) {
    let side = select(1.0, -1.0, index == 0u);
    let amplitude = clamp(effort * 0.025 - side * steer * 0.12 + brake * 0.12, 0.0, 0.30);
    let sweepTarget = side * amplitude * sin(phase);
    let feather = tanh(cos(phase) * 3.0);
    let pitchTarget = (0.08 + 0.4 * (0.5 + feather * 0.5) + brake * 0.12) * min(1.0, amplitude / 0.2);
    let initial = vec2f(previous[index], previous[2u + index]);
    let next = mix(initial, vec2f(sweepTarget, pitchTarget), response);
    body[FINS + index] = next.x;
    body[FINS + 2u + index] = next.y;
    let rate = (next - initial) / dt;
    let pose = (initial + next) * 0.5;
    let sweep = unit(pose.x);
    let pitch = unit(pose.y);
    point(k, FIN_ROOT - f32(k), false);
    let armForward = -0.16333333333333333 / FISH_LENGTH;
    let armDown = -0.013 / FISH_LENGTH;
    let armSide = side * 0.04666666666666667 / FISH_LENGTH;
    let featheredForward = armForward * pitch.x - armDown * pitch.y;
    let featherRate = (-armForward * pitch.y - armDown * pitch.x) * rate.y;
    let arm = featheredForward * sweep + armSide * rotate90(sweep);
    let localVelocity = featherRate * sweep + rate.x * rotate90(arm);
    let rootSide = side * 0.06 / FISH_LENGTH;
    let worldArm = fixedAxis * arm.x + rotate90(fixedAxis) * (arm.y + rootSide);
    jacobian[k + 2u] += rotate90(worldArm);
    let v = fixedAxis * localVelocity.x + rotate90(fixedAxis) * localVelocity.y + pointVelocity();
    let coefficient = 0.5 * 1.2 * (0.01575 / (FISH_LENGTH * FISH_LENGTH)) / BODY_VOLUME * config.fluid.y;
    resistance(rotate90(unit(angle + pose.x)), coefficient * vec2f(0.025, 0.04 + pitch.y * pitch.y), v, dt);
  }
}

fn addContact(bounds: vec4f, bodyLength: f32, dt: f32) {
  let center = vec2f(body[CENTER], body[CENTER + 1u]);
  let travel = vec2f(velocity[0], velocity[1]) * bodyLength * dt;
  let fromLo = center - bounds.xz;
  let fromHi = bounds.yw - center;
  let wallDistance = min(min(fromLo.x, fromLo.y), min(fromHi.x, fromHi.y));
  let reach = bodyLength * CONTACT_REACH + 0.018;
  if (wallDistance >= reach + length(travel)) { return; }
  for (var k = 0u; k < N; k++) {
    for (var p = 0u; p < 2u; p++) {
      point(k, f32(p), false);
      let position = center + pointPosition * bodyLength + travel * 0.5;
      let radius = LINK_WIDTH[k] + 0.018 / bodyLength;
      let lo = (position - bounds.xz) / bodyLength - radius;
      let hi = (bounds.yw - position) / bodyLength - radius;
      wall(lo.x, vec2f(1.0, 0.0), dt);
      wall(hi.x, vec2f(-1.0, 0.0), dt);
      wall(lo.y, vec2f(0.0, 1.0), dt);
      wall(hi.y, vec2f(0.0, -1.0), dt);
    }
  }
}

fn integrate(phase: f32, dt: f32, bodyLength: f32, bounds: vec4f, pitch: f32) -> f32 {
  spatialForward = headingVector();
  spatialPitchCos = cos(pitch);
  for (var a = 0u; a < D; a++) {
    oldVelocity[a] = body[VELOCITY + a];
    guess[a] = oldVelocity[a] + body[ACCELERATION + a] * dt;
  }
  let previousFins = vec4f(body[FINS], body[FINS + 1u], body[FINS + 2u], body[FINS + 3u]);
  let cadence = clamp(command[2], 0.5, 4.2);
  let effort = clamp(command[1], 0.0, 1.4) * command[4];
  updateSteering(bodyLength, cadence, dt);
  let finAssist = min(1.0, 0.15 + abs(command[0]) / cadence);
  var residual = 1.0;
  for (var iteration = 0u; iteration < 7u; iteration++) {
    rebuild = iteration == 0u || (iteration == 3u && residual > 0.001);
    if (rebuild) { forceJacobian = array<f32, 196>(); }
    rhs = DofValues();
    spatialForwardForce = 0.0;
    for (var a = 0u; a < D; a++) { velocity[a] = (oldVelocity[a] + guess[a]) * 0.5; }
    for (var k = 0u; k < N; k++) { tangent[k] = unit(body[YAW + k] + velocity[k + 2u] * dt * 0.5); }
    addInertia(dt);
    addMuscles(phase, effort, cadence, dt);
    addBodyDrag(dt);
    addFinDrag(previousFins, effort * command[10], body[STEERING] * finAssist * command[10], command[6] * command[4] * command[10], dt);
    if (config.fluid.w > 0.0) { addContact(bounds, bodyLength, dt); }
    solve();
    residual = 0.0;
    for (var a = 0u; a < D; a++) {
      guess[a] += rhs[a];
      let correction = abs(rhs[a]) / (1.0 + abs(guess[a]));
      if (!(abs(guess[a]) < 1.0e20) || !(correction < 1.0e20)) { return -1.0; }
      residual = max(residual, correction);
    }
    if (iteration > 0u && residual < 0.00005) { break; }
  }
  if (residual > 0.001) { return -1.0; }
  for (var a = 0u; a < D; a++) {
    body[ACCELERATION + a] = (guess[a] - oldVelocity[a]) / dt;
    body[VELOCITY + a] = guess[a];
  }
  body[CENTER] += (oldVelocity[0] + guess[0]) * 0.5 * bodyLength * dt;
  body[CENTER + 1u] += (oldVelocity[1] + guess[1]) * 0.5 * bodyLength * dt;
  for (var k = 0u; k < N; k++) { body[YAW + k] += (oldVelocity[k + 2u] + guess[k + 2u]) * 0.5 * dt; }
  let oldTravel = vec2f(oldVelocity[0], oldVelocity[1]);
  let newTravel = vec2f(guess[0], guess[1]);
  body[COURSE_RATE] = select(0.0, atan2(cross2(oldTravel, newTravel), dot(oldTravel, newTravel)) / dt,
    min(length(oldTravel), length(newTravel)) > 0.025);
  return residual;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn mechanicsMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= config.count) { return; }
  body = mechanics[id.x];
  command = commands[id.x];
  var pose = poses[id.x];
  let bodyLength = pose[12] * FISH_LENGTH;
  let bounds = config.bounds[u32(pose[13])];
  let spatialEnabled = command[12] > 0.0;
  let pitch = select(0.0, pose[16], spatialEnabled);
  let steps = max(1u, u32(ceil(config.dt / MAX_H)));
  let baseStep = config.dt / f32(steps);
  var accepted = 0u;
  var worstResidual = 0.0;
  var forwardImpulse = 0.0;
  for (var step = 0u; step < steps; step++) {
    let phase = command[3] - f32(steps - step - 1u) * baseStep * command[2] * TAU;
    // Integer dyadic intervals reproduce level-five recursive bisection
    // without a call stack. A failed trial rolls back all model state.
    var start = 0u;
    var span = 32u;
    while (start < 32u) {
      let previous = body;
      let dt = baseStep * f32(span) / 32.0;
      let substepPhase = phase - baseStep * f32(32u - start - span) / 32.0 * command[2] * TAU;
      let residual = integrate(substepPhase, dt, bodyLength, bounds, pitch);
      if (residual < 0.0) {
        if (span == 1u) {
          // Leave the last published state intact. The caller checks this
          // sentinel and reports the failed solve rather than clipping motion.
          poses[id.x][14] = -1.0;
          poses[id.x][15] = f32(accepted);
          return;
        }
        body = previous;
        span /= 2u;
        continue;
      }
      accepted++;
      worstResidual = max(worstResidual, residual);
      forwardImpulse += spatialForwardForce * bodyLength * dt;
      start += span;
      if (start == 32u) { break; }
      while (start % (span * 2u) == 0u && start + span * 2u <= 32u) { span *= 2u; }
    }
  }

  let center = vec2f(body[CENTER], body[CENTER + 1u]);
  var noseOffset = vec2f(0.0);
  for (var k = 0u; k < N; k++) { noseOffset += unit(body[YAW + k]) * LINK_CENTER[k] * bodyLength * SEG; }
  let travel = vec2f(body[VELOCITY], body[VELOCITY + 1u]) * bodyLength;
  let direction = headingVector();
  let heading = pose[6] + angleDelta(atan2(direction.y, direction.x), pose[6]);
  let filteredTurn = pose[8] + (body[COURSE_RATE] - pose[8]) * (1.0 - exp(-config.dt / 0.24));
  var head = center + noseOffset;
  if (spatialEnabled) {
    let centerDepth = select(pose[9], pose[21], pose[21] > 0.0);
    let previous = SpatialState(centerDepth, pose[17], pose[16], pose[18], pose[19], pose[20]);
    let drive = SpatialDrive(command[7], command[12], command[13], command[14], dot(travel, direction),
      forwardImpulse / config.dt, filteredTurn, command[1], command[4], bodyLength,
      (body[FINS + 2u] + body[FINS + 3u]) * 0.5, config.fluid.y, command[15]);
    let spatial = stepSpatialFish(previous, drive, config.dt);
    let worldOffset = spatialHeadOffset(noseOffset, heading, spatial.pitch, spatial.roll);
    head = center + worldOffset.xz;
    pose[9] = spatial.depth - worldOffset.y;
    pose[16] = spatial.pitch; pose[17] = spatial.downSpeed;
    pose[18] = spatial.pitchRate; pose[19] = spatial.roll;
    pose[20] = spatial.rollRate; pose[21] = spatial.depth;
  }
  pose[0] = head.x; pose[1] = head.y;
  pose[2] = center.x; pose[3] = center.y;
  pose[4] = travel.x; pose[5] = travel.y;
  pose[6] = heading; pose[7] = length(travel);
  pose[8] = filteredTurn;
  pose[10] = command[8]; pose[11] = command[9];
  pose[14] = worstResidual; pose[15] = f32(accepted);
  mechanics[id.x] = body;
  poses[id.x] = pose;
}
`
