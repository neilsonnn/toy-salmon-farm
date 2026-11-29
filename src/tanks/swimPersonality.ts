import { FISH_DEPTH, SWIM_DEPTH_REFERENCE } from './depth'

export interface SwimPersonality {
  bursts: number
  restlessness: number
  turns: number
  crossings: number
}

export const SWIM_PERSONALITY: Readonly<SwimPersonality> = {
  bursts: 0.65,
  restlessness: 0.65,
  turns: 0,
  crossings: 0.30,
}
const SWIM_PERSONALITY_KEY = 'salmon-farm.swimming-behavior'
const SWIM_PERSONALITY_PARAMS = ['bursts', 'restlessness', 'turns', 'crossings'] as const

export function normalizeSwimPersonality(values: Partial<SwimPersonality>, fallback = SWIM_PERSONALITY): SwimPersonality {
  const setting = (requested: number | undefined, previous: number) =>
    requested !== undefined && Number.isFinite(requested) ? Math.max(0, Math.min(1, requested)) : previous
  return {
    bursts: setting(values.bursts, fallback.bursts),
    restlessness: setting(values.restlessness, fallback.restlessness),
    turns: setting(values.turns, fallback.turns),
    crossings: setting(values.crossings, fallback.crossings),
  }
}

export function readSwimPersonality(params: URLSearchParams): SwimPersonality {
  let saved = SWIM_PERSONALITY
  try {
    const value = window.localStorage.getItem(SWIM_PERSONALITY_KEY)
    const parsed = value === null ? null : JSON.parse(value)
    if (parsed && typeof parsed === 'object') saved = normalizeSwimPersonality(parsed)
  } catch {
    // Blocked storage and invalid saved values both fall back to defaults.
  }
  const read = (key: keyof SwimPersonality) => {
    const value = params.get(key)
    return value?.trim() ? Number(value) : undefined
  }
  return normalizeSwimPersonality({
    bursts: read('bursts'), restlessness: read('restlessness'), turns: read('turns'), crossings: read('crossings'),
  }, saved)
}

export function saveSwimPersonality(settings?: Readonly<SwimPersonality>) {
  let useAddressBar = false
  try {
    if (settings) window.localStorage.setItem(SWIM_PERSONALITY_KEY, JSON.stringify(settings))
    else window.localStorage.removeItem(SWIM_PERSONALITY_KEY)
  } catch {
    useAddressBar = true
  }

  // Tuning a preset uses the saved values on refresh. When storage is blocked,
  // keep the new settings in the address bar instead.
  const url = new URL(window.location.href)
  for (const key of SWIM_PERSONALITY_PARAMS) {
    if (settings && useAddressBar) url.searchParams.set(key, String(settings[key]))
    else if (url.searchParams.has(key)) url.searchParams.delete(key)
  }
  if (url.href !== window.location.href) window.history.replaceState(window.history.state, '', url)
}

const fract = (value: number) => value - Math.floor(value)
function smoothStep(low: number, high: number, value: number) {
  const t = Math.max(0, Math.min(1, (value - low) / (high - low)))
  return t * t * (3 - 2 * t)
}

// Trait-derived clocks keep the episodes asynchronous and deterministic. Live
// sliders scale their effect without resetting a fish's phase or the school.
export function sampleSwimPersonality(trait: number, time: number, settings: Readonly<SwimPersonality>) {
  const burstClock = fract(time / (4.1 + 8.2 * fract(trait * 13.83 + 0.47)) + fract(trait * 39.02 + 0.19))
  const burst = smoothStep(0.07, 0.16, burstClock) * (1 - smoothStep(0.24, 0.41, burstClock))
  const speedMultiplier = 1 + settings.bursts * burst * (0.20 + 0.60 * fract(trait * 27.61 + 0.73))
  const turnClock = time / (17.5 + 17 * fract(trait * 11.11 + 0.07)) + fract(trait * 18.17 + 0.31)
  const turnChance = fract(trait * 29.11 + Math.floor(turnClock) * 0.618034 + 0.38)
  const turnPhase = fract(turnClock)
  const direction = turnChance < settings.turns * 0.58 && turnPhase > 0.22 && turnPhase < 0.71 ? -1 : 1
  return { speedMultiplier, direction }
}

function sampleCrossingEvent(individuality: number, time: number, amount: number) {
  const clock = time / (24 + 12 * fract(individuality * 21.19 + 0.12)) + fract(individuality * 80.57 + 0.38)
  const event = Math.floor(clock)
  const phase = fract(clock)
  const chance = fract(individuality * 47.31 + event * 0.754877666 + 0.21)
  return chance < amount * 0.52 && phase > 0.08 && phase < 0.84 ? event : -1
}

// Choose a point on the far side at departure and hold it for the crossing.
// The slight angle offset keeps different fish from aiming at one center point.
function crossingTarget(localX: number, localZ: number, halfWidth: number, halfLength: number, heading: number, individuality: number) {
  const x = localX / halfWidth, z = localZ / halfLength
  const across = Math.hypot(x, z) > 0.08 ? Math.atan2(-z, -x) : heading
  const angle = across + (fract(individuality * 31.17 + 0.07) - 0.5) * 0.54
  const reach = 0.46 + 0.25 * fract(individuality * 53.77 + 0.56)
  return { x: Math.cos(angle) * reach * halfWidth, z: Math.sin(angle) * reach * halfLength }
}

// Even tokens identify crossings and odd tokens identify shorter explorations.
export function sampleSwimTrip(individuality: number, time: number, settings: Readonly<SwimPersonality>, maxDepth: number) {
  const crossing = sampleCrossingEvent(individuality, time, settings.crossings)
  if (crossing >= 0) return crossing * 2
  const clock = time / (12 + 10 * fract(individuality * 25.17)) + fract(individuality * 61.43 + 0.19)
  const event = Math.floor(clock), phase = fract(clock)
  const chance = fract(individuality * 39.73 + event * 0.618034 + 0.42)
  const depthRoom = Math.sqrt(Math.min(1, (maxDepth - FISH_DEPTH.surfaceClearance) / (SWIM_DEPTH_REFERENCE - FISH_DEPTH.surfaceClearance)))
  const restlessness = settings.restlessness * (0.55 + 0.45 * settings.restlessness) * depthRoom
  return chance < restlessness * 0.86 && phase > 0.12 && phase < 0.72 ? event * 2 + 1 : -1
}

export function swimTripTarget(localX: number, localZ: number, halfWidth: number, halfLength: number,
  course: number, individuality: number, token: number) {
  if (token % 2 === 0) return crossingTarget(localX, localZ, halfWidth, halfLength, course, individuality)
  const choice = fract(individuality * 49.17 + token * 0.381966)
  const angle = course + (choice < 0.5 ? -1 : 1) * (0.35 + 0.45 * fract(choice * 2))
  const distance = 1.15 + 0.65 * fract(individuality * 19.93 + token * 0.414214)
  const x = Math.max(-halfWidth + 0.42, Math.min(halfWidth - 0.42, localX + Math.cos(angle) * distance))
  const z = Math.max(-halfLength + 0.42, Math.min(halfLength - 0.42, localZ + Math.sin(angle) * distance))
  if (Math.hypot(x - localX, z - localZ) < 0.66) return { x: localX * 0.48, z: localZ * 0.48 }
  return { x, z }
}

export function swimTripDepth(lane: number, individuality: number, token: number) {
  const change = 0.20 + 0.24 * fract(individuality * 37.79 + token * 0.754878)
  const direction = fract(individuality * 57.29 + token * 0.414214) < 0.5 ? -1 : 1
  const candidate = lane + change * direction
  const alternate = candidate < 0.08 || candidate > 0.91 ? lane - change * direction : candidate
  return Math.max(0.08, Math.min(0.91, alternate))
}

// A fish makes depth progress as it swims toward its destination. A new depth
// limit can also bring a fish back into the allowed water column.
export function advanceSwimDepth(depth: number, aim: number, speed: number, distance: number, alignment: number, maxDepth: number, dt: number) {
  const goal = Math.max(FISH_DEPTH.surfaceClearance, Math.min(maxDepth, aim))
  const slope = Math.max(-0.38, Math.min(0.38, (goal - depth) / Math.max(distance, 0.48)))
  const along = slope * speed * alignment
  const rate = depth > maxDepth ? Math.min(along, (maxDepth - depth) * 0.95) : along
  return depth + rate * dt
}

function personalityShader(wgsl: boolean) {
  const value = wgsl ? 'let' : 'float'
  const localVector = wgsl ? 'vec2f' : 'vec2'
  const select = (f: string, t: string, cond: string) => wgsl ? `select(${f}, ${t}, ${cond})` : `((${cond}) ? ${t} : ${f})`
  const scalarFunction = (name: string, ...args: string[]) => wgsl
    ? `fn ${name}(${args.map(arg => `${arg}: f32`).join(', ')}) -> f32`
    : `float ${name}(${args.map(arg => `float ${arg}`).join(', ')})`
  const signature = wgsl
    ? 'fn sampleSwimPersonality(individuality: f32, time: f32, settings: vec4f) -> vec2f'
    : 'vec2 sampleSwimPersonality(float individuality, float time, vec4 settings)'
  const turnSign = wgsl
    ? 'select(1.0, -1.0, turnChance < settings.z * 0.58 && turnPhase > 0.22 && turnPhase < 0.71)'
    : '(turnChance < settings.z * 0.58 && turnPhase > 0.22 && turnPhase < 0.71) ? -1.0 : 1.0'
  return /* wgsl */ `
    ${signature} {
      ${value} burstClock = fract(time / (4.1 + 8.2 * fract(individuality * 13.83 + 0.47)) + fract(individuality * 39.02 + 0.19));
      ${value} burst = smoothstep(0.07, 0.16, burstClock) * (1.0 - smoothstep(0.24, 0.41, burstClock));
      ${value} speedMultiplier = 1.0 + settings.x * burst * (0.20 + 0.60 * fract(individuality * 27.61 + 0.73));
      ${value} turnClock = time / (17.5 + 17.0 * fract(individuality * 11.11 + 0.07)) + fract(individuality * 18.17 + 0.31);
      ${value} turnChance = fract(individuality * 29.11 + floor(turnClock) * 0.618034 + 0.38);
      ${value} turnPhase = fract(turnClock);
      ${value} direction = ${turnSign};
      return ${localVector}(speedMultiplier, direction);
    }

    ${wgsl
      ? 'fn sampleCrossingEvent(individuality: f32, time: f32, amount: f32) -> f32'
      : 'float sampleCrossingEvent(float individuality, float time, float amount)'} {
      ${value} clock = time / (24.0 + 12.0 * fract(individuality * 21.19 + 0.12)) + fract(individuality * 80.57 + 0.38);
      ${value} event = floor(clock);
      ${value} phase = fract(clock);
      ${value} chance = fract(individuality * 47.31 + event * 0.754877666 + 0.21);
      if (chance < amount * 0.52 && phase > 0.08 && phase < 0.84) { return event; }
      return -1.0;
    }

    ${wgsl
      ? 'fn crossingTarget(local: vec2f, halfSize: vec2f, heading: f32, individuality: f32) -> vec2f'
      : 'vec2 crossingTarget(vec2 local, vec2 halfSize, float heading, float individuality)'} {
      ${wgsl ? 'let' : 'vec2'} normalized = local / halfSize;
      ${wgsl ? 'var' : 'float'} across = heading;
      if (length(normalized) > 0.08) { across = ${wgsl ? 'atan2' : 'atan'}(-normalized.y, -normalized.x); }
      ${value} angle = across + (fract(individuality * 31.17 + 0.07) - 0.5) * 0.54;
      ${value} reach = 0.46 + 0.25 * fract(individuality * 53.77 + 0.56);
      return ${wgsl ? 'vec2f' : 'vec2'}(cos(angle), sin(angle)) * reach * halfSize;
    }

    ${wgsl
      ? 'fn sampleSwimTrip(individuality: f32, time: f32, settings: vec4f, maxDepth: f32) -> f32'
      : 'float sampleSwimTrip(float individuality, float time, vec4 settings, float maxDepth)'} {
      ${value} crossing = sampleCrossingEvent(individuality, time, settings.w);
      if (crossing >= 0.0) { return crossing * 2.0; }
      ${value} clock = time / (12.0 + 10.0 * fract(individuality * 25.17)) + fract(individuality * 61.43 + 0.19);
      ${value} event = floor(clock);
      ${value} phase = fract(clock);
      ${value} chance = fract(individuality * 39.73 + event * 0.618034 + 0.42);
      ${value} depthRoom = sqrt(min(1.0, (maxDepth - ${FISH_DEPTH.surfaceClearance}) / ${SWIM_DEPTH_REFERENCE - FISH_DEPTH.surfaceClearance}));
      ${value} restlessness = settings.y * (0.55 + 0.45 * settings.y) * depthRoom;
      if (chance < restlessness * 0.86 && phase > 0.12 && phase < 0.72) { return event * 2.0 + 1.0; }
      return -1.0;
    }

    ${wgsl
      ? 'fn swimTripTarget(local: vec2f, halfSize: vec2f, course: f32, individuality: f32, token: f32) -> vec2f'
      : 'vec2 swimTripTarget(vec2 local, vec2 halfSize, float course, float individuality, float token)'} {
      if (fract(token * 0.5) == 0.0) { return crossingTarget(local, halfSize, course, individuality); }
      ${value} choice = fract(individuality * 49.17 + token * 0.381966);
      ${value} angle = course + ${select('1.0', '-1.0', 'choice < 0.5')} * (0.35 + 0.45 * fract(choice * 2.0));
      ${value} distance = 1.15 + 0.65 * fract(individuality * 19.93 + token * 0.414214);
      ${wgsl ? 'let' : localVector} goal = clamp(local + ${localVector}(cos(angle), sin(angle)) * distance,
        -halfSize + ${localVector}(0.42), halfSize - ${localVector}(0.42));
      if (length(goal - local) < 0.66) { return local * 0.48; }
      return goal;
    }

    ${scalarFunction('swimTripDepth', 'lane', 'individuality', 'token')} {
      ${value} change = 0.20 + 0.24 * fract(individuality * 37.79 + token * 0.754878);
      ${value} direction = ${select('1.0', '-1.0', 'fract(individuality * 57.29 + token * 0.414214) < 0.5')};
      ${value} candidate = lane + change * direction;
      return clamp(${select('candidate', 'lane - change * direction', 'candidate < 0.08 || candidate > 0.91')}, 0.08, 0.91);
    }

    ${scalarFunction('advanceSwimDepth', 'depth', 'aim', 'speed', 'distance', 'alignment', 'maxDepth', 'dt')} {
      ${value} goal = clamp(aim, ${FISH_DEPTH.surfaceClearance}, maxDepth);
      ${value} slope = clamp((goal - depth) / max(distance, 0.48), -0.38, 0.38);
      ${value} along = slope * speed * alignment;
      ${value} rate = ${select('along', 'min(along, (maxDepth - depth) * 0.95)', 'depth > maxDepth')};
      return depth + rate * dt;
    }
  `
}

export const WGSL_SWIM_PERSONALITY = personalityShader(true)
export const GLSL_SWIM_PERSONALITY = personalityShader(false)
