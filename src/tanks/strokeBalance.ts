export interface StrokeBalance {
  amplitude: number
  resistance: number
  headSway: number
  bodyFlex: number
  tailDrive: number
}

export const PREVIOUS_STROKE_BALANCE: Readonly<StrokeBalance> = { amplitude: 1, resistance: 1, headSway: 1, bodyFlex: 1, tailDrive: 1 }
export const STROKE_BALANCE: Readonly<StrokeBalance> = { ...PREVIOUS_STROKE_BALANCE, headSway: 0.65, bodyFlex: 0.78, tailDrive: 1.14 }
export const STROKE_BALANCE_LIMITS = { min: 0.25, max: 1.65, step: 0.01 } as const
export const STROKE_AMPLITUDE_LIMITS = { min: 0.65, max: 1.35, step: 0.01 } as const
export const SWIM_RESISTANCE_LIMITS = { min: 0.60, max: 1.65, step: 0.01 } as const
export const STROKE_REGIONS = { headStart: 0.14, headEnd: 0.46, tailStart: 0.49, tailEnd: 0.82 } as const
/** Phase lag from the nose to the tip for the single traveling stroke, in radians. */
export const STROKE_PHASE_LAG = 5.3
const STORAGE_KEY = 'salmon-farm.stroke-balance'

function strokeWeight(low: number, high: number, position: number) {
  const t = Math.max(0, Math.min(1, (position - low) / (high - low)))
  return t * t * (3 - 2 * t)
}

export const strokeHeadWeight = (position: number) => 1 - strokeWeight(STROKE_REGIONS.headStart, STROKE_REGIONS.headEnd, position)
export const strokeTailWeight = (position: number) => strokeWeight(STROKE_REGIONS.tailStart, STROKE_REGIONS.tailEnd, position)

export function normalizeStrokeBalance(changes: Partial<StrokeBalance>, previous = STROKE_BALANCE): StrokeBalance {
  const setting = (next: number | undefined, fallback: number, { min, max }: { min: number; max: number } = STROKE_BALANCE_LIMITS) =>
    next !== undefined && Number.isFinite(next) ? Math.max(min, Math.min(max, next)) : fallback
  return {
    amplitude: setting(changes.amplitude, previous.amplitude, STROKE_AMPLITUDE_LIMITS),
    resistance: setting(changes.resistance, previous.resistance, SWIM_RESISTANCE_LIMITS),
    headSway: setting(changes.headSway, previous.headSway),
    bodyFlex: setting(changes.bodyFlex, previous.bodyFlex),
    tailDrive: setting(changes.tailDrive, previous.tailDrive),
  }
}

export function readStrokeBalance(): Readonly<StrokeBalance> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    const saved = raw === null ? null : JSON.parse(raw)
    if (saved && typeof saved === 'object') return normalizeStrokeBalance(saved)
  } catch {
    // A blocked or malformed preference should never prevent startup.
  }
  return STROKE_BALANCE
}

export function saveStrokeBalance(profile: Readonly<StrokeBalance>) {
  try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(profile)) } catch {
    // The current session can still use the selected balance.
  }
}
