export interface FishTraits {
  minSize: number
  maxSize: number
  minSpeed: number
  maxSpeed: number
}

export const FISH_TRAITS: Readonly<FishTraits> = {
  minSize: 0.44,
  maxSize: 0.80,
  minSpeed: 0.26,
  maxSpeed: 0.76,
}
export const FISH_TRAIT_LIMITS = {
  size: { min: 0.24, max: 1.20, step: 0.01 },
  speed: { min: 0.16, max: 1.25, step: 0.01 },
} as const
const STORAGE_KEY = 'salmon-farm.fish-traits'

export function sameFishTraits(a: Readonly<FishTraits>, b: Readonly<FishTraits>) {
  return a.minSize === b.minSize && a.maxSize === b.maxSize && a.minSpeed === b.minSpeed && a.maxSpeed === b.maxSpeed
}

export function normalizeFishTraits(changes: Partial<FishTraits>, previous = FISH_TRAITS): FishTraits {
  const bound = (value: number | undefined, fallback: number, { min, max }: { min: number; max: number }) =>
    value !== undefined && Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback
  const minSize = bound(changes.minSize, previous.minSize, FISH_TRAIT_LIMITS.size)
  const maxSize = bound(changes.maxSize, previous.maxSize, FISH_TRAIT_LIMITS.size)
  const minSpeed = bound(changes.minSpeed, previous.minSpeed, FISH_TRAIT_LIMITS.speed)
  const maxSpeed = bound(changes.maxSpeed, previous.maxSpeed, FISH_TRAIT_LIMITS.speed)
  return {
    minSize: changes.minSize === undefined ? minSize : Math.min(minSize, maxSize),
    maxSize: changes.minSize === undefined ? Math.max(minSize, maxSize) : maxSize,
    minSpeed: changes.minSpeed === undefined ? minSpeed : Math.min(minSpeed, maxSpeed),
    maxSpeed: changes.minSpeed === undefined ? Math.max(minSpeed, maxSpeed) : maxSpeed,
  }
}

export function readFishTraits(): Readonly<FishTraits> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    const saved = raw === null ? null : JSON.parse(raw)
    if (saved && typeof saved === 'object') return normalizeFishTraits(saved)
  } catch {
    // A blocked or malformed preference should never prevent startup.
  }
  return FISH_TRAITS
}

export function saveFishTraits(traits: Readonly<FishTraits>) {
  try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(traits)) } catch {
    // The current session can still use the selected ranges.
  }
}
