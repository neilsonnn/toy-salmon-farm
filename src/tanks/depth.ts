export const FISH_DEPTH = { surfaceClearance: 0.18, min: 0.5, default: 1.6, max: 2.7 } as const
export const SWIM_DEPTH_REFERENCE = 1.5
export const FISH_PITCH = { max: 0.42, minSpeed: 0.12, response: 7.0, surfaceMargin: 0.10 } as const
const STORAGE_KEY = 'salmon-farm.max-depth'

export function clampMaxDepth(value: number = FISH_DEPTH.default) {
  return Number.isFinite(value) ? Math.max(FISH_DEPTH.min, Math.min(FISH_DEPTH.max, value)) : FISH_DEPTH.default
}

export function readMaxDepth() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved?.trim()) return clampMaxDepth(Number(saved))
  } catch {
    // Storage can be unavailable in an embedded preview.
  }
  return FISH_DEPTH.default
}

export function saveMaxDepth(value: number) {
  try { window.localStorage.setItem(STORAGE_KEY, String(value)) } catch {
    // The live scene can still use the setting.
  }
}
