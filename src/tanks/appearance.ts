import { MURKINESS } from './optics'

export const TONE_MAPPING_MODES = ['ACES', 'AgX', 'Neutral', 'Linear'] as const
type ToneMappingMode = typeof TONE_MAPPING_MODES[number]

export const TONE_DEFAULTS = { toneMapping: 'ACES' as ToneMappingMode, sunPower: 1.15, exposure: 1.27, contrast: 1.12, blackCrush: 0, saturation: 1 }
export const WATER_DEFAULTS = {
  solidSky: true, solidSkyColor: '#d6e6ff', solidSkyExposure: 1.75,
  skyReflection: 1.9, skyBrightness: 1, reflections: 1.05, waveHeight: 0.8, waveSpeed: 0.8,
  fineRippleStrength: 0.15, fineRippleSize: 1.45, murk: Number(MURKINESS.default), waterTint: '#111d17',
}
export const DEFAULT_APPEARANCE = { ...TONE_DEFAULTS, ...WATER_DEFAULTS }
export type SceneAppearance = typeof DEFAULT_APPEARANCE

export const TONE_SLIDERS = [
  { key: 'sunPower', label: 'Sun power', min: 0, max: 4, step: 0.05, unit: '' },
  { key: 'exposure', label: 'Exposure', min: 0.25, max: 3, step: 0.01, unit: '×' },
  { key: 'contrast', label: 'Contrast', min: 0.5, max: 2, step: 0.01, unit: '%' },
  { key: 'blackCrush', label: 'Black crush', min: 0, max: 1, step: 0.01, unit: '%' },
  { key: 'saturation', label: 'Saturation', min: 0, max: 2, step: 0.01, unit: '%' },
] as const

export const WATER_SLIDERS = [
  { key: 'solidSkyExposure', label: 'Solid sky exposure', min: 0, max: 8, step: 0.05, unit: '×' },
  { key: 'skyReflection', label: 'Sky reflection', min: 0, max: 8, step: 0.05, unit: '×' },
  { key: 'skyBrightness', label: 'Sky backdrop', min: 0, max: 5, step: 0.05, unit: '×' },
  { key: 'reflections', label: 'Overall reflection strength', min: 0, max: 3, step: 0.05, unit: '×' },
  { key: 'waveHeight', label: 'Wave height', min: 0, max: 3, step: 0.05, unit: '×' },
  { key: 'waveSpeed', label: 'Wave speed', min: 0, max: 2.5, step: 0.05, unit: '×' },
  { key: 'fineRippleStrength', label: 'Fine ripple strength', min: 0, max: 3, step: 0.05, unit: '×' },
  { key: 'fineRippleSize', label: 'Fine ripple size', min: 0.4, max: 1.8, step: 0.05, unit: '×' },
  { key: 'murk', label: 'Murkiness', min: MURKINESS.min, max: MURKINESS.max, step: 0.01, unit: '' },
] as const

const STORAGE_KEY = 'salmon-farm.appearance'

export function isToneMappingMode(value: unknown): value is ToneMappingMode {
  return TONE_MAPPING_MODES.some(mode => mode === value)
}

export function normalizeAppearance(settings: Partial<SceneAppearance>, previous = DEFAULT_APPEARANCE): SceneAppearance {
  const next = { ...previous }
  for (const { key, min, max } of [...TONE_SLIDERS, ...WATER_SLIDERS]) {
    const value = settings[key]
    if (value !== undefined && Number.isFinite(value)) next[key] = Math.min(max, Math.max(min, value))
  }
  if (isToneMappingMode(settings.toneMapping)) next.toneMapping = settings.toneMapping
  if (typeof settings.solidSky === 'boolean') next.solidSky = settings.solidSky
  if (typeof settings.solidSkyColor === 'string' && /^#[0-9a-f]{6}$/i.test(settings.solidSkyColor)) next.solidSkyColor = settings.solidSkyColor
  if (typeof settings.waterTint === 'string' && /^#[0-9a-f]{6}$/i.test(settings.waterTint)) next.waterTint = settings.waterTint
  return next
}

export function isDefaultAppearance(appearance: Readonly<SceneAppearance>) {
  return (Object.keys(DEFAULT_APPEARANCE) as Array<keyof SceneAppearance>)
    .every(key => appearance[key] === DEFAULT_APPEARANCE[key])
}

export function readAppearance(): Readonly<SceneAppearance> {
  try {
    const saved = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? 'null')
    if (saved && typeof saved === 'object') return normalizeAppearance(saved)
  } catch {
    // A blocked or malformed preference should never prevent startup.
  }
  return DEFAULT_APPEARANCE
}

export function saveAppearance(appearance: Readonly<SceneAppearance>) {
  try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(appearance)) } catch {
    // The selected settings still apply for the current session.
  }
}
