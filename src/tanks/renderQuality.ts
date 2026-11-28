export const FISH_MESH_DETAILS = ['full', 'medium', 'low'] as const
export type FishMeshDetail = typeof FISH_MESH_DETAILS[number]

export interface RenderQuality {
  fishDetail: FishMeshDetail
  renderScale: number
  reflectionScale: number
}

export const RENDER_SCALE_MIN = 0.5
export const REFLECTION_SCALE_MIN = 0.25
export const DEFAULT_RENDER_QUALITY: Readonly<RenderQuality> = {
  fishDetail: 'full',
  renderScale: 1,
  reflectionScale: 1,
}

export function isFishMeshDetail(value: unknown): value is FishMeshDetail {
  return FISH_MESH_DETAILS.some(detail => detail === value)
}

export function normalizeRenderQuality(
  values: Partial<RenderQuality>,
  fallback: Readonly<RenderQuality> = DEFAULT_RENDER_QUALITY,
): RenderQuality {
  return {
    fishDetail: isFishMeshDetail(values.fishDetail) ? values.fishDetail : fallback.fishDetail,
    renderScale: scale(values.renderScale, RENDER_SCALE_MIN, fallback.renderScale),
    reflectionScale: scale(values.reflectionScale, REFLECTION_SCALE_MIN, fallback.reflectionScale),
  }
}

function scale(value: number | undefined, minimum: number, fallback: number) {
  return value !== undefined && Number.isFinite(value) ? Math.max(minimum, Math.min(1, value)) : fallback
}

export function readRenderQuality(params: URLSearchParams): RenderQuality {
  const fishDetail = params.get('fishDetail')
  const renderScale = params.get('renderScale')
  const reflectionScale = params.get('reflectionScale')
  return normalizeRenderQuality({
    fishDetail: isFishMeshDetail(fishDetail) ? fishDetail : undefined,
    renderScale: renderScale?.trim() ? Number(renderScale) : undefined,
    reflectionScale: reflectionScale?.trim() ? Number(reflectionScale) : undefined,
  })
}
