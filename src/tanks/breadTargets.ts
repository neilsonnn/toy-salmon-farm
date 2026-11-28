export const MAX_BREAD_TARGETS = 32
export const BREAD_SURFACE_DEPTH = 0.018

export type BreadTarget = { fish: number; x: number; z: number; returnDepth?: undefined }
  | { fish: number; returnDepth: number }
export interface BreadFishPose { x: number; z: number; depth: number; heading: number }
export type ReadBreadFishPose = (fish: number, pose: BreadFishPose) => boolean

export function readPackedBreadFishPose(data: ArrayLike<number>, fish: number, pose: BreadFishPose) {
  const offset = fish * 4
  pose.x = data[offset]; pose.z = data[offset + 1]; pose.depth = data[offset + 2]; pose.heading = data[offset + 3]
  return Number.isFinite(pose.depth)
}
