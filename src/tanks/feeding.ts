import { Color, DynamicDrawUsage, IcosahedronGeometry, InstancedMesh, MeshBasicMaterial, MeshStandardMaterial, Object3D } from 'three'
import { MAX_BREAD_TARGETS, type BreadFishPose, type BreadTarget, type ReadBreadFishPose } from './breadTargets'
import { FEED_RESPONSE, PENS, seededRandom, type Pen } from './simulation'
import { sampleRenderedWaterHeight, type WaterWaveUniforms } from './water'

const CRUMBS_PER_FEED = 24
const MAX_FEEDINGS = 8
const LAND_TIME = 0.14
const MAX_SPLASHES = 16
const DROPS_PER_SPLASH = 6
const DROP_LIFETIME = 0.33
const BREAD_COLORS = ['#d8ad73', '#c89854', '#e0be86', '#a87645', '#bb8b5b'].map(color => new Color(color))

interface Crumb {
  directionX: number
  directionZ: number
  spread: number
  size: number
  aspect: number
  spin: number
  phase: number
  lifetime: number
  color: Color
  x: number
  z: number
  fish: number
  strikeAfter: number
  eaten: boolean
}

interface FeedingSpot {
  x: number; z: number; started: number; pen: Pen; penIndex: number; crumbs: Crumb[]; landed: boolean; recruited: boolean
}
interface Splash { x: number; z: number; started: number; strength: number; phase: number }

export function createFeeding(waves: WaterWaveUniforms, fishPens: Uint8Array, readPose: ReadBreadFishPose,
  addRipple: (x: number, z: number, time: number, strength: number) => void) {
  const geometry = new IcosahedronGeometry(1)
  const vertices = geometry.getAttribute('position')
  for (let i = 0; i < vertices.count; i++) {
    const x = vertices.getX(i), y = vertices.getY(i), z = vertices.getZ(i)
    const roughness = 1 + 0.19 * Math.sin(x * 14.2 + y * 19.4 + z * 22.6)
    vertices.setXYZ(i, x * roughness, y * roughness, z * roughness)
  }
  geometry.computeVertexNormals()
  const mesh = new InstancedMesh(geometry, new MeshStandardMaterial({ roughness: 0.85, flatShading: true }),
    MAX_FEEDINGS * CRUMBS_PER_FEED)
  mesh.name = 'TanksFeedingCrumbs'
  const spray = new InstancedMesh(geometry, new MeshBasicMaterial({ color: '#b8c6b7' }), MAX_SPLASHES * DROPS_PER_SPLASH)
  spray.name = 'TanksFeedingSpray'
  for (const object of [mesh, spray]) {
    object.count = 0
    object.visible = false
    object.frustumCulled = false
    object.instanceMatrix.setUsage(DynamicDrawUsage)
  }

  const random = seededRandom(74416), transform = new Object3D()
  const splashRandom = seededRandom(52595)
  const spots: FeedingSpot[] = []
  const splashes: Splash[] = []
  const targets: BreadTarget[] = []
  const pose: BreadFishPose = { x: 0, z: 0, depth: 0, heading: 0 }
  const reserved = new Set<number>()

  function splash(x: number, z: number, time: number, strength: number) {
    addRipple(x, z, time, strength)
    if (splashes.length >= MAX_SPLASHES) splashes.shift()
    splashes.push({ x, z, started: time, strength, phase: splashRandom() * Math.PI * 2 })
  }

  function recruit(spot: FeedingSpot, age: number) {
    const candidates: { fish: number; score: number; x: number; z: number; heading: number; approach: number }[] = []
    for (let fish = 0; fish < fishPens.length; fish++) {
      if (fishPens[fish] !== spot.penIndex || reserved.has(fish) || !readPose(fish, pose)) continue
      const x = spot.x - pose.x, z = spot.z - pose.z, distance = Math.hypot(x, z)
      if (distance > 3.25) continue
      const facing = (x * Math.cos(pose.heading) + z * Math.sin(pose.heading)) / Math.max(0.04, distance)
      // Leave deeper fish enough forward travel to rise before reaching the crumb.
      const approach = 0.20 + pose.depth * 0.73
      const score = Math.abs(distance - approach) * 1.17 + pose.depth * 1.58 + (1 - facing) * 0.85 + (fish % 7) * 0.016
      candidates.push({ fish, score, x: pose.x, z: pose.z, heading: pose.heading, approach })
    }
    candidates.sort((a, b) => a.score - b.score)
    const limit = Math.min(MAX_BREAD_TARGETS - reserved.size, spot.pen.population >= 60 ? 6 : 3, candidates.length)
    for (let i = 0; i < limit; i++) {
      const fish = candidates[i]
      let target: Crumb | undefined, best = Infinity
      for (const crumb of spot.crumbs) {
        if (crumb.fish >= 0 || crumb.eaten || crumb.lifetime - age < 3) continue
        const x = crumb.x - fish.x, z = crumb.z - fish.z, distance = Math.hypot(x, z)
        const facing = (x * Math.cos(fish.heading) + z * Math.sin(fish.heading)) / Math.max(0.04, distance)
        const score = Math.abs(distance - fish.approach) + (1 - facing) * 0.62
        if (score < best) { best = score; target = crumb }
      }
      if (target) {
        target.fish = fish.fish
        target.strikeAfter = age + i * 0.14
        reserved.add(fish.fish)
        spot.recruited = true
      }
    }
  }

  function update(time: number) {
    while (spots.length && time - spots[0].started >= FEED_RESPONSE.lifetime) spots.shift()
    while (splashes.length && time - splashes[0].started >= DROP_LIFETIME) splashes.shift()
    targets.length = 0
    reserved.clear()
    for (const spot of spots) for (const crumb of spot.crumbs) {
      if (crumb.fish >= 0 && !crumb.eaten && time - spot.started < crumb.lifetime) reserved.add(crumb.fish)
    }
    let count = 0
    for (const spot of spots) {
      const { pen, crumbs } = spot
      const age = time - spot.started
      if (!spot.landed && age >= LAND_TIME) {
        spot.landed = true
        splash(spot.x, spot.z, time, 0.75)
      }
      const dispersal = (1 - Math.exp(-age * 3.5)) * 0.72 + 0.28
      for (const crumb of crumbs) {
        const distance = crumb.spread * dispersal + age * 0.018
        crumb.x = Math.min(pen.x + pen.halfWidth - 0.22, Math.max(pen.x - pen.halfWidth + 0.22,
          spot.x + crumb.directionX * distance + age * 0.010))
        crumb.z = Math.min(pen.z + pen.halfLength - 0.22, Math.max(pen.z - pen.halfLength + 0.22,
          spot.z + crumb.directionZ * distance - age * 0.007))
      }
      if (spot.landed && !spot.recruited && age < 1.7 && reserved.size < MAX_BREAD_TARGETS) recruit(spot, age)
      for (const crumb of crumbs) {
        if (crumb.eaten || age >= crumb.lifetime) continue
        const { x, z, fish } = crumb
        const surface = sampleRenderedWaterHeight(x, z, waves)
        if (fish >= 0 && age >= crumb.strikeAfter) {
          if (readPose(fish, pose) && Math.abs(pose.depth + surface) < 0.115 && Math.hypot(pose.x - x, pose.z - z) < 0.19) {
            crumb.eaten = true
            splash(x, z, time, 0.55)
            continue
          }
          targets.push({ fish, x, z })
        }
        const bob = Math.sin(age * 3.2 + crumb.phase)
        const size = crumb.size * Math.min(1, (crumb.lifetime - age) * 3)
        const falling = spot.landed ? 0 : 0.095 * (1 - (age / LAND_TIME) ** 2)
        transform.position.set(x, surface + falling + size * (0.30 + 0.09 * bob), z)
        transform.rotation.set(bob * 0.13, crumb.phase + age * crumb.spin, Math.cos(age * 2 + crumb.phase) * 0.16)
        transform.scale.set(size * crumb.aspect, size * 0.61, size)
        transform.updateMatrix()
        mesh.setMatrixAt(count, transform.matrix)
        mesh.setColorAt(count, crumb.color)
        count++
      }
    }
    mesh.count = count
    mesh.visible = count > 0
    if (count) {
      mesh.instanceMatrix.needsUpdate = true
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
    }
    let drops = 0
    for (const burst of splashes) {
      const t = (time - burst.started) / DROP_LIFETIME
      const height = sampleRenderedWaterHeight(burst.x, burst.z, waves)
      for (let i = 0; i < DROPS_PER_SPLASH; i++) {
        const angle = burst.phase + i * 2.39996
        const distance = (0.022 + t * (0.14 + 0.018 * i)) * burst.strength
        const rise = 4 * t * (1 - t) * (0.05 + 0.013 * (i % 3))
        const size = (0.006 + 0.0012 * (i % 3)) * Math.min(1, (1 - t) * 3)
        transform.position.set(burst.x + Math.cos(angle) * distance, height + 0.01 + rise,
          burst.z + Math.sin(angle) * distance)
        transform.rotation.set(0, angle, -0.26)
        transform.scale.set(size, size * 1.34, size)
        transform.updateMatrix()
        spray.setMatrixAt(drops++, transform.matrix)
      }
    }
    spray.count = drops
    spray.visible = drops > 0
    if (drops) spray.instanceMatrix.needsUpdate = true
  }

  function start(x: number, z: number, time: number) {
    const penIndex = PENS.findIndex(pen => Math.abs(x - pen.x) < pen.halfWidth && Math.abs(z - pen.z) < pen.halfLength)
    if (penIndex < 0) return
    const pen = PENS[penIndex]
    const offset = random() * Math.PI * 2
    const crumbs = Array.from({ length: CRUMBS_PER_FEED }, (_, index): Crumb => {
      const angle = offset + index * 2.39996 + (random() - 0.5) * 0.62
      return {
        directionX: Math.cos(angle), directionZ: Math.sin(angle), spread: 0.06 + random() ** 0.75 * 0.40,
        size: 0.010 + random() ** 1.8 * 0.014, aspect: 0.85 + random() * 0.55,
        spin: (random() - 0.5) * 0.9, phase: random() * Math.PI * 2,
        lifetime: FEED_RESPONSE.lifetime - (index === 0 ? 0 : random() ** 1.5 * 3),
        color: BREAD_COLORS[Math.floor(random() * BREAD_COLORS.length)],
        x, z, fish: -1, strikeAfter: 0, eaten: false,
      }
    })
    if (spots.length >= MAX_FEEDINGS) spots.shift()
    spots.push({ x, z, started: time, pen, penIndex, crumbs, landed: false, recruited: false })
    update(time)
  }

  return { mesh, spray, targets, start, update, get active() { return spots.length > 0 } }
}
