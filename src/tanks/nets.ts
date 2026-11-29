import {
  BufferGeometry, CylinderGeometry, DoubleSide, DynamicDrawUsage, Float32BufferAttribute, Group,
  InstancedMesh, Mesh, MeshStandardMaterial, Object3D, PlaneGeometry, ShaderMaterial, Vector3,
} from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { DECK_SURFACE_HEIGHT, DECK_TOP_LAYER, type FloatingDock } from './docks'
import { PENS, seededRandom, TANK_LAYOUT } from './simulation'

const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const
const TIE_POSITIONS = [0.32, 0.70] as const
const WALL_CLEARANCE = 0.044
const SWIM_CLEARANCE = 0.026
const BOTTOM_CLEARANCE = 0.18
const SPAN_STEPS = 7
const DEPTH_STEPS = 10
const TOP_ROWS = 3
const TOP_DROP = 0.30
const VERTICES_PER_SPAN = (SPAN_STEPS + 1) * (DEPTH_STEPS + 1)

function wallDrop(row: number, height: number) {
  if (row <= TOP_ROWS) return TOP_DROP * row / TOP_ROWS
  return TOP_DROP + (height - TOP_DROP) * (row - TOP_ROWS) / (DEPTH_STEPS - TOP_ROWS)
}

interface SideBolt {
  dock: FloatingDock
  localHead: Vector3
  head: Vector3
  boltDirection: Vector3
}

interface Anchor extends SideBolt {
  rest: Vector3
  foot: Vector3
}

interface CrossingEnd {
  bolt: SideBolt
  deck: FloatingDock
  guide: Vector3
}

function createBoltGeometry() {
  const parts = [
    new CylinderGeometry(0.006, 0.007, 0.034, 6).translate(0, -0.014, 0),
    new CylinderGeometry(0.014, 0.015, 0.010, 6).translate(0, 0.004, 0),
  ]
  const geometry = mergeGeometries(parts, false)
  parts.forEach(part => part.dispose())
  if (!geometry) throw new Error('Unable to assemble the net bolts.')
  return geometry
}

const NET_VERTEX = /* glsl */ `
  varying vec2 vNetUv;
  #include <clipping_planes_pars_vertex>
  void main() {
    vNetUv = uv;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    #include <clipping_planes_vertex>
  }
`

const NET_FRAGMENT = /* glsl */ `
  varying vec2 vNetUv;
  #include <clipping_planes_pars_fragment>
  void main() {
    #include <clipping_planes_fragment>
    vec2 weave = vec2(vNetUv.x + vNetUv.y, vNetUv.y - vNetUv.x) * (0.70710678 / 0.056);
    vec2 distanceToThread = abs(fract(weave - 0.5) - 0.5);
    vec2 pixelWidth = max(fwidth(weave), vec2(0.002));
    vec2 thread = 1.0 - smoothstep(vec2(0.026), vec2(0.026) + pixelWidth * 0.43, distanceToThread);
    // Only actual strands write depth, so the water attenuates each strand at its own depth.
    float resolution = 1.0 - smoothstep(0.35, 0.88, max(pixelWidth.x, pixelWidth.y));
    if (max(thread.x, thread.y) * resolution < 0.53) discard;
    vec3 fiber = mix(vec3(0.008, 0.014, 0.009), vec3(0.024, 0.037, 0.021), thread.x * thread.y);
    gl_FragColor = vec4(fiber, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`

export function createPenNets(docks: readonly FloatingDock[], maxDepth: number) {
  const submerged = new Group(), ties = new Group()
  const { pitchX, pitchZ, dockWidth } = TANK_LAYOUT
  const anchors: Anchor[] = []
  const spans: { start: Anchor; end: Anchor; length: number; sag: number; outwardX: number; outwardZ: number; offset: number }[] = []
  const junctions = new Map<string, [number, number]>()
  const findDock = (atX: number, atZ: number) => docks.find(({ x, z }) => Math.abs(x - atX) < 0.001 && Math.abs(z - atZ) < 0.001)
  const random = seededRandom(10307)
  const slackRandom = seededRandom(52231)
  const netMaterial = new ShaderMaterial({ name: 'TanksNet', vertexShader: NET_VERTEX, fragmentShader: NET_FRAGMENT, side: DoubleSide, clipping: true })
  const floors: { mesh: Mesh; slack: number }[] = []

  for (const pen of PENS) {
    const netSlack = pen === PENS[0] ? 0.95 : 0.35 + slackRandom() * 1.52
    const halfWidth = pen.halfWidth + WALL_CLEARANCE, halfLength = pen.halfLength + WALL_CLEARANCE
    const bagWidth = pen.halfWidth + SWIM_CLEARANCE, bagLength = pen.halfLength + SWIM_CLEARANCE
    const dockHalfWidth = pen.columns * pitchX / 2, dockHalfLength = pen.rows * pitchZ / 2
    for (const [sx, sz] of CORNERS) {
      const x = pen.x + sx * dockHalfWidth, z = pen.z + sz * dockHalfLength
      junctions.set(`${x.toFixed(3)},${z.toFixed(3)}`, [x, z])
    }
    const forcedCorner = Math.floor(random() * CORNERS.length)
    const cuts = CORNERS.map((_, index) => index === forcedCorner || random() < 0.48
      ? { before: 0.22 + random() * 0.19, after: 0.18 + random() * 0.17 }
      : { before: 0, after: 0 })
    const perimeter = CORNERS.flatMap(([x0, z0], side) => {
      const [x1, z1] = CORNERS[(side + 1) % CORNERS.length]
      const edgeLength = 2 * (x0 === x1 ? halfLength : halfWidth)
      const edgeTiles = x0 === x1 ? pen.rows : pen.columns
      const start = cuts[side].after / edgeLength
      const end = 1 - cuts[(side + 1) % CORNERS.length].before / edgeLength
      const stations = [{ along: start, foot: 0 }]
      for (let tile = 0; tile < edgeTiles; tile++) for (const nominal of TIE_POSITIONS) {
        const along = (tile + nominal + (random() - 0.5) * 0.13) / edgeTiles
        stations.push({ along, foot: along })
      }
      if (end < 1) stations.push({ along: end, foot: 1 })
      return stations.map(({ along, foot }) => {
        // The lengthwise boards run through the intersections and hold the corner ties.
        const lengthwise = along === 0 || x0 === x1
        const x = pen.x + halfWidth * (x0 + (x1 - x0) * along)
        const z = pen.z + halfLength * (z0 + (z1 - z0) * along)
        const dockX = lengthwise ? pen.x + x0 * dockHalfWidth : Math.round(x / pitchX) * pitchX
        const dockZ = lengthwise ? Math.round(z / pitchZ) * pitchZ : pen.z + z0 * dockHalfLength
        const dock = findDock(dockX, dockZ)
        if (!dock) throw new Error('Missing floating dock at a net tie point.')
        const rest = new Vector3(x, DECK_SURFACE_HEIGHT - 0.024 + (random() - 0.5) * 0.009, z)
        const anchor = {
          dock, rest,
          foot: new Vector3(pen.x + bagWidth * (x0 + (x1 - x0) * foot), 0, pen.z + bagLength * (z0 + (z1 - z0) * foot)),
          localHead: dock.group.worldToLocal(rest.clone()), head: new Vector3(),
          boltDirection: new Vector3(lengthwise ? -x0 : 0, 0, lengthwise ? 0 : -z0),
        }
        anchors.push(anchor)
        return anchor
      })
    })
    let offset = 0
    for (const [index, start] of perimeter.entries()) {
      const end = perimeter[(index + 1) % perimeter.length]
      const dx = end.rest.x - start.rest.x, dz = end.rest.z - start.rest.z
      const length = Math.hypot(dx, dz)
      const sag = Math.min(0.32, netSlack * Math.min(0.205, (0.031 + 0.009 * Math.sin(spans.length * 2.17)) * length * length))
      spans.push({ start, end, length, sag, outwardX: dz / length, outwardZ: -dx / length, offset })
      offset += length
    }

    const geometry = new PlaneGeometry(2 * bagWidth, 2 * bagLength, 24 * pen.columns, 24 * pen.rows).rotateX(-Math.PI / 2)
    const positions = geometry.getAttribute('position'), uv = geometry.getAttribute('uv')
    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i), z = positions.getZ(i)
      const acrossX = Math.abs(x) / bagWidth, acrossZ = Math.abs(z) / bagLength
      const bowl = acrossX >= 1 || acrossZ >= 1 ? 0 : Math.sqrt((1 - acrossX ** 2) * (1 - acrossZ ** 2))
      positions.setY(i, -bowl)
      uv.setXY(i, x, z)
    }
    const floor = new Mesh(geometry, netMaterial)
    floor.name = 'TanksNetFloor'
    floor.position.set(pen.x, 0, pen.z)
    floors.push({ mesh: floor, slack: netSlack })
    submerged.add(floor)
  }

  const wallPositions = new Float32BufferAttribute(new Float32Array(spans.length * VERTICES_PER_SPAN * 3), 3)
  wallPositions.setUsage(DynamicDrawUsage)
  const wallUv = new Float32BufferAttribute(new Float32Array(wallPositions.count * 2), 2)
  const indices: number[] = []
  for (const [index, span] of spans.entries()) {
    const first = index * VERTICES_PER_SPAN
    for (let column = 0; column <= SPAN_STEPS; column++) for (let row = 0; row <= DEPTH_STEPS; row++) {
      const vertex = first + column * (DEPTH_STEPS + 1) + row
      wallUv.setX(vertex, span.offset + span.length * column / SPAN_STEPS)
      if (column < SPAN_STEPS && row < DEPTH_STEPS) {
        const right = vertex + DEPTH_STEPS + 1
        indices.push(vertex, vertex + 1, right, right, vertex + 1, right + 1)
      }
    }
  }
  const geometry = new BufferGeometry().setAttribute('position', wallPositions).setAttribute('uv', wallUv)
  geometry.setIndex(indices)
  const walls = new Mesh(geometry, netMaterial)
  walls.name = 'TanksNetWalls'
  walls.frustumCulled = false
  walls.layers.set(DECK_TOP_LAYER)
  ties.add(walls)

  const edgeBolts: SideBolt[] = []
  const crossedTies: { from: CrossingEnd; to: CrossingEnd; x: number; z: number; decks: FloatingDock[]; rise: number }[] = []
  function cornerTie(x: number, z: number, side: number, end: number) {
    let closest: Anchor | undefined, best = 0.78
    for (const anchor of anchors) {
      const dx = (anchor.rest.x - x) * side, dz = (anchor.rest.z - z) * end
      if (dx <= 0 || dz <= 0) continue
      const distance = Math.hypot(dx - 0.40, dz - 0.40)
      if (distance < best) { closest = anchor; best = distance }
    }
    return closest
  }
  for (const [x, z] of junctions.values()) {
    const decks = [-1, 1].flatMap(end => {
      const dock = findDock(x, z + end * pitchZ / 2)
      return dock ? [dock] : []
    })
    const ends = CORNERS.map(([side, end]): CrossingEnd => {
      const branch = findDock(x + side * pitchX / 2, z)
      const main = findDock(x, z + end * pitchZ / 2)
      const deck = branch ?? main ?? decks[0]
      if (!deck) throw new Error('Missing floating dock at a net junction.')

      const guide = deck.group.worldToLocal(new Vector3(
        x + side * (branch ? dockWidth / 2 + 0.09 : 0.22), DECK_SURFACE_HEIGHT + 0.013,
        z + end * (branch ? 0.24 : main ? 0.36 : 0.22),
      ))
      const anchor = cornerTie(x, z, side, end)
      if (anchor) return { bolt: anchor, deck, guide }

      // The unoccupied sides of perimeter joints tie off on the outside face of the deck.
      const halfEdge = dockWidth / 2
      const rest = new Vector3(x + side * (branch ? halfEdge + 0.20 : halfEdge), DECK_SURFACE_HEIGHT - 0.024,
        z + end * (main && !branch ? 0.42 : halfEdge))
      const bolt = {
        dock: deck, localHead: deck.group.worldToLocal(rest), head: new Vector3(),
        boltDirection: new Vector3(main && !branch ? side : 0, 0, main && !branch ? 0 : end),
      }
      edgeBolts.push(bolt)
      return { bolt, deck, guide }
    })
    crossedTies.push(
      { from: ends[0], to: ends[2], x, z, decks, rise: 0.013 },
      { from: ends[1], to: ends[3], x, z, decks, rise: 0.033 },
    )
  }

  const ropeMaterial = new MeshStandardMaterial({ color: '#313a2e', roughness: 1 })
  const deckRope = new InstancedMesh(new CylinderGeometry(0.012, 0.012, 1, 7), ropeMaterial, spans.length * SPAN_STEPS)
  const lashings = new InstancedMesh(new CylinderGeometry(0.010, 0.010, 1, 6), ropeMaterial, crossedTies.length * 4)
  const sideBolts = [...anchors, ...edgeBolts]
  const bolts = new InstancedMesh(createBoltGeometry(),
    new MeshStandardMaterial({ color: '#37332b', roughness: 0.93, metalness: 0.38 }), sideBolts.length)
  deckRope.name = 'TanksNetDeckRope'
  lashings.name = 'TanksNetCrossTies'
  bolts.name = 'TanksNetSideBolts'
  for (const mesh of [deckRope, lashings, bolts]) {
    mesh.frustumCulled = false
    mesh.instanceMatrix.setUsage(DynamicDrawUsage)
    mesh.layers.set(DECK_TOP_LAYER)
  }
  ties.add(deckRope, lashings, bolts)

  const fitting = new Object3D(), direction = new Vector3(), up = new Vector3(0, 1, 0)
  const top = new Vector3(), previous = new Vector3()
  const crossStart = new Vector3(), crossEnd = new Vector3(), crossMiddle = new Vector3(), deckPoint = new Vector3()
  let depth = 0, time = 0

  function setRope(mesh: InstancedMesh, index: number, start: Vector3, end: Vector3) {
    direction.subVectors(end, start)
    const length = direction.length()
    fitting.position.lerpVectors(start, end, 0.5)
    fitting.quaternion.setFromUnitVectors(up, direction.divideScalar(length))
    fitting.scale.set(1, length + 0.003, 1)
    fitting.updateMatrix()
    mesh.setMatrixAt(index, fitting.matrix)
  }

  function update(now: number) {
    time = now
    for (const [index, anchor] of sideBolts.entries()) {
      anchor.dock.group.localToWorld(anchor.head.copy(anchor.localHead))
      fitting.position.copy(anchor.head)
      fitting.quaternion.setFromUnitVectors(up, anchor.boltDirection)
      fitting.scale.setScalar(1)
      fitting.updateMatrix()
      bolts.setMatrixAt(index, fitting.matrix)
    }
    for (const [index, tie] of crossedTies.entries()) {
      tie.from.deck.group.localToWorld(crossStart.copy(tie.from.guide))
      tie.to.deck.group.localToWorld(crossEnd.copy(tie.to.guide))
      let height = -Infinity
      for (const dock of tie.decks) {
        dock.group.localToWorld(deckPoint.set(tie.x - dock.x, DECK_SURFACE_HEIGHT, tie.z - dock.z))
        height = Math.max(height, deckPoint.y)
      }
      crossMiddle.set(tie.x, height + tie.rise, tie.z)
      setRope(lashings, index * 4, tie.from.bolt.head, crossStart)
      setRope(lashings, index * 4 + 1, crossStart, crossMiddle)
      setRope(lashings, index * 4 + 2, crossMiddle, crossEnd)
      setRope(lashings, index * 4 + 3, crossEnd, tie.to.bolt.head)
    }
    for (const [index, { start, end, length, sag, outwardX, outwardZ }] of spans.entries()) {
      const current = (0.020 + 0.009 * Math.sin(time * 0.64 + index * 0.67)) * Math.min(1, start.foot.distanceTo(end.foot) / length)
      for (let column = 0; column <= SPAN_STEPS; column++) {
        const across = column / SPAN_STEPS, slack = 4 * across * (1 - across)
        top.lerpVectors(start.head, end.head, across)
        top.y -= slack * sag
        // Loose spans pull in toward the pen as they hang alongside the floats.
        const inset = 0.035 * slack * Math.min(1, Math.max(0, (0.21 - top.y) / 0.13))
        top.x -= outwardX * inset
        top.z -= outwardZ * inset
        if (column > 0) setRope(deckRope, index * SPAN_STEPS + column - 1, previous, top)
        previous.copy(top)
        const bottomX = start.foot.x + (end.foot.x - start.foot.x) * across
        const bottomZ = start.foot.z + (end.foot.z - start.foot.z) * across
        const height = depth + top.y
        for (let row = 0; row <= DEPTH_STEPS; row++) {
          const drop = wallDrop(row, height), y = top.y - drop
          const edge = 1 - (1 - Math.min(1, drop / 0.22)) ** 3
          const belowFloats = Math.max(0, Math.min(1, (-y - 0.33) / (depth - 0.33)))
          const bow = 4 * belowFloats * (1 - belowFloats) * slack * current
          wallPositions.setXYZ(index * VERTICES_PER_SPAN + column * (DEPTH_STEPS + 1) + row,
            top.x + (bottomX - top.x) * edge + outwardX * bow, y,
            top.z + (bottomZ - top.z) * edge + outwardZ * bow)
        }
      }
    }
    wallPositions.needsUpdate = true
    deckRope.instanceMatrix.needsUpdate = lashings.instanceMatrix.needsUpdate = bolts.instanceMatrix.needsUpdate = true
  }

  function setMaxDepth(value: number) {
    depth = value + BOTTOM_CLEARANCE
    // The wall hangs inside the floats and the bowl rounds in below the fish.
    for (const { mesh, slack } of floors) {
      mesh.position.y = -depth
      mesh.scale.y = 0.57 + value * 0.18 + 0.138 * slack
    }
    for (let i = 0; i < wallUv.count; i++) wallUv.setY(i, wallDrop(i % (DEPTH_STEPS + 1), depth + DECK_SURFACE_HEIGHT))
    wallUv.needsUpdate = true
    update(time)
  }

  setMaxDepth(maxDepth)
  return { submerged, ties, update, setMaxDepth }
}
