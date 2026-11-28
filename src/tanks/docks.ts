import {
  BoxGeometry, BufferGeometry, CatmullRomCurve3, Color, CylinderGeometry, Float32BufferAttribute,
  Group, InstancedBufferAttribute, InstancedMesh, LatheGeometry, LineBasicMaterial, LineSegments,
  Mesh, MeshStandardMaterial, Object3D, Shape, ShapeGeometry,
  SRGBColorSpace, TextureLoader, TubeGeometry, Vector2, Vector3,
  type Texture,
} from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { PENS, seededRandom, TANK_LAYOUT } from './simulation'
import { WATER_SURFACE_SAMPLE, type WaterWaveUniforms } from './water'

export interface FloatingDock { group: Group; phase: number; x: number; z: number }

export const DECK_TOP_LAYER = 1
export const DECK_SURFACE_HEIGHT = 0.320
const DECK_PLANK_THICKNESS = 0.052

export async function loadWoodTextures() {
  const loader = new TextureLoader()
  const textures = await Promise.allSettled([
    loader.loadAsync(`${import.meta.env.BASE_URL}tanks/wood-planks-color.webp`),
    loader.loadAsync(`${import.meta.env.BASE_URL}tanks/wood-planks-normal.webp`),
    loader.loadAsync(`${import.meta.env.BASE_URL}tanks/wood-planks-roughness.webp`),
  ])
  const [map, normalMap, roughnessMap] = textures.map(result => result.status === 'fulfilled' ? result.value : null)
  if (map) map.colorSpace = SRGBColorSpace
  for (const texture of [map, normalMap, roughnessMap]) if (texture) texture.anisotropy = 8
  return { map, normalMap, roughnessMap }
}

export function createDocks(
  textures: { map: Texture | null; normalMap: Texture | null; roughnessMap: Texture | null },
  waveUniforms: WaterWaveUniforms = { uWaveTime: { value: 0 }, uWaveHeight: { value: 1 } },
  floatPass = { value: 0 },
) {
  const root = new Group(), docks: FloatingDock[] = []
  const { pitchX, pitchZ, dockWidth } = TANK_LAYOUT
  const across = dockWidth / 0.84
  const random = seededRandom(39612)
  const rigRandom = seededRandom(79143)
  const finishRandom = seededRandom(43819)
  const floatRandom = seededRandom(8161)
  const plankGeometry = new RoundedBoxGeometry(1, 1, 1, 2, 0.035)
  // Give the upper face continuous, lengthwise grain instead of the box's side UVs.
  const uv = plankGeometry.getAttribute('uv'), position = plankGeometry.getAttribute('position'), normal = plankGeometry.getAttribute('normal')
  for (let i = 0; i < uv.count; i++) {
    if (Math.abs(normal.getY(i)) > 0.6) uv.setXY(i, position.getX(i) + 0.5, position.getZ(i) + 0.5)
    else if (Math.abs(normal.getX(i)) > 0.6) uv.setXY(i, position.getZ(i) + 0.5, position.getY(i) + 0.5)
    else uv.setXY(i, position.getX(i) + 0.5, position.getY(i) + 0.5)
  }
  const wood = new MeshStandardMaterial({
    name: 'TanksTimber',
    ...textures, color: textures.map ? '#b7b5a6' : '#8d8b77', roughness: 0.94,
    normalScale: new Vector2(0.48, 0.48), envMapIntensity: 0.65,
  })
  wood.onBeforeCompile = shader => {
    shader.vertexShader = `attribute vec2 plankOffset;\nattribute vec3 plankScale;\n${shader.vertexShader}`
      .replace('#include <uv_vertex>', `
        #include <uv_vertex>
        vTimberDesaturation = plankScale.z;
        #ifdef USE_MAP
          vMapUv = uv * plankScale.xy + plankOffset;
        #endif
        #ifdef USE_NORMALMAP
          vNormalMapUv = uv * plankScale.xy + plankOffset;
        #endif
        #ifdef USE_ROUGHNESSMAP
          vRoughnessMapUv = uv * plankScale.xy + plankOffset;
        #endif
      `)
    const timberVaryings = '#include <common>\nvarying vec3 vTimberPosition;\nvarying float vTimberDesaturation;'
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', timberVaryings)
      .replace('#include <color_fragment>', `
        #include <color_fragment>
        float luminance = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(luminance), vTimberDesaturation);
        float damp = 1.0 - smoothstep(-0.025, 0.23, vTimberPosition.y);
        diffuseColor.rgb *= mix(vec3(1.0), vec3(0.54, 0.48, 0.40), damp * 0.72);
      `)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', timberVaryings)
      .replace('#include <project_vertex>', `
        #include <project_vertex>
        vec4 timberPosition = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          timberPosition = instanceMatrix * timberPosition;
        #endif
        vTimberPosition = (modelMatrix * timberPosition).xyz;
      `)
  }
  wood.customProgramCacheKey = () => 'weathered-timber-v3'
  const floatRadius = dockWidth * 0.45
  const floatCenter = DECK_SURFACE_HEIGHT - DECK_PLANK_THICKNESS - floatRadius + 0.006
  const floatMaterial = new MeshStandardMaterial({ name: 'TanksFloats', color: '#929389', roughness: 0.96, envMapIntensity: 0.43 })
  floatMaterial.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, waveUniforms, { uFloatPass: floatPass })
    const varyings = 'varying vec3 vFloatPosition;\nvarying vec3 vFloatWorld;\nvarying float vFloatLength;\n'
    shader.vertexShader = (varyings + shader.vertexShader).replace('#include <begin_vertex>', `
      #include <begin_vertex>
      vFloatPosition = position;
      vFloatWorld = (modelMatrix * vec4(position, 1.0)).xyz;
      vFloatLength = uv.y;
    `)
    shader.fragmentShader = (varyings + shader.fragmentShader)
      .replace('#include <common>', `
        #include <common>
        uniform float uFloatPass;
        ${WATER_SURFACE_SAMPLE}
        float grimeHash(vec2 cell) {
          vec3 h = fract(cell.xyx * vec3(0.1031, 0.1030, 0.0973));
          h += dot(h, h.yxz + 33.33);
          return fract((h.x + h.y) * h.z);
        }
        float grimeNoise(vec2 p) {
          vec2 cell = floor(p), f = fract(p);
          vec2 w = f * f * (3.0 - 2.0 * f);
          return mix(mix(grimeHash(cell), grimeHash(cell + vec2(1.0, 0.0)), w.x),
            mix(grimeHash(cell + vec2(0.0, 1.0)), grimeHash(cell + 1.0), w.x), w.y);
        }
      `)
      .replace('#include <clipping_planes_fragment>', `
        #include <clipping_planes_fragment>
        float waterOffset = vFloatWorld.y - renderedWaterHeight(vFloatWorld.xz);
        if (uFloatPass * waterOffset < 0.0) discard;
      `)
      .replace('#include <color_fragment>', `
        #include <color_fragment>
        vec2 grimeUv = vec2(vFloatPosition.z + 0.55 * vFloatPosition.x, vFloatPosition.y - 0.48 * vFloatPosition.x);
        float clusters = grimeNoise(grimeUv * 19.0);
        float specks = grimeNoise(grimeUv * 102.0 + vec2(3.7, 8.2));
        float stains = mix(clusters, specks, 0.27);
        // Let individual clumps climb above the wet band, with small breaks between them.
        float growth = grimeNoise(vec2(grimeUv.x * 17.0, 4.1));
        float crest = 0.010 + 0.046 * smoothstep(0.38, 0.78, growth) + 0.010 * (specks - 0.5);
        float dry = smoothstep(crest - 0.003, crest + 0.006, waterOffset);
        float detachedMoss = smoothstep(0.68, 0.78, stains) * (1.0 - smoothstep(0.047, 0.064, waterOffset));
        dry *= 1.0 - detachedMoss;
        float tideHeight = waterOffset + 0.012 * (growth - 0.5);
        float submerged = 1.0 - smoothstep(-0.128, -0.020, tideHeight);
        float lowerCoat = 1.0 - smoothstep(-0.172, -0.075, waterOffset);
        float stainEdge = max(0.012, fwidth(stains) * 0.42);
        float topGunk = smoothstep(0.715 - stainEdge, 0.715 + stainEdge, stains);
        float streaks = grimeNoise(grimeUv * vec2(53.0, 8.0) + vec2(8.2, 0.3));
        float runoff = smoothstep(0.58, 0.87, streaks);
        vec3 moss = mix(vec3(0.025, 0.037, 0.012), vec3(0.093, 0.142, 0.043), smoothstep(0.23, 0.76, clusters));
        moss *= mix(1.0, 0.38, smoothstep(0.62, 0.88, specks));
        vec3 darkGunk = mix(vec3(0.007, 0.009, 0.003), moss * 0.31, 0.20 + 0.56 * stains);
        darkGunk *= 1.0 - 0.43 * runoff;
        vec3 blackBuildup = mix(vec3(0.002, 0.0025, 0.0014), moss * 0.11, 0.45 * smoothstep(0.52, 0.85, stains));
        float ropeWear = 1.0 - smoothstep(0.016, 0.045, abs(abs(vFloatLength - 0.5) - 0.17));
        float scuffs = grimeNoise(grimeUv * vec2(24.0, 162.0) + 2.4);
        float dent = 0.0017 * clusters + 0.00055 * specks + 0.00046 * scuffs;
        vec3 tarSpots = mix(vec3(0.012, 0.011, 0.009), vec3(0.045, 0.036, 0.024), specks);
        vec3 dryShell = mix(diffuseColor.rgb * (0.96 + 0.04 * specks), tarSpots, 0.89 * topGunk);
        vec3 shell = mix(mix(moss, darkGunk, submerged), dryShell, dry);
        diffuseColor.rgb = mix(shell, blackBuildup, lowerCoat) * (0.86 + 0.19 * scuffs) * (1.0 - 0.13 * ropeWear);
      `)
      .replace('#include <roughnessmap_fragment>', `
        #include <roughnessmap_fragment>
        roughnessFactor = mix(0.73 + 0.245 * scuffs, 0.99, max(1.0 - dry, topGunk));
      `)
      .replace('#include <normal_fragment_maps>', `
        #include <normal_fragment_maps>
        vec3 surfaceX = dFdx(-vViewPosition), surfaceY = dFdy(-vViewPosition);
        vec3 bumpX = cross(surfaceY, normal), bumpY = cross(normal, surfaceX);
        float area = dot(surfaceX, bumpX);
        normal = normalize(max(0.00000001, abs(area)) * normal
          - sign(area) * (dFdx(dent) * bumpX + dFdy(dent) * bumpY));
      `)
      .replace('#include <opaque_fragment>', `
        #include <opaque_fragment>
        // The water uses alpha in the refraction pass to identify the floats.
        if (uFloatPass < 0.0) gl_FragColor.a = 0.0;
      `)
  }
  floatMaterial.customProgramCacheKey = () => 'weathered-round-floats-v7'
  const floatRope = new MeshStandardMaterial({ name: 'TanksFloatLashings', color: '#191812', roughness: 1 })
  const metalMaterial = new MeshStandardMaterial({ color: '#494d40', metalness: 0.68, roughness: 0.8 })
  const rustMaterial = new MeshStandardMaterial({ color: '#554334', metalness: 0.35, roughness: 0.95 })
  const floatLength = 0.82
  const halfFloatLength = floatLength / 2
  const floatGeometry = new LatheGeometry([
    new Vector2(0, -halfFloatLength), new Vector2(floatRadius * 0.82, -halfFloatLength),
    new Vector2(floatRadius * 0.96, -halfFloatLength + 0.018), new Vector2(floatRadius, -halfFloatLength + 0.052),
    new Vector2(floatRadius, halfFloatLength - 0.052), new Vector2(floatRadius * 0.96, halfFloatLength - 0.018),
    new Vector2(floatRadius * 0.82, halfFloatLength), new Vector2(0, halfFloatLength),
  ], 24)
  const floatUv = floatGeometry.getAttribute('uv'), floatPosition = floatGeometry.getAttribute('position')
  for (let i = 0; i < floatUv.count; i++) floatUv.setY(i, 0.5 + floatPosition.getY(i) / floatLength)
  floatGeometry.rotateX(Math.PI / 2)
  const boltGeometry = new CylinderGeometry(0.018, 0.022, 0.011, 7)
  const dummy = new Object3D(), tint = new Color()
  const timberFinishes = {
    dark: { brightness: 0.62, desaturation: 0.09 },
    midtone: { brightness: 0.81, desaturation: 0.14 },
    muted: { brightness: 0.98, desaturation: 0.23 },
    original: { brightness: 1, desaturation: 0 },
  }

  function addSection(x: number, z: number, startZ: number, endZ: number, rotation: number) {
    const group = new Group()
    group.position.set(x, 0, z)
    group.rotation.y = rotation
    const row = Math.round((rotation === 0 ? x / pitchX : z / pitchZ) + 2.5)
    const darkRun = rotation === 0 ? row === 2 : row === 3
    const darkChance = darkRun ? 0.50 : 0.09
    const finish = finishRandom()
    const sectionFinish = finish < darkChance ? timberFinishes.dark
      : finish < darkChance + 0.19 ? timberFinishes.midtone
        : finish < darkChance + 0.36 ? timberFinishes.muted : timberFinishes.original
    const boards: { x: number; z: number; length: number; tone: number }[] = []
    const nails: { x: number; y: number; z: number }[] = []
    const scars: number[] = []
    for (let lane = 0; lane < 3; lane++) {
      let start = startZ
      while (start < endZ - 0.05) {
        const boardLength = Math.min(1.25 + random() * 1.1, endZ - start)
        const boardX = ((lane - 1) * 0.277 + (random() - 0.5) * 0.009) * across
        const boardZ = start + boardLength / 2
        boards.push({ x: boardX, z: boardZ, length: boardLength - 0.025, tone: random() })
        for (const side of [-1, 1]) for (const end of [-1, 1]) {
          nails.push({ x: boardX + side * 0.086 * across, y: DECK_SURFACE_HEIGHT, z: boardZ + end * (boardLength / 2 - 0.095) })
        }
        for (let c = 0; c < 2; c++) {
          const scarX = boardX + (random() - 0.5) * 0.2 * across, scarZ = start + random() * boardLength
          scars.push(scarX, DECK_SURFACE_HEIGHT, scarZ, scarX + (random() - 0.5) * 0.012, DECK_SURFACE_HEIGHT, Math.min(endZ, scarZ + random() * 0.5))
        }
        start += boardLength
      }
    }
    const geometry = plankGeometry.clone()
    const offsets = new Float32Array(boards.length * 2), scales = new Float32Array(boards.length * 3)
    geometry.setAttribute('plankOffset', new InstancedBufferAttribute(offsets, 2))
    geometry.setAttribute('plankScale', new InstancedBufferAttribute(scales, 3))
    const planks = new InstancedMesh(geometry, wood, boards.length)
    boards.forEach((board, i) => {
      dummy.position.set(board.x, DECK_SURFACE_HEIGHT - DECK_PLANK_THICKNESS / 2 + (random() - 0.5) * 0.01, board.z)
      dummy.rotation.set((random() - 0.5) * 0.005, (random() - 0.5) * 0.008, (random() - 0.5) * 0.015)
      dummy.scale.set(0.262 * across, DECK_PLANK_THICKNESS, board.length)
      dummy.updateMatrix()
      planks.setMatrixAt(i, dummy.matrix)
      tint.setHSL(0.10 + random() * 0.04, 0.04 + random() * 0.07, 0.68 + board.tone * 0.3).multiplyScalar(sectionFinish.brightness)
      planks.setColorAt(i, tint)
      offsets[i * 2] = random() * 0.87; offsets[i * 2 + 1] = random() * 0.12
      scales[i * 3] = 0.10; scales[i * 3 + 1] = 0.72 + random() * 0.22; scales[i * 3 + 2] = sectionFinish.desaturation
    })
    planks.castShadow = true
    planks.receiveShadow = true
    group.add(planks)
    const bolts = new InstancedMesh(boltGeometry, metalMaterial, nails.length)
    bolts.layers.set(DECK_TOP_LAYER)
    dummy.rotation.set(0, 0, 0); dummy.scale.setScalar(1)
    nails.forEach((nail, i) => {
      dummy.position.set(nail.x, nail.y, nail.z); dummy.updateMatrix(); bolts.setMatrixAt(i, dummy.matrix)
    })
    group.add(bolts)
    const scarGeometry = new BufferGeometry()
    scarGeometry.setAttribute('position', new Float32BufferAttribute(scars, 3))
    const scuffs = new LineSegments(scarGeometry, new LineBasicMaterial({ color: '#4b4a3e', transparent: true, opacity: 0.35 }))
    scuffs.layers.set(DECK_TOP_LAYER)
    group.add(scuffs)
    const length = endZ - startZ
    const floatCount = Math.max(1, Math.round(length / 1.24))
    // Leave one or two consecutive positions empty while retaining supports at the ends.
    const gapRoll = floatRandom()
    const missingFloats = Math.min(Math.max(0, floatCount - 2), gapRoll < 0.08 ? 0 : gapRoll < 0.32 ? 1 : 2)
    const gapStart = 1 + Math.floor(floatRandom() * Math.max(0, floatCount - 1 - missingFloats))
    for (let i = 0; i < floatCount; i++) {
      const floatZ = startZ + (i + 0.5) * length / floatCount
      const floatX = (random() - 0.5) * 0.05, turn = (random() - 0.5) * 0.06
      if (i >= gapStart && i < gapStart + missingFloats) continue
      const float = new Mesh(floatGeometry, floatMaterial)
      float.position.set(floatX, floatCenter, floatZ)
      float.rotation.y = turn
      float.castShadow = true
      group.add(float)
      for (const band of [1 / 3, 2 / 3]) for (const wrap of [-1, 1]) {
        const axial = (band - 0.5) * floatLength + wrap * 0.007 + (rigRandom() - 0.5) * 0.005
        const z = floatZ + Math.cos(float.rotation.y) * axial
        const center = float.position.x + Math.sin(float.rotation.y) * axial
        const outer = dockWidth * 0.495, deckY = DECK_SURFACE_HEIGHT + 0.009 + wrap * 0.0015
        const skew = (rigRandom() - 0.5) * 0.050
        const leftBite = rigRandom() < 0.26 ? 0.008 + rigRandom() * 0.006 : 0
        const rightBite = rigRandom() < 0.26 ? 0.008 + rigRandom() * 0.006 : 0
        const route = [new Vector3(-outer + leftBite, deckY - 0.006 - leftBite, z - skew), new Vector3(-outer * 0.75, deckY, z - 0.60 * skew),
          new Vector3(0, deckY + 0.003, z + 0.005 * wrap), new Vector3(outer * 0.75, deckY, z + 0.60 * skew),
          new Vector3(outer - rightBite, deckY - 0.006 - rightBite, z + skew)]
        const radius = floatRadius + 0.012 + wrap * 0.001
        for (let step = 0; step <= 10; step++) {
          const angle = -Math.PI * step / 10
          route.push(new Vector3(center + Math.cos(angle) * radius, floatCenter + Math.sin(angle) * radius,
            z + Math.cos(angle) * skew))
        }
        const curve = new CatmullRomCurve3(route, true)
        group.add(new Mesh(new TubeGeometry(curve, 27, 0.0065, 4, true), floatRope))
        if (wrap > 0) {
          const knotX = (rigRandom() < 0.5 ? -1 : 1) * (0.16 + rigRandom() * 0.067)
          const knot = new CatmullRomCurve3([
            new Vector3(knotX - 0.026, deckY, z - 0.020), new Vector3(knotX, deckY + 0.010, z + 0.005),
            new Vector3(knotX + 0.018, deckY + 0.014, z - 0.014), new Vector3(knotX - 0.013, deckY + 0.004, z - 0.026),
          ])
          group.add(new Mesh(new TubeGeometry(knot, 8, 0.0065, 4, false), floatRope))
        }
      }
    }
    root.add(group)
    docks.push({ group, phase: random() * Math.PI * 2, x, z })
    return group
  }
  const lengthwise = new Map<string, [number, number]>()
  const crosswise = new Map<string, [number, number]>()
  const sectionKey = (x: number, z: number) => `${x.toFixed(3)},${z.toFixed(3)}`
  for (const pen of PENS) for (const side of [-1, 1]) {
    const x = pen.x + side * pen.columns * pitchX / 2, z = pen.z + side * pen.rows * pitchZ / 2
    for (let tile = 0; tile < pen.rows; tile++) {
      const centerZ = pen.z + (tile - (pen.rows - 1) / 2) * pitchZ
      lengthwise.set(sectionKey(x, centerZ), [x, centerZ])
    }
    for (let tile = 0; tile < pen.columns; tile++) {
      const centerX = pen.x + (tile - (pen.columns - 1) / 2) * pitchX
      crosswise.set(sectionKey(centerX, z), [centerX, z])
    }
  }
  for (const [x, z] of lengthwise.values()) {
    // The lengthwise planks fill the joints. At the perimeter they end flush with the crosswalk.
    const start = lengthwise.has(sectionKey(x, z - pitchZ)) ? pitchZ / 2 : (pitchZ + dockWidth) / 2
    const end = lengthwise.has(sectionKey(x, z + pitchZ)) ? pitchZ / 2 : (pitchZ + dockWidth) / 2
    addSection(x, z, -start, end, 0)
  }
  for (const [x, z] of crosswise.values()) {
    const halfLength = (side: number) => {
      const joint = x + side * pitchX / 2
      const vertical = lengthwise.has(sectionKey(joint, z - pitchZ / 2)) || lengthwise.has(sectionKey(joint, z + pitchZ / 2))
      return (pitchX - (vertical ? dockWidth : 0)) / 2
    }
    addSection(x, z, -halfLength(-1), halfLength(1), Math.PI / 2)
  }
  const scrapShape = new Shape()
  scrapShape.moveTo(-0.17, -0.04); scrapShape.lineTo(-0.11, 0.04); scrapShape.lineTo(0.01, 0.065)
  scrapShape.lineTo(0.08, 0.03); scrapShape.lineTo(0.2, 0.07); scrapShape.lineTo(0.17, -0.035); scrapShape.lineTo(0.02, -0.02); scrapShape.closePath()
  const scrap = new Mesh(new ShapeGeometry(scrapShape), new MeshStandardMaterial({ color: '#287a9e', roughness: 0.45, side: 2 }))
  scrap.rotation.x = -Math.PI / 2; scrap.position.set(0.05, DECK_SURFACE_HEIGHT + 0.013, 1.8)
  scrap.scale.setScalar(0.75)
  docks.find(dock => dock.x === 0 && dock.z === pitchZ / 2)?.group.add(scrap)
  // A few rusty repair plates are deliberately sparse.
  for (const [x, z] of [[-pitchX / 2, 0], [pitchX / 2, 0], [0, -1.5 * pitchZ], [0, -pitchZ / 2]]) {
    const plate = new Mesh(new BoxGeometry(0.19, 0.009, 0.37), rustMaterial)
    plate.position.set(0.08, DECK_SURFACE_HEIGHT + 0.009, -1.3); plate.rotation.y = 0.08
    docks.find(dock => dock.x === x && dock.z === z)?.group.add(plate)
  }
  // Bake the fixed fittings per floating assembly to keep the three water passes affordable.
  const sourceGeometries = new Set<BufferGeometry>()
  for (const dock of docks) {
    const batches = new Map<MeshStandardMaterial, BufferGeometry[]>()
    for (const child of [...dock.group.children]) {
      if (!(child instanceof Mesh) || child instanceof InstancedMesh) continue
      child.updateMatrix()
      const material = child.material as MeshStandardMaterial
      const geometry = child.geometry.clone().applyMatrix4(child.matrix)
      const batch = batches.get(material) ?? []
      batch.push(geometry)
      batches.set(material, batch)
      sourceGeometries.add(child.geometry)
      dock.group.remove(child)
    }
    for (const [material, geometries] of batches) {
      const merged = mergeGeometries(geometries, false)
      if (merged) {
        const mesh = new Mesh(merged, material)
        mesh.castShadow = material !== floatRope; mesh.receiveShadow = true
        if (material !== floatMaterial && material !== floatRope) mesh.layers.set(DECK_TOP_LAYER)
        dock.group.add(mesh)
      }
      geometries.forEach(geometry => geometry.dispose())
    }
  }
  sourceGeometries.forEach(geometry => geometry.dispose())
  plankGeometry.dispose()
  return { group: root, docks }
}

export function updateDocks(docks: FloatingDock[], time: number) {
  for (const dock of docks) {
    const swell = Math.sin(time * 0.64 + dock.x * 0.16 + dock.z * 0.12)
    dock.group.position.y = swell * 0.012 + Math.sin(time * 1.02 + dock.phase) * 0.003
    dock.group.rotation.x = Math.sin(time * 0.51 + dock.phase) * 0.0016
    dock.group.rotation.z = Math.cos(time * 0.43 + dock.phase) * 0.0023
    dock.group.position.x = dock.x + Math.sin(time * 0.23 + dock.phase) * 0.003
    dock.group.position.z = dock.z + Math.sin(time * 0.19 + dock.phase) * 0.004
  }
}
