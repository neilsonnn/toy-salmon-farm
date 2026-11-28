import {
  ACESFilmicToneMapping, AgXToneMapping, AmbientLight, BufferGeometry, Color, DataTexture, DepthTexture,
  DirectionalLight, EquirectangularReflectionMapping, Float32BufferAttribute, Group,
  HalfFloatType, HemisphereLight, LinearToneMapping, Matrix4, Mesh, MeshStandardMaterial, MOUSE, NeutralToneMapping, NoToneMapping,
  Object3D, PCFSoftShadowMap, PerspectiveCamera, Plane, PlaneGeometry, PMREMGenerator,
  Points, Raycaster, RGBAFormat, Scene, ShaderMaterial, SRGBColorSpace, TOUCH, UnsignedByteType,
  UnsignedIntType, Vector2, Vector3, WebGLRenderer, WebGLRenderTarget,
  type Material, type Texture,
} from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js'
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js'
import { DEFAULT_APPEARANCE, normalizeAppearance, type SceneAppearance } from './appearance'
import { createDocks, DECK_TOP_LAYER, loadWoodTextures, updateDocks, type FloatingDock } from './docks'
import { createPenNets } from './nets'
import { createFeeding } from './feeding'
import { createFishMesh, createGpuFishMesh } from './fish'
import { GpuFishSchool } from './gpuSchool'
import { clampMaxDepth, FISH_DEPTH } from './depth'
import type { FishTraits } from './fishTraits'
import { FishSchool, MAIN_TANK_FISH_COUNT, PENS, SchoolClock, seededRandom } from './simulation'
import { createWater, fallbackSkyPixels, MAX_WAVE_HEIGHT } from './water'
import { FishPhysicsRunner } from './physicsRunner'
import { shaderCompilationError, TanksSceneError, toTanksSceneError } from './errors'
import { OPENING_ASPECT, openingFieldOfView } from './opening'
import { SceneGestures } from './gestures'
import { normalizeRenderQuality, readRenderQuality, type RenderQuality } from './renderQuality'
import type { DetailedGpuSchool } from './detailedGpuSchool'
import { normalizeSwimPersonality, readSwimPersonality, type SwimPersonality } from './swimPersonality'
import { normalizeStrokeBalance, readStrokeBalance, STROKE_BALANCE, type StrokeBalance } from './strokeBalance'

interface SceneCallbacks { onReady: () => void; onError: (error: TanksSceneError) => void; onEnvironmentFallback: () => void }
interface CameraView { position: Vector3; target: Vector3 }
const MAX_TEST_FISH_COUNT = 10_000
const GPU_SCHOOL_THRESHOLD = 1000
export const MAX_SIMULATION_RATE = 16
const SKY_INTENSITY = 0.26
const BASE_WATER_COLOR = new Color(DEFAULT_APPEARANCE.waterTint)
const TONE_MAPPING = { ACES: ACESFilmicToneMapping, AgX: AgXToneMapping, Neutral: NeutralToneMapping, Linear: LinearToneMapping }

function createColorGrade(width: number, height: number) {
  const target = new WebGLRenderTarget(width, height, { type: HalfFloatType })
  const material = new ShaderMaterial({
    name: 'TanksColorGrade', depthTest: false, depthWrite: false,
    uniforms: { uImage: { value: target.texture }, uContrast: { value: 1 }, uBlackCrush: { value: 0 }, uSaturation: { value: 1 },
      uVignetteScale: { value: new Vector2(1, 1) } },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uImage;
      uniform float uContrast;
      uniform float uBlackCrush;
      uniform float uSaturation;
      uniform vec2 uVignetteScale;
      varying vec2 vUv;
      void main() {
        gl_FragColor = vec4(texture2D(uImage, vUv).rgb, 1.0);
        #include <tonemapping_fragment>
        gl_FragColor.rgb = max(vec3(0.0), mix(vec3(0.18), gl_FragColor.rgb, uContrast));
        float luminance = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722));
        float shadowScale = mix(1.0, smoothstep(0.014, 0.135, luminance), uBlackCrush);
        gl_FragColor.rgb = max(vec3(0.0), mix(vec3(luminance), gl_FragColor.rgb, uSaturation)) * shadowScale;
        vec2 edge = (vUv * 2.0 - 1.0) * uVignetteScale;
        gl_FragColor.rgb *= 1.0 - 0.29 * smoothstep(0.58, 1.29, length(edge));
        #include <colorspace_fragment>
      }
    `,
  })
  return { target, material, quad: new FullScreenQuad(material) }
}

export class TanksScene {
  private readonly school: SchoolClock
  private readonly mainPopulation: number
  private readonly physics: FishPhysicsRunner | null
  private readonly gpuSchool: GpuFishSchool | null
  private readonly detailedGpu: DetailedGpuSchool | null
  private readonly renderer: WebGLRenderer
  private readonly scene = new Scene()
  private readonly sun = new DirectionalLight('#fff4d9', 2.1)
  private readonly underwater = new Group()
  private readonly camera = new PerspectiveCamera(40, 1, 0.1, 150)
  private readonly reflectionCamera = new PerspectiveCamera(40, 1, 0.1, 150)
  private readonly controls: OrbitControls
  private readonly gestures: SceneGestures
  private readonly refraction = new WebGLRenderTarget(1, 1, { type: HalfFloatType, depthBuffer: true })
  private readonly reflection = new WebGLRenderTarget(1, 1, { type: HalfFloatType, depthBuffer: true })
  private readonly fish: (ReturnType<typeof createFishMesh> & { school: FishSchool }) | ReturnType<typeof createGpuFishMesh>
  private readonly dummy = new Object3D()
  private readonly raycaster = new Raycaster()
  private readonly pointer = new Vector2()
  private readonly hit = new Vector3()
  private readonly waterPlane = new Plane(new Vector3(0, 1, 0), 0)
  private readonly underwaterClip = [new Plane(new Vector3(0, -1, 0), 0.018)]
  private readonly reflectionClip = [new Plane(new Vector3(0, 1, 0), 0.018)]
  private readonly floatRenderPass = { value: 0 }
  private readonly darkWater = BASE_WATER_COLOR.clone()
  private readonly lookAt = new Vector3()
  private readonly up = new Vector3()
  private readonly textures = new Set<Texture>()
  private readonly resizeObserver: ResizeObserver
  private readonly ambientMaterials: ShaderMaterial[] = []
  private environment: Texture
  private environmentTarget: WebGLRenderTarget | null = null
  private water: ReturnType<typeof createWater>
  private readonly feeding: ReturnType<typeof createFeeding>
  private appearance: Readonly<SceneAppearance> = DEFAULT_APPEARANCE
  private readonly colorGrade = createColorGrade(1, 1)
  private docks: FloatingDock[] = []
  private nets?: ReturnType<typeof createPenNets>
  private lastFrame = 0
  private renderedFrames = 0
  private submittedGpuSteps = 0
  private uploadedPoseVersion = 0
  private maxDepth: number = FISH_DEPTH.default
  private renderQuality: RenderQuality
  private swimPersonality: Readonly<SwimPersonality>
  private strokeBalance: Readonly<StrokeBalance>
  private accumulator = 0
  private simulationRate = 1
  private dirty = true
  private disposed = false
  private initialized = false
  private ready = false
  private paused: boolean
  private pointerDown: { id: number; x: number; y: number; time: number } | null = null

  static async create(host: HTMLElement, callbacks: SceneCallbacks, paused: boolean, signal: AbortSignal,
    fishTraits?: Readonly<FishTraits>, maxDepth?: number) {
    const params = new URLSearchParams(location.search)
    const requested = params.get('fish')
    const mainPopulation = requested === null ? MAIN_TANK_FISH_COUNT : Number(requested)
    if (requested !== null && (!/^\d+$/.test(requested) || mainPopulation > MAX_TEST_FISH_COUNT)) {
      throw new TanksSceneError('fish-count', 'Set ?fish= to a whole number from 0 to 10,000.')
    }
    const mode = params.get('physics')
    const forceDetailedGpu = mode === 'gpu-detailed'
    const reference = import.meta.env.DEV && mode === 'detailed'
    const preferGpu = mainPopulation >= GPU_SCHOOL_THRESHOLD || params.get('school') === 'gpu'
    const useFastGpu = preferGpu && mode === 'fast'
    const useDetailedGpu = forceDetailedGpu || (preferGpu && !reference && !useFastGpu)
    const realtime = !useDetailedGpu && !reference
    const school = new FishSchool(undefined, undefined, { mainPopulation, realtime, fishTraits, maxDepth, emergeFromDepth: true })
    school.setSwimPersonality(readSwimPersonality(params))
    school.spines.setStrokeBalance(import.meta.env.DEV ? readStrokeBalance() : STROKE_BALANCE)
    let detailed: DetailedGpuSchool | null = null
    if (useDetailedGpu) {
      try {
        const { DetailedGpuSchool } = await import('./detailedGpuSchool')
        if (signal.aborted) return null
        detailed = await DetailedGpuSchool.create(school, error => callbacks.onError(toTanksSceneError(error, 'simulation')))
      } catch (error) {
        if (forceDetailedGpu) throw toTanksSceneError(error, 'simulation')
        if (!signal.aborted) console.warn('Detailed GPU schooling is unavailable. Using the detailed worker simulation.', error)
      }
    }
    if (signal.aborted) { detailed?.dispose(); return null }
    try {
      return new TanksScene(host, callbacks, paused, params, school, useFastGpu, detailed)
    } catch (error) {
      detailed?.dispose()
      throw error
    }
  }

  private constructor(private host: HTMLElement, private callbacks: SceneCallbacks, paused: boolean,
    params: URLSearchParams, school: FishSchool, useFastGpu: boolean, detailedGpu: DetailedGpuSchool | null) {
    this.paused = paused
    this.maxDepth = school.getMaxDepth()
    this.detailedGpu = detailedGpu
    this.renderQuality = readRenderQuality(params)
    this.swimPersonality = school.getSwimPersonality()
    this.strokeBalance = school.spines.getStrokeBalance()
    try {
      this.renderer = new WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' })
    } catch (error) {
      throw toTanksSceneError(error, 'context-unavailable')
    }
    this.renderer.setClearColor(this.darkWater)
    this.renderer.outputColorSpace = SRGBColorSpace
    this.renderer.toneMapping = ACESFilmicToneMapping
    this.renderer.shadowMap.enabled = false
    this.renderer.shadowMap.type = PCFSoftShadowMap
    this.renderer.shadowMap.autoUpdate = false
    this.renderer.localClippingEnabled = true
    this.renderer.debug.onShaderError = (gl, program, vertex, fragment) => {
      const error = shaderCompilationError(gl, program, vertex, fragment)
      console.error(error.message, error.details)
      throw error
    }
    let gpuSchool: GpuFishSchool | null = null
    let gpuFish: ReturnType<typeof createGpuFishMesh> | undefined
    if (detailedGpu) {
      gpuFish = createGpuFishMesh(school, detailedGpu, this.renderQuality.fishDetail)
    } else if (school.realtime && useFastGpu) {
      try {
        gpuSchool = new GpuFishSchool(this.renderer, school)
        gpuSchool.setSwimPersonality(this.swimPersonality)
        gpuSchool.setSwimResistance(this.strokeBalance.resistance)
        gpuFish = createGpuFishMesh(school, gpuSchool, this.renderQuality.fishDetail)
        gpuFish.setStrokeBalance(this.strokeBalance)
        gpuFish.updatePose(this.renderer)
      } catch (error) {
        gpuFish?.dispose()
        gpuFish?.mesh.geometry.dispose()
        gpuFish?.mesh.material.dispose()
        gpuFish = undefined
        gpuSchool?.dispose()
        gpuSchool = null
        console.warn('The GPU school is unavailable. Using the worker simulation.', error)
      }
    }
    this.school = gpuFish ? new SchoolClock(school.count) : school
    this.mainPopulation = school.mainPopulation
    this.gpuSchool = gpuSchool
    this.fish = gpuFish ?? { ...createFishMesh(school, this.renderer.capabilities.maxTextureSize, this.renderQuality.fishDetail), school }
    this.renderer.domElement.setAttribute('aria-hidden', 'true')
    host.appendChild(this.renderer.domElement)
    if ('poseTexture' in this.fish) this.textures.add(this.fish.poseTexture)
    this.refraction.depthTexture = new DepthTexture(1, 1, UnsignedIntType)
    this.reflection.depthTexture = new DepthTexture(1, 1, UnsignedIntType)
    const fallback = fallbackSkyPixels()
    this.environment = new DataTexture(fallback.data, fallback.width, fallback.height, RGBAFormat, UnsignedByteType)
    this.environment.mapping = EquirectangularReflectionMapping
    this.environment.needsUpdate = true
    this.textures.add(this.environment)
    this.scene.background = this.environment
    this.scene.backgroundIntensity = SKY_INTENSITY
    this.scene.environment = this.environment
    this.scene.environmentIntensity = 0.65
    this.water = createWater(
      this.refraction.texture, this.refraction.depthTexture,
      this.reflection.texture, this.reflection.depthTexture, this.environment,
    )
    this.setAppearance(DEFAULT_APPEARANCE)
    this.feeding = createFeeding(this.water.waveUniforms, school.penIndex, (fish, pose) => {
      if (this.detailedGpu) return this.detailedGpu.readBreadFishPose(fish, pose)
      if (this.gpuSchool) return this.gpuSchool.readBreadFishPose(fish, pose)
      pose.x = school.x[fish]; pose.z = school.z[fish]; pose.depth = school.depth[fish]; pose.heading = school.heading[fish]
      return true
    }, this.water.addSplash)
    this.scene.add(this.water.mesh, this.underwater, this.feeding.mesh, this.feeding.spray)
    this.underwater.add(this.fish.mesh)
    this.camera.position.set(1.88, 6.25, 5.25)
    this.camera.layers.enable(DECK_TOP_LAYER)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.mouseButtons.RIGHT = MOUSE.ROTATE
    this.controls.touches.TWO = TOUCH.DOLLY_ROTATE
    this.controls.target.set(-0.15, -0.75, 0)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.065
    this.controls.enablePan = false
    this.controls.minDistance = 3.5
    this.controls.maxDistance = 10.5
    this.controls.minPolarAngle = 0.22
    this.controls.maxPolarAngle = 1.03
    this.controls.rotateSpeed = 0.35
    this.controls.zoomSpeed = 1
    this.controls.update()
    this.controls.saveState()
    this.gestures = new SceneGestures(this.controls, this.renderer.domElement)
    this.controls.addEventListener('change', this.invalidate)
    this.addLighting()
    this.addBottom()
    this.addParticles()
    this.resizeObserver = new ResizeObserver(this.resize)
    this.resizeObserver.observe(host)
    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown)
    this.renderer.domElement.addEventListener('pointerup', this.onPointerUp)
    this.renderer.domElement.addEventListener('webglcontextlost', this.onContextLost)
    document.addEventListener('visibilitychange', this.onVisibility)
    this.physics = gpuFish ? null : new FishPhysicsRunner(school, message => {
      this.renderer.setAnimationLoop(null)
      this.callbacks.onError(new TanksSceneError('simulation', message))
    })
    this.physics?.suspend(paused || document.hidden)
    this.resize()
    if (this.physics) this.updateFish()
  }

  async start() {
    try {
      const [hdrResult, woodResult] = await Promise.allSettled([
        new HDRLoader().loadAsync(`${import.meta.env.BASE_URL}tanks/misty-pines-512.hdr`), loadWoodTextures(),
      ])
      if (this.disposed) {
        if (hdrResult.status === 'fulfilled') hdrResult.value.dispose()
        if (woodResult.status === 'fulfilled') Object.values(woodResult.value).forEach(texture => texture?.dispose())
        return
      }
      if (hdrResult.status === 'fulfilled') {
        const hdr = hdrResult.value
        hdr.mapping = EquirectangularReflectionMapping
        this.environment = hdr
        this.textures.add(hdr)
        const generator = new PMREMGenerator(this.renderer)
        this.environmentTarget = generator.fromEquirectangular(hdr)
        this.scene.environment = this.environmentTarget.texture
        this.scene.background = hdr
        this.water.material.uniforms.uEnvironment.value = hdr
        generator.dispose()
      } else this.callbacks.onEnvironmentFallback()
      const wood = woodResult.status === 'fulfilled' ? woodResult.value : { map: null, normalMap: null, roughnessMap: null }
      Object.values(wood).forEach(texture => { if (texture) this.textures.add(texture) })
      const docks = createDocks(wood, this.water.waveUniforms, this.floatRenderPass)
      this.docks = docks.docks
      this.scene.add(docks.group)
      this.nets = createPenNets(this.docks, this.maxDepth)
      this.scene.add(this.nets.ties)
      this.underwater.add(this.nets.submerged)
      this.initialized = true
      this.renderer.shadowMap.needsUpdate = this.renderer.shadowMap.enabled
      this.lastFrame = performance.now()
      if (!document.hidden) this.renderer.setAnimationLoop(this.frame)
    } catch (error) {
      if (!this.disposed) this.callbacks.onError(toTanksSceneError(error, 'loading'))
    }
  }

  setPaused(value: boolean) { this.paused = value; this.physics?.suspend(value || document.hidden); this.accumulator = 0; this.lastFrame = performance.now(); this.dirty = true }
  setShadows(enabled: boolean) {
    const { shadowMap } = this.renderer
    if (shadowMap.enabled === enabled) return
    shadowMap.enabled = enabled
    this.sun.castShadow = enabled
    shadowMap.needsUpdate = enabled
    this.dirty = true
  }
  getSimulationRate() { return this.simulationRate }
  setSimulationRate(rate: number) {
    if (!Number.isFinite(rate)) return
    this.simulationRate = Math.max(1, Math.min(MAX_SIMULATION_RATE, rate))
    this.accumulator = 0
  }
  getAppearance(): Readonly<SceneAppearance> { return this.appearance }
  setAppearance(changes: Partial<SceneAppearance>) {
    this.appearance = normalizeAppearance(changes, this.appearance)
    const {
      exposure, contrast, blackCrush, saturation, waterTint, waveHeight, waveSpeed,
      fineRippleStrength, fineRippleSize, skyReflection, reflections, murk,
    } = this.appearance
    this.renderer.toneMappingExposure = exposure
    this.darkWater.set(waterTint)
    const uniforms = this.water.material.uniforms
    uniforms.uWaterTint.value.set(
      this.darkWater.r / BASE_WATER_COLOR.r, this.darkWater.g / BASE_WATER_COLOR.g, this.darkWater.b / BASE_WATER_COLOR.b,
    )
    this.water.waveUniforms.uWaveHeight.value = waveHeight
    uniforms.uFineRippleStrength.value = fineRippleStrength
    uniforms.uFineRippleSize.value = fineRippleSize
    uniforms.uMurk.value = murk
    uniforms.uSkyReflection.value = skyReflection
    uniforms.uReflectionStrength.value = reflections
    this.water.setWaveSpeed(waveSpeed)
    const clipMargin = MAX_WAVE_HEIGHT * waveHeight + 0.003
    this.underwaterClip[0].constant = clipMargin
    this.reflectionClip[0].constant = clipMargin
    const grade = this.colorGrade.material.uniforms
    grade.uContrast.value = contrast
    grade.uBlackCrush.value = blackCrush
    grade.uSaturation.value = saturation
    this.dirty = true
  }
  setMaxDepth(value: number) {
    if (!Number.isFinite(value)) return
    this.maxDepth = clampMaxDepth(value)
    this.physics?.setMaxDepth(this.maxDepth)
    this.nets?.setMaxDepth(this.maxDepth)
    this.dirty = true
  }
  getSwimPersonality(): Readonly<SwimPersonality> { return this.swimPersonality }
  setSwimPersonality(changes: Partial<SwimPersonality>) {
    this.swimPersonality = normalizeSwimPersonality(changes, this.swimPersonality)
    this.physics?.setSwimPersonality(this.swimPersonality)
    this.gpuSchool?.setSwimPersonality(this.swimPersonality)
  }
  getStrokeBalance(): Readonly<StrokeBalance> { return this.strokeBalance }
  setStrokeBalance(changes: Partial<StrokeBalance>) {
    this.strokeBalance = normalizeStrokeBalance(changes, this.strokeBalance)
    this.physics?.setStrokeBalance(this.strokeBalance)
    this.detailedGpu?.setStrokeBalance(this.strokeBalance)
    if (this.gpuSchool && 'setStrokeBalance' in this.fish) {
      this.gpuSchool.setSwimResistance(this.strokeBalance.resistance)
      this.fish.setStrokeBalance(this.strokeBalance)
      if (this.paused) this.fish.updatePose(this.renderer)
      this.dirty = true
    }
  }
  getPerformanceCounters() {
    return { frames: this.renderedFrames, steps: this.detailedGpu?.completedSteps ?? this.physics?.completedSteps ?? this.submittedGpuSteps,
      fish: this.school.count, mainFish: this.mainPopulation, gpu: this.gpuSchool !== null || this.detailedGpu !== null,
      detailedGpu: this.detailedGpu !== null }
  }
  getRenderQuality(): Readonly<RenderQuality> { return this.renderQuality }
  setRenderQuality(changes: Partial<RenderQuality>) {
    const previous = this.renderQuality
    this.renderQuality = normalizeRenderQuality(changes, previous)
    if (this.renderQuality.fishDetail !== previous.fishDetail) {
      this.fish.setDetail(this.renderQuality.fishDetail)
      this.dirty = true
    }
    if (this.renderQuality.renderScale !== previous.renderScale || this.renderQuality.reflectionScale !== previous.reflectionScale) this.resize()
  }
  getView(): CameraView { return { position: this.camera.position.clone(), target: this.controls.target.clone() } }
  setView(view: CameraView) {
    this.camera.position.copy(view.position)
    this.controls.target.copy(view.target)
    this.controls.update()
    this.dirty = true
  }
  resetView() { this.gestures.reset(); this.controls.reset(); this.dirty = true }
  feed() {
    const pen = PENS[0], margin = 0.65
    const x = pen.x + (Math.random() * 2 - 1) * (pen.halfWidth - margin)
    const z = pen.z + (Math.random() * 2 - 1) * (pen.halfLength - margin)
    this.feeding.start(x, z, this.school.time)
    this.dirty = true
  }

  captureFrame(width: number, height: number) {
    if (!import.meta.env.DEV) throw new Error('Scene capture is available in development.')
    if (!this.initialized || this.disposed) throw new Error('Wait for the scene to finish loading.')
    try {
      this.setViewport(width, height, 1, false)
      this.renderer.shadowMap.needsUpdate = this.renderer.shadowMap.enabled
      this.render()
      // Read in the same task as the render; preserving the drawing buffer is unnecessary.
      return this.renderer.domElement.toDataURL('image/webp', 0.92)
    } finally {
      this.resize()
    }
  }

  recordPreview() {
    if (!import.meta.env.DEV) throw new Error('Scene recording is available in development.')
    if (!this.initialized || this.disposed) throw new Error('Wait for the scene to finish loading.')
    if (typeof MediaRecorder === 'undefined') throw new Error('Video recording is unavailable in this browser.')
    this.setViewport(1200, 675, 1, false)
    const stream = this.renderer.domElement.captureStream(24)
    return new Promise<Blob>((resolve, reject) => {
      let timer = 0
      const cleanup = () => { window.clearTimeout(timer); stream.getTracks().forEach(track => track.stop()); if (!this.disposed) this.resize() }
      try {
        const mimeType = ['video/mp4', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type))
        if (!mimeType) throw new Error('No supported video recorder was found.')
        const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2_000_000 })
        const chunks: Blob[] = []
        recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
        recorder.onerror = () => { cleanup(); reject(new Error('Scene recording was interrupted.')) }
        recorder.onstop = () => { cleanup(); resolve(new Blob(chunks, { type: recorder.mimeType.split(';')[0] })) }
        recorder.start()
        timer = window.setTimeout(() => recorder.stop(), 4500)
      } catch (reason) { cleanup(); reject(reason) }
    })
  }

  private addLighting() {
    this.scene.add(new HemisphereLight('#d5dfd7', '#34452b', 1.45), new AmbientLight('#9baa91', 0.3))
    const sun = this.sun
    sun.position.set(-9, 19, -8)
    sun.shadow.mapSize.set(2048, 2048)
    sun.shadow.camera.left = -20; sun.shadow.camera.right = 20
    sun.shadow.camera.top = 23; sun.shadow.camera.bottom = -23
    sun.shadow.camera.near = 1; sun.shadow.camera.far = 65
    sun.shadow.normalBias = 0.018; sun.shadow.bias = -0.00015
    sun.shadow.radius = 3
    this.scene.add(sun)
  }

  private addBottom() {
    const geometry = new PlaneGeometry(150, 150)
    geometry.rotateX(-Math.PI / 2)
    const material = new MeshStandardMaterial({ name: 'TanksBottom', color: '#46503a', roughness: 1, envMapIntensity: 0.2 })
    const time = { value: 0 }
    material.onBeforeCompile = shader => {
      shader.uniforms.uBottomTime = time
      shader.vertexShader = `varying vec3 vBottomWorld;\n${shader.vertexShader}`
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvBottomWorld = (modelMatrix * vec4(position, 1.0)).xyz;')
      shader.fragmentShader = `uniform float uBottomTime;\nvarying vec3 vBottomWorld;\n${shader.fragmentShader}`
        .replace('#include <color_fragment>', `
          #include <color_fragment>
          float silt = sin(vBottomWorld.x * 1.7 + sin(vBottomWorld.z * 2.3)) * 0.08;
          silt += sin(vBottomWorld.x * 13.0 + vBottomWorld.z * 9.0) * 0.018;
          float caustic = pow(max(0.0, sin(vBottomWorld.x * 3.3 + sin(vBottomWorld.z * 4.1 + uBottomTime * 0.3)) * sin(vBottomWorld.z * 4.0 + uBottomTime * 0.25)), 10.0);
          diffuseColor.rgb *= 0.72 + silt + caustic * 0.06;
        `)
    }
    material.userData.time = time
    const bottom = new Mesh(geometry, material)
    bottom.position.y = -4.3
    bottom.receiveShadow = true
    this.underwater.add(bottom)
  }

  private addParticles() {
    const random = seededRandom(303)
    const positions = new Float32Array(800 * 3)
    const seeds = new Float32Array(800)
    for (let i = 0; i < seeds.length; i++) {
      positions[i * 3] = (random() - 0.5) * 35
      positions[i * 3 + 1] = -0.1 - random() * 2.7
      positions[i * 3 + 2] = (random() - 0.5) * 40
      seeds[i] = random()
    }
    const geometry = new BufferGeometry()
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
    geometry.setAttribute('seed', new Float32BufferAttribute(seeds, 1))
    const material = new ShaderMaterial({
      name: 'TanksSilt',
      uniforms: { uTime: { value: 0 } }, transparent: true, depthWrite: false,
      vertexShader: /* glsl */ `
        uniform float uTime; attribute float seed; varying float vAlpha;
        void main() {
          vec3 p = position;
          p.x += sin(uTime * 0.035 + seed * 39.0) * 0.22;
          p.z += cos(uTime * 0.028 + seed * 17.0) * 0.19;
          p.y += sin(uTime * 0.09 + seed * 6.28) * 0.035;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = clamp((10.0 + seed * 9.0) / -mv.z, 0.6, 2.0);
          vAlpha = 0.1 + seed * 0.19;
        }
      `,
      fragmentShader: /* glsl */ `
        varying float vAlpha;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          gl_FragColor = vec4(0.36, 0.39, 0.24, (1.0 - smoothstep(0.05, 0.5, d)) * vAlpha);
        }
      `,
    })
    this.ambientMaterials.push(material)
    this.underwater.add(new Points(geometry, material))
  }

  private updateFish() {
    const { dummy, fish } = this
    if (!('school' in fish)) {
      fish.updatePose(this.renderer)
      return
    }
    const { school } = fish
    for (let i = 0; i < school.count; i++) {
      dummy.position.set(school.x[i], -school.depth[i], school.z[i])
      dummy.rotation.set(school.roll[i], -school.heading[i], school.pitch[i], 'YZX')
      dummy.scale.setScalar(school.length[i])
      dummy.updateMatrix()
      fish.mesh.setMatrixAt(i, dummy.matrix)
    }
    fish.mesh.instanceMatrix.needsUpdate = true
    fish.updatePose()
  }

  private invalidate = () => { this.dirty = true }

  private resize = () => {
    if (this.disposed) return
    const width = Math.max(1, this.host.clientWidth), height = Math.max(1, this.host.clientHeight)
    const nativeRatio = window.devicePixelRatio || 1
    const pixelRatio = Math.min(nativeRatio * this.renderQuality.renderScale,
      this.renderer.capabilities.maxTextureSize / Math.max(width, height))
    this.setViewport(width, height, pixelRatio)
  }

  private setViewport(width: number, height: number, pixelRatio: number, updateStyle = true) {
    this.renderer.setPixelRatio(pixelRatio)
    this.renderer.setSize(width, height, updateStyle)
    this.camera.aspect = width / height
    this.camera.fov = openingFieldOfView(this.camera.aspect)
    this.camera.updateProjectionMatrix()
    const size = this.renderer.getDrawingBufferSize(new Vector2())
    this.refraction.setSize(Math.max(1, size.x), Math.max(1, size.y))
    this.colorGrade.target.setSize(this.refraction.width, this.refraction.height)
    // Match the opening still's cover crop at any aspect ratio.
    const openingRatio = this.camera.aspect / OPENING_ASPECT
    this.colorGrade.material.uniforms.uVignetteScale.value.set(Math.min(1, openingRatio), Math.min(1, 1 / openingRatio))
    const reflectionScale = updateStyle ? this.renderQuality.reflectionScale : 1
    this.reflection.setSize(Math.max(1, Math.round(size.x * reflectionScale)), Math.max(1, Math.round(size.y * reflectionScale)))
    this.water.material.uniforms.uResolution.value.set(this.refraction.width, this.refraction.height)
    this.dirty = true
  }

  private onPointerDown = (event: PointerEvent) => {
    this.pointerDown = event.button === 0 && !this.gestures.hasMultipleTouches
      ? { id: event.pointerId, x: event.clientX, y: event.clientY, time: performance.now() } : null
  }

  private disturb(x: number, z: number) {
    const accepted = this.physics?.disturb(x, z) ?? this.school.disturb(x, z)
    if (!accepted) return false
    this.water.addRipple(x, z, this.school.time, 0.9)
    return true
  }

  private onPointerUp = (event: PointerEvent) => {
    const start = this.pointerDown
    if (!start || start.id !== event.pointerId) return
    this.pointerDown = null
    if (event.button !== 0 || performance.now() - start.time > 450
      || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 7) return
    const rect = this.renderer.domElement.getBoundingClientRect()
    this.pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1)
    this.raycaster.setFromCamera(this.pointer, this.camera)
    if (this.raycaster.ray.intersectPlane(this.waterPlane, this.hit)
      && this.disturb(this.hit.x, this.hit.z)) {
      this.dirty = true
    }
  }

  private onContextLost = (event: Event) => {
    event.preventDefault()
    this.renderer.setAnimationLoop(null)
    this.callbacks.onError(new TanksSceneError('context-lost', 'The graphics context was interrupted.'))
  }

  private onVisibility = () => {
    if (this.disposed || !this.initialized) return
    if (document.hidden) { this.gestures.reset(); this.pointerDown = null }
    this.lastFrame = performance.now(); this.accumulator = 0
    this.physics?.suspend(this.paused || document.hidden)
    this.renderer.setAnimationLoop(document.hidden ? null : this.frame)
  }

  private frame = (now: number) => {
    if (this.disposed || document.hidden) return
    const elapsed = Math.min(0.075, Math.max(0, (now - this.lastFrame) / 1000))
    this.lastFrame = now
    this.gestures.update(elapsed)
    const moved = this.controls.update()
    try {
      if (!this.paused) {
        const backlogLimit = Math.min(0.075 * this.simulationRate, Math.max(16, 2 * this.simulationRate) / 60)
        this.accumulator = Math.min(backlogLimit, this.accumulator + elapsed * this.simulationRate)
        let advanced = false
        while (this.accumulator >= 1 / 60) {
          if (this.detailedGpu) {
            if (!this.detailedGpu.canStep) break
            this.school.advanceClock(1 / 60)
            this.detailedGpu.step(this.school.time, this.maxDepth, this.school.disturbances, this.swimPersonality, this.feeding.targets)
          } else if (this.gpuSchool) {
            this.school.advanceClock(1 / 60)
            this.gpuSchool.step(1 / 60, this.maxDepth, this.school.disturbances, this.feeding.targets)
            this.submittedGpuSteps++
          } else if (!this.physics?.step(1 / 60)) break
          this.accumulator -= 1 / 60
          advanced = true
        }
        const poseVersion = this.physics?.poseVersion ?? 0
        if ((this.gpuSchool && advanced) || poseVersion !== this.uploadedPoseVersion) {
          this.updateFish()
          this.uploadedPoseVersion = poseVersion
        }
        updateDocks(this.docks, this.school.time)
        this.nets?.update(this.school.time)
        this.water.update(this.school.time)
        if (this.feeding.active) this.gpuSchool?.refreshBreadFishPoses()
        this.feeding.update(this.school.time)
        this.physics?.setBreadTargets(this.feeding.targets)
        this.ambientMaterials.forEach(material => { material.uniforms.uTime.value = this.school.time })
        this.dirty = true
      }
      if (this.dirty || moved) {
        this.render()
        this.renderedFrames++
        this.dirty = false
        if (!this.ready) { this.ready = true; this.callbacks.onReady() }
      }
    } catch (error) {
      this.renderer.setAnimationLoop(null)
      this.callbacks.onError(toTanksSceneError(error, 'render'))
    }
  }

  private render() {
    const { renderer, scene, camera, reflectionCamera, water } = this
    camera.updateMatrixWorld()
    // The underwater pass remains linear HDR; absorption is applied once at the surface.
    water.mesh.visible = false
    scene.background = this.darkWater
    renderer.toneMapping = NoToneMapping
    this.floatRenderPass.value = -1
    renderer.clippingPlanes = this.underwaterClip
    renderer.setRenderTarget(this.refraction)
    renderer.render(scene, camera)
    // Mirrored camera supplies real dock reflections, together with the photographed sky.
    this.underwater.visible = false
    this.floatRenderPass.value = 1
    scene.background = this.environment
    scene.backgroundIntensity = SKY_INTENSITY * this.appearance.skyReflection
    reflectionCamera.position.copy(camera.position)
    reflectionCamera.position.y *= -1
    camera.getWorldDirection(this.lookAt)
    this.lookAt.add(camera.position); this.lookAt.y *= -1
    this.up.copy(camera.up); this.up.y *= -1
    reflectionCamera.up.copy(this.up)
    reflectionCamera.lookAt(this.lookAt)
    reflectionCamera.projectionMatrix.copy(camera.projectionMatrix)
    reflectionCamera.projectionMatrixInverse.copy(camera.projectionMatrixInverse)
    reflectionCamera.updateMatrixWorld()
    const reflectionMatrix: Matrix4 = water.material.uniforms.uReflectionMatrix.value
    reflectionMatrix.multiplyMatrices(reflectionCamera.projectionMatrix, reflectionCamera.matrixWorldInverse)
    renderer.clippingPlanes = this.reflectionClip
    renderer.setRenderTarget(this.reflection)
    renderer.render(scene, reflectionCamera)
    water.mesh.visible = true
    this.floatRenderPass.value = 0
    scene.backgroundIntensity = SKY_INTENSITY * this.appearance.skyBrightness
    renderer.clippingPlanes = []
    const grade = this.colorGrade
    renderer.setRenderTarget(grade.target)
    renderer.render(scene, camera)
    renderer.setRenderTarget(null)
    renderer.toneMapping = TONE_MAPPING[this.appearance.toneMapping]
    grade.quad.render(renderer)
    this.underwater.visible = true
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    this.physics?.dispose()
    if ('dispose' in this.fish) this.fish.dispose()
    this.gpuSchool?.dispose()
    this.detailedGpu?.dispose()
    this.renderer.setAnimationLoop(null)
    this.resizeObserver.disconnect()
    this.controls.removeEventListener('change', this.invalidate)
    this.gestures.dispose()
    this.controls.dispose()
    document.removeEventListener('visibilitychange', this.onVisibility)
    const canvas = this.renderer.domElement
    canvas.removeEventListener('pointerdown', this.onPointerDown)
    canvas.removeEventListener('pointerup', this.onPointerUp)
    canvas.removeEventListener('webglcontextlost', this.onContextLost)
    const geometries = new Set<BufferGeometry>(), materials = new Set<Material>()
    this.scene.traverse(object => {
      const drawable = object as Mesh
      if (drawable.geometry) geometries.add(drawable.geometry)
      if (drawable.material) (Array.isArray(drawable.material) ? drawable.material : [drawable.material]).forEach(material => materials.add(material))
      if (object instanceof DirectionalLight) { object.shadow.map?.dispose(); object.shadow.mapPass?.dispose() }
    })
    geometries.forEach(geometry => geometry.dispose())
    materials.forEach(material => material.dispose())
    this.textures.forEach(texture => texture.dispose())
    this.refraction.dispose(); this.reflection.dispose(); this.environmentTarget?.dispose()
    this.colorGrade.target.dispose()
    this.colorGrade.material.dispose()
    this.colorGrade.quad.dispose()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    canvas.remove()
  }
}
