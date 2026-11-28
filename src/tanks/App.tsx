import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import type { TanksScene } from './scene'
import { DEFAULT_APPEARANCE, isDefaultAppearance, readAppearance } from './appearance'
import { FISH_DEPTH, readMaxDepth, saveMaxDepth } from './depth'
import { FISH_TRAITS, normalizeFishTraits, readFishTraits, sameFishTraits, saveFishTraits, type FishTraits } from './fishTraits'
import { sceneErrorMessage, toTanksSceneError, type TanksSceneError } from './errors'
import { hideOpening, resetOpening, revealOpening } from './opening'
import './style.css'

// Vite removes this import and all debug controls from the production build.
const DevControls = import.meta.env.DEV ? lazy(() => import('./DevControls')) : null
const captureOpening = import.meta.env.DEV && new URLSearchParams(location.search).has('opening')
const TRAIT_APPLY_DELAY = 300

export default function Tanks() {
  const hostRef = useRef<HTMLDivElement>(null)
  const sceneRef = useRef<TanksScene | null>(null)
  const [revealed, setRevealed] = useState(false)
  const [error, setError] = useState<TanksSceneError | null>(null)
  const [generation, setGeneration] = useState(0)
  const [paused, setPaused] = useState(() => captureOpening || window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [shadows, setShadows] = useState(false)
  const [maxDepth, setMaxDepth] = useState(() => DevControls && !captureOpening ? readMaxDepth() : FISH_DEPTH.default)
  const [fishTraits, setFishTraits] = useState(() => DevControls && !captureOpening ? readFishTraits() : FISH_TRAITS)
  const [appliedFishTraits, setAppliedFishTraits] = useState(fishTraits)
  const [fallbackEnvironment, setFallbackEnvironment] = useState(false)
  const restoreRef = useRef<{
    view: ReturnType<TanksScene['getView']>
    quality: ReturnType<TanksScene['getRenderQuality']>
    personality: ReturnType<TanksScene['getSwimPersonality']>
    stroke: ReturnType<TanksScene['getStrokeBalance']>
    appearance: ReturnType<TanksScene['getAppearance']>
    simulationRate: number
  } | null>(null)
  const pausedRef = useRef(paused)
  const maxDepthRef = useRef(maxDepth)
  const shadowsRef = useRef(shadows)
  pausedRef.current = paused
  maxDepthRef.current = maxDepth
  shadowsRef.current = shadows

  useEffect(() => {
    let abandoned = false
    let scene: TanksScene | null = null
    const setup = new AbortController()
    let cancelReveal: (() => void) | undefined
    const restore = restoreRef.current
    const startingDepth = maxDepthRef.current
    const startingAppearance = restore?.appearance ?? (DevControls && !captureOpening ? readAppearance() : DEFAULT_APPEARANCE)
    const showOpening = !restore && !shadowsRef.current && isDefaultAppearance(startingAppearance)
      && startingDepth === FISH_DEPTH.default && sameFishTraits(appliedFishTraits, FISH_TRAITS)
    setError(null); setFallbackEnvironment(false)
    if (!restore) {
      setRevealed(false)
      if (showOpening) resetOpening()
      else hideOpening()
    }
    void import('./scene').then(async ({ TanksScene }) => {
      if (abandoned || !hostRef.current) return
      scene = await TanksScene.create(hostRef.current, {
        onReady: () => {
          if (abandoned) return
          const finish = () => {
            if (abandoned) return
            setRevealed(true)
            scene?.setPaused(pausedRef.current)
          }
          if (showOpening) cancelReveal = revealOpening(finish)
          else finish()
        },
        onError: reason => {
          if (abandoned) return
          cancelReveal?.()
          hideOpening()
          setError(reason)
        },
        onEnvironmentFallback: () => { if (!abandoned) setFallbackEnvironment(true) },
      }, true, setup.signal, appliedFishTraits, startingDepth)
      if (!scene || abandoned) { scene?.dispose(); return }
      sceneRef.current = scene
      scene.setAppearance(startingAppearance)
      scene.setMaxDepth(maxDepthRef.current)
      scene.setShadows(shadowsRef.current)
      if (restore) {
        scene.setView(restore.view)
        scene.setRenderQuality(restore.quality)
        scene.setSwimPersonality(restore.personality)
        scene.setStrokeBalance(restore.stroke)
        scene.setSimulationRate(restore.simulationRate)
      }
      void scene.start()
    }).catch(reason => {
      if (!abandoned) { hideOpening(); setError(toTanksSceneError(reason)) }
    })
    return () => { abandoned = true; setup.abort(); cancelReveal?.(); sceneRef.current = null; scene?.dispose() }
  }, [generation, appliedFishTraits])

  useEffect(() => {
    if (sameFishTraits(fishTraits, appliedFishTraits)) return
    const timer = window.setTimeout(() => {
      const scene = sceneRef.current
      if (scene) restoreRef.current = {
        view: scene.getView(), quality: scene.getRenderQuality(),
        personality: scene.getSwimPersonality(), stroke: scene.getStrokeBalance(), appearance: scene.getAppearance(),
        simulationRate: scene.getSimulationRate(),
      }
      saveFishTraits(fishTraits)
      setAppliedFishTraits(fishTraits)
    }, TRAIT_APPLY_DELAY)
    return () => window.clearTimeout(timer)
  }, [fishTraits, appliedFishTraits])

  const changeFishTraits = useCallback((changes: Partial<FishTraits>) => {
    setFishTraits(previous => {
      const next = normalizeFishTraits(changes, previous)
      return sameFishTraits(next, previous) ? previous : next
    })
  }, [])

  useEffect(() => { if (revealed) sceneRef.current?.setPaused(paused) }, [paused, revealed])
  useEffect(() => { sceneRef.current?.setShadows(shadows) }, [shadows])
  useEffect(() => {
    sceneRef.current?.setMaxDepth(maxDepth)
    if (DevControls && !captureOpening) saveMaxDepth(maxDepth)
  }, [maxDepth])
  useEffect(() => {
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)')
    const onChange = () => { if (preference.matches) setPaused(true) }
    preference.addEventListener('change', onChange)
    return () => preference.removeEventListener('change', onChange)
  }, [])
  useEffect(() => {
    if (error) { sceneRef.current?.dispose(); sceneRef.current = null }
  }, [error])

  const feed = useCallback(() => { sceneRef.current?.feed(); setPaused(false) }, [])
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.repeat || event.isComposing || event.metaKey || event.altKey || event.ctrlKey) return
      if (event.target instanceof Element && event.target.closest('button, a, input, textarea, select, summary, [contenteditable="true"]')) return
      if (event.code === 'Space') { event.preventDefault(); setPaused(value => !value) }
      if (event.key.toLowerCase() === 'r') sceneRef.current?.resetView()
      if (event.key.toLowerCase() === 'f') feed()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [feed])

  return <div className="tanks-page" aria-busy={!revealed && !error}>
    <div ref={hostRef} className="tanks-canvas" role="img" aria-label="Fish swim in submerged net pens between floating wooden docks, fading into deep, murky water." />
    {error && <div className="tanks-error" role="alert">
      <p>{sceneErrorMessage(error)}</p>
      <button type="button" onClick={() => setGeneration(value => value + 1)}>Retry</button>
      {import.meta.env.DEV && <details><summary>Technical details</summary><pre>{error.details}</pre></details>}
    </div>}
    {revealed && !error && <div className="tanks-quick-controls">
      <button type="button" className="tanks-overlay-control" aria-label="Feed" title="Feed" onClick={feed}>
        <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <circle cx="7" cy="5" r="1" />
          <circle cx="13" cy="8" r="1" />
          <circle cx="17" cy="4" r="1" />
          <path d="M3 15c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2 1 3 1.5M3 20c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2 1 3 1.5" />
        </svg>
      </button>
      <button type="button" className="tanks-overlay-control" aria-label="Shadows" aria-pressed={shadows} title="Shadows"
        onClick={() => setShadows(value => !value)}>
        <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <circle cx="12" cy="10" r="3.4" />
          <path d="M12 2v2M12 16v2M4 10h2M18 10h2M6.3 4.3l1.4 1.4m8.6 8.6 1.4 1.4m0-11.4-1.4 1.4m-8.6 8.6-1.4 1.4M4 21h16" />
          {!shadows && <path d="m3 3 18 18" />}
        </svg>
      </button>
      {DevControls && <Suspense fallback={null}>
        <DevControls sceneRef={sceneRef} paused={paused} setPaused={setPaused}
          maxDepth={maxDepth} setMaxDepth={setMaxDepth} fallbackEnvironment={fallbackEnvironment}
          fishTraits={fishTraits} onFishTraitsChange={changeFishTraits} />
      </Suspense>}
    </div>}
    <p className="sr-only">Drag with either mouse button or one finger to orbit. Move two fingers together to orbit and pinch to zoom during the same gesture. Scroll with a mouse or trackpad, or middle-drag to zoom. Hold Shift while scrolling to orbit. Tap the water to create a ripple. Use Feed or press F to scatter food. Space pauses or resumes, and R resets the view. Reduced motion starts the scene paused.</p>
  </div>
}
