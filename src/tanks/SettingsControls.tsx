import { useEffect, useRef, useState, type RefObject } from 'react'
import { MAX_SIMULATION_RATE, type TanksScene } from './scene'
import {
  DEFAULT_APPEARANCE, isToneMappingMode, saveAppearance, TONE_DEFAULTS, TONE_MAPPING_MODES, TONE_SLIDERS,
  WATER_DEFAULTS, WATER_SLIDERS, type SceneAppearance,
} from './appearance'
import { FISH_DEPTH } from './depth'
import { FISH_TRAIT_LIMITS, type FishTraits } from './fishTraits'
import {
  DEFAULT_RENDER_QUALITY, FISH_MESH_DETAILS, isFishMeshDetail, REFLECTION_SCALE_MIN, RENDER_SCALE_MIN,
  type RenderQuality,
} from './renderQuality'
import {
  saveStrokeBalance, STROKE_AMPLITUDE_LIMITS, STROKE_BALANCE, STROKE_BALANCE_LIMITS,
  SWIM_RESISTANCE_LIMITS, type StrokeBalance,
} from './strokeBalance'
import { saveSwimPersonality, SWIM_PERSONALITY, type SwimPersonality } from './swimPersonality'
import './settings.css'

const swimControls = [
  { key: 'bursts', label: 'Speed bursts' },
  { key: 'restlessness', label: 'Restlessness' },
  { key: 'turns', label: 'Direction changes' },
  { key: 'crossings', label: 'Crossings' },
] as const satisfies readonly { key: keyof SwimPersonality; label: string }[]

const strokeControls = [
  { key: 'amplitude', label: 'Stroke amplitude', limits: STROKE_AMPLITUDE_LIMITS },
  { key: 'resistance', label: 'Swim resistance', limits: SWIM_RESISTANCE_LIMITS },
  { key: 'headSway', label: 'Head sway', limits: STROKE_BALANCE_LIMITS },
  { key: 'bodyFlex', label: 'Body flex', limits: STROKE_BALANCE_LIMITS },
  { key: 'tailDrive', label: 'Tail drive', limits: STROKE_BALANCE_LIMITS },
] as const satisfies readonly { key: keyof StrokeBalance; label: string; limits: { min: number; max: number; step: number } }[]

type RangeEnd = 'min' | 'max'

function AppearanceSliders({ sliders, appearance, disabled, onChange }: {
  sliders: readonly (typeof TONE_SLIDERS[number] | typeof WATER_SLIDERS[number])[]
  appearance: Readonly<SceneAppearance>
  disabled: boolean
  onChange: (changes: Partial<SceneAppearance>) => void
}) {
  return sliders.map(({ key, label, min, max, step, unit }) => {
    const id = `appearance-${key}`
    const value = appearance[key]
    const display = unit === '%' ? `${Math.round(value * 100)}%` : `${value.toFixed(2)}${unit}`
    return <div key={key}>
      <label htmlFor={id}>{label} <output htmlFor={id}>{display}</output></label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-valuetext={display}
        disabled={disabled} onChange={event => onChange({ [key]: event.currentTarget.valueAsNumber })} />
    </div>
  })
}

function FishTraitRange({ label, unit, limits, lower, upper, disabled, onChange }: {
  label: string
  unit: string
  limits: { min: number; max: number; step: number }
  lower: number
  upper: number
  disabled: boolean
  onChange: (end: RangeEnd, value: number) => void
}) {
  const rail = useRef<HTMLDivElement>(null)
  const drag = useRef<{ id: number; end: RangeEnd; offset: number } | null>(null)
  const span = limits.max - limits.min
  const fraction = (value: number) => (value - limits.min) / span
  const display = (value: number) => `${value.toFixed(2)}${unit}`
  const update = (end: RangeEnd, value: number) => {
    const snapped = Number((limits.min + Math.round((value - limits.min) / limits.step) * limits.step).toFixed(2))
    onChange(end, end === 'min' ? Math.max(limits.min, Math.min(upper, snapped)) : Math.min(limits.max, Math.max(lower, snapped)))
  }
  return <div role="group" aria-label={label}>
    <div className="tanks-range-label"><span>{label}</span><output>{display(lower)} – {display(upper)}</output></div>
    <div className="tanks-dual-range" data-overlap={lower === upper} data-disabled={disabled}
      onPointerDown={event => {
        if (disabled || event.button !== 0 || drag.current || !rail.current) return
        const { left, width } = rail.current.getBoundingClientRect()
        const x = event.clientX - left
        const end = x <= width * fraction((lower + upper) / 2) ? 'min' : 'max'
        const distance = x - width * fraction(end === 'min' ? lower : upper)
        const offset = Math.abs(distance) <= 8 ? distance : 0
        drag.current = { id: event.pointerId, end, offset }
        event.currentTarget.querySelector<HTMLInputElement>(`[data-end="${end}"]`)?.focus({ preventScroll: true })
        event.currentTarget.setPointerCapture(event.pointerId)
        if (offset === 0) update(end, limits.min + x / width * span)
      }}
      onPointerMove={event => {
        if (disabled || drag.current?.id !== event.pointerId || !rail.current) return
        const { left, width } = rail.current.getBoundingClientRect()
        update(drag.current.end, limits.min + (event.clientX - left - drag.current.offset) / width * span)
      }}
      onLostPointerCapture={() => { drag.current = null }}
    >
      <div className="tanks-range-rail" ref={rail} aria-hidden="true">
        <span style={{ left: `${fraction(lower) * 100}%`, right: `${(1 - fraction(upper)) * 100}%` }} />
      </div>
      {(['min', 'max'] as const).map(end => {
        const value = end === 'min' ? lower : upper
        return <input key={end} data-end={end} type="range" {...limits} value={value} disabled={disabled}
          aria-label={`${end === 'min' ? 'Minimum' : 'Maximum'} ${label.toLowerCase()}`}
          aria-valuemin={end === 'min' ? limits.min : lower} aria-valuemax={end === 'min' ? upper : limits.max}
          aria-valuetext={display(value)} onChange={event => update(end, event.currentTarget.valueAsNumber)} />
      })}
    </div>
  </div>
}

interface Props {
  sceneRef: RefObject<TanksScene | null>
  paused: boolean
  setPaused: (value: boolean) => void
  maxDepth: number
  setMaxDepth: (value: number) => void
  fishTraits: Readonly<FishTraits>
  onFishTraitsChange: (changes: Partial<FishTraits>) => void
  fallbackEnvironment: boolean
}

export default function SettingsControls({
  sceneRef, paused, setPaused, maxDepth, setMaxDepth,
  fishTraits, onFishTraitsChange, fallbackEnvironment,
}: Props) {
  const [status, setStatus] = useState('')
  const [copyStatus, setCopyStatus] = useState('')
  const [recording, setRecording] = useState(false)
  const [open, setOpen] = useState(false)
  const [performanceSummary, setPerformanceSummary] = useState('')
  const [simulationRate, setSimulationRate] = useState(() => sceneRef.current?.getSimulationRate() ?? 1)
  const [appearance, setAppearance] = useState(() => sceneRef.current?.getAppearance() ?? DEFAULT_APPEARANCE)
  const [renderQuality, setRenderQuality] = useState<RenderQuality>(() => sceneRef.current?.getRenderQuality() ?? DEFAULT_RENDER_QUALITY)
  const [swimPersonality, setSwimPersonality] = useState<Readonly<SwimPersonality>>(
    () => sceneRef.current?.getSwimPersonality() ?? SWIM_PERSONALITY,
  )
  const [strokeBalance, setStrokeBalance] = useState<Readonly<StrokeBalance>>(
    () => sceneRef.current?.getStrokeBalance() ?? STROKE_BALANCE,
  )
  const applyRenderQuality = (changes: Partial<RenderQuality>) => {
    const scene = sceneRef.current
    if (!scene) return
    scene.setRenderQuality(changes)
    setRenderQuality(scene.getRenderQuality())
  }
  const applyAppearance = (changes: Partial<SceneAppearance>) => {
    const scene = sceneRef.current
    if (!scene) return
    scene.setAppearance(changes)
    const settings = scene.getAppearance()
    setAppearance(settings)
    saveAppearance(settings)
  }
  const applySwimPersonality = (changes?: Partial<SwimPersonality>) => {
    const scene = sceneRef.current
    if (!scene) return
    scene.setSwimPersonality(changes ?? SWIM_PERSONALITY)
    const settings = scene.getSwimPersonality()
    setSwimPersonality(settings)
    saveSwimPersonality(changes ? settings : undefined)
  }
  const applyStrokeBalance = (changes: Partial<StrokeBalance>) => {
    const scene = sceneRef.current
    if (!scene) return
    scene.setStrokeBalance(changes)
    const settings = scene.getStrokeBalance()
    setStrokeBalance(settings)
    saveStrokeBalance(settings)
  }
  const copySettings = async () => {
    const values = { appearance, swimPersonality, strokeBalance, fishTraits, maxDepth, renderQuality, simulationRate }
    try {
      await navigator.clipboard.writeText(JSON.stringify(values, null, 2))
      setCopyStatus('Settings copied.')
    } catch {
      setCopyStatus('Couldn’t copy settings. Check your browser’s clipboard permissions.')
    }
  }
  useEffect(() => {
    const scene = sceneRef.current
    if (!import.meta.env.DEV || !open || !scene) return
    let previous = scene.getPerformanceCounters(), previousTime = performance.now()
    const timer = window.setInterval(() => {
      const current = scene.getPerformanceCounters(), now = performance.now()
      const seconds = (now - previousTime) / 1000
      const fps = Math.round((current.frames - previous.frames) / seconds)
      const steps = Math.round((current.steps - previous.steps) / seconds)
      const stepLabel = current.detailedGpu ? 'detailed GPU steps/s' : current.gpu ? 'GPU steps/s submitted' : 'simulation steps/s'
      const elapsed = Math.floor(current.steps / 60)
      const simulationTime = `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, '0')}`
      setPerformanceSummary(`${current.mainFish} fish in the main tank · ${current.fish} total · ${fps} fps · ${steps} ${stepLabel} · ${simulationTime} simulated`)
      previous = current; previousTime = now
    }, 1000)
    return () => window.clearInterval(timer)
  }, [open, sceneRef])
  const save = async (kind: 'opening' | 'thumbnail') => {
    const scene = sceneRef.current
    if (!scene) return
    try {
      setStatus('Saving…')
      const data = kind === 'opening' ? scene.captureFrame(2880, 960) : scene.captureFrame(2560, 1440)
      const image = await (await fetch(data)).blob()
      const result = await fetch(`/__capture/${kind}`, { method: 'POST', headers: { 'Content-Type': 'image/webp' }, body: image })
      if (!result.ok) throw new Error(await result.text())
      setStatus(kind === 'opening' ? 'Opening still saved.' : 'Thumbnail saved.')
    } catch (reason) { setStatus(reason instanceof Error ? reason.message : 'Capture failed.') }
  }
  const record = async () => {
    const scene = sceneRef.current
    if (!scene || recording) return
    setRecording(true); setStatus('Recording…'); setPaused(false)
    try {
      const video = await scene.recordPreview()
      const result = await fetch('/__capture/video', { method: 'POST', headers: { 'Content-Type': video.type }, body: video })
      if (!result.ok) throw new Error(await result.text())
      setStatus('Video saved.')
    } catch (reason) { setStatus(reason instanceof Error ? reason.message : 'Recording failed.') }
    finally { setRecording(false); setPaused(paused) }
  }
  const settings = <details className="tanks-debug tanks-debug-settings"
    onToggle={import.meta.env.DEV ? event => setOpen(event.currentTarget.open) : undefined}>
    <summary className="tanks-overlay-control" aria-label="Settings" title="Settings">
      <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round">
        <path d="M10 2h4l.7 3 1.2.7 3-.9 2 3.5-2.2 2.2v3l2.2 2.2-2 3.5-3-.9-1.2.7-.7 3h-4l-.7-3-1.2-.7-3 .9-2-3.5 2.2-2.2v-3L3.1 8.3l2-3.5 3 .9L9.3 5z" />
        <circle cx="12" cy="12" r="3" />
      </svg>
    </summary>
    <div className="tanks-debug-panel">
      {performanceSummary && <p>{performanceSummary}</p>}
      <div className="tanks-debug-buttons">
        <button type="button" aria-pressed={paused} onClick={() => setPaused(!paused)}>{paused ? 'Resume' : 'Pause'}</button>
        <button type="button" onClick={() => sceneRef.current?.resetView()}>Reset view</button>
        <button type="button" onClick={copySettings}>Copy settings</button>
      </div>
      <p role="status">{copyStatus}</p>
      <fieldset className="tanks-debug-group" disabled={recording}>
        <legend>Water</legend>
        <label>
          Solid sky
          <input type="checkbox" checked={appearance.solidSky} onChange={event => applyAppearance({ solidSky: event.currentTarget.checked })} />
        </label>
        {appearance.solidSky && <label>
          Solid sky color
          <input type="color" value={appearance.solidSkyColor} onChange={event => applyAppearance({ solidSkyColor: event.currentTarget.value })} />
        </label>}
        <AppearanceSliders sliders={WATER_SLIDERS.filter(({ key }) => appearance.solidSky || key !== 'solidSkyExposure')}
          appearance={appearance} disabled={recording} onChange={applyAppearance} />
        <label htmlFor="appearance-waterTint">
          Water tint
          <input id="appearance-waterTint" type="color" value={appearance.waterTint}
            onChange={event => applyAppearance({ waterTint: event.currentTarget.value })} />
        </label>
        <div className="tanks-debug-buttons">
          <button type="button" onClick={() => applyAppearance(WATER_DEFAULTS)}>Reset water</button>
        </div>
      </fieldset>
      <fieldset className="tanks-debug-group" disabled={recording}>
        <legend>Tone and color</legend>
        <label htmlFor="appearance-toneMapping">
          Tone mapping
          <select id="appearance-toneMapping" value={appearance.toneMapping} onChange={event => {
            if (isToneMappingMode(event.currentTarget.value)) applyAppearance({ toneMapping: event.currentTarget.value })
          }}>
            {TONE_MAPPING_MODES.map(mode => <option key={mode}>{mode}</option>)}
          </select>
        </label>
        <AppearanceSliders sliders={TONE_SLIDERS} appearance={appearance} disabled={recording} onChange={applyAppearance} />
        <div className="tanks-debug-buttons">
          <button type="button" onClick={() => applyAppearance(TONE_DEFAULTS)}>Reset tone and color</button>
        </div>
      </fieldset>
      <fieldset className="tanks-debug-group">
        <legend>Swimming behavior</legend>
        {swimControls.map(({ key, label }) => {
          const percent = `${Math.round(swimPersonality[key] * 100)}%`
          return (
            <div key={key}>
              <label htmlFor={`swim-${key}`}>{label} <output htmlFor={`swim-${key}`}>{percent}</output></label>
              <input id={`swim-${key}`} type="range" min="0" max="1" step="0.01" value={swimPersonality[key]} aria-valuetext={percent}
                disabled={recording} onChange={event => applySwimPersonality({ [key]: event.currentTarget.valueAsNumber })} />
            </div>
          )
        })}
        <div className="tanks-debug-buttons">
          <button type="button" disabled={recording} onClick={() => applySwimPersonality()}>Reset defaults</button>
        </div>
      </fieldset>
      <fieldset className="tanks-debug-group">
        <legend>Stroke balance</legend>
        {strokeControls.map(({ key, label, limits }) => {
          const id = `stroke-${key}`
          const percent = `${Math.round(strokeBalance[key] * 100)}%`
          return (
            <div key={key}>
              <label htmlFor={id}>{label} <output htmlFor={id}>{percent}</output></label>
              <input id={id} type="range" {...limits} value={strokeBalance[key]} aria-valuetext={percent}
                disabled={recording} onChange={event => applyStrokeBalance({ [key]: event.currentTarget.valueAsNumber })} />
            </div>
          )
        })}
        <div className="tanks-debug-buttons">
          <button type="button" disabled={recording} onClick={() => applyStrokeBalance(STROKE_BALANCE)}>Reset stroke balance</button>
        </div>
      </fieldset>
      <fieldset className="tanks-debug-group">
        <legend>Fish size and speed</legend>
        <FishTraitRange label="Size" unit="×" limits={FISH_TRAIT_LIMITS.size} lower={fishTraits.minSize} upper={fishTraits.maxSize}
          disabled={recording} onChange={(end, value) => onFishTraitsChange({ [end === 'min' ? 'minSize' : 'maxSize']: value })} />
        <FishTraitRange label="Base speed" unit=" m/s" limits={FISH_TRAIT_LIMITS.speed} lower={fishTraits.minSpeed} upper={fishTraits.maxSpeed}
          disabled={recording} onChange={(end, value) => onFishTraitsChange({ [end === 'min' ? 'minSpeed' : 'maxSpeed']: value })} />
      </fieldset>
      <label htmlFor="max-fish-depth">Maximum swimming depth <output htmlFor="max-fish-depth">{maxDepth.toFixed(1)} m</output></label>
      <input id="max-fish-depth" type="range" min={FISH_DEPTH.min} max={FISH_DEPTH.max} step="0.1" value={maxDepth} onChange={event => setMaxDepth(Number(event.target.value))} />
      <label htmlFor="fish-detail">
        Fish mesh detail
        <select id="fish-detail" value={renderQuality.fishDetail} disabled={recording} onChange={({ target }) => {
          if (isFishMeshDetail(target.value)) applyRenderQuality({ fishDetail: target.value })
        }}>
          {FISH_MESH_DETAILS.map(detail => <option key={detail} value={detail}>{detail[0].toUpperCase() + detail.slice(1)}</option>)}
        </select>
      </label>
      <label htmlFor="render-scale">Render resolution <output htmlFor="render-scale">{Math.round(renderQuality.renderScale * 100)}%</output></label>
      <input id="render-scale" type="range" min={RENDER_SCALE_MIN} max="1" step="0.05" value={renderQuality.renderScale} disabled={recording}
        onChange={event => applyRenderQuality({ renderScale: Number(event.target.value) })} />
      <label htmlFor="reflection-scale">Reflection resolution <output htmlFor="reflection-scale">{Math.round(renderQuality.reflectionScale * 100)}%</output></label>
      <input id="reflection-scale" type="range" min={REFLECTION_SCALE_MIN} max="1" step="0.05" value={renderQuality.reflectionScale} disabled={recording}
        onChange={event => applyRenderQuality({ reflectionScale: Number(event.target.value) })} />
      {import.meta.env.DEV && <div className="tanks-debug-buttons">
        <button type="button" disabled={recording} onClick={() => save('opening')}>Save opening still</button>
        <button type="button" disabled={recording} onClick={() => save('thumbnail')}>Save thumbnail</button>
        <button type="button" disabled={recording} onClick={record}>Record preview</button>
      </div>}
      {fallbackEnvironment && <p>Using the procedural sky.</p>}
      {import.meta.env.DEV && <p role="status">{status}</p>}
    </div>
  </details>
  const nextRate = simulationRate >= MAX_SIMULATION_RATE ? 1 : simulationRate * 2
  return <>
    <button type="button" className="tanks-overlay-control" disabled={recording}
      aria-label={`Simulation speed ${simulationRate}×. Switch to ${nextRate}×`}
      onClick={() => {
        sceneRef.current?.setSimulationRate(nextRate)
        setSimulationRate(nextRate)
      }}>{simulationRate}×</button>
    {settings}
  </>
}
