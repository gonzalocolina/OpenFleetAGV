import {
  ArrowLeft,
  ArrowRight,
  CameraOff,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Maximize2,
  Minimize2,
  Navigation,
  Pause,
  Play,
  TriangleAlert,
  Zap,
} from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { formatDuration, formatNumber, formatPercent } from '../lib/format'
import { fieldStatus } from '../lib/safety'
import { load, save } from '../lib/storage'
import { usePrefs } from '../prefs'
import type { Layout, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { LidarView } from './LidarView'
import { StationOptions } from './StationOptions'
import { batteryColor, FieldChip, Meter, OrderStatusChip, PriorityLabel, severityColor, StateChip, useAction } from './ui'

const CAMERA_PERIOD_MS = 500

function Section({ title, children, end }: { title: string; children: ReactNode; end?: ReactNode }) {
  return (
    <section className="border-b border-line px-3 py-2 last:border-b-0">
      <h3 className="mb-1.5 flex items-center gap-2 text-[11px] leading-[14px] font-medium text-muted">
        <span className="flex-1">{title}</span>
        {end}
      </h3>
      {children}
    </section>
  )
}

function DiagRow({ label, hint, tone, children }: { label: string; hint: string; tone?: string; children: ReactNode }) {
  return (
    <div className="flex h-[22px] items-center justify-between gap-2 border-b border-line/60" title={hint}>
      <dt className="truncate text-[11px] text-muted">{label}</dt>
      <dd className="shrink-0 text-[12px] text-ink tabular-nums" style={tone ? { color: tone, fontWeight: 500 } : undefined}>
        {children}
      </dd>
    </div>
  )
}

function Camera({ robotId }: { robotId: string }) {
  const { t } = usePrefs()
  const [stamp, setStamp] = useState(() => Date.now())
  const [failed, setFailed] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)

  useEffect(() => () => clearTimeout(timer.current), [])
  useEffect(() => {
    if (!expanded) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopPropagation()
      setExpanded(false)
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [expanded])

  const next = (ok: boolean) => {
    setFailed(!ok)
    clearTimeout(timer.current)
    const poll = () => {
      if (document.hidden) timer.current = setTimeout(poll, CAMERA_PERIOD_MS)
      else setStamp(Date.now())
    }
    timer.current = setTimeout(poll, ok ? CAMERA_PERIOD_MS : 2000)
  }

  const toggle = expanded ? t('robot.camera.shrink') : t('robot.camera.expand')
  const feed = (
    <div className={`relative overflow-hidden border border-line bg-black ${expanded ? 'aspect-[4/3]' : 'aspect-[16/9]'}`}>
      <img
        src={api.cameraUrl(robotId, stamp)}
        alt={t('robot.cameraAlt', { id: robotId })}
        className={`h-full w-full object-cover ${failed ? 'invisible' : ''}`}
        onLoad={() => next(true)}
        onError={() => next(false)}
      />
      {failed ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-[11px] text-neutral-400">
          <CameraOff size={16} />
          {t('robot.cameraUnavailable')}
        </div>
      ) : (
        <>
          <span className="pointer-events-none absolute top-1.5 left-2 font-mono text-[10px] font-medium tracking-[0.06em] text-white/90 uppercase">
            {t('robot.live')}
          </span>
          <span className="pointer-events-none absolute right-2 bottom-1.5 font-mono text-[10px] text-white/75">
            {robotId} · CAM 0
          </span>
        </>
      )}
      <button
        type="button"
        className="absolute top-0 right-0 grid size-6 cursor-pointer place-items-center bg-black/55 text-white/80 hover:bg-black/80 hover:text-white"
        title={toggle}
        aria-label={toggle}
        onClick={() => setExpanded(!expanded)}
      >
        {expanded ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
      </button>
    </div>
  )

  if (!expanded) return feed
  return (
    <>
      <div className="grid aspect-[16/9] place-items-center border border-dashed border-line-strong text-[11px] text-muted">
        {t('robot.camera.expanded')}
      </div>
      <div
        className="fixed inset-0 z-40 grid place-items-center bg-black/75 p-6"
        role="dialog"
        aria-modal="true"
        aria-label={t('robot.section.camera')}
        onClick={() => setExpanded(false)}
      >
        <div className="w-[min(92vw,calc(86vh*4/3))]" onClick={(e) => e.stopPropagation()}>
          {feed}
        </div>
      </div>
    </>
  )
}

function FaultButton({ robotId }: { robotId: string }) {
  const { t } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const { busy, run } = useAction()
  const [armed, setArmed] = useState(false)
  useEffect(() => {
    if (!armed) return
    const timer = setTimeout(() => setArmed(false), 4000)
    return () => clearTimeout(timer)
  }, [armed])
  return (
    <button
      type="button"
      className={`btn w-full justify-start px-2.5 ${
        armed ? '!border-critical !bg-critical !text-white' : 'border-dashed text-ink-2 hover:!border-critical hover:!text-critical'
      }`}
      title={t('robot.faultHint')}
      disabled={!online || busy}
      onClick={() => {
        if (!armed) return setArmed(true)
        setArmed(false)
        void run(() => api.injectFault(robotId), () => t('toast.fault', { id: robotId }))
      }}
    >
      <TriangleAlert size={12} />
      {armed ? t('robot.fault.confirm') : t('robot.fault')}
      <span className="ml-auto text-[11px] font-normal opacity-75">{armed ? t('robot.fault.armed') : t('robot.fault.what')}</span>
    </button>
  )
}

function Actions({
  robot,
  layout,
  picking,
  onPickStation,
}: {
  robot: RobotView
  layout: Layout | null
  picking: boolean
  onPickStation: (done: ((station: string) => void) | null) => void
}) {
  const { t, lang } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const [station, setStation] = useState('')
  const { busy, run } = useAction()
  const disabled = !online || busy
  const paused = robot.state === 'PAUSED'
  const charging = robot.state === 'CHARGING' || robot.battery.charging
  const id = robot.id

  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          className={`btn ${paused ? 'btn-primary' : ''}`}
          disabled={disabled}
          onClick={() =>
            void run(
              () => (paused ? api.resume(id) : api.pause(id)),
              () => t(paused ? 'toast.resumed' : 'toast.paused', { id }),
            )
          }
        >
          {paused ? <Play size={12} /> : <Pause size={12} />}
          {t(paused ? 'robot.resume' : 'robot.pause')}
        </button>
        <button
          type="button"
          className="btn"
          disabled={disabled || charging}
          title={charging ? t('robot.charge.already') : undefined}
          onClick={() => void run(() => api.charge(id), () => t('toast.charge', { id }))}
        >
          <Zap size={12} />
          {t('robot.charge')}
        </button>
      </div>
      <form
        className="flex flex-col gap-1.5"
        onSubmit={(e) => {
          e.preventDefault()
          const target = layout?.stations[station]
          if (!target) return
          const name = lang === 'es' ? target.label_es : target.label_en
          void run(() => api.goto(id, station), () => t('toast.goto', { id, station: name }))
        }}
      >
        <select className="field w-full" aria-label={t('robot.goto')} value={station} onChange={(e) => setStation(e.target.value)}>
          <option value="">{t('robot.selectStation')}</option>
          <StationOptions layout={layout} />
        </select>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            className={`btn ${picking ? 'btn-primary' : ''}`}
            title={t('robot.pickOnMap')}
            aria-pressed={picking}
            disabled={!layout}
            onClick={() => onPickStation(picking ? null : setStation)}
          >
            <Crosshair size={12} />
            {t('robot.pickOnMap.short')}
          </button>
          <button type="submit" className="btn btn-primary" disabled={disabled || !station}>
            <Navigation size={12} />
            {t('robot.go')}
          </button>
        </div>
      </form>
    </div>
  )
}

function Mission({ robot, layout, onOpenOrder }: { robot: RobotView; layout: Layout | null; onOpenOrder: (id: string) => void }) {
  const { t, lang } = usePrefs()
  const order = useDashboard((s) => s.snapshot?.orders.find((o) => o.id === robot.orderId) ?? null)
  const name = (id: string) => {
    const s = layout?.stations[id]
    return s ? (lang === 'es' ? s.label_es : s.label_en) : id
  }
  if (!robot.orderId) {
    return <p className="text-[12px] text-muted">{t('robot.noMission')}</p>
  }
  return (
    <div className="flex flex-col gap-1 text-[12px]">
      <div className="flex items-center gap-2">
        <button
          type="button"
          className="cursor-pointer font-mono text-[11px] font-medium text-accent hover:underline"
          title={t('fleet.openOrder', { id: robot.orderId })}
          onClick={() => onOpenOrder(robot.orderId!)}
        >
          {robot.orderId}
        </button>
        {order && order.priority !== 'normal' && <PriorityLabel priority={order.priority} />}
        <span className="flex-1" />
        {order && <OrderStatusChip status={order.status} />}
      </div>
      <div className="flex items-center justify-between gap-2 text-[12px]">
        {order && (
          <span className="flex min-w-0 items-center gap-1.5 truncate text-ink" title={t('orders.route')}>
            <span className="truncate text-ink-2">{name(order.source)}</span>
            <ArrowRight size={11} className="shrink-0 text-muted" />
            <span className="truncate font-medium">{name(order.destination)}</span>
          </span>
        )}
        <span className="shrink-0 text-[11px] text-muted">
          {t('robot.load')} <span className="ml-1 font-mono text-ink-2">{robot.load ?? '–'}</span>
        </span>
      </div>
    </div>
  )
}

export function RobotPanel({
  robotId,
  layout,
  onSelect,
  picking,
  onPickStation,
  onOpenOrder,
  lidarOnMap,
  onToggleLidarOnMap,
}: {
  robotId: string
  layout: Layout | null
  onSelect: (id: string | null) => void
  picking: boolean
  onPickStation: (done: ((station: string) => void) | null) => void
  onOpenOrder: (id: string) => void
  lidarOnMap: boolean
  onToggleLidarOnMap: () => void
}) {
  const { t, tv } = usePrefs()
  const robot = useDashboard((s) => s.snapshot?.robots.find((r) => r.id === robotId) ?? null)
  const ids = useDashboard((s) => s.snapshot?.robots.map((r) => r.id).join('|') ?? '')
  const [sensorTab, setSensorTab] = useState<'camera' | 'lidar'>(() => {
    const saved = load<string>('robotSensorTab', 'camera')
    return saved === 'lidar' ? 'lidar' : 'camera'
  })
  useEffect(() => save('robotSensorTab', sensorTab), [sensorTab])

  if (!robot) {
    return (
      <div className="p-4 text-center text-[12px] text-muted">
        <button type="button" className="btn mx-auto" onClick={() => onSelect(null)}>
          <ArrowLeft size={13} />
          {t('robot.back')}
        </button>
      </div>
    )
  }

  const list = ids.split('|')
  const at = list.indexOf(robot.id)
  const step = (d: number) => onSelect(list[(at + d + list.length) % list.length])
  const { battery, health, safety, localization } = robot
  const riskColor = severityColor(health.failureRisk, 0.25, 0.6)
  const field = fieldStatus(robot)
  const hasLimit = safety.speedLimit != null && Number.isFinite(safety.speedLimit)
  const people = robot.detections.filter((d) => d.cls === 'person').length
  const reversing = robot.velocity.v < -0.01

  return (
    <div className="flex h-full flex-col">
      {/* 40px inspector header on --chrome */}
      <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line bg-chrome px-2">
        <button type="button" className="icon-btn" onClick={() => onSelect(null)} title={t('robot.back')} aria-label={t('robot.back')}>
          <ArrowLeft size={14} />
        </button>
        <div className="flex min-w-0 flex-1 items-baseline gap-2">
          <h2 className="font-mono text-[13px] font-semibold text-ink">{robot.id}</h2>
          <span className="truncate text-[11px] text-muted">{t(`robot.kind.${robot.kind}`)}</span>
        </div>
        <StateChip state={robot.state} />
        <span className="h-4 w-px bg-line" aria-hidden />
        <div className="flex items-center">
          <button type="button" className="icon-btn" onClick={() => step(-1)} aria-label={t('robot.prev')} title={t('robot.prev')}>
            <ChevronLeft size={14} />
          </button>
          <button type="button" className="icon-btn" onClick={() => step(1)} aria-label={t('robot.next')} title={t('robot.next')}>
            <ChevronRight size={14} />
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {/* Pattern A hero instrument strip: 3 aligned columns with 2px bottom-edge meter */}
        <section className="grid grid-cols-3 divide-x divide-line border-b border-line bg-panel">
          <div className="grid grid-rows-[12px_22px_14px] gap-y-1 px-3 py-2">
            <span className="instrument-label">{t('robot.battery.short')}</span>
            <div
              className="text-[18px] leading-[22px] font-medium text-ink tabular-nums"
              style={
                battery.soc < 0.2
                  ? { color: 'var(--critical)' }
                  : battery.charging
                    ? { color: 'var(--good)' }
                    : undefined
              }
            >
              {formatPercent(battery.soc)}
            </div>
            <div className="flex items-end">
              <Meter value={battery.soc} color={batteryColor(battery.soc, battery.charging)} label={t('robot.soc')} height={2} />
            </div>
          </div>

          <div className="grid grid-rows-[12px_22px_14px] gap-y-1 px-3 py-2">
            <span className="instrument-label">{t('robot.velocity')}</span>
            <div className="flex items-baseline gap-1 text-[18px] leading-[22px] font-medium text-ink tabular-nums">
              <span>{formatNumber(Math.abs(robot.velocity.v), 2)}</span>
              <span className="text-[11px] font-normal text-muted">m/s</span>
            </div>
            <div className="truncate text-[11px] leading-[14px] text-muted">
              {reversing
                ? t('robot.reversing')
                : field === 'clear' || field === 'standby'
                  ? hasLimit
                    ? `≤ ${formatNumber(safety.speedLimit, 1, ' m/s')}`
                    : '–'
                  : <FieldChip robot={robot} />}
            </div>
          </div>

          <div
            className="grid grid-rows-[12px_22px_14px] gap-y-1 px-3 py-2"
            style={health.failureRisk >= 0.6 ? { background: 'var(--alarm-bg)' } : undefined}
          >
            <span className="instrument-label">{t('robot.failureRisk.short')}</span>
            <div
              className="text-[18px] leading-[22px] font-medium text-ink tabular-nums"
              style={health.failureRisk >= 0.25 ? { color: riskColor } : undefined}
            >
              {formatPercent(health.failureRisk, 1)}
            </div>
            <div className="truncate text-[11px] leading-[14px] text-muted">
              {health.component ? tv('component', health.component) : t('robot.healthy')}
            </div>
          </div>
        </section>

        <Section title={t('robot.section.actions')}>
          <Actions robot={robot} layout={layout} picking={picking} onPickStation={onPickStation} />
        </Section>

        <Section title={t('robot.section.mission')}>
          <Mission robot={robot} layout={layout} onOpenOrder={onOpenOrder} />
        </Section>

        {/* Sensors: flat text tabs + 0-radius viewport */}
        <section className="border-b border-line px-3 py-2">
          <div className="mb-1.5 flex h-6 items-stretch gap-3 border-b border-line">
            <div className="flex items-stretch gap-3" role="tablist" aria-label={t('robot.section.sensors')}>
              <button
                type="button"
                role="tab"
                aria-selected={sensorTab === 'camera'}
                className={`relative inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium transition-colors ${
                  sensorTab === 'camera' ? 'text-ink' : 'text-muted hover:text-ink-2'
                }`}
                onClick={() => setSensorTab('camera')}
              >
                {sensorTab === 'camera' && <span className="absolute inset-x-0 bottom-0 h-[2px] bg-ink" />}
                {t('robot.sensor.camera')}
                {robot.detections.length > 0 && <span className="text-muted tabular-nums">{robot.detections.length}</span>}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sensorTab === 'lidar'}
                className={`relative inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium transition-colors ${
                  sensorTab === 'lidar' ? 'text-ink' : 'text-muted hover:text-ink-2'
                }`}
                onClick={() => setSensorTab('lidar')}
              >
                {sensorTab === 'lidar' && <span className="absolute inset-x-0 bottom-0 h-[2px] bg-ink" />}
                {t('robot.sensor.lidar')}
              </button>
            </div>
            <span className="flex-1" />
            <div className="flex items-center text-[11px]">
              {sensorTab === 'camera' ? (
                people > 0 ? (
                  <span className="font-medium text-warning">{t('robot.detections.people', { n: people })}</span>
                ) : null
              ) : (
                <FieldChip robot={robot} />
              )}
            </div>
          </div>

          {sensorTab === 'camera' ? (
            <>
              <Camera robotId={robot.id} />
              {robot.detections.length > 0 && (
                <ul className="mt-2 flex flex-col gap-1">
                  {robot.detections.map((d, i) => (
                    <li key={i} className="flex items-center gap-2 text-[11px] tabular-nums">
                      <span className="w-16 truncate text-ink-2">{tv('cls', d.cls)}</span>
                      <span className="w-9 text-right text-ink">{formatPercent(d.conf)}</span>
                      <div className="w-16 shrink-0">
                        <Meter value={d.conf} color="var(--ink-2)" label={tv('cls', d.cls)} height={2} />
                      </div>
                      <span className="flex-1 text-right font-mono text-[10px] text-muted">
                        {d.x.toFixed(1)}, {d.y.toFixed(1)} m
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <LidarView robot={robot} lidarOnMap={lidarOnMap} onToggleLidarOnMap={onToggleLidarOnMap} />
          )}
        </section>

        {/* Diagnostics: 2-column 22px rows with 1px horizontal rules */}
        <Section
          title={t('robot.section.diagnostics')}
          end={battery.chargeRecommended ? <span className="font-medium text-warning">{t('robot.chargeRecommended')}</span> : undefined}
        >
          <dl className="grid grid-cols-2 gap-x-4">
            <DiagRow label={t('diag.voltage')} hint={t('robot.voltage')}>
              {formatNumber(battery.voltage, 1, ' V')}
            </DiagRow>
            <DiagRow label={t('diag.autonomy')} hint={t('robot.minutes')}>
              {battery.charging ? t('robot.charging') : formatDuration(battery.minutesToEmpty == null ? null : battery.minutesToEmpty * 60)}
            </DiagRow>
            <DiagRow label={t('diag.anomaly')} hint={t('robot.anomaly')} tone={health.anomaly >= 0.4 ? 'var(--warning)' : undefined}>
              {formatNumber(health.anomaly, 2)}
            </DiagRow>
            <DiagRow label={t('diag.speedLimit')} hint={t('robot.speedLimit')}>
              {formatNumber(safety.speedLimit, 2, ' m/s')}
            </DiagRow>
            <DiagRow label={t('diag.nearestHuman')} hint={t('robot.nearestHuman')}>
              {formatNumber(safety.nearestHuman, 1, ' m')}
            </DiagRow>
            <DiagRow label={t('diag.protectiveStops')} hint={t('robot.protectiveStops')}>
              {safety.protectiveStops ?? '–'}
            </DiagRow>
            <DiagRow label={t('diag.locConfidence')} hint={t('robot.locConfidence')}>
              {formatPercent(localization.confidence)}
            </DiagRow>
            <DiagRow label={t('diag.locError')} hint={t('robot.locError')}>
              {formatNumber(localization.error == null ? null : localization.error * 100, 1, ' cm')}
            </DiagRow>
          </dl>
        </Section>

        <Section title={t('robot.section.demo')}>
          <FaultButton robotId={robot.id} />
        </Section>
      </div>
    </div>
  )
}
