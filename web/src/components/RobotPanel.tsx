import {
  ArrowLeft,
  ArrowRight,
  BatteryCharging,
  Camera as CameraIcon,
  CameraOff,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Maximize2,
  Minimize2,
  Navigation,
  Pause,
  Play,
  Radar,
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
import { KIND_ICON } from './FleetOverview'
import { LidarView } from './LidarView'
import { StationOptions } from './StationOptions'
import { batteryColor, Chip, FieldChip, Meter, OrderStatusChip, PriorityLabel, severityColor, StateChip, useAction } from './ui'

const CAMERA_PERIOD_MS = 500

function Section({ title, children, end }: { title: string; children: ReactNode; end?: ReactNode }) {
  return (
    <section className="border-b border-line px-3 pt-1.5 pb-2.5 last:border-b-0">
      <h3 className="label mb-1 flex h-5 items-center gap-2">
        <span className="flex-1">{title}</span>
        {end}
      </h3>
      {children}
    </section>
  )
}

/** One cell of the readout strip under the robot header. */
function Readout({ label, children, sub, color }: { label: string; children: ReactNode; sub?: ReactNode; color?: string }) {
  return (
    <div className="flex min-w-0 flex-col bg-panel px-3 py-2">
      <span className="label truncate">{label}</span>
      <span className="font-mono text-[18px] leading-7 font-medium tabular-nums" style={color ? { color } : undefined}>
        {children}
      </span>
      {sub && <span className="truncate text-[11px] text-muted">{sub}</span>}
    </div>
  )
}

/** One figure of the diagnostics grid: label over value. */
function Metric({ label, hint, children }: { label: string; hint: string; children: ReactNode }) {
  return (
    <div className="min-w-0 bg-panel px-2.5 py-1.5" title={hint}>
      <dt className="truncate text-[11px] text-muted">
        {label}
      </dt>
      <dd className="truncate font-mono text-[12px] font-medium tabular-nums">
        {children}
      </dd>
    </div>
  )
}

/** Onboard camera: request the next frame ~500 ms after the previous one arrived or failed. */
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
      // Do not keep the backend rendering frames nobody sees.
      if (document.hidden) timer.current = setTimeout(poll, CAMERA_PERIOD_MS)
      else setStamp(Date.now())
    }
    timer.current = setTimeout(poll, ok ? CAMERA_PERIOD_MS : 2000)
  }

  const toggle = expanded ? t('robot.camera.shrink') : t('robot.camera.expand')
  // One <img> only: the enlarged view moves the same feed instead of polling a second one.
  const feed = (
    // Inline the frame is cropped a little top and bottom (ceiling and floor) to leave room for diagnostics.
    <div className={`relative overflow-hidden border border-line bg-black ${expanded ? 'aspect-[4/3]' : 'aspect-[16/10]'}`}>
      <img
        src={api.cameraUrl(robotId, stamp)}
        alt={t('robot.cameraAlt', { id: robotId })}
        className={`h-full w-full object-cover ${failed ? 'invisible' : ''}`}
        onLoad={() => next(true)}
        onError={() => next(false)}
      />
      {failed ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-xs text-neutral-400">
          <CameraOff size={18} />
          {t('robot.cameraUnavailable')}
        </div>
      ) : (
        <>
          <span className="absolute top-0 left-0 flex items-center gap-1.5 bg-black/75 px-2 py-1 font-mono text-[10px] font-medium tracking-wider text-white uppercase">
            <span className="live-dot size-1.5 bg-[#e5484d]" />
            {t('robot.live')}
          </span>
          <span className="absolute right-0 bottom-0 bg-black/75 px-2 py-1 font-mono text-[10px] text-white/80">{robotId} · CAM 0</span>
        </>
      )}
      <button
        type="button"
        className="absolute top-0 right-0 grid size-7 cursor-pointer place-items-center bg-black/75 text-white/80 hover:text-white"
        title={toggle}
        aria-label={toggle}
        onClick={() => setExpanded(!expanded)}
      >
        {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
      </button>
    </div>
  )

  if (!expanded) return feed
  return (
    <>
      <div className="grid aspect-[16/10] place-items-center border border-dashed border-line-strong text-xs text-muted">{t('robot.camera.expanded')}</div>
      <div
        className="fixed inset-0 z-40 grid place-items-center bg-black/70 p-6"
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

/** Demo-only fault injection, kept apart from the operational actions and armed by a first click. */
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
      className={`btn w-full justify-start border-dashed px-2 ${armed ? '!border-critical !bg-critical !text-white' : 'text-ink-2 hover:!border-critical hover:!text-critical'}`}
      title={t('robot.faultHint')}
      disabled={!online || busy}
      onClick={() => {
        if (!armed) return setArmed(true)
        setArmed(false)
        void run(() => api.injectFault(robotId), () => t('toast.fault', { id: robotId }))
      }}
    >
      <TriangleAlert size={13} />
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
          className={`btn px-2 ${paused ? 'btn-primary' : ''}`}
          disabled={disabled}
          onClick={() =>
            void run(
              () => (paused ? api.resume(id) : api.pause(id)),
              () => t(paused ? 'toast.resumed' : 'toast.paused', { id }),
            )
          }
        >
          {paused ? <Play size={13} /> : <Pause size={13} />}
          {t(paused ? 'robot.resume' : 'robot.pause')}
        </button>
        <button
          type="button"
          className="btn px-2"
          // Already on the charger: a second charge order would do nothing. The state itself is in the header.
          disabled={disabled || charging}
          title={charging ? t('robot.charge.already') : undefined}
          onClick={() => void run(() => api.charge(id), () => t('toast.charge', { id }))}
        >
          <Zap size={13} />
          {t('robot.charge')}
        </button>
      </div>
      <form
        className="flex gap-1.5"
        onSubmit={(e) => {
          e.preventDefault()
          const target = layout?.stations[station]
          if (!target) return
          const name = lang === 'es' ? target.label_es : target.label_en
          void run(() => api.goto(id, station), () => t('toast.goto', { id, station: name }))
        }}
      >
        <select className="field flex-1" aria-label={t('robot.goto')} value={station} onChange={(e) => setStation(e.target.value)}>
          <option value="">{t('robot.selectStation')}</option>
          <StationOptions layout={layout} />
        </select>
        <button
          type="button"
          className={`btn shrink-0 px-2 ${picking ? 'btn-primary' : ''}`}
          title={t('robot.pickOnMap')}
          aria-pressed={picking}
          disabled={!layout}
          onClick={() => onPickStation(picking ? null : setStation)}
        >
          <Crosshair size={13} />
          {t('robot.pickOnMap.short')}
        </button>
        <button type="submit" className="btn btn-primary" disabled={disabled || !station}>
          <Navigation size={13} />
          {t('robot.go')}
        </button>
      </form>
    </div>
  )
}

/** Order, status, route and load in two lines. */
function Mission({ robot, layout, onOpenOrder }: { robot: RobotView; layout: Layout | null; onOpenOrder: (id: string) => void }) {
  const { t, lang } = usePrefs()
  const order = useDashboard((s) => s.snapshot?.orders.find((o) => o.id === robot.orderId) ?? null)
  const name = (id: string) => {
    const s = layout?.stations[id]
    return s ? (lang === 'es' ? s.label_es : s.label_en) : id
  }
  if (!robot.orderId) {
    return <p className="text-xs text-muted">{t('robot.noMission')}</p>
  }
  return (
    <div className="flex flex-col gap-1 text-xs">
      <div className="flex h-5 items-center gap-2">
        {order && order.priority !== 'normal' && <PriorityLabel priority={order.priority} />}
        <button
          type="button"
          className="cursor-pointer font-mono text-[12px] font-semibold text-accent hover:underline"
          title={t('fleet.openOrder', { id: robot.orderId })}
          onClick={() => onOpenOrder(robot.orderId!)}
        >
          {robot.orderId}
        </button>
        <span className="flex-1" />
        {order && <OrderStatusChip status={order.status} />}
      </div>
      <div className="flex h-5 items-center gap-1.5">
        {order && (
          <span className="flex min-w-0 items-center gap-1.5 truncate" title={t('orders.route')}>
            {name(order.source)}
            <ArrowRight size={12} className="shrink-0 text-muted" />
            {name(order.destination)}
          </span>
        )}
        <span className="flex-1" />
        <span className="shrink-0 text-muted">{t('robot.load')}</span>
        <span className="shrink-0 font-mono text-[11.5px]">{robot.load ?? '–'}</span>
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
      <div className="p-4 text-center text-xs text-muted">
        <button type="button" className="btn mx-auto" onClick={() => onSelect(null)}>
          <ArrowLeft size={14} />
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
  const Icon = KIND_ICON[robot.kind]
  const field = fieldStatus(robot)
  const hasLimit = safety.speedLimit != null && Number.isFinite(safety.speedLimit)
  const people = robot.detections.filter((d) => d.cls === 'person').length
  const reversing = robot.velocity.v < -0.01

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-center gap-2 border-b border-line pr-2 pl-1.5">
        <button type="button" className="icon-btn" onClick={() => onSelect(null)} title={t('robot.back')} aria-label={t('robot.back')}>
          <ArrowLeft size={15} />
        </button>
        <Icon size={16} className="shrink-0 text-muted" />
        <div className="min-w-0 flex-1 leading-tight">
          <h2 className="font-mono text-[15px] font-semibold">{robot.id}</h2>
          <p className="truncate text-[11px] text-muted">
            {t(`robot.kind.${robot.kind}`)}
            {robot.serialNumber !== robot.id && (
              <>
                {' · '}
                <span className="font-mono">{robot.serialNumber}</span>
              </>
            )}
          </p>
        </div>
        <StateChip state={robot.state} />
        <div className="ml-1 flex border-l border-line pl-1">
          <button type="button" className="icon-btn" onClick={() => step(-1)} aria-label={t('robot.prev')} title={t('robot.prev')}>
            <ChevronLeft size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={() => step(1)} aria-label={t('robot.next')} title={t('robot.next')}>
            <ChevronRight size={15} />
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <section className="grid grid-cols-3 gap-px border-b border-line bg-line">
          <Readout
            label={t('robot.battery.short')}
            color={battery.soc < 0.2 ? 'var(--critical)' : undefined}
            sub={
              <span className="mt-1 flex items-center gap-1.5">
                <Meter value={battery.soc} color={batteryColor(battery.soc)} label={t('robot.soc')} height={3} />
                {battery.charging && <BatteryCharging size={12} className="shrink-0 text-good" aria-label={t('robot.charging')} />}
              </span>
            }
          >
            {Math.round(battery.soc * 100)}
            <span className="ml-0.5 font-sans text-[11px] text-muted">%</span>
          </Readout>
          <Readout
            label={t('robot.velocity')}
            sub={
              // The safety field is what limits the speed: show it here, not at the bottom of the panel.
              // A field occupied while parked (standby) limits nothing: show the speed limit instead.
              field === 'clear' || field === 'standby' ? (
                hasLimit ? <span title={t('robot.speedLimit')}>≤ {formatNumber(safety.speedLimit, 1, ' m/s')}</span> : undefined
              ) : (
                <span className="mt-0.5 inline-flex">
                  <FieldChip robot={robot} />
                </span>
              )
            }
          >
            {/* Negative speed is reversing (backing onto a load), not a sensor glitch: say so. */}
            {formatNumber(Math.abs(robot.velocity.v), 2)}
            <span className="ml-0.5 font-sans text-[11px] text-muted">m/s</span>
            {reversing && <span className="ml-1.5 font-sans text-[11px] font-medium text-ink-2">{t('robot.reversing')}</span>}
          </Readout>
          <Readout
            label={t('robot.failureRisk')}
            color={health.failureRisk >= 0.25 ? riskColor : undefined}
            sub={health.component ? tv('component', health.component) : t('robot.healthy')}
          >
            {formatPercent(health.failureRisk, 1)}
          </Readout>
        </section>

        <Section title={t('robot.section.actions')}>
          <Actions robot={robot} layout={layout} picking={picking} onPickStation={onPickStation} />
        </Section>

        <Section title={t('robot.section.mission')}>
          <Mission robot={robot} layout={layout} onOpenOrder={onOpenOrder} />
        </Section>

        {/* Onboard sensors (camera and 2D lidar) share one slot so diagnostics stay above the fold. */}
        <section className="border-b border-line px-3 pt-1.5 pb-2.5 last:border-b-0">
          <div className="mb-1.5 flex h-6 items-center gap-2">
            <div className="inline-flex border border-line-strong bg-panel-2" role="tablist" aria-label={t('robot.section.sensors')}>
              <button
                type="button"
                role="tab"
                aria-selected={sensorTab === 'camera'}
                className={`inline-flex h-5.5 cursor-pointer items-center gap-1.5 px-2 text-[11px] font-medium transition-colors ${
                  sensorTab === 'camera' ? 'bg-panel-3 text-ink' : 'text-muted hover:text-ink'
                }`}
                onClick={() => setSensorTab('camera')}
              >
                <CameraIcon size={12} />
                {t('robot.sensor.camera')}
                {robot.detections.length > 0 && <span className="count">{robot.detections.length}</span>}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sensorTab === 'lidar'}
                className={`inline-flex h-5.5 cursor-pointer items-center gap-1.5 border-l border-line-strong px-2 text-[11px] font-medium transition-colors ${
                  sensorTab === 'lidar' ? 'bg-panel-3 text-ink' : 'text-muted hover:text-ink'
                }`}
                onClick={() => setSensorTab('lidar')}
              >
                <Radar size={12} />
                {t('robot.sensor.lidar')}
              </button>
            </div>
            <span className="flex-1" />
            {sensorTab === 'camera' ? (
              people > 0 ? (
                <Chip color="var(--warning)" strong>
                  {t('robot.detections.people', { n: people })}
                </Chip>
              ) : null
            ) : (
              <FieldChip robot={robot} />
            )}
          </div>
          {sensorTab === 'camera' ? (
            <>
              <Camera robotId={robot.id} />
              {robot.detections.length > 0 && (
                <ul className="mt-2 flex flex-col gap-1">
                  {robot.detections.map((d, i) => (
                    <li key={i} className="flex items-center gap-2 text-xs tabular-nums">
                      <span className="w-20 text-ink-2">{tv('cls', d.cls)}</span>
                      <div className="flex-1">
                        <Meter value={d.conf} color="var(--ink-2)" label={tv('cls', d.cls)} height={3} />
                      </div>
                      <span className="w-9 text-right font-mono text-[11px]">{formatPercent(d.conf)}</span>
                      <span className="w-24 text-right font-mono text-[11px] text-muted">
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

        <Section
          title={t('robot.section.diagnostics')}
          end={battery.chargeRecommended ? <Chip color="var(--warning)">{t('robot.chargeRecommended')}</Chip> : undefined}
        >
          <dl className="-mx-3 -mb-2.5 grid grid-cols-3 gap-px border-t border-line bg-line">
            <Metric label={t('diag.voltage')} hint={t('robot.voltage')}>
              {formatNumber(battery.voltage, 1, ' V')}
            </Metric>
            <Metric label={t('diag.autonomy')} hint={t('robot.minutes')}>
              {battery.charging ? t('robot.charging') : formatDuration(battery.minutesToEmpty == null ? null : battery.minutesToEmpty * 60)}
            </Metric>
            <Metric label={t('diag.anomaly')} hint={t('robot.anomaly')}>
              {formatNumber(health.anomaly, 2)}
            </Metric>
            <Metric label={t('diag.speedLimit')} hint={t('robot.speedLimit')}>
              {formatNumber(safety.speedLimit, 2, ' m/s')}
            </Metric>
            <Metric label={t('diag.nearestHuman')} hint={t('robot.nearestHuman')}>
              {formatNumber(safety.nearestHuman, 1, ' m')}
            </Metric>
            <Metric label={t('diag.protectiveStops')} hint={t('robot.protectiveStops')}>
              {safety.protectiveStops ?? '–'}
            </Metric>
            <Metric label={t('diag.locConfidence')} hint={t('robot.locConfidence')}>
              {formatPercent(localization.confidence)}
            </Metric>
            <Metric label={t('diag.locError')} hint={t('robot.locError')}>
              {formatNumber(localization.error == null ? null : localization.error * 100, 1, ' cm')}
            </Metric>
            <Metric label={t('diag.field')} hint={t('robot.field')}>
              <span className="font-sans">
                <FieldChip robot={robot} />
              </span>
            </Metric>
          </dl>
        </Section>

        <Section title={t('robot.section.demo')}>
          <FaultButton robotId={robot.id} />
        </Section>
      </div>
    </div>
  )
}
