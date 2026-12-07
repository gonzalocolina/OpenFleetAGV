import {
  ArrowLeft,
  ArrowRight,
  BatteryCharging,
  CameraOff,
  ChevronLeft,
  ChevronRight,
  Navigation,
  Pause,
  Play,
  TriangleAlert,
  Zap,
} from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { formatDuration, formatNumber, formatPercent } from '../lib/format'
import { usePrefs } from '../prefs'
import type { Layout, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { KIND_ICON } from './FleetOverview'
import { StationOptions } from './StationOptions'
import { batteryColor, Chip, FieldChip, Meter, OrderStatusChip, PriorityLabel, severityColor, StateChip, useAction } from './ui'

const CAMERA_PERIOD_MS = 500

function Section({ title, children, end }: { title: string; children: ReactNode; end?: ReactNode }) {
  return (
    <section className="border-b border-line px-3 pt-2 pb-3 last:border-b-0">
      <h3 className="label mb-1.5 flex h-5 items-center gap-2">
        <span className="flex-1">{title}</span>
        {end}
      </h3>
      {children}
    </section>
  )
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2 py-[3px] text-xs">
      <dt className="text-ink-2">{label}</dt>
      <dd className="text-right font-mono text-[11.5px] tabular-nums">{children}</dd>
    </div>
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

/** Onboard camera: request the next frame ~500 ms after the previous one arrived or failed. */
function Camera({ robotId }: { robotId: string }) {
  const { t } = usePrefs()
  const [stamp, setStamp] = useState(() => Date.now())
  const [failed, setFailed] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)

  useEffect(() => () => clearTimeout(timer.current), [])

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

  return (
    <div className="relative aspect-[4/3] overflow-hidden border border-line bg-black">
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
    </div>
  )
}

function Actions({ robot, layout }: { robot: RobotView; layout: Layout | null }) {
  const { t, lang } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const [station, setStation] = useState('')
  const { busy, run } = useAction()
  const disabled = !online || busy
  const paused = robot.state === 'PAUSED'
  const id = robot.id

  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-3 gap-1.5">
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
        <button type="button" className="btn px-2" disabled={disabled} onClick={() => void run(() => api.charge(id), () => t('toast.charge', { id }))}>
          <Zap size={13} />
          {t('robot.charge')}
        </button>
        <button
          type="button"
          className="btn btn-danger px-2"
          title={t('robot.faultHint')}
          disabled={disabled}
          onClick={() => void run(() => api.injectFault(id), () => t('toast.fault', { id }))}
        >
          <TriangleAlert size={13} />
          {t('robot.fault')}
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
        <button type="submit" className="btn btn-primary" disabled={disabled || !station}>
          <Navigation size={13} />
          {t('robot.go')}
        </button>
      </form>
    </div>
  )
}

function Mission({ robot, layout }: { robot: RobotView; layout: Layout | null }) {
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
    <dl>
      <Row label={t('orders.id')}>
        <span className="flex items-center justify-end gap-2">
          {order && order.priority !== 'normal' && <PriorityLabel priority={order.priority} />}
          <span className="font-semibold">{robot.orderId}</span>
        </span>
      </Row>
      {order && (
        <>
          <Row label={t('orders.status')}>
            <span className="font-sans">
              <OrderStatusChip status={order.status} />
            </span>
          </Row>
          <Row label={t('orders.route')}>
            <span className="flex items-center justify-end gap-1.5 font-sans text-xs">
              {name(order.source)}
              <ArrowRight size={12} className="text-muted" />
              {name(order.destination)}
            </span>
          </Row>
        </>
      )}
      <Row label={t('robot.load')}>{robot.load ?? '–'}</Row>
    </dl>
  )
}

export function RobotPanel({
  robotId,
  layout,
  onSelect,
}: {
  robotId: string
  layout: Layout | null
  onSelect: (id: string | null) => void
}) {
  const { t, tv } = usePrefs()
  const robot = useDashboard((s) => s.snapshot?.robots.find((r) => r.id === robotId) ?? null)
  const ids = useDashboard((s) => s.snapshot?.robots.map((r) => r.id).join('|') ?? '')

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
            {t(`robot.kind.${robot.kind}`)} · <span className="font-mono">{robot.serialNumber}</span>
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
            sub={safety.speedLimit == null || !Number.isFinite(safety.speedLimit) ? undefined : <span title={t('robot.speedLimit')}>≤ {formatNumber(safety.speedLimit, 1, ' m/s')}</span>}
          >
            {formatNumber(robot.velocity.v, 2)}
            <span className="ml-0.5 font-sans text-[11px] text-muted">m/s</span>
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
          <Actions robot={robot} layout={layout} />
        </Section>

        <Section title={t('robot.section.mission')}>
          <Mission robot={robot} layout={layout} />
        </Section>

        <Section title={t('robot.section.camera')}>
          <Camera robotId={robot.id} />
        </Section>

        <Section
          title={t('robot.section.battery')}
          end={
            battery.chargeRecommended ? (
              <Chip color="var(--warning)">{t('robot.chargeRecommended')}</Chip>
            ) : (
              <span className="font-normal tracking-normal normal-case">{t('robot.chargeOk')}</span>
            )
          }
        >
          <dl>
            <Row label={t('robot.soc')}>{formatPercent(battery.soc)}</Row>
            <Row label={t('robot.voltage')}>{formatNumber(battery.voltage, 1, ' V')}</Row>
            <Row label={t('robot.minutes')}>
              {battery.charging ? t('robot.charging') : formatDuration(battery.minutesToEmpty == null ? null : battery.minutesToEmpty * 60)}
            </Row>
          </dl>
        </Section>

        <Section title={t('robot.section.health')}>
          <div className="mb-1.5">
            <Meter value={health.failureRisk} color={riskColor} label={t('robot.failureRisk')} />
          </div>
          <dl>
            <Row label={t('robot.failureRisk')}>{formatPercent(health.failureRisk, 1)}</Row>
            <Row label={t('robot.component')}>{health.component ? tv('component', health.component) : '–'}</Row>
            <Row label={t('robot.anomaly')}>{formatNumber(health.anomaly, 2)}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.safety')} end={<FieldChip field={safety.field} />}>
          <dl>
            <Row label={t('robot.speedLimit')}>{formatNumber(safety.speedLimit, 2, ' m/s')}</Row>
            <Row label={t('robot.nearestHuman')}>{formatNumber(safety.nearestHuman, 1, ' m')}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.localization')}>
          <div className="mb-1.5">
            <Meter value={localization.confidence ?? 0} color="var(--ink-2)" label={t('robot.locConfidence')} />
          </div>
          <dl>
            <Row label={t('robot.locConfidence')}>{formatPercent(localization.confidence)}</Row>
            <Row label={t('robot.locError')}>{formatNumber(localization.error == null ? null : localization.error * 100, 1, ' cm')}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.detections')} end={<span className="count">{robot.detections.length}</span>}>
          {robot.detections.length === 0 ? (
            <p className="text-xs text-muted">{t('robot.noDetections')}</p>
          ) : (
            <ul className="flex flex-col gap-1">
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
        </Section>
      </div>
    </div>
  )
}
