import {
  ArrowLeft,
  ArrowRight,
  BatteryCharging,
  Camera as CameraIcon,
  CameraOff,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  HeartPulse,
  Navigation,
  Pause,
  Play,
  ScanEye,
  ShieldCheck,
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
import { batteryColor, Chip, FIELD_TONE, Meter, OrderStatusChip, PriorityLabel, Ring, severityColor, StateChip, useAction } from './ui'

const CAMERA_PERIOD_MS = 500

function Section({ title, icon, children, end }: { title: string; icon: ReactNode; children: ReactNode; end?: ReactNode }) {
  return (
    <section className="border-b border-line px-4 py-3 last:border-b-0">
      <h3 className="label mb-2 flex items-center gap-1.5">
        {icon}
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
      <dt className="text-muted">{label}</dt>
      <dd className="text-right font-medium tabular-nums">{children}</dd>
    </div>
  )
}

function Tile({ label, children, sub, color }: { label: string; children: ReactNode; sub?: ReactNode; color?: string }) {
  return (
    <div className="flex min-w-0 flex-col rounded-lg border border-line bg-panel-2 px-2.5 py-2">
      <span className="truncate text-[10.5px] text-muted">{label}</span>
      <span className="text-[17px] leading-6 font-semibold tabular-nums" style={color ? { color } : undefined}>
        {children}
      </span>
      {sub && <span className="truncate text-[10.5px] text-muted">{sub}</span>}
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
    <div className="relative aspect-[4/3] overflow-hidden rounded-lg border border-line bg-black">
      <img
        src={api.cameraUrl(robotId, stamp)}
        alt={t('robot.cameraAlt', { id: robotId })}
        className={`h-full w-full object-cover ${failed ? 'invisible' : ''}`}
        onLoad={() => next(true)}
        onError={() => next(false)}
      />
      {failed ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-xs text-neutral-400">
          <CameraOff size={22} />
          {t('robot.cameraUnavailable')}
        </div>
      ) : (
        <>
          <span className="absolute top-2 left-2 flex items-center gap-1.5 rounded-md bg-black/60 px-2 py-0.5 text-[10px] font-bold tracking-wider text-white uppercase backdrop-blur">
            <span className="live-dot size-1.5 rounded-full bg-red-500 text-red-500" />
            {t('robot.live')}
          </span>
          <span className="absolute right-2 bottom-2 rounded-md bg-black/60 px-2 py-0.5 font-mono text-[10px] text-white/85 backdrop-blur">
            {robotId} · CAM 0
          </span>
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
          {paused ? <Play size={14} /> : <Pause size={14} />}
          {t(paused ? 'robot.resume' : 'robot.pause')}
        </button>
        <button type="button" className="btn px-2" disabled={disabled} onClick={() => void run(() => api.charge(id), () => t('toast.charge', { id }))}>
          <Zap size={14} />
          {t('robot.charge')}
        </button>
        <button
          type="button"
          className="btn btn-danger px-2"
          title={t('robot.faultHint')}
          disabled={disabled}
          onClick={() => void run(() => api.injectFault(id), () => t('toast.fault', { id }))}
        >
          <TriangleAlert size={14} />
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
          <Navigation size={14} />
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
    return <p className="rounded-lg border border-dashed border-line px-3 py-2.5 text-center text-xs text-muted">{t('robot.noMission')}</p>
  }
  return (
    <div className="rounded-lg border border-line bg-panel-2 p-3">
      <div className="mb-2 flex items-center gap-2">
        <span className="font-mono text-xs font-semibold">{robot.orderId}</span>
        {order && <PriorityLabel priority={order.priority} />}
        <span className="flex-1" />
        {order && <OrderStatusChip status={order.status} />}
      </div>
      {order && (
        <div className="flex items-center gap-2 text-xs">
          <span className="min-w-0 flex-1 truncate rounded-md bg-panel px-2 py-1 font-medium">{name(order.source)}</span>
          <ArrowRight size={14} className="shrink-0 text-accent" />
          <span className="min-w-0 flex-1 truncate rounded-md bg-panel px-2 py-1 font-medium">{name(order.destination)}</span>
        </div>
      )}
      <dl className="mt-2">
        <Row label={t('robot.load')}>{robot.load ?? '–'}</Row>
      </dl>
    </div>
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
      <div className="flex items-center gap-2 border-b border-line px-3 py-2.5">
        <button type="button" className="icon-btn size-7" onClick={() => onSelect(null)} title={t('robot.back')} aria-label={t('robot.back')}>
          <ArrowLeft size={15} />
        </button>
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-accent-soft text-accent">
          <Icon size={18} />
        </span>
        <div className="min-w-0 flex-1">
          <h2 className="flex items-center gap-2 text-base leading-tight font-bold">{robot.id}</h2>
          <p className="truncate text-[11px] text-muted">
            {t(`robot.kind.${robot.kind}`)} · {robot.serialNumber}
          </p>
        </div>
        <StateChip state={robot.state} />
        <div className="flex">
          <button type="button" className="cursor-pointer rounded p-1 text-muted hover:text-ink" onClick={() => step(-1)} aria-label={t('robot.prev')} title={t('robot.prev')}>
            <ChevronLeft size={16} />
          </button>
          <button type="button" className="cursor-pointer rounded p-1 text-muted hover:text-ink" onClick={() => step(1)} aria-label={t('robot.next')} title={t('robot.next')}>
            <ChevronRight size={16} />
          </button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <section className="flex gap-3 border-b border-line px-4 py-3">
          <Ring value={battery.soc} color={batteryColor(battery.soc)} size={76} stroke={7} label={t('robot.soc')}>
            <div className="text-center leading-tight">
              <div className="text-base font-bold tabular-nums">{Math.round(battery.soc * 100)}%</div>
              {battery.charging ? <BatteryCharging size={13} className="mx-auto text-good" /> : <div className="text-[9.5px] text-muted">{t('robot.battery.short')}</div>}
            </div>
          </Ring>
          <div className="grid min-w-0 flex-1 grid-cols-2 gap-1.5">
            <Tile label={t('robot.velocity')} sub={safety.speedLimit == null || !Number.isFinite(safety.speedLimit) ? undefined : `${t('robot.speedLimit')} ${formatNumber(safety.speedLimit, 1, ' m/s')}`}>
              {formatNumber(robot.velocity.v, 2)}
              <span className="ml-0.5 text-[11px] font-medium text-muted">m/s</span>
            </Tile>
            <Tile label={t('robot.failureRisk')} color={riskColor} sub={health.component ? tv('component', health.component) : t('robot.healthy')}>
              {formatPercent(health.failureRisk, 1)}
            </Tile>
          </div>
        </section>

        <Section title={t('robot.section.actions')} icon={<Navigation size={12} />}>
          <Actions robot={robot} layout={layout} />
        </Section>

        <Section title={t('robot.section.mission')} icon={<ArrowRight size={12} />}>
          <Mission robot={robot} layout={layout} />
        </Section>

        <Section title={t('robot.section.camera')} icon={<CameraIcon size={12} />}>
          <Camera robotId={robot.id} />
        </Section>

        <Section
          title={t('robot.section.battery')}
          icon={<Zap size={12} />}
          end={
            battery.chargeRecommended ? (
              <Chip color="var(--warning)">{t('robot.chargeRecommended')}</Chip>
            ) : (
              <span className="normal-case tracking-normal text-muted">{t('robot.chargeOk')}</span>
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

        <Section title={t('robot.section.health')} icon={<HeartPulse size={12} />}>
          <div className="mb-1.5">
            <Meter value={health.failureRisk} color={riskColor} label={t('robot.failureRisk')} />
          </div>
          <dl>
            <Row label={t('robot.failureRisk')}>{formatPercent(health.failureRisk, 1)}</Row>
            <Row label={t('robot.component')}>{health.component ? tv('component', health.component) : '–'}</Row>
            <Row label={t('robot.anomaly')}>{formatNumber(health.anomaly, 2)}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.safety')} icon={<ShieldCheck size={12} />} end={<Chip color={FIELD_TONE[safety.field]}>{t(`robot.field.${safety.field}`)}</Chip>}>
          <dl>
            <Row label={t('robot.speedLimit')}>{formatNumber(safety.speedLimit, 2, ' m/s')}</Row>
            <Row label={t('robot.nearestHuman')}>{formatNumber(safety.nearestHuman, 1, ' m')}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.localization')} icon={<Crosshair size={12} />}>
          <div className="mb-1.5">
            <Meter value={localization.confidence ?? 0} color="var(--accent)" label={t('robot.locConfidence')} />
          </div>
          <dl>
            <Row label={t('robot.locConfidence')}>{formatPercent(localization.confidence)}</Row>
            <Row label={t('robot.locError')}>{formatNumber(localization.error == null ? null : localization.error * 100, 1, ' cm')}</Row>
          </dl>
        </Section>

        <Section title={t('robot.section.detections')} icon={<ScanEye size={12} />} end={<span className="badge">{robot.detections.length}</span>}>
          {robot.detections.length === 0 ? (
            <p className="text-xs text-muted">{t('robot.noDetections')}</p>
          ) : (
            <ul className="flex flex-col gap-1">
              {robot.detections.map((d, i) => (
                <li key={i} className="flex items-center gap-2 text-xs tabular-nums">
                  <span className="w-20 font-medium">{tv('cls', d.cls)}</span>
                  <div className="flex-1">
                    <Meter value={d.conf} color="var(--accent)" label={tv('cls', d.cls)} height={4} />
                  </div>
                  <span className="w-9 text-right">{formatPercent(d.conf)}</span>
                  <span className="w-24 text-right text-muted">
                    ({d.x.toFixed(1)}, {d.y.toFixed(1)}) m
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
