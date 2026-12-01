import { BatteryCharging, CameraOff, Navigation, Pause, Play, TriangleAlert, Zap } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { formatDuration, formatNumber, formatPercent } from '../lib/format'
import { usePrefs } from '../prefs'
import type { Layout, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { StationOptions } from './StationOptions'
import { batteryColor, Chip, FeedbackLine, FIELD_TONE, Meter, severityColor, StateChip, useAction } from './ui'

const CAMERA_PERIOD_MS = 500

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="border-b border-line px-3 py-2">
      <h3 className="section-title">{title}</h3>
      {children}
    </section>
  )
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2 py-px text-xs">
      <dt className="text-muted">{label}</dt>
      <dd className="text-right font-medium tabular-nums">{children}</dd>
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
    <div className="relative aspect-[4/3] overflow-hidden rounded border border-line bg-black">
      <img
        src={api.cameraUrl(robotId, stamp)}
        alt={t('robot.cameraAlt', { id: robotId })}
        className={`h-full w-full object-contain ${failed ? 'invisible' : ''}`}
        onLoad={() => next(true)}
        onError={() => next(false)}
      />
      {failed && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-1 text-xs text-neutral-400">
          <CameraOff size={20} />
          {t('robot.cameraUnavailable')}
        </div>
      )}
    </div>
  )
}

function Actions({ robot, layout }: { robot: RobotView; layout: Layout | null }) {
  const { t, lang } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const [station, setStation] = useState('')
  const { busy, feedback, run } = useAction()
  const disabled = !online || busy
  const paused = robot.state === 'PAUSED'
  const id = robot.id

  return (
    <div className="flex flex-col gap-1.5">
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          className="btn"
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
        <button
          type="button"
          className="btn"
          disabled={disabled}
          onClick={() => void run(() => api.charge(id), () => t('toast.charge', { id }))}
        >
          <Zap size={14} />
          {t('robot.charge')}
        </button>
      </div>
      <button
        type="button"
        className="btn"
        title={t('robot.faultHint')}
        disabled={disabled}
        onClick={() => void run(() => api.injectFault(id), () => t('toast.fault', { id }))}
      >
        <TriangleAlert size={14} />
        {t('robot.fault')}
      </button>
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
      <FeedbackLine feedback={feedback} />
    </div>
  )
}

export function RobotPanel({ robotId, layout }: { robotId: string | null; layout: Layout | null }) {
  const { t, tv } = usePrefs()
  const robot = useDashboard((s) => s.snapshot?.robots.find((r) => r.id === robotId) ?? null)

  if (!robot) return <p className="p-4 text-center text-xs text-muted">{t('robot.none')}</p>

  const { battery, health, safety, localization } = robot
  const riskColor = severityColor(health.failureRisk, 0.25, 0.6)

  return (
    <div className="h-full overflow-y-auto">
      <div className="flex items-center justify-between gap-2 border-b border-line px-3 py-2">
        <div>
          <h2 className="text-lg leading-tight font-bold">{robot.id}</h2>
          <p className="text-[11px] text-muted">
            {t(`robot.kind.${robot.kind}`)} · {robot.manufacturer} · {robot.serialNumber}
          </p>
        </div>
        <StateChip state={robot.state} />
      </div>

      <Section title={t('robot.section.actions')}>
        <Actions robot={robot} layout={layout} />
      </Section>

      <Section title={t('robot.section.status')}>
        <dl>
          <Row label={t('robot.order')}>{robot.orderId ?? '–'}</Row>
          <Row label={t('robot.load')}>{robot.load ?? '–'}</Row>
          <Row label={t('robot.velocity')}>
            {formatNumber(robot.velocity.v, 2, ' m/s')} · {formatNumber(robot.velocity.w, 2, ' rad/s')}
          </Row>
        </dl>
      </Section>

      <Section title={t('robot.section.camera')}>
        <Camera robotId={robot.id} />
      </Section>

      <Section title={t('robot.section.battery')}>
        <dl>
          <Row label={t('robot.soc')}>
            <span className="inline-flex items-center gap-1">
              {battery.charging && <BatteryCharging size={13} aria-label={t('robot.charging')} />}
              {formatPercent(battery.soc)}
            </span>
          </Row>
          <Meter value={battery.soc} color={batteryColor(battery.soc)} label={t('robot.soc')} />
          <Row label={t('robot.voltage')}>{formatNumber(battery.voltage, 1, ' V')}</Row>
          <Row label={t('robot.minutes')}>
            {battery.charging
              ? t('robot.charging')
              : formatDuration(battery.minutesToEmpty == null ? null : battery.minutesToEmpty * 60)}
          </Row>
        </dl>
        <p className={`mt-0.5 text-xs ${battery.chargeRecommended ? 'font-semibold' : 'text-muted'}`}>
          {battery.chargeRecommended ? `⚠ ${t('robot.chargeRecommended')}` : t('robot.chargeOk')}
        </p>
      </Section>

      <Section title={t('robot.section.health')}>
        <dl>
          <Row label={t('robot.failureRisk')}>{formatPercent(health.failureRisk, 1)}</Row>
          <Meter value={health.failureRisk} color={riskColor} label={t('robot.failureRisk')} />
          <Row label={t('robot.component')}>{health.component ? tv('component', health.component) : '–'}</Row>
          <Row label={t('robot.anomaly')}>{formatNumber(health.anomaly, 2)}</Row>
        </dl>
      </Section>

      <Section title={t('robot.section.safety')}>
        <dl>
          <Row label={t('robot.field')}>
            <Chip color={FIELD_TONE[safety.field]}>{t(`robot.field.${safety.field}`)}</Chip>
          </Row>
          <Row label={t('robot.speedLimit')}>{formatNumber(safety.speedLimit, 2, ' m/s')}</Row>
          <Row label={t('robot.nearestHuman')}>{formatNumber(safety.nearestHuman, 1, ' m')}</Row>
        </dl>
      </Section>

      <Section title={t('robot.section.localization')}>
        <dl>
          <Row label={t('robot.locError')}>{formatNumber(localization.error * 100, 1, ' cm')}</Row>
          <Row label={t('robot.locConfidence')}>{formatPercent(localization.confidence)}</Row>
        </dl>
      </Section>

      <Section title={t('robot.section.detections')}>
        {robot.detections.length === 0 ? (
          <p className="text-xs text-muted">{t('robot.noDetections')}</p>
        ) : (
          <ul>
            {robot.detections.map((d, i) => (
              <li key={i} className="flex justify-between gap-2 py-px text-xs tabular-nums">
                <span className="font-medium">{tv('cls', d.cls)}</span>
                <span className="text-muted">
                  ({d.x.toFixed(1)}, {d.y.toFixed(1)}) m · {formatPercent(d.conf)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Section>
    </div>
  )
}
