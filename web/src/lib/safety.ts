import type { RobotState, SafetyField } from '../types'

/** States in which the robot is trying to move, so an occupied protective field is holding it back. */
const IN_MOTION: ReadonlySet<RobotState> = new Set(['MOVING', 'DOCKING', 'WAITING'])

export type FieldStatus = SafetyField | 'standby'

/**
 * The safety field as an operator should read it. The scanner keeps evaluating while the robot
 * stands still, so a robot parked nose-in at a charger reports `protective` (the charger is in
 * the field) although nothing is being stopped: that case is `standby`, not an alarm.
 */
export function fieldStatus(robot: { state: RobotState; safety: { field: SafetyField } }): FieldStatus {
  const { field } = robot.safety
  return field === 'protective' && !IN_MOTION.has(robot.state) ? 'standby' : field
}
