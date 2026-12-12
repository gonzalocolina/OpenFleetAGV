# Limitations — what this project is not

OpenFleetAGV is a serious engineering exercise, but it is a simulation. These are the gaps a reviewer
should know about, in rough order of importance.

## Data and sim-to-real

* **All learned models are trained on synthetic data from this simulator** (camera images, telemetry,
  plant demand). The synthetic benchmarks measure how well the pipeline works *inside* the simulation;
  evaluated zero-shot on the 5,097 real warehouse images of LOCO (`scripts/eval_vision_real.py`), the
  shipped detector drops from 0.80 / 0.79 AP (`pallet` / `forklift`) in simulation to **0.019 / 0.042**
  overall and **0.098 / 0.052** on near floor-level objects (**0.101 / 0.058** center-cropped 4:3;
  up from 0.008 / 0.024 and 0.053 / 0.030 after improving synthetic geometry, materials, lighting,
  camera response, reach trucks, stacked pallets, varied camera viewpoints and hard-negative distractors;
  see `src/openfleet/vision/README.md`).
  Closing the gap further would need real labelled images (or at least domain adaptation and real-image
  fine-tuning), real telemetry with failure labels, and real order logs.
* **The renderer is a rasteriser, not a path tracer.** The shaded style has overhead lamps (LED
  battens or high-bay bells, neutral, cool, warm or sodium, some of them off), daylight from
  skylights and as a patch of sun through open dock doors, light that fades up the walls and
  bounces off the floor, overhead shadows from racks and moving actors, ambient occlusion, floors
  of several finishes (polished, sealed or raw concrete, coloured epoxy, worn coating, puddles, oil)
  whose reflections are as strong and as sharp as the finish allows, walls of several builds
  (precast concrete, painted block, sandwich panels) with doors, extinguishers, cabinets, pipes,
  signs, bins and ladders on them, a roof structure (trusses or rafters, purlins, sprinkler lines,
  ducts, cable trays, aisle signs), grime and scuffs, and a camera model: auto exposure, shot and
  read noise, lateral chromatic aberration, bloom and veiling glare, motion blur, vignetting,
  sharpening, JPEG, residual lens distortion and rolling-shutter skew (randomised, and subtle, in
  the training data, with the ground truth warped alike; the live view keeps a clean pinhole
  camera). It still has no real global illumination: light bounces only off the floor, in grey,
  and daylight takes the colour of the lamps. The sun casts no shadows of its own inside its
  patch, the overhead services cast none at all, there is no reflective stretch film or
  transparent material, and the people are simple articulated figures. Without the GPU backend
  the floor mirrors only the roof, not the racks and vehicles.
  Domain randomisation covers part of the rest.
* **Failures are synthetic and gradual.** The degradation simulator produces faults that develop over
  minutes; sudden failures (a cable, a controller) cannot be predicted from telemetry and are not
  modelled. Failure rates are far higher than in a real fleet so that there is something to learn.

## Physics and sensors

* 2D rigid-body kinematics with acceleration limits; no wheel dynamics, suspension, floor slope or
  load sway. Collisions stop the robot instead of producing contact forces.
* The lidar is a perfect 2D plane with Gaussian noise and random dropouts; no multipath, no glass,
  no mixed pixels. Pallets are seen as solid boxes (the goods on them), not as wooden blocks.
* People follow waypoint graphs, stop before walking into machines and step aside; they do not run,
  hide behind racks on purpose, or crouch. Manual forklifts work in their own zone (rack aisles); the
  harder case of forklifts sharing AMR lanes was tried and produced deadlocks this fleet manager does
  not resolve (see `docs/decisions.md` §3b).

## Safety

* The safety scanner is an **emulation** of the logic (speed-dependent fields, protective stop,
  warning slow-down, muting during docking). It is not a safety function and has none of the
  properties of a certified one (dual channel, diagnostics, PL d). The camera is never used as a safety
  sensor: person recall within 3 m is ~0.84 (see `src/openfleet/vision/README.md`).
* **Contacts with people are rare but not excluded.** In the last 48 simulated fleet-hours (288
  robot-hours) of the full-system benchmark there was one: a robot putting a pallet down at a line
  pushed it into a person standing on the drop spot, because the scanner muted the whole drop
  outline. Muting for drops is now limited to mapped structure; that fix has unit tests but has not
  yet been through a full 16-seed run. The bend geometry that caused the earlier contacts (a robot's
  front corner on the inside of a tight turn) is covered by sweeping the footprint along the arc for
  the stopping time; real scanners do this with field sets per steering angle, tuned per site.
  Anything not on the map within 0.5 m beside the body now caps the speed at 0.3 m/s, which cut
  the time robots drive faster than that within 0.5 m of a person from 16.8 to 2.8 s/h, 83 %
  (`docs/decisions.md` §22); what is left is mostly people walking towards the side of a robot
  that is already braking. Slow passes still come down to 12 cm, mostly while docking at a line
  beside its operator.
* "No contact" in a benchmark means none in the scenarios that were run, with the pedestrian and
  forklift behaviour described above.

## Fleet management

* Traffic control is node reservation on a one-way lane graph with conflict zones, atomic critical
  sections at corners and junctions, time-aware route choice, deadlock detection and re-planning.
  It is not a space-time planner that robots follow in time (no SIPP/CBS execution). **A long stall is now rare but
  possible:** in the last benchmark none of the 32 one-hour runs at the nominal load with the
  deployed traffic control (nor any of the 24 under higher load or a lossy network) had a stall
  longer than 5 minutes; the shortest-path variant without atomic sections still had 2 of 16. A
  known cause of earlier ones: a robot standing at a STORE pre-dock node sticks out 0.8 m towards
  the north lane, and a robot coming round the NE corner at a slight angle sees it in its
  straight-ahead corridor and waits, while the robot in the spur waits for the lane node the other
  holds. Turning in place towards the lane (`docs/decisions.md` §19) handles it unless a person stands within the
  robot's turning circle. Checking the corridor along the path instead of the heading was tried
  and made no measurable difference in 8 paired seeds (`docs/decisions.md` §21), so it is an option, not the default.
  Reserving the spur's access node for as long as a robot is in the spur cost ~10 % of deliveries
  and was reverted.
* **The learned dispatcher does not matter in the full simulation**: −1.0 deliveries/h [−2.6, +0.6]
  at the nominal load and 0.0/h [−2.1, +2.4] at the higher load on paired seeds, although it
  halves the lead time in the plant model it was trained on. With a fleet short of robots
  (2 + 1 robots at load 1.0, busy 85–89 %) it delivers 2.5/h fewer [−4.4, −0.8] (`docs/decisions.md` §24). On the floor, waiting for people and
  for other robots dominates the cost the dispatcher can influence.
* The dispatch plant has two fidelities of the **same** order lifecycle. `abstract` is travel on the
  lane graph plus a flat congestion penalty — the plant the checked-in policy was trained on.
  `floor` draws, once per seed, the waits that dominate the full simulation: people on junction
  nodes, a queue behind a long stall, the replan delay after `pathBlocked`, and docking retries at
  about the full-simulation failure rate. Two dispatchers on the same seed see the same schedule.
  It is still a schedule, not the pedestrian physics. A retrain on it did not beat the checked-in
  network (trained on `abstract`), so that network is still the one shipped. Most of its gain in the
  plant comes from a hand-designed prior; learning adds the tail improvement.
* The plant/WMS emulation is simple (Poisson truck arrivals, line consumption, kitting cycles); there is
  no order batching, no time windows from an ERP, no multi-floor or lift.

## Interfaces

* The benchmarks run over an emulated network (latency, jitter, QoS 0 loss, disconnections) on the
  in-process bus, deterministic per seed. They have not been run against a real MQTT broker under
  load, or with real Wi-Fi roaming.
* VDA 5050 v3 coverage is the subset a fleet manager needs for transport with free navigation on a lane
  graph: orders with base/horizon and updates, node actions (`pick`, `drop`, `startCharging`), instant
  actions, state, visualization, connection, factsheet. Not implemented: zones and zone requests,
  corridors negotiation (`edgeRequests`), `responses` topic, trajectories (NURBS), maps distribution.
* **The ROS 2 bridge is experimental.** It exposes lidar, odometry, TF and `cmd_vel` only (no camera,
  loads or docking). slam_toolbox and Nav2 were verified with one robot. The exported Gazebo SDF world loads in Gazebo Sim 10
  but contains static geometry only: no robot model and no `ros_gz` bridge.

## Engineering

* Two halls have been run (`hall_1`, and `hall_2` laid out differently to check that nothing is
  tuned to the first, `docs/decisions.md` §23), each with 8 people and 2 forklifts. Other layouts, more people or
  forklifts sharing robot lanes have not been tried.
* Single process per role, Python everywhere: fine for 6–10 robots at real time on a laptop, not a
  design for hundreds of robots. The fleet manager keeps its state in memory (no database, no HA).
* The dashboard, the HTTP API and the MQTT broker have no authentication. They listen on
  `127.0.0.1` unless told otherwise. Docker Compose publishes port 8000 on the host's loopback
  only; the process inside the image listens on all of its interfaces so that mapping works.
  A browser page on another site cannot open the live WebSocket. See [SECURITY.md](../SECURITY.md).
* A natural-language assistant (LLM with tool calling) was prototyped and intentionally removed — see
  `docs/decisions.md` §8.
