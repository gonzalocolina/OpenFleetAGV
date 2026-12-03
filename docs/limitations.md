# Limitations — what this project is not

OpenFleetAGV is a serious engineering exercise, but it is a simulation. These are the gaps a reviewer
should know about, in rough order of importance.

## Data and sim-to-real

* **All learned models are trained on synthetic data from this simulator** (camera images, telemetry,
  plant demand). The numbers measure how well the pipeline works *inside* the simulation; they say
  nothing yet about a real camera, real batteries or a real plant. Closing the gap would need real
  labelled images (or at least domain adaptation and real-image fine-tuning), real telemetry with
  failure labels, and real order logs.
* **The renderer is flat-shaded.** Domain randomisation (lighting, colours, noise, blur, camera pose
  jitter) helps, but there is no physically based rendering, no motion blur from vibration, no
  reflective stretch film, no sun through dock doors.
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
  sensor: person recall within 3 m is ~0.77 (see `src/openfleet/vision/README.md`).
* **Contacts with people still happen in the simulation.** In 48 simulated fleet-hours (288 robot-hours) of the full-system
  benchmark there were two, both of the same kind. A robot turned left at ~0.3 m/s on a tight radius
  and drove its front into a person standing just beside its straight protective field. The emulated
  scanner switches fields with speed and watches the outside of a bend, where the rear swings out.
  It does not yet switch fields with the steering angle for the front. A first attempt at that froze
  the fleet whenever a parked cart sat inside a bend, so it was reverted. A real site would tune field
  sets per bend and enforce a larger lateral clearance to people. The closest passes, a few
  centimetres, are below what a real site would accept.
* "No contact" in a benchmark means none in the scenarios that were run, with the pedestrian and
  forklift behaviour described above.

## Fleet management

* Traffic control is node reservation on a one-way lane graph with conflict zones, atomic critical
  sections at corners and junctions, time-aware route choice, deadlock detection and re-planning.
  It is not a space-time planner that robots follow in time (no SIPP/CBS execution). **Some runs
  still stall for a long time:** with the baseline dispatcher, 2 of 16 one-hour runs had a stall
  longer than 5 minutes, and 5 of 16 with the AI dispatcher. The traced causes:
  * a robot backing out of a dead-end spur into a robot that was driving past it. Reserving the
    spur's access node prevents this but cost ~10 % of deliveries, so it was reverted;
  * robots stopped beside people at line-side stations, with others queueing behind.
* **The learned dispatcher does not beat FIFO + nearest robot in the full simulation** (−4.9
  deliveries/h, 95 % interval [−11.7, +1.2] on 16 paired seeds), although it halves the lead time in
  the plant model it was trained on. The plant model has no stalls, and in the full simulation stalls
  decide throughput.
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
  loads or docking). slam_toolbox and Nav2 were verified with one robot. The exported Gazebo SDF world contains static geometry only and
  has not been loaded in a running Gazebo (no GPU on the development machine).

## Engineering

* Single process per role, Python everywhere: fine for 6–10 robots at real time on a laptop, not a
  design for hundreds of robots. The fleet manager keeps its state in memory (no database, no HA).
* The dashboard has no authentication.
* A natural-language assistant (LLM with tool calling) was prototyped and intentionally removed — see
  `docs/decisions.md` §8.
