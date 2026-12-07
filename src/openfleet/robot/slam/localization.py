"""Localisation on a saved occupancy map: Monte Carlo localisation plus scan matching.

Robustness rules for a plant with unmapped pallets and people: the filter and the
scan matcher only act when the robot has moved, very short returns and returns far
from any mapped obstacle are left out, corrections are bounded, and the tracked pose
is only abandoned after a sustained disagreement *while moving*, for a pose that
explains the scan clearly better.

Three regimes:

* **global search** - when the pose is unknown (or the robot has evidently been moved)
  every free position and heading is scored against one scan on a coarse grid, a few
  heading slices per call so that no single update stalls. The best distinct poses are
  refined and become particle clusters.
* **converging** - a particle filter (odometry motion model, likelihood-field sensor
  model, low-variance resampling) discards the wrong hypotheses as the robot moves.
* **tracking** - a small particle filter monitors the pose while a Gauss-Newton scan
  match against the map provides the centimetre-level estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D, clamp, wrap_angle
from openfleet.robot.slam.grid import LikelihoodField, scan_to_points
from openfleet.robot.slam.map_io import GridMap, load_map
from openfleet.robot.slam.scan_matcher import MatchResult, refine


@dataclass
class LocalizerConfig:
    # particle filter
    particles: int = 250  # tracking
    max_particles: int = 2000  # while several hypotheses are alive
    beams: int = 60
    sigma_hit: float = 0.12
    z_rand: float = 0.08
    temperature: float = 0.2  # neighbouring beams are not independent
    update_distance: float = 0.1  # motion needed before the filter looks at a new scan
    update_angle: float = 0.1  # rad
    min_range: float = 0.5  # shorter returns are almost always unmapped objects
    max_range: float = 19.5  # sensor reach minus a margin: returns at the limit are biased short
    # Nearby clutter matches any tight spot of the map, so only longer returns count as
    # evidence about *where* the robot is (lost detection and global search).
    evidence_range: float = 1.0
    skip_dist: float = 0.5  # tracking: returns this far from the map are ignored
    # scan-matching refinement
    match_points: int = 180
    match_iterations: int = 6
    match_gate: float = 0.3  # returns used by the matcher lie this close to the map
    min_match_points: int = 30
    # Below this share of explained beams the scan is not trusted to correct the pose: matching
    # on clutter can drag the estimate along a corridor, which is far worse than dead reckoning.
    match_quality: float = 0.6
    max_correction: float = 0.15  # m per update, plus 5 % of the distance since the last match
    max_correction_angle: float = math.radians(5.0)
    init_correction: float = 0.5  # m, right after a pose was given or found
    # lost detection: share of beams that end close to a mapped obstacle
    inlier_dist: float = 0.15
    lost_quality: float = 0.65  # a snapped-on wrong pose still explains about half the beams
    lost_updates: int = 15  # consecutive motion updates below `lost_quality` ...
    lost_travel: float = 1.5  # ... covering this much motion (m, 1 rad counts as 1 m) ...
    lost_time: float = 3.0  # ... and lasting this long (s)
    min_beams: int = 60  # fewer usable returns are no evidence either way
    accept_score: float = 0.55  # to replace a tracked pose, a search result needs this likelihood
    accept_margin: float = 0.15  # and must beat the tracked pose by this much
    # global search
    search_step: float = 0.25
    search_angle: float = math.radians(4.0)
    search_beams: int = 40
    search_sigma: float = 0.25
    search_slices_per_update: int = 6
    search_hypotheses: int = 40
    search_refines_per_update: int = 3


class _SearchSpace:
    """Candidate positions and a padded score grid, shared by all localisers on one map."""

    def __init__(self, grid: GridMap, field: LikelihoodField, cfg: LocalizerConfig) -> None:
        res = grid.resolution
        radius = int(round(0.25 / res))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        standable = cv2.erode(grid.free.astype(np.uint8), disk).astype(bool)
        stride = max(1, int(round(cfg.search_step / res)))
        rows, cols = np.nonzero(standable[::stride, ::stride])
        self.rows, self.cols = rows * stride, cols * stride
        self.positions = grid.cell_to_world(self.rows, self.cols)
        self.pad = int(math.ceil(20.0 / res)) + 2
        scores = np.exp(-0.5 * (field.dist / cfg.search_sigma) ** 2).astype(np.float32)
        self.scores = np.pad(scores, self.pad)
        self.width = self.scores.shape[1]
        self.base = ((self.rows + self.pad) * self.width + (self.cols + self.pad)).astype(np.int64)


class _GlobalSearch:
    """Exhaustive search of one scan over the map, executed in small slices."""

    def __init__(self, space: _SearchSpace, points: np.ndarray, odom: Pose2D, cfg: LocalizerConfig) -> None:
        self.space, self.cfg, self.odom = space, cfg, odom
        self.points = points
        sub = points[np.linspace(0, len(points) - 1, min(cfg.search_beams, len(points))).astype(int)]
        self.sub = sub
        self.thetas = np.arange(-math.pi, math.pi, cfg.search_angle)
        self.scores = np.zeros((len(self.thetas), len(space.base)), np.float32)
        self.next = 0
        self.pending: list[Pose2D] | None = None  # candidates still to be refined
        self.scored: list[tuple[float, Pose2D]] = []

    def step(self, resolution: float) -> bool:
        """Evaluate a few heading slices; True when the whole space has been covered."""
        flat = self.space.scores.ravel()
        end = min(self.next + self.cfg.search_slices_per_update, len(self.thetas))
        for i in range(self.next, end):
            c, s = math.cos(self.thetas[i]), math.sin(self.thetas[i])
            dx = np.round((c * self.sub[:, 0] - s * self.sub[:, 1]) / resolution).astype(np.int64)
            dy = np.round((s * self.sub[:, 0] + c * self.sub[:, 1]) / resolution).astype(np.int64)
            offsets = np.clip(dy, -self.space.pad, self.space.pad) * self.space.width
            offsets += np.clip(dx, -self.space.pad, self.space.pad)
            total = np.zeros(len(self.space.base), np.float32)
            for off in offsets:
                total += flat.take(self.space.base + off)
            self.scores[i] = total / len(offsets)
        self.next = end
        return end >= len(self.thetas)

    def candidates(self) -> list[Pose2D]:
        """The best distinct poses (non-maximum suppression over 1 m / 30 deg)."""
        flat = self.scores.ravel()
        k = min(20000, flat.size)
        top = np.argpartition(flat, -k)[-k:]
        top = top[np.argsort(flat[top])[::-1]]
        it, ip = np.unravel_index(top, self.scores.shape)
        chosen: list[Pose2D] = []
        xy, th = self.space.positions[ip], self.thetas[it]
        alive = np.ones(len(top), bool)
        while alive.any() and len(chosen) < self.cfg.search_hypotheses:
            j = int(np.argmax(alive))
            chosen.append(Pose2D(float(xy[j, 0]), float(xy[j, 1]), float(th[j])))
            near = (np.hypot(*(xy - xy[j]).T) < 1.0) & (np.abs(wrap_angle(th - th[j])) < math.radians(30))
            alive &= ~near
        return chosen


class Localizer:
    """Estimate the robot pose in a map from odometry and lidar scans.

    `update` returns `(pose, covariance, confidence)`. With `initial_pose=None` the
    localiser starts with a global search; until the first hypothesis exists the
    returned pose is meaningless and the confidence is 0.
    """

    name = "mcl"

    def __init__(
        self,
        map: GridMap | str | Path,
        initial_pose: Pose2D | None = None,
        seed: int = 0,
        config: LocalizerConfig | None = None,
        initial_std: tuple[float, float] = (0.2, math.radians(6.0)),
    ) -> None:
        self.map = map if isinstance(map, GridMap) else load_map(map)
        self.config = config or LocalizerConfig()
        self.rng = np.random.default_rng(seed)
        if "field" not in self.map.cache:
            self.map.cache["field"] = LikelihoodField.from_map(self.map, max_dist=1.0)
        self.field: LikelihoodField = self.map.cache["field"]
        self.pose = initial_pose or Pose2D()
        self.covariance = np.diag([100.0, 100.0, 10.0])
        self.confidence = 0.0
        self.quality = 0.0
        self.mode = "global"
        self.recoveries = 0  # searches started because the pose looked wrong
        self.relocations = 0  # searches whose result replaced the tracked pose
        self._odom: Pose2D | None = None
        self._moved = np.zeros(2)  # motion since the last filter update
        self._unmatched = np.zeros(2)  # motion since the last scan match
        self._forced_updates = 3
        self._anchored = False  # there is a pose worth defending
        self._holding = False  # relocating: keep reporting dead reckoning until converged
        self._clear_evidence()
        self._search: _GlobalSearch | None = None
        self.particles = np.zeros((0, 3))
        self.weights = np.zeros(0)
        if initial_pose is not None:
            self.reset(initial_pose, initial_std)

    # ------------------------------------------------------------------ control
    def reset(self, pose: Pose2D, std: tuple[float, float] = (0.2, math.radians(6.0))) -> None:
        """Restart tracking around a known pose."""
        n = self.config.particles * 2
        self.particles = pose.as_array() + self.rng.normal(0.0, [std[0], std[0], std[1]], (n, 3))
        self.particles[0] = pose.as_array()
        self.weights = np.full(n, 1.0 / n)
        self.pose = pose
        self.mode = "converging"
        self.confidence = 0.5
        self._odom, self._search = None, None
        self._forced_updates = 3
        self._anchored, self._holding = True, False
        self._unmatched[:] = 0.0
        self._clear_evidence()

    def global_localize(self) -> None:
        """Forget the pose and search the whole map from the next update on."""
        self.mode = "global"
        self.particles, self.weights = np.zeros((0, 3)), np.zeros(0)
        self._search, self.confidence = None, 0.0
        self._anchored, self._holding = False, False
        self._clear_evidence()

    @property
    def searching(self) -> bool:
        """True while a global search runs or several hypotheses are still alive."""
        return self._search is not None or self.mode != "tracking"

    # ------------------------------------------------------------------ main entry
    def update(
        self, odom: Pose2D, angles: np.ndarray, ranges: np.ndarray, t: float = 0.0
    ) -> tuple[Pose2D, np.ndarray, float]:
        cfg = self.config
        points = scan_to_points(angles, ranges, cfg.max_range)
        points = points[np.hypot(points[:, 0], points[:, 1]) >= cfg.min_range]
        delta = Pose2D() if self._odom is None else odom.relative_to(self._odom)
        self._odom = odom
        self.pose = self.pose.compose(delta)
        self._predict(delta)
        step = np.array([math.hypot(delta.x, delta.y), abs(delta.theta)])
        self._moved += step
        self._unmatched += step
        if len(points) < 20:  # blinded sensor: dead reckoning only
            self.confidence *= 0.95
            return self.pose, self.covariance, self.confidence

        if self.mode == "global" or self._search is not None:
            self._run_search(odom, points)
        if len(self.particles) == 0:
            return self.pose, self.covariance, 0.0

        forced = self._forced_updates > 0
        moving = self._moved[0] > cfg.update_distance or self._moved[1] > cfg.update_angle
        travel = float(self._moved.sum())
        if forced or moving:
            self._forced_updates = max(self._forced_updates - 1, 0)
            self._moved[:] = 0.0
            self._measure(points)
        self._estimate(points, forced)
        if moving:
            self._watch_for_loss(odom, points, travel, t)
        return self.pose, self.covariance, self.confidence

    # ------------------------------------------------------------------ particle filter
    def _predict(self, delta: Pose2D) -> None:
        trans, rot = math.hypot(delta.x, delta.y), abs(delta.theta)
        n = len(self.particles)
        if n == 0 or (trans < 1e-4 and rot < 1e-4):
            return
        sigma_xy = 0.004 + 0.08 * trans + 0.01 * rot
        sigma_th = 0.002 + 0.08 * rot + 0.02 * trans
        noise = self.rng.normal(0.0, [sigma_xy, sigma_xy, sigma_th], (n, 3))
        local = np.array([delta.x, delta.y, delta.theta]) + noise
        c, s = np.cos(self.particles[:, 2]), np.sin(self.particles[:, 2])
        self.particles[:, 0] += c * local[:, 0] - s * local[:, 1]
        self.particles[:, 1] += s * local[:, 0] + c * local[:, 1]
        self.particles[:, 2] = wrap_angle(self.particles[:, 2] + local[:, 2])

    def _distances(self, poses: np.ndarray, points: np.ndarray) -> np.ndarray:
        """(len(poses), len(points)) distance from each beam end to the nearest obstacle."""
        c, s = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
        x = c * points[:, 0] - s * points[:, 1] + poses[:, 0:1]
        y = s * points[:, 0] + c * points[:, 1] + poses[:, 1:2]
        return self.field.distance_nearest(x, y)

    def _subsample(self, points: np.ndarray, count: int) -> np.ndarray:
        if len(points) <= count:
            return points
        return points[np.linspace(0, len(points) - 1, count).astype(int)]

    def _measure(self, points: np.ndarray) -> None:
        cfg = self.config
        if self.mode == "tracking":
            # beam skipping: leave out what the map cannot explain (people, pallets)
            near = self._distances(self.pose.as_array()[None, :], points)[0] < cfg.skip_dist
            if near.mean() > 0.4:
                points = points[near]
        d = self._distances(self.particles, self._subsample(points, cfg.beams))
        likelihood = np.exp(-0.5 * (d / cfg.sigma_hit) ** 2) + cfg.z_rand
        log_w = cfg.temperature * np.log(likelihood).sum(1) + np.log(self.weights + 1e-300)
        w = np.exp(log_w - log_w.max())
        self.weights = w / w.sum()
        n = len(self.particles)
        if 1.0 / np.square(self.weights).sum() < 0.5 * n:
            self._resample()

    def _resample(self) -> None:
        """Low-variance resampling; the population shrinks once the cloud has collapsed."""
        cfg = self.config
        mean = self.weights @ self.particles[:, :2]
        xy_std = float(np.sqrt(self.weights @ np.square(self.particles[:, :2] - mean).sum(1)))
        size = len(self.particles)
        if xy_std < 0.5:
            n = cfg.particles
        elif size > 800:
            n = int(size * 0.8)
        else:
            n = max(size // 2 * 2, cfg.particles)
        positions = (self.rng.random() + np.arange(n)) / n
        index = np.minimum(np.searchsorted(np.cumsum(self.weights), positions), len(self.weights) - 1)
        self.particles = self.particles[index] + self.rng.normal(0.0, [0.01, 0.01, 0.005], (n, 3))
        self.weights = np.full(n, 1.0 / n)

    def _cluster(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Mean, covariance and weight share of the heaviest particle cluster.

        A robot standing still leaves the filter untouched between scans (more than half of all
        calls): the last result is reused while particles and weights are unchanged."""
        p, w = self.particles, self.weights
        key = (p.shape, p.tobytes(), w.tobytes())  # bit-exact: the result depends on nothing else
        last = getattr(self, "_cluster_memo", None)
        if last is not None and last[0] == key:
            mean, cov, share = last[1]
            return mean.copy(), cov.copy(), share
        result = self._cluster_of(p, w)
        self._cluster_memo = (key, (result[0].copy(), result[1].copy(), result[2]))
        return result

    @staticmethod
    def _cluster_of(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        # density vote on a coarse (x, y, theta) histogram
        keys = np.floor(p / np.array([0.5, 0.5, math.radians(20)])).astype(np.int64)
        flat = (keys[:, 0] * 100003 + keys[:, 1]) * 101 + keys[:, 2]
        _, inverse = np.unique(flat, return_inverse=True)
        members = p[inverse == np.argmax(np.bincount(inverse, w))]
        peak = members.mean(0)
        peak[2] = members[0, 2]  # headings of one 20 deg bin; avoids averaging across +-pi
        near = (np.hypot(p[:, 0] - peak[0], p[:, 1] - peak[1]) < 0.6) & (
            np.abs(wrap_angle(p[:, 2] - peak[2])) < math.radians(25)
        )
        wn = w[near] / w[near].sum()
        rel = p[near] - peak
        rel[:, 2] = wrap_angle(rel[:, 2])
        mean_rel = wn @ rel
        mean = peak + mean_rel
        mean[2] = wrap_angle(float(mean[2]))
        rel -= mean_rel
        return mean, (rel * wn[:, None]).T @ rel, float(w[near].sum())

    # ------------------------------------------------------------------ estimate
    def _evidence(self, points: np.ndarray) -> np.ndarray:
        return points[np.hypot(points[:, 0], points[:, 1]) >= self.config.evidence_range]

    def _quality(self, points: np.ndarray, pose: Pose2D) -> float:
        d = self._distances(pose.as_array()[None, :], points)[0]
        return float((d < self.config.inlier_dist).mean())

    def _match(self, points: np.ndarray, forced: bool = False) -> None:
        """Correct the tracked pose against the map, if the scan supports a small correction."""
        cfg = self.config
        evidence = self._evidence(points)
        if not forced and len(evidence) >= 20 and self._quality(evidence, self.pose) < cfg.match_quality:
            return
        near = points[self._distances(self.pose.as_array()[None, :], points)[0] < cfg.match_gate]
        if len(near) < max(cfg.min_match_points, 0.2 * len(points)):
            return
        result: MatchResult = refine(
            self.field,
            self._subsample(near, cfg.match_points),
            self.pose,
            iterations=cfg.match_iterations,
            kernel=0.08,
            prior=self.pose,
            prior_information=np.diag([400.0, 400.0, 3000.0]),
        )
        limit = cfg.max_correction + 0.05 * self._unmatched[0]
        turn_limit = cfg.max_correction_angle
        # A freshly given pose may be further off: allow that if the scan clearly agrees better.
        if (
            forced
            and len(evidence) >= 20
            and self._quality(evidence, result.pose) > self._quality(evidence, self.pose) + 0.02
        ):
            limit, turn_limit = cfg.init_correction, 3.0 * cfg.max_correction_angle
        turn = abs(float(wrap_angle(result.pose.theta - self.pose.theta)))
        if result.pose.distance_to(self.pose) <= limit and turn <= turn_limit:
            self.pose = result.pose
            self.covariance = result.covariance + np.diag([0.02**2, 0.02**2, math.radians(0.5) ** 2])
            self._unmatched[:] = 0.0

    def _estimate(self, points: np.ndarray, forced: bool) -> None:
        mean, cov, share = self._cluster()
        cluster = Pose2D.from_array(mean)
        spread = math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0))
        if self.mode != "tracking" and share > 0.85 and spread < 0.35:
            self.mode, self.pose = "tracking", cluster
            self._anchored, self._holding, forced = True, False, True
            self._clear_evidence()

        if self.mode == "tracking":
            # A robot that stands still keeps its pose: nothing it sees can have moved it.
            if forced or self._unmatched[0] > 0.01 or self._unmatched[1] > 0.01:
                self._match(points, forced)
                apart = self.pose.distance_to(cluster)
                if apart > 0.2:
                    better = self._quality(points, cluster) - self._quality(points, self.pose)
                    if apart < 1.0 and better > 0.2 and self._quality(points, cluster) > 0.7:
                        self.pose = cluster
                    else:  # the filter wandered off: bring it back to the matched pose
                        n = self.config.particles
                        self.particles = self.pose.as_array() + self.rng.normal(0, [0.05, 0.05, 0.02], (n, 3))
                        self.weights = np.full(n, 1.0 / n)
                        share = 1.0
        else:
            if not self._holding:
                self.pose = cluster
            self.covariance = cov + np.diag([0.05**2, 0.05**2, math.radians(1.0) ** 2])

        evidence = self._evidence(points)
        if len(evidence) >= 20:
            self.quality = self._quality(evidence, self.pose if self.mode == "tracking" else cluster)
        fit = float(clamp((self.quality - 0.45) / 0.4, 0.0, 1.0))
        ambiguity = share if self.mode == "tracking" else share * 0.5
        confidence = fit * float(clamp(ambiguity * 1.2, 0.0, 1.0))
        if self._holding:
            confidence = min(confidence, 0.1)
        if confidence < self.confidence and not self._holding:
            confidence = 0.85 * self.confidence + 0.15 * confidence  # one bad scan is not a verdict
        self.confidence = confidence

    # ------------------------------------------------------------------ recovery
    def _clear_evidence(self) -> None:
        self._bad_updates, self._bad_travel, self._bad_since = 0, 0.0, 0.0

    def _watch_for_loss(self, odom: Pose2D, points: np.ndarray, travel: float, t: float) -> None:
        """Search again only after the scans have disagreed for a while *during motion*."""
        cfg = self.config
        if self._search is not None or len(self._evidence(points)) < cfg.min_beams:
            return
        if self.quality >= cfg.lost_quality:
            self._clear_evidence()
            return
        if self._bad_updates == 0:
            self._bad_since = t
        self._bad_updates += 1
        self._bad_travel += travel
        lasting = t == 0.0 or t - self._bad_since >= cfg.lost_time  # t == 0: no clock given
        if self._bad_updates >= cfg.lost_updates and self._bad_travel >= cfg.lost_travel and lasting:
            self._clear_evidence()
            self.recoveries += 1
            self._start_search(odom, points)

    def _start_search(self, odom: Pose2D, points: np.ndarray) -> None:
        if "search_space" not in self.map.cache:
            self.map.cache["search_space"] = _SearchSpace(self.map, self.field, self.config)
        evidence = self._evidence(points)
        if len(evidence) >= self.config.min_beams:
            self._search = _GlobalSearch(self.map.cache["search_space"], evidence.copy(), odom, self.config)

    def _score_hypothesis(self, points: np.ndarray, pose: Pose2D) -> tuple[float, Pose2D]:
        """Refine a candidate pose on a scan; returns its mean beam likelihood and pose."""
        fine = refine(self.field, self._subsample(points, 90), pose, iterations=8, kernel=0.15)
        d = self._distances(fine.pose.as_array()[None, :], points)[0]
        return float(np.exp(-0.5 * (d / 0.1) ** 2).mean()), fine.pose

    def _challenges_tracked_pose(
        self, points: np.ndarray, best: float, best_pose: Pose2D, motion: Pose2D
    ) -> bool:
        """Decide what a finished search means for a robot that already has a pose.

        A clearly better pose nearby is applied as a correction. A clearly better pose
        elsewhere (returns True) replaces the tracked one. Anything else is ignored.
        """
        cfg = self.config

        def near(a: Pose2D, b: Pose2D) -> bool:
            return a.distance_to(b) < 0.5 and abs(float(wrap_angle(a.theta - b.theta))) < math.radians(15)

        before = self.pose.compose(motion.inverse())  # the tracked pose when the scan was taken
        d = self._distances(before.as_array()[None, :], points)[0]
        current = float(np.exp(-0.5 * (d / 0.1) ** 2).mean())
        if best < cfg.accept_score or best < current + cfg.accept_margin:
            return False
        if near(best_pose, before):
            self.pose = best_pose.compose(motion)
            return False
        # Give the tracked pose the same refinement as the candidates, if that keeps it in place.
        refined, refined_pose = self._score_hypothesis(points, before)
        if near(refined_pose, before) and best < refined + cfg.accept_margin:
            return False
        self.relocations += 1
        self._anchored, self._holding = False, True
        return True

    def _run_search(self, odom: Pose2D, points: np.ndarray) -> None:
        if self._search is None:
            self._start_search(odom, points)
        search = self._search
        if search is None:  # too little to go on in this scan
            return
        if search.pending is None:
            if search.step(self.map.resolution):
                search.pending = search.candidates()
            return
        # refine a few candidates per call on the scan they came from
        for _ in range(min(self.config.search_refines_per_update, len(search.pending))):
            search.scored.append(self._score_hypothesis(search.points, search.pending.pop()))
        if search.pending:
            return
        self._search = None
        scored = search.scored
        best, best_pose = max(scored, key=lambda item: item[0])
        motion = odom.relative_to(search.odom)
        if self._anchored and not self._challenges_tracked_pose(search.points, best, best_pose, motion):
            return
        keep = [(s, p) for s, p in scored if s > 0.75 * best]
        poses = [p.compose(motion).as_array() for _, p in keep]
        weights = np.exp((np.array([s for s, _ in keep]) - best) / 0.08)
        per = np.maximum((weights / weights.sum() * self.config.max_particles).astype(int), 20)
        cloud = np.vstack(
            [q + self.rng.normal(0.0, [0.08, 0.08, 0.03], (n, 3)) for q, n in zip(poses, per, strict=True)]
        )
        weight = np.concatenate([np.full(n, w / n) for w, n in zip(weights, per, strict=True)])
        self.particles, self.weights = cloud, weight / weight.sum()
        self.mode = "converging"
        self._forced_updates = 1
        self._moved[:] = 0.0
