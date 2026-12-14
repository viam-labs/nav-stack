"""Multi-point maneuvers for a turn the body cannot make where it stands.

A rectangular body beside furniture often cannot turn toward its route in
place: the tail swings into whatever is next to it. A person would turn the
other way a little, back up, and then turn. This module finds such a sequence
by searching over short moves (forward, back, turn left, turn right), each
checked against the live obstacle points with the footprint guard's own
collision rules, until the body faces the route with room to drive. A base
that moves sideways (``crab`` / ``omni``) can also slide left and right: a
step sideways away from a table leg often makes room to turn where backing
up would take several moves. A car-like base (``ackermann``) cannot turn in
place: it searches forward and backward arcs at its turning radius instead,
and near its goal it can search for the goal pose itself (parking).

The search replaces single-purpose rules ("back out when the route is
behind", "keep the direction you started in"): those each fixed one layout
and pecked in place in the next.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from viam.logging import getLogger

from ...geom import conversions as conv
from ..motion.base_envelope import ANG_EPS_RAD_S, LIN_EPS_MPS
from ..types import Pose2D

if TYPE_CHECKING:
    from .footprint_guard import FootprintGuard

LOGGER = getLogger(__name__)

FORWARD, BACK, LEFT, RIGHT = "F", "B", "L", "R"
# Slides, for a base that moves sideways: the heading stays as it is.
SLIDE_LEFT, SLIDE_RIGHT = "SL", "SR"
_TRANSLATIONS = (FORWARD, BACK, SLIDE_LEFT, SLIDE_RIGHT)
# Car-like moves: arcs at the minimum turning radius. Value is
# (direction, steer): direction +1 forward / -1 back, steer +1 left / -1 right.
FWD_LEFT, FWD_RIGHT, BACK_LEFT, BACK_RIGHT = "FL", "FR", "BL", "BR"
ARCS = {
    FWD_LEFT: (1.0, 1.0),
    FWD_RIGHT: (1.0, -1.0),
    BACK_LEFT: (-1.0, 1.0),
    BACK_RIGHT: (-1.0, -1.0),
}
_DIRECTION = {FORWARD: 1.0, BACK: -1.0, **{k: d for k, (d, _s) in ARCS.items()}}

STEP_M = 0.05
STEP_RAD = math.radians(5.0)
# Dedupe grid for visited states.
_CELL_M = 0.025
# The search stays this close to where it started: it is for getting out of a
# tight spot, not for route planning.
SEARCH_RADIUS_M = 0.7
MAX_EXPANSIONS = 2500
# ponytail: pure-Python A*; a car searches a bigger space. Over the timing
# test's budget, the answer is a heading-aware global planner, not tuning.
ACKERMANN_MAX_EXPANSIONS = 8000
# ponytail: weighted A* — plans are not shortest, but at weight 1.0 a 2 m
# hallway turnaround needs ~16000 expansions (1.7 s); at 2.0 it takes ~5 ms.
ACKERMANN_HEURISTIC_WEIGHT = 2.0
# Done when the body faces the route this closely with room to drive on
# (inside the follower's 25 degree rotate-to-heading exit).
GOAL_TOL_RAD = math.radians(15.0)
# Slowest speeds the executor will command; a step is only planned where the
# guard would still allow motion at these speeds.
MIN_SPEED_MPS = max(LIN_EPS_MPS, 0.05) + 0.01
MIN_TURN_RAD_S = max(ANG_EPS_RAD_S, 0.08) + 0.04
SPEED_MPS = 0.12
TURN_RAD_S = 0.5
# Ticks of zero command between segments, so the rate limiter does not blend
# the end of a turn into the start of a straight (an arc nobody checked).
SETTLE_TICKS = 3
_SEG_DONE_M = 0.015
_SEG_DONE_RAD = math.radians(2.5)

# Search costs, in steps. Reversing costs a little more than driving forward,
# and changing what the robot is doing costs more than continuing, so plans
# are a few long moves rather than many short ones.
_COST = {
    FORWARD: 1.0,
    BACK: 1.3,
    LEFT: 1.0,
    RIGHT: 1.0,
    SLIDE_LEFT: 1.0,
    SLIDE_RIGHT: 1.0,
    FWD_LEFT: 1.0,
    FWD_RIGHT: 1.0,
    BACK_LEFT: 1.3,
    BACK_RIGHT: 1.3,
}
_SWITCH_COST = 4.0
_REVERSAL_COST = 8.0
_OPPOSITE = {
    FORWARD: BACK,
    BACK: FORWARD,
    LEFT: RIGHT,
    RIGHT: LEFT,
    SLIDE_LEFT: SLIDE_RIGHT,
    SLIDE_RIGHT: SLIDE_LEFT,
}
_HEURISTIC_WEIGHT = 1.0

# NumPy lets other threads run while it works on more than 500 elements, and
# a thread that let go then waits out the busy thread's switch interval
# (5 ms) to carry on. One position checked against all the points made
# several such calls, so with SLAM busy in the same process a search that
# takes 0.25 s alone took minutes (G2-Genie, 2026-12-09: 28 s inside one
# control tick). The search keeps every NumPy array at or under this size.
# The collision checks themselves are C that keeps the lock
# (``src/native/footprint.c``), so they need no point-and-pose arrays.
_NUMPY_KEEPS_LOCK = 500


@dataclass(frozen=True)
class Segment:
    kind: str  # F | B | L | R | SL | SR | FL | FR | BL | BR (arcs)
    amount: float  # meters or radians


def _slide_speed(guard: "FootprintGuard") -> float:
    """Speed for a slide segment, or 0 when the base does not slide."""
    cfg = guard.cfg
    if not cfg.sideways:
        return 0.0
    v = min(SPEED_MPS, float(cfg.max_vel_y))
    return v if v >= MIN_SPEED_MPS else 0.0


def _margins(guard: "FootprintGuard") -> Tuple[float, float]:
    """Free travel / sweep a move needs beyond itself for the guard to allow it."""
    cfg = guard.cfg
    translate = cfg.stop_gap_m + MIN_SPEED_MPS * cfg.time_to_collision_s
    rotate = MIN_TURN_RAD_S * 0.5 + cfg.rot_step_rad
    return translate, rotate


def _within(pts: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """Points within ``r`` of ``(x, y)``, a few hundred at a time."""
    rows = _NUMPY_KEEPS_LOCK // 2
    if len(pts) <= rows:
        d2 = (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2
        return pts[d2 <= r * r]
    out = []
    for i in range(0, len(pts), rows):
        part = pts[i : i + rows]
        d2 = (part[:, 0] - x) ** 2 + (part[:, 1] - y) ** 2
        out.append(part[d2 <= r * r])
    return np.concatenate(out)


def _moves_free(
    guard: "FootprintGuard", x: float, y: float, th: float, pts: np.ndarray
) -> Tuple[bool, bool, bool, bool, bool, bool]:
    """Whether one step forward / back / turn left / turn right / slide left /
    slide right is allowed from a pose. Slides are False for a base that does
    not slide.

    Only points the body could reach in one step can block it. Those are
    checked a few hundred at a time, so no NumPy array goes over
    ``_NUMPY_KEEPS_LOCK`` (a point's floors are two values). Each point is
    judged on its own, so the answer is the same as checking all the points
    together.
    """
    from .footprint_guard import _arc_poses, _rot_poses, _twist_poses

    cfg = guard.cfg
    pose = Pose2D(x, y, th)
    t_margin, r_margin = _margins(guard)
    fwd = _arc_poses(pose, 1.0, 0.0, STEP_M + t_margin, cfg.step_m)
    back = _arc_poses(pose, -1.0, 0.0, STEP_M + t_margin, cfg.step_m)
    left = _rot_poses(pose, 1.0, STEP_RAD + r_margin, cfg.rot_step_rad)
    right = _rot_poses(pose, -1.0, STEP_RAD + r_margin, cfg.rot_step_rad)
    slides = _slide_speed(guard) > 0.0
    lin = [fwd, back]
    if slides:
        lin.append(_twist_poses(pose, 0.0, 1.0, 0.0, STEP_M + t_margin, cfg.step_m))
        lin.append(_twist_poses(pose, 0.0, -1.0, 0.0, STEP_M + t_margin, cfg.step_m))
    lin_poses = np.concatenate(lin)
    rot_poses = np.concatenate([left, right])
    p_rot = min(cfg.rot_padding_m, cfg.padding_m)
    other_rot_padding = abs(p_rot - cfg.padding_m) > 1e-9
    # A point farther than this from the pose is outside every padded shape
    # (base and parts) at every pose of every move.
    reach = (
        STEP_M + t_margin + guard.reach_m + math.sqrt(2.0) * max(cfg.padding_m, p_rot)
    )
    pts = _within(pts, x, y, reach + 1e-6)
    nf, nl = len(fwd), len(left)
    ok_f = ok_b = ok_l = ok_r = True
    ok_sl = ok_sr = slides
    group = _NUMPY_KEEPS_LOCK // 2
    for i in range(0, len(pts), group):
        part = pts[i : i + group]
        far, near, floor = guard._split(pose, part)  # noqa: SLF001
        if ok_f or ok_b or ok_sl or ok_sr:
            hit = guard._hits(lin_poses, far, near, floor)  # noqa: SLF001
            ok_f = ok_f and not hit[:nf].any()
            ok_b = ok_b and not hit[nf : 2 * nf].any()
            if slides:
                ok_sl = ok_sl and not hit[2 * nf : 3 * nf].any()
                ok_sr = ok_sr and not hit[3 * nf :].any()
        if ok_l or ok_r:
            if other_rot_padding:
                far, near, floor = guard._split(pose, part, p_rot)  # noqa: SLF001
            rot = guard._hits(rot_poses, far, near, floor, p_rot)  # noqa: SLF001
            ok_l = ok_l and not rot[:nl].any()
            ok_r = ok_r and not rot[nl:].any()
        if not (ok_f or ok_b or ok_l or ok_r or ok_sl or ok_sr):
            break
    return ok_f, ok_b, ok_l, ok_r, ok_sl, ok_sr


def arc_end(
    x: float, y: float, th: float, direction: float, steer: float, r: float
) -> Tuple[float, float, float]:
    """Pose after one arc step (turns STEP_RAD) at radius ``r``."""
    th1 = th + direction * steer * STEP_RAD
    return (
        x + steer * r * (math.sin(th1) - math.sin(th)),
        y - steer * r * (math.cos(th1) - math.cos(th)),
        th1,
    )


def _car_children(
    guard: "FootprintGuard", x: float, y: float, k: int, th: float, pts: np.ndarray
) -> List[Tuple[str, bool, Tuple[float, float, int]]]:
    """Straight and arc moves from a pose, each checked against ``pts``."""
    from .footprint_guard import _arc_poses

    cfg = guard.cfg
    r = float(cfg.min_turn_radius_m)
    pose = Pose2D(x, y, th)
    t_margin, _ = _margins(guard)
    sweeps = [
        _arc_poses(pose, 1.0, 0.0, STEP_M + t_margin, cfg.step_m),
        _arc_poses(pose, -1.0, 0.0, STEP_M + t_margin, cfg.step_m),
    ] + [
        _arc_poses(pose, d, d * s / r, r * STEP_RAD + t_margin, cfg.step_m)
        for d, s in ARCS.values()
    ]
    far, near, floor = guard._split(pose, pts)  # noqa: SLF001
    hits = guard._hits(np.concatenate(sweeps), far, near, floor)  # noqa: SLF001
    free, i = [], 0
    for sw in sweeps:
        free.append(not hits[i : i + len(sw)].any())
        i += len(sw)
    c, s = math.cos(th), math.sin(th)
    out = [
        (FORWARD, free[0], (x + STEP_M * c, y + STEP_M * s, k)),
        (BACK, free[1], (x - STEP_M * c, y - STEP_M * s, k)),
    ]
    for (kind, (d, st)), ok in zip(ARCS.items(), free[2:]):
        ax, ay, _ = arc_end(x, y, th, d, st, r)
        out.append((kind, ok, (ax, ay, k + int(d * st))))
    return out


def plan_maneuver(
    guard: "FootprintGuard",
    pose: Pose2D,
    pts: np.ndarray,
    target: Optional[Pose2D],
    *,
    goal_pose: Optional[Pose2D] = None,
    max_expansions: Optional[int] = None,
    radius_m: float = SEARCH_RADIUS_M,
    goal_tol_rad: float = GOAL_TOL_RAD,
) -> Optional[List[Segment]]:
    """Moves that leave the body facing ``target`` with room to drive, or None.

    With ``goal_pose`` the search instead ends within the guard's goal
    tolerances of that pose (parking). A guard with ``min_turn_radius_m``
    (car-like base) searches arcs instead of turns in place.
    """
    search = ManeuverSearch(
        guard,
        pose,
        pts,
        target,
        goal_pose=goal_pose,
        max_expansions=max_expansions,
        radius_m=radius_m,
        goal_tol_rad=goal_tol_rad,
    )
    search.run()
    return search.plan


class ManeuverSearch:
    """``plan_maneuver``'s search, which can stop and carry on later.

    A* over short moves (forward, back, turn left, turn right, and slides for
    a base that moves sideways; forward and backward arcs for a car-like
    base) from ``pose``. It ends facing ``target`` with room to drive, or,
    given ``goal_pose``, within the guard's goal tolerances of that pose.
    ``run`` searches for as long as it is given and picks up where it left
    off on the next call, so a control tick never waits on a whole search.
    """

    def __init__(
        self,
        guard: "FootprintGuard",
        pose: Pose2D,
        pts: np.ndarray,
        target: Optional[Pose2D],
        *,
        goal_pose: Optional[Pose2D] = None,
        max_expansions: Optional[int] = None,
        radius_m: float = SEARCH_RADIUS_M,
        goal_tol_rad: float = GOAL_TOL_RAD,
    ) -> None:
        r = guard.cfg.min_turn_radius_m
        self._r = None if r is None else float(r)
        if self._r is not None:
            radius_m = max(radius_m, 1.5 * self._r)
        if max_expansions is None:
            max_expansions = (
                MAX_EXPANSIONS if self._r is None else ACKERMANN_MAX_EXPANSIONS
            )
        self.goal_pose = goal_pose
        # ponytail: tolerances floored at the lattice (2.5 cm, 5 deg); the
        # follower re-plans from the new pose if the residual is still out.
        self._xy_tol = max(guard.cfg.goal_xy_tol_m, 2 * _CELL_M)
        self._yaw_tol = max(guard.cfg.goal_yaw_tol_rad, 0.6 * STEP_RAD)
        self._step_len = STEP_M if self._r is None else self._r * STEP_RAD
        self._weight = (
            _HEURISTIC_WEIGHT if self._r is None else ACKERMANN_HEURISTIC_WEIGHT
        )
        if pts.size:
            pts = _within(pts, pose.x, pose.y, radius_m + STEP_M + 0.3 + guard.reach_m)
        self.guard = guard
        self.pose = pose
        self.target = target
        self._pts = pts
        self._max_expansions = int(max_expansions)
        self._radius_m = float(radius_m)
        self._goal_tol_rad = float(goal_tol_rad)
        # Heading is tracked as an integer count of steps from the start
        # heading, so it never drifts off the 5 degree lattice.
        self._start = (pose.x, pose.y, 0)
        self._best: Dict[Tuple[int, int, int], float] = {
            self._key(pose.x, pose.y, 0): 0.0
        }
        self._parent: dict = {}
        self._counter = 0
        self._heap: List[tuple] = [
            (
                self._weight * self._h(pose.x, pose.y, pose.theta),
                0,
                0.0,
                self._start,
                "",
            )
        ]
        self.expansions = 0
        self.seconds = 0.0
        self.finished = False
        self.plan: Optional[List[Segment]] = None
        if (
            goal_pose is not None
            and math.hypot(goal_pose.x - pose.x, goal_pose.y - pose.y)
            > self._radius_m + self._xy_tol
        ):
            # Outside the search area: don't burn the expansion budget.
            self.finished = True

    def _err(self, x: float, y: float, th: float) -> float:
        t = self.target
        return abs(conv.normalize_angle(math.atan2(t.y - y, t.x - x) - th))

    def _goal_dist_yaw(self, x: float, y: float, th: float) -> Tuple[float, float]:
        g = self.goal_pose
        return (
            math.hypot(g.x - x, g.y - y),
            abs(conv.normalize_angle(g.theta - th)),
        )

    def _h(self, x: float, y: float, th: float) -> float:
        """Heuristic, in steps."""
        if self.goal_pose is None:
            return self._err(x, y, th) / STEP_RAD
        dist, yaw = self._goal_dist_yaw(x, y, th)
        return max(dist / self._step_len, yaw / STEP_RAD)

    def _done(self, x: float, y: float, th: float, room: bool) -> bool:
        if self.goal_pose is None:
            return room and self._err(x, y, th) <= self._goal_tol_rad
        dist, yaw = self._goal_dist_yaw(x, y, th)
        return dist <= self._xy_tol and yaw <= self._yaw_tol

    def _key(self, x: float, y: float, k: int) -> Tuple[int, int, int]:
        p = self.pose
        return (round((x - p.x) / _CELL_M), round((y - p.y) / _CELL_M), k % 72)

    def run(self, budget_s: float = math.inf) -> bool:
        """Search for about ``budget_s``; True once finished (answer in ``plan``).

        Each call expands at least one position, so it always makes progress.
        """
        if self.finished:
            return True
        t0 = time.perf_counter()
        deadline = t0 + budget_s
        pose, heap, best = self.pose, self._heap, self._best
        expanded = False
        try:
            while heap and self.expansions < self._max_expansions:
                if expanded and time.perf_counter() >= deadline:
                    return False
                _f, _c, g, node, last = heapq.heappop(heap)
                x, y, k = node
                node_key = self._key(x, y, k)
                if g > best.get(node_key, math.inf) + 1e-9:
                    continue
                th = pose.theta + k * STEP_RAD
                self.expansions += 1
                expanded = True
                if self._r is None:
                    ok_f, ok_b, ok_l, ok_r, ok_sl, ok_sr = _moves_free(
                        self.guard, x, y, th, self._pts
                    )
                    c, s = math.cos(th), math.sin(th)
                    children = (
                        (FORWARD, ok_f, (x + STEP_M * c, y + STEP_M * s, k)),
                        (BACK, ok_b, (x - STEP_M * c, y - STEP_M * s, k)),
                        (LEFT, ok_l, (x, y, k + 1)),
                        (RIGHT, ok_r, (x, y, k - 1)),
                        # Body left is (-sin, cos) in the world.
                        (SLIDE_LEFT, ok_sl, (x - STEP_M * s, y + STEP_M * c, k)),
                        (SLIDE_RIGHT, ok_sr, (x + STEP_M * s, y - STEP_M * c, k)),
                    )
                else:
                    children = _car_children(self.guard, x, y, k, th, self._pts)
                    ok_f = children[0][1]
                if node != self._start and self._done(x, y, th, ok_f):
                    self.plan = _segments(self._parent, node_key)
                    self.finished = True
                    return True
                for kind, ok, child in children:
                    if not ok:
                        continue
                    cx, cy, ck = child
                    if math.hypot(cx - pose.x, cy - pose.y) > self._radius_m:
                        continue
                    step = _COST[kind]
                    if last and kind != last:
                        if self._r is None:
                            rev = _OPPOSITE[kind] == last
                        else:
                            rev = _DIRECTION[kind] * _DIRECTION[last] < 0
                        step += _REVERSAL_COST if rev else _SWITCH_COST
                    ng = g + step
                    child_key = self._key(cx, cy, ck)
                    if ng >= best.get(child_key, math.inf) - 1e-9:
                        continue
                    best[child_key] = ng
                    self._parent[child_key] = (node_key, kind)
                    self._counter += 1
                    h = self._h(cx, cy, pose.theta + ck * STEP_RAD)
                    heapq.heappush(
                        heap,
                        (ng + self._weight * h, self._counter, ng, child, kind),
                    )
            self.finished = True
            return True
        finally:
            self.seconds += time.perf_counter() - t0


def _segments(parent: dict, goal_key) -> List[Segment]:
    kinds: List[str] = []
    cur = goal_key
    while cur in parent:
        cur, kind = parent[cur]
        kinds.append(kind)
    kinds.reverse()
    out: List[Segment] = []
    for kind in kinds:
        amount = STEP_M if kind in _TRANSLATIONS else STEP_RAD
        if out and out[-1].kind == kind:
            out[-1] = Segment(kind, out[-1].amount + amount)
        else:
            out.append(Segment(kind, amount))
    return out


def describe(plan: List[Segment]) -> str:
    """Short text for logs: ``back 15 cm, right 70 deg, slide left 10 cm``."""
    names = {
        FORWARD: "forward",
        BACK: "back",
        LEFT: "left",
        RIGHT: "right",
        SLIDE_LEFT: "slide left",
        SLIDE_RIGHT: "slide right",
        FWD_LEFT: "forward-left",
        FWD_RIGHT: "forward-right",
        BACK_LEFT: "back-left",
        BACK_RIGHT: "back-right",
    }
    return ", ".join(
        f"{names[s.kind]} {s.amount * 100:.0f} cm"
        if s.kind in _TRANSLATIONS
        else f"{names[s.kind]} {math.degrees(s.amount):.0f} deg"
        for s in plan
    )


class ManeuverRunner:
    """Executes a planned maneuver one control tick at a time.

    ``step`` returns ``(vx, vy, vtheta)`` while the plan is running and ``None``
    once it has finished or can no longer be followed. Every command is
    re-checked against the live obstacle points, with the limits the guard's
    own veto applies, so a plan made on an older scan cannot drive into
    something that has since appeared.
    """

    # Ticks to wait before searching again after a search found nothing: a
    # failed search is the expensive kind and the answer rarely changes in
    # the next 50 ms.
    RETRY_TICKS = 30
    # Ticks to hold still after a plan had to be abandoned (something moved,
    # or the pose shifted) before planning again from the new situation.
    ABORT_HOLD_TICKS = 6
    # A search gets this much of each control tick and carries on in the
    # next; meanwhile the robot is told to stand still. On G2-Genie
    # (2026-12-09) one search ran 28 s inside a single tick while the base
    # kept turning.
    SEARCH_TICK_S = 0.1
    # A search still going after this long is given up and tried again later.
    SEARCH_MAX_S = 5.0
    # A search belongs to where it started: from a pose that has since moved
    # this far, or toward a target this far off, it starts again.
    SEARCH_MOVED_M = 0.05
    SEARCH_TURNED_RAD = math.radians(5.0)
    SEARCH_TARGET_M = 0.25

    def __init__(self) -> None:
        self._plan: List[Segment] = []
        self._i = 0
        self._seg_start: Optional[Pose2D] = None
        self._last_theta = 0.0
        self._turned = 0.0
        self._settle = 0
        self._retry_in = 0
        self._hold = 0
        self._search: Optional[ManeuverSearch] = None
        self._search_started = 0.0
        self.plans_made = 0

    @property
    def active(self) -> bool:
        return self._i < len(self._plan)

    @property
    def searching(self) -> bool:
        """A search has started and not finished; the robot stands still."""
        return self._search is not None

    @property
    def plan(self) -> List[Segment]:
        return list(self._plan[self._i :])

    def cancel(self) -> None:
        self._plan = []
        self._i = 0
        self._seg_start = None
        self._settle = 0
        self._search = None

    @property
    def holding(self) -> bool:
        """True for a few ticks after an abandoned plan: stand still."""
        return self._hold > 0

    def tick(self) -> None:
        if self._retry_in > 0:
            self._retry_in -= 1
        if self._hold > 0:
            self._hold -= 1

    def _abort(self) -> None:
        LOGGER.info(
            "maneuver: move %d of %d no longer fits; re-planning",
            self._i + 1,
            len(self._plan),
        )
        self.cancel()
        self._hold = self.ABORT_HOLD_TICKS

    def start(
        self,
        guard: "FootprintGuard",
        pose: Pose2D,
        pts: np.ndarray,
        target: Optional[Pose2D],
        *,
        goal_pose: Optional[Pose2D] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """Plan from ``pose`` and return the first command, or None.

        A search that does not finish within ``SEARCH_TICK_S`` carries on at
        the next call, and the command until then is to stand still.
        """
        search = self._search
        self.cancel()
        if (
            (target is None and goal_pose is None)
            or self._retry_in > 0
            or self._hold > 0
        ):
            return None
        if search is None or not self._search_fits(search, pose, target, goal_pose):
            search = ManeuverSearch(guard, pose, pts, target, goal_pose=goal_pose)
            self._search_started = time.monotonic()
        if not search.run(self.SEARCH_TICK_S):
            if time.monotonic() - self._search_started < self.SEARCH_MAX_S:
                self._search = search
                return 0.0, 0.0, 0.0
            LOGGER.info(
                "maneuver: no plan after %.1f s of searching (%d positions); "
                "trying again shortly",
                time.monotonic() - self._search_started,
                search.expansions,
            )
            self._retry_in = self.RETRY_TICKS
            return None
        plan = search.plan
        if not plan:
            self._retry_in = self.RETRY_TICKS
            return None
        self._plan = plan
        self.plans_made += 1
        took = time.monotonic() - self._search_started
        LOGGER.info(
            "maneuver (%s) at (%.2f, %.2f, %.0f deg); plan %s%s",
            "reach_pose" if goal_pose is not None else "face_route",
            pose.x,
            pose.y,
            math.degrees(pose.theta),
            describe(plan),
            f" (searched {took:.1f} s)" if took > self.SEARCH_TICK_S else "",
        )
        return self.step(guard, pose, pts)

    def _search_fits(
        self,
        search: "ManeuverSearch",
        pose: Pose2D,
        target: Optional[Pose2D],
        goal_pose: Optional[Pose2D] = None,
    ) -> bool:
        p = search.pose
        if (
            math.hypot(pose.x - p.x, pose.y - p.y) > self.SEARCH_MOVED_M
            or abs(conv.normalize_angle(pose.theta - p.theta)) > self.SEARCH_TURNED_RAD
        ):
            return False
        for want, had in ((target, search.target), (goal_pose, search.goal_pose)):
            if (want is None) != (had is None):
                return False
            if want is not None and (
                math.hypot(want.x - had.x, want.y - had.y) > self.SEARCH_TARGET_M
                or abs(conv.normalize_angle(want.theta - had.theta))
                > (self.SEARCH_TURNED_RAD if want is goal_pose else math.inf)
            ):
                return False
        return True

    def step(
        self, guard: "FootprintGuard", pose: Pose2D, pts: np.ndarray
    ) -> Optional[Tuple[float, float, float]]:
        cfg = guard.cfg
        while self.active:
            if self._settle > 0:
                self._settle -= 1
                return 0.0, 0.0, 0.0
            seg = self._plan[self._i]
            if self._seg_start is None:
                self._seg_start = pose
                self._last_theta = pose.theta
                self._turned = 0.0
            s0 = self._seg_start
            if seg.kind in ARCS:
                d, st = ARCS[seg.kind]
                r = float(cfg.min_turn_radius_m)
                self._turned += (
                    d * st * conv.normalize_angle(pose.theta - self._last_theta)
                )
                self._last_theta = pose.theta
                remaining = seg.amount - self._turned
                if remaining <= _SEG_DONE_RAD:
                    self._next_segment()
                    continue
                free = guard.free_distance(
                    pose,
                    d * SPEED_MPS,
                    d * st * SPEED_MPS / r,
                    pts,
                    min(cfg.horizon_m, remaining * r + 0.3),
                )
                v = min(SPEED_MPS, max(MIN_SPEED_MPS, remaining * r * 1.5))
                if math.isfinite(free):
                    v = min(v, 0.9 * (free - cfg.stop_gap_m) / cfg.time_to_collision_s)
                if v < LIN_EPS_MPS:
                    if remaining <= STEP_RAD:
                        self._next_segment()
                        continue
                    self._abort()
                    return None
                return d * v, 0.0, d * st * v / r
            if seg.kind in (FORWARD, BACK):
                sign = 1.0 if seg.kind == FORWARD else -1.0
                travelled = sign * (
                    (pose.x - s0.x) * math.cos(s0.theta)
                    + (pose.y - s0.y) * math.sin(s0.theta)
                )
                remaining = seg.amount - travelled
                if remaining <= _SEG_DONE_M:
                    self._next_segment()
                    continue
                free = guard.free_distance(
                    pose,
                    sign * SPEED_MPS,
                    0.0,
                    pts,
                    min(cfg.horizon_m, remaining + 0.3),
                )
                # Ease off toward the end of the move: the pose lags the
                # robot by a few tenths of a second on a real base.
                v = min(SPEED_MPS, max(MIN_SPEED_MPS, remaining * 1.5))
                if math.isfinite(free):
                    v = min(v, 0.9 * (free - cfg.stop_gap_m) / cfg.time_to_collision_s)
                if v < LIN_EPS_MPS:
                    if remaining <= STEP_M:
                        # Close enough: the last few cm were the margin.
                        self._next_segment()
                        continue
                    self._abort()
                    return None
                return sign * v, 0.0, 0.0
            if seg.kind in (SLIDE_LEFT, SLIDE_RIGHT):
                sign = 1.0 if seg.kind == SLIDE_LEFT else -1.0
                # Along the body's left axis at the start, (-sin, cos).
                travelled = sign * (
                    -(pose.x - s0.x) * math.sin(s0.theta)
                    + (pose.y - s0.y) * math.cos(s0.theta)
                )
                remaining = seg.amount - travelled
                if remaining <= _SEG_DONE_M:
                    self._next_segment()
                    continue
                speed = _slide_speed(guard)
                free = guard.free_distance(
                    pose,
                    0.0,
                    0.0,
                    pts,
                    min(cfg.horizon_m, remaining + 0.3),
                    vy=sign * max(speed, MIN_SPEED_MPS),
                )
                v = min(speed, max(MIN_SPEED_MPS, remaining * 1.5))
                if math.isfinite(free):
                    v = min(v, 0.9 * (free - cfg.stop_gap_m) / cfg.time_to_collision_s)
                if speed <= 0.0 or v < LIN_EPS_MPS:
                    if remaining <= STEP_M:
                        self._next_segment()
                        continue
                    self._abort()
                    return None
                return 0.0, sign * v, 0.0
            sign = 1.0 if seg.kind == LEFT else -1.0
            # Summed tick by tick: a turn the long way round is over 180 deg.
            self._turned += sign * conv.normalize_angle(pose.theta - self._last_theta)
            self._last_theta = pose.theta
            remaining = seg.amount - self._turned
            if remaining <= _SEG_DONE_RAD:
                self._next_segment()
                continue
            free = guard.free_rotation(pose, sign, pts)
            w = min(TURN_RAD_S, max(MIN_TURN_RAD_S, remaining * 2.0))
            if math.isfinite(free):
                # A little under what the veto allows, so the rate limiter's
                # lag never pushes the command over it.
                w = min(w, 0.9 * (free - cfg.rot_step_rad) / 0.5)
            if w < ANG_EPS_RAD_S:
                if remaining <= STEP_RAD:
                    self._next_segment()
                    continue
                self._abort()
                return None
            return 0.0, 0.0, sign * w
        self.cancel()
        return None

    def _next_segment(self) -> None:
        self._i += 1
        self._seg_start = None
        self._settle = SETTLE_TICKS if self.active else 0
