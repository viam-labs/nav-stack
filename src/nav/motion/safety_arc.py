"""Slow whatever moves where the safety sensor does not look.

A certified personnel-detection sensor covers an arc of directions around the
robot (``safety_arc_deg`` wide, centered ``safety_arc_center_deg`` from
straight ahead). Motion into that arc is protected by the sensor. Motion in
any other direction is not, and is held to ``safety_arc_outside_max_velocity``
(0.3 m/s unless set).

The rule is per point of the body, not per robot. Driving straight, every
point moves the same way and the rule reads "reversing and sliding sideways
are slow". Turning, each point of the outline moves its own way: in a turn in
place one front corner swings forward and the other backward, so the turn
rate is held to what keeps the fastest such corner at the limit. Arms and
attachments that reach past the base count: they swing farther and faster.

A command over the limit is slowed as a whole, forward, sideways and turn
together, so the robot drives the same path more slowly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

# ``x_min, x_max, y_min, y_max`` in the body frame (+x forward, +y left).
Rect = Tuple[float, float, float, float]

# A direction this close to the arc's edge counts as inside it.
_EDGE_TOL_RAD = 1e-9


@dataclass(frozen=True)
class SafetyArc:
    """The directions a safety sensor covers, and the speed limit outside them."""

    width_deg: float
    center_deg: float = 0.0
    outside_max_mps: float = 0.3

    def covers(self, vx: float, vy: float) -> bool:
        """Whether motion along ``(vx, vy)`` (body frame) heads into the arc."""
        if self.width_deg >= 360.0:
            return True
        if self.width_deg <= 0.0:
            return False
        off = math.atan2(vy, vx) - math.radians(self.center_deg)
        off = math.atan2(math.sin(off), math.cos(off))
        return abs(off) <= math.radians(self.width_deg) / 2.0 + _EDGE_TOL_RAD

    def _edges(self) -> Tuple[Tuple[float, float], ...]:
        """Unit vectors along the arc's two edges (none for no arc or a full one)."""
        if self.width_deg <= 0.0 or self.width_deg >= 360.0:
            return ()
        center = math.radians(self.center_deg)
        half = math.radians(self.width_deg) / 2.0
        return (
            (math.cos(center + half), math.sin(center + half)),
            (math.cos(center - half), math.sin(center - half)),
        )


def body_rects(half_length_m: float, half_width_m: float, body=None) -> List[Rect]:
    """The base's rectangle, then one per part reaching past it (``robot_body``)."""
    hl, hw = float(half_length_m), float(half_width_m)
    rects: List[Rect] = [(-hl, hl, -hw, hw)]
    if body is not None:
        try:
            parts = body.parts()
        except Exception:  # noqa: BLE001 - the base alone still limits the turn
            parts = ()
        rects.extend(
            (float(p.x_min), float(p.x_max), float(p.y_min), float(p.y_max))
            for p in parts
        )
    return rects


def fastest_uncovered_speed(
    vx: float, vy: float, vtheta: float, arc: SafetyArc, rects: Iterable[Rect]
) -> float:
    """Speed of the fastest point of the outline moving outside the arc (m/s).

    A point at ``(px, py)`` moves at ``(vx - vtheta * py, vy + vtheta * px)``.
    Along one side of a rectangle that velocity changes in a straight line, so
    its speed peaks at an end of whatever stretch of the side is outside the
    arc: a corner, or the point where the direction of motion crosses an edge
    of the arc. Both are checked, so nothing between the corners is missed.
    """
    if arc.width_deg >= 360.0:
        return 0.0
    edges = arc._edges() if vtheta != 0.0 else ()
    top = 0.0
    for x0, x1, y0, y1 in rects:
        corners = ((x1, y1), (x0, y1), (x0, y0), (x1, y0))
        vels = [(vx - vtheta * py, vy + vtheta * px) for px, py in corners]
        for i in range(4):
            ax, ay = vels[i]
            speed = math.hypot(ax, ay)
            if speed > top and not arc.covers(ax, ay):
                top = speed
            bx, by = vels[(i + 1) % 4]
            dx, dy = bx - ax, by - ay
            for ux, uy in edges:
                den = dx * uy - dy * ux
                if abs(den) < 1e-12:
                    continue
                t = -(ax * uy - ay * ux) / den
                if not 0.0 < t < 1.0:
                    continue
                cx, cy = ax + t * dx, ay + t * dy
                if cx * ux + cy * uy > 0.0:
                    top = max(top, math.hypot(cx, cy))
    return top


def limit_twist(
    vx: float, vy: float, vtheta: float, arc: SafetyArc, rects: Sequence[Rect]
) -> Tuple[float, float, float]:
    """The twist, slowed as a whole until nothing outside the arc beats the limit."""
    top = fastest_uncovered_speed(vx, vy, vtheta, arc, rects)
    cap = max(0.0, float(arc.outside_max_mps))
    if top <= cap + 1e-12:
        return vx, vy, vtheta
    scale = cap / top
    return vx * scale, vy * scale, vtheta * scale


def turn_in_place_max_rad_s(arc: SafetyArc, rects: Sequence[Rect]) -> Optional[float]:
    """The fastest turn in place the limit allows; None when it does not limit one."""
    top = fastest_uncovered_speed(0.0, 0.0, 1.0, arc, rects)
    if top <= 0.0:
        return None
    return max(0.0, float(arc.outside_max_mps)) / top
