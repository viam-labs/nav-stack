"""Named-locations store (CRUD), scoped to a single map.

A location is a named pose in the map frame, stored in meters/radians in the
map's ``metadata.json`` (see ``record.py``). Routes name locations, so renaming
or deleting one rewrites the routes in the same write.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..naming import validate_name
from .record import MapRecord
from .routes import Route, drop_waypoints, rename_waypoints


def validate_location_name(name: str) -> str:
    return validate_name(name, "location")


@dataclass
class Location:
    name: str
    x: float  # meters, map frame
    y: float  # meters, map frame
    theta: float = 0.0  # radians, map frame

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Location":
        return cls(
            name=d["name"],
            x=float(d["x"]),
            y=float(d["y"]),
            theta=float(d.get("theta", 0.0)),
        )


class LocationStore:
    """The locations of the map in ``map_dir``."""

    def __init__(self, map_dir: Path):
        self._record = MapRecord(map_dir)
        self._locations: Dict[str, Location] = {}
        self._load()

    def _load(self) -> None:
        self._locations = {}
        for item in self._record.section("locations"):
            loc = Location.from_dict(item)
            self._locations[loc.name] = loc

    def _save(
        self, routes_change: Optional[Callable[[List[Route]], Any]] = None
    ) -> None:
        """Write the locations, and apply ``routes_change`` to the routes in the same write."""
        locations = [loc.to_dict() for loc in self._locations.values()]

        def _apply(data: Dict[str, Any]) -> None:
            data["locations"] = locations
            if routes_change is not None:
                routes = [Route.from_dict(r) for r in data["routes"]]
                routes_change(routes)
                data["routes"] = [r.to_dict() for r in routes]

        self._record.update(_apply)

    # -- CRUD ----------------------------------------------------------------
    def add(self, name: str, x: float, y: float, theta: float = 0.0) -> Location:
        name = validate_location_name(name)
        if name in self._locations:
            raise ValueError(f"location {name!r} already exists")
        loc = Location(name=name, x=float(x), y=float(y), theta=float(theta))
        self._locations[name] = loc
        self._save()
        return loc

    def get(self, name: str) -> Location:
        if name not in self._locations:
            raise KeyError(f"location {name!r} not found")
        return self._locations[name]

    def list(self) -> List[Location]:
        return list(self._locations.values())

    def update(
        self,
        name: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        theta: Optional[float] = None,
        new_name: Optional[str] = None,
    ) -> Location:
        loc = self.get(name)
        if x is not None:
            loc.x = float(x)
        if y is not None:
            loc.y = float(y)
        if theta is not None:
            loc.theta = float(theta)
        if new_name is not None and new_name != name:
            new_name = validate_location_name(new_name)
            if new_name in self._locations:
                raise ValueError(f"location {new_name!r} already exists")
            del self._locations[name]
            loc.name = new_name
            self._locations[new_name] = loc
            self._save(lambda routes: rename_waypoints(routes, name, new_name))
        else:
            self._save()
        return loc

    def delete(self, name: str) -> None:
        """Delete a location and remove it from every route's waypoints."""
        if name not in self._locations:
            raise KeyError(f"location {name!r} not found")
        del self._locations[name]
        self._save(lambda routes: drop_waypoints(routes, name))

    def delete_all(self) -> None:
        """Delete every location and empty every route (the routes remain)."""
        self._locations.clear()

        def _clear(routes: List[Route]) -> None:
            for route in routes:
                route.waypoints = []

        self._save(_clear)
