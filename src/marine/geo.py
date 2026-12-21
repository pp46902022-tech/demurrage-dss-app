"""Geofencing engine: polygon / circle / corridor zones, vectorised point-in-zone tests.

Coordinates are never invented here. Zones come from a GeoJSON file that an authorised user prepares from verified
charts or port drawings (CRS 'lonlat', WGS84). A schematic frame ('local_km', kilometres on a flat plane) exists only
for the clearly-labelled synthetic demonstration; it is not a chart of Jawahar Dweep.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

R_EARTH_KM = 6371.0088
# Higher wins where zones overlap (a berth box inside the port area is a berth).
ZONE_PRIORITY = {"BERTH": 7, "SPM": 6, "MANOEUVRING": 5, "CHANNEL": 4, "ANCHORAGE": 3, "WAITING": 2, "PORT_AREA": 1}
ZONE_TYPES = list(ZONE_PRIORITY)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def to_xy_km(lat, lon, lat0, lon0):
    """Local equirectangular projection (accurate to well under 1% over a port area)."""
    x = np.radians(np.asarray(lon, float) - lon0) * R_EARTH_KM * np.cos(np.radians(lat0))
    y = np.radians(np.asarray(lat, float) - lat0) * R_EARTH_KM
    return x, y


def _pip(x, y, poly):
    """Ray casting, vectorised over points. poly: (n,2) array, closed or open."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    inside = np.zeros(x.shape, bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def _dist_to_polyline(x, y, line):
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = (ab ** 2).sum(1)
    L2[L2 == 0] = 1e-12
    t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / L2, 0, 1)
    cx, cy = a[:, 0] + t * ab[:, 0], a[:, 1] + t * ab[:, 1]
    return np.sqrt((x - cx) ** 2 + (y - cy) ** 2).min(1)


@dataclass
class Zone:
    zone_id: str
    zone_type: str
    shape: str                       # polygon | circle | corridor
    coords: np.ndarray               # polygon ring / circle centre (1,2) / corridor centre line, in (x, y) of the CRS
    radius_km: float = 0.0           # circle radius or corridor half-width
    berth_id: Optional[str] = None
    verified: bool = False
    source: str = ""


@dataclass
class GeofenceSet:
    crs: str                          # lonlat | local_km
    zones: List[Zone] = field(default_factory=list)
    origin: tuple = (0.0, 0.0)        # (lat0, lon0) for projection when crs == lonlat
    label: str = ""

    @property
    def verified(self) -> bool:
        return bool(self.zones) and all(z.verified for z in self.zones)

    def _xy(self, a, b):
        """a, b = lat, lon for lonlat sets; x, y for local_km sets."""
        if self.crs == "lonlat":
            return to_xy_km(a, b, *self.origin)
        return np.asarray(a, float), np.asarray(b, float)

    def _zone_xy(self, z: Zone):
        if self.crs == "lonlat":
            x, y = to_xy_km(z.coords[:, 1], z.coords[:, 0], *self.origin)   # GeoJSON order lon, lat
            return np.column_stack([x, y])
        return z.coords

    def membership(self, a, b) -> pd.DataFrame:
        """Boolean matrix: rows = points, columns = zone ids."""
        x, y = self._xy(a, b)
        out = {}
        for z in self.zones:
            c = self._zone_xy(z)
            if z.shape == "polygon":
                out[z.zone_id] = _pip(x, y, c)
            elif z.shape == "circle":
                out[z.zone_id] = np.hypot(x - c[0, 0], y - c[0, 1]) <= z.radius_km
            else:
                out[z.zone_id] = _dist_to_polyline(x, y, c) <= z.radius_km
        return pd.DataFrame(out, index=range(len(x)))

    def classify(self, a, b) -> pd.DataFrame:
        """Highest-priority zone for each point: zone_id, zone_type, berth_id (None outside all zones)."""
        m = self.membership(a, b)
        meta = {z.zone_id: z for z in self.zones}
        best_id, best_type, best_berth = [], [], []
        for _, row in m.iterrows():
            hits = [meta[k] for k, v in row.items() if v]
            if not hits:
                best_id.append(None); best_type.append("OUTSIDE"); best_berth.append(None)
                continue
            z = max(hits, key=lambda q: ZONE_PRIORITY.get(q.zone_type, 0))
            best_id.append(z.zone_id); best_type.append(z.zone_type); best_berth.append(z.berth_id)
        return pd.DataFrame(dict(zone_id=best_id, zone_type=best_type, berth_id=best_berth))

    def distance_to(self, zone_type: str, a, b) -> np.ndarray:
        """Distance (km) from each point to the nearest zone of a type (0 inside)."""
        x, y = self._xy(a, b)
        best = np.full(np.shape(x), np.inf)
        for z in self.zones:
            if z.zone_type != zone_type:
                continue
            c = self._zone_xy(z)
            if z.shape == "circle":
                d = np.maximum(np.hypot(x - c[0, 0], y - c[0, 1]) - z.radius_km, 0)
            elif z.shape == "corridor":
                d = np.maximum(_dist_to_polyline(x, y, c) - z.radius_km, 0)
            else:
                ring = np.vstack([c, c[:1]])
                d = np.where(_pip(x, y, c), 0, _dist_to_polyline(x, y, ring))
            best = np.minimum(best, d)
        return best

    def to_geojson(self) -> dict:
        feats = []
        for z in self.zones:
            if z.shape == "polygon":
                geom = {"type": "Polygon", "coordinates": [z.coords.tolist() + [z.coords[0].tolist()]]}
            elif z.shape == "circle":
                geom = {"type": "Point", "coordinates": z.coords[0].tolist()}
            else:
                geom = {"type": "LineString", "coordinates": z.coords.tolist()}
            feats.append({"type": "Feature", "geometry": geom,
                          "properties": {"zone_id": z.zone_id, "zone_type": z.zone_type, "berth_id": z.berth_id,
                                         "radius_km": z.radius_km, "verified": z.verified, "source": z.source}})
        return {"type": "FeatureCollection", "crs_note": self.crs, "label": self.label, "features": feats}


def from_geojson(obj, crs: str = "lonlat") -> GeofenceSet:
    """Build zones from a GeoJSON FeatureCollection.

    Properties used: zone_id, zone_type (one of ZONE_TYPES), berth_id, radius_km (Point = circle, LineString = corridor
    half-width), verified (bool), source (text). Polygons follow GeoJSON order (lon, lat)."""
    if isinstance(obj, (str, bytes)):
        obj = json.loads(obj)
    zones = []
    for i, f in enumerate(obj.get("features", [])):
        p, g = f.get("properties", {}) or {}, f["geometry"]
        zt = str(p.get("zone_type", "PORT_AREA")).upper()
        if zt not in ZONE_PRIORITY:
            raise ValueError(f"Feature {i}: zone_type '{zt}' is not one of {ZONE_TYPES}")
        zid = str(p.get("zone_id") or f"{zt}_{i}")
        if g["type"] == "Polygon":
            ring = np.asarray(g["coordinates"][0], float)
            if len(ring) > 3 and np.allclose(ring[0], ring[-1]):
                ring = ring[:-1]
            zones.append(Zone(zid, zt, "polygon", ring, 0, p.get("berth_id"), bool(p.get("verified")), p.get("source", "")))
        elif g["type"] == "Point":
            r = float(p.get("radius_km") or 0)
            if r <= 0:
                raise ValueError(f"Feature {zid}: a Point needs radius_km > 0 (circular zone)")
            zones.append(Zone(zid, zt, "circle", np.asarray([g["coordinates"]], float), r, p.get("berth_id"),
                              bool(p.get("verified")), p.get("source", "")))
        elif g["type"] == "LineString":
            r = float(p.get("radius_km") or 0)
            if r <= 0:
                raise ValueError(f"Feature {zid}: a LineString corridor needs radius_km (half-width) > 0")
            zones.append(Zone(zid, zt, "corridor", np.asarray(g["coordinates"], float), r, p.get("berth_id"),
                              bool(p.get("verified")), p.get("source", "")))
        else:
            raise ValueError(f"Feature {zid}: geometry {g['type']} not supported (Polygon, Point+radius, LineString+radius)")
    gs = GeofenceSet(crs=crs, zones=zones, label=obj.get("label", ""))
    if crs == "lonlat" and zones:
        pts = np.vstack([z.coords for z in zones])
        gs.origin = (float(pts[:, 1].mean()), float(pts[:, 0].mean()))
    return gs


def schematic_demo() -> GeofenceSet:
    """SYNTHETIC schematic for the demonstration only - a flat km plane, not a chart of Jawahar Dweep."""
    def box(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    zones = [Zone("PORT", "PORT_AREA", "polygon", box(-12, -10, 8, 10), source="synthetic schematic")]
    zones.append(Zone("ANCH_A", "ANCHORAGE", "polygon", box(-11, -6, -5, 2), source="synthetic schematic"))
    zones.append(Zone("ANCH_B", "ANCHORAGE", "polygon", box(-11, 3, -6, 8), source="synthetic schematic"))
    zones.append(Zone("CHANNEL", "CHANNEL", "corridor", np.array([[-5, -1], [0, 0], [3, 0.5]]), 0.6, source="synthetic schematic"))
    for i, b in enumerate(["JD1", "JD2", "JD3", "JD4", "JD5"]):
        x = 3.6 + i * 0.7
        zones.append(Zone(f"BERTH_{b}", "BERTH", "polygon", box(x, 0.0, x + 0.45, 1.2), berth_id=b,
                          source="synthetic schematic"))
    zones.append(Zone("MANOEUVRE", "MANOEUVRING", "circle", np.array([[4.8, -0.6]]), 1.0, source="synthetic schematic"))
    return GeofenceSet(crs="local_km", zones=zones, label="SYNTHETIC SCHEMATIC - not a chart; positions are illustrative")
