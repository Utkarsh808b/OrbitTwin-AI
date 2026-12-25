"""Simplified circular-orbit model and ground-station visibility utilities.

This is an educational, physics-informed visualization model for a hackathon
prototype, not an operational ephemeris propagator (no J2, drag, or SRP).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
MU_KM3_S2 = 398600.4418
SIDEREAL_DAY_S = 86164.0905

# Representative real-world LEO ground stations (name -> lat_deg, lon_deg).
GROUND_STATIONS: dict[str, tuple[float, float]] = {
    "Bengaluru (ISTRAC)": (13.034, 77.512),
    "Svalbard (KSAT)": (78.230, 15.390),
    "Kourou (ESA)": (5.251, -52.804),
    "Goldstone (NASA)": (35.426, -116.890),
    "Hartebeesthoek (SANSA)": (-25.887, 27.685),
    "Canberra (CDSCC)": (-35.401, 148.982),
}


def orbital_period_minutes(altitude_km: float) -> float:
    """Return theoretical circular-orbit period in minutes via Kepler's third law."""
    r_m = (EARTH_RADIUS_KM + altitude_km) * 1000.0
    mu_m3_s2 = MU_KM3_S2 * 1e9
    period_s = 2.0 * np.pi * np.sqrt(r_m**3 / mu_m3_s2)
    return float(period_s / 60.0)


def orbital_velocity_km_s(altitude_km: float) -> float:
    """Return circular orbital speed in km/s."""
    r_km = EARTH_RADIUS_KM + altitude_km
    return float(np.sqrt(MU_KM3_S2 / r_km))


def ground_track_footprint_radius_deg(altitude_km: float, min_elevation_deg: float = 10.0) -> float:
    """Approximate geocentric half-angle (degrees) of satellite visibility footprint."""
    r = EARTH_RADIUS_KM + altitude_km
    el = np.deg2rad(np.clip(min_elevation_deg, 0.0, 89.0))
    sin_eta = (EARTH_RADIUS_KM / r) * np.cos(el)
    sin_eta = np.clip(sin_eta, -1.0, 1.0)
    psi = np.pi / 2.0 - el - np.arcsin(sin_eta)
    return float(np.rad2deg(psi))


def _geodetic_to_ecef(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float, radius_km: float):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    x = radius_km * np.cos(lat) * np.cos(lon)
    y = radius_km * np.cos(lat) * np.sin(lon)
    z = radius_km * np.sin(lat)
    return x, y, z


def compute_station_elevation_deg(
    sat_lat_deg: np.ndarray,
    sat_lon_deg: np.ndarray,
    altitude_km: float,
    station_lat_deg: float,
    station_lon_deg: float,
) -> np.ndarray:
    """Compute approximate topocentric elevation angle (deg) from a spherical Earth station."""
    r_sat = EARTH_RADIUS_KM + altitude_km
    sx, sy, sz = _geodetic_to_ecef(sat_lat_deg, sat_lon_deg, r_sat)
    gx, gy, gz = _geodetic_to_ecef(station_lat_deg, station_lon_deg, EARTH_RADIUS_KM)

    dx, dy, dz = sx - gx, sy - gy, sz - gz
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Local zenith unit vector at the ground station on a spherical Earth.
    nx, ny, nz = gx / EARTH_RADIUS_KM, gy / EARTH_RADIUS_KM, gz / EARTH_RADIUS_KM
    sin_el = np.clip((dx * nx + dy * ny + dz * nz) / np.maximum(dist, 1e-9), -1.0, 1.0)
    return np.rad2deg(np.arcsin(sin_el))


def split_antimeridian(lon_deg: np.ndarray, lat_deg: np.ndarray, threshold: float = 180.0):
    """Insert NaNs wherever longitude jumps across ±180° so map lines never streak."""
    lon = np.asarray(lon_deg, dtype=float)
    lat = np.asarray(lat_deg, dtype=float)
    if len(lon) < 2:
        return lon, lat
    jumps = np.abs(np.diff(lon)) > threshold
    out_lon = []
    out_lat = []
    for i in range(len(lon)):
        out_lon.append(lon[i])
        out_lat.append(lat[i])
        if i < len(jumps) and jumps[i]:
            out_lon.append(np.nan)
            out_lat.append(np.nan)
    return np.array(out_lon), np.array(out_lat)


def simulate_orbit(
    duration_hours: float = 24,
    step_seconds: int = 60,
    altitude_km: float = 500,
    inclination_deg: float = 51.6,
    earth_rotation: bool = True,
) -> pd.DataFrame:
    """Return a DataFrame with a simplified circular orbit and approximate ground track."""
    n = int(duration_hours * 3600 / step_seconds) + 1
    t = np.arange(n, dtype=float) * step_seconds
    r = EARTH_RADIUS_KM + float(altitude_km)
    omega = np.sqrt(MU_KM3_S2 / r**3)  # rad/s
    inc = np.deg2rad(inclination_deg)
    theta = omega * t

    # Circular orbit in an inclined plane; RAAN and initial phase set to zero.
    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.cos(inc)
    z = r * np.sin(theta) * np.sin(inc)

    # Approximate inertial longitude corrected for sidereal Earth rotation.
    lon = np.rad2deg(np.arctan2(y, x))
    if earth_rotation:
        lon = (lon - 360.0 * t / SIDEREAL_DAY_S + 180.0) % 360.0 - 180.0
    lat = np.rad2deg(np.arctan2(z, np.sqrt(x * x + y * y)))
    radius = np.sqrt(x * x + y * y + z * z)
    velocity = np.full(n, orbital_velocity_km_s(altitude_km), dtype=float)

    return pd.DataFrame(
        {
            "time_min": t / 60.0,
            "x_km": x,
            "y_km": y,
            "z_km": z,
            "orbital_radius_km": radius,
            "altitude_km": radius - EARTH_RADIUS_KM,
            "velocity_km_s": velocity,
            "latitude_deg": lat,
            "longitude_deg": lon,
            "orbit_phase_rad": theta % (2.0 * np.pi),
        }
    )
