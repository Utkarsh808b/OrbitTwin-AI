"""Physics-informed simplified power, thermal, data-buffer, and comms subsystem models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.orbit import GROUND_STATIONS, compute_station_elevation_deg

DATA_BUFFER_CAPACITY_MB = 512.0
PAYLOAD_DATA_RATE_MB_MIN = 0.28
DOWNLINK_RATE_MB_MIN = 8.0
INITIAL_BUFFER_MB = 25.0


def apply_comms_model(
    df: pd.DataFrame,
    comms_mode: str = "Ground-station visibility",
    selected_stations: list[str] | None = None,
    min_elevation_deg: float = 10.0,
) -> pd.DataFrame:
    """Populate communication_status, signal_strength_db, active_ground_station, elevation_deg."""
    out = df.copy()
    n = len(out)
    phase = out["orbit_phase_rad"].to_numpy()

    if comms_mode == "Ground-station visibility":
        stations = selected_stations or list(GROUND_STATIONS.keys())[:3]
        valid_stations = [s for s in stations if s in GROUND_STATIONS]
        if not valid_stations:
            valid_stations = ["Bengaluru (ISTRAC)"]

        altitude_km = float(out["altitude_km"].iloc[0]) if "altitude_km" in out.columns else 500.0
        lats = out["latitude_deg"].to_numpy()
        lons = out["longitude_deg"].to_numpy()

        best_el = np.full(n, -90.0, dtype=float)
        best_station = np.full(n, "None", dtype=object)

        for name in valid_stations:
            gs_lat, gs_lon = GROUND_STATIONS[name]
            el = compute_station_elevation_deg(lats, lons, altitude_km, gs_lat, gs_lon)
            better = el > best_el
            best_el[better] = el[better]
            best_station[better] = name

        contact = best_el >= float(min_elevation_deg)
        status = np.where(contact, "CONTACT", "NO CONTACT")
        # Illustrative elevation-dependent signal curve: -102 dB at horizon to -70 dB at zenith.
        el_norm = np.clip(
            (best_el - min_elevation_deg) / max(90.0 - min_elevation_deg, 1.0),
            0.0,
            1.0,
        )
        signal = np.where(contact, -102.0 + 32.0 * np.sqrt(el_norm), -120.0)

        out["communication_status"] = status
        out["signal_strength_db"] = signal
        out["active_ground_station"] = np.where(contact, best_station, "None")
        out["elevation_deg"] = np.where(contact, np.round(best_el, 1), np.nan)
    else:
        # Simplified recurring orbital phase windows (matches the starter guide).
        contact = (phase < 0.55) | (phase > 5.75)
        out["communication_status"] = np.where(contact, "CONTACT", "NO CONTACT")
        out["signal_strength_db"] = np.where(contact, -75.0, -120.0)
        out["active_ground_station"] = np.where(contact, "Periodic Window", "None")
        out["elevation_deg"] = np.nan

    return out


def simulate_data_buffer(
    df: pd.DataFrame,
    step_seconds: int = 60,
    capacity_mb: float = DATA_BUFFER_CAPACITY_MB,
    initial_mb: float = INITIAL_BUFFER_MB,
    generation_mb_min: float = PAYLOAD_DATA_RATE_MB_MIN,
    downlink_mb_min: float = DOWNLINK_RATE_MB_MIN,
) -> pd.DataFrame:
    """Model store-and-forward onboard telemetry/payload data buffer (MB)."""
    out = df.copy()
    n = len(out)
    dt_min = step_seconds / 60.0
    in_contact = (out["communication_status"].to_numpy() == "CONTACT")

    buffer_mb = np.zeros(n, dtype=float)
    downlink_rate = np.zeros(n, dtype=float)
    buffer_mb[0] = np.clip(initial_mb, 0.0, capacity_mb)

    for i in range(1, n):
        generated = generation_mb_min * dt_min
        if in_contact[i]:
            dl = min(buffer_mb[i - 1] + generated, downlink_mb_min * dt_min)
            downlink_rate[i] = dl / max(dt_min, 1e-9)
            buffer_mb[i] = np.clip(buffer_mb[i - 1] + generated - dl, 0.0, capacity_mb)
        else:
            buffer_mb[i] = np.clip(buffer_mb[i - 1] + generated, 0.0, capacity_mb)

    out["data_buffer_mb"] = buffer_mb
    out["downlink_rate_mb_min"] = downlink_rate
    return out


def add_subsystem_telemetry(
    orbit_df: pd.DataFrame,
    step_seconds: int = 60,
    battery_capacity_wh: float = 40.0,
    initial_battery_wh: float = 32.0,
    solar_power_w: float = 20.0,
    base_load_w: float = 8.0,
    scenario: str = "Normal mission",
    comms_mode: str = "Ground-station visibility",
    selected_stations: list[str] | None = None,
    min_elevation_deg: float = 10.0,
) -> pd.DataFrame:
    """Generate battery, solar, load, thermal, comms, and onboard buffer telemetry."""
    df = orbit_df.reset_index(drop=True).copy()
    n = len(df)
    dt_h = step_seconds / 3600.0
    phase = df["orbit_phase_rad"].to_numpy()

    # Simplified eclipse: shadow for a fixed portion of each orbit.
    # Replace with Sun-vector / Earth-shadow geometry for higher fidelity.
    eclipse = np.sin(phase) < -0.35
    solar = np.where(eclipse, 0.0, float(solar_power_w))
    load = np.full(n, float(base_load_w), dtype=float)

    if scenario == "Battery degradation":
        load += np.linspace(0.0, 5.0, n)
        solar *= 0.85
    elif scenario == "Solar panel degradation":
        solar *= 0.55
    elif scenario == "High payload demand":
        load += 7.0

    battery = np.zeros(n, dtype=float)
    battery[0] = min(float(initial_battery_wh), float(battery_capacity_wh))
    for i in range(1, n):
        battery[i] = np.clip(
            battery[i - 1] + (solar[i - 1] - load[i - 1]) * dt_h,
            0.0,
            float(battery_capacity_wh),
        )

    # Lumped first-order thermal approximation with visible sunlight/eclipse cycling.
    # Units and coefficients are illustrative, not a validated spacecraft thermal model.
    temp = np.zeros(n, dtype=float)
    temp[0] = 22.0
    for i in range(1, n):
        sunlight_heat = 0.08 * solar[i - 1]
        load_heat = 0.18 * load[i - 1]
        cooling = 0.11 * (temp[i - 1] - 12.0)
        temp[i] = temp[i - 1] + (sunlight_heat + load_heat - cooling) * dt_h

    df["eclipse"] = eclipse
    df["solar_power_w"] = solar
    df["load_power_w"] = load
    df["net_power_w"] = solar - load
    df["battery_wh"] = battery
    df["battery_pct"] = (battery / max(float(battery_capacity_wh), 1e-9)) * 100.0
    df["temperature_c"] = temp

    df = apply_comms_model(
        df,
        comms_mode=comms_mode,
        selected_stations=selected_stations,
        min_elevation_deg=min_elevation_deg,
    )
    df = simulate_data_buffer(df, step_seconds=step_seconds)

    df["is_injected_fault"] = False
    df["fault_type"] = "Nominal"
    return df
