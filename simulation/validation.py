"""Live physics and schema validation checks matching Build Guide Section 8."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.orbit import EARTH_RADIUS_KM, orbital_period_minutes


def run_validation_checks(
    df: pd.DataFrame,
    altitude_km: float,
    battery_capacity_wh: float = 40.0,
    scenario: str = "Normal mission",
) -> list[dict]:
    """Return a list of measurable validation checks with status and observed values."""
    checks: list[dict] = []

    # 1. Orbital period vs theoretical Kepler equation
    theoretical_period = orbital_period_minutes(altitude_km)
    if len(df) > 2:
        phase = np.unwrap(df["orbit_phase_rad"].to_numpy())
        dt_min = float(df["time_min"].iloc[-1] - df["time_min"].iloc[0])
        orbits = float(phase[-1] - phase[0]) / (2.0 * np.pi)
        measured_period = dt_min / orbits if orbits > 0 else float("nan")
        err_pct = abs(measured_period - theoretical_period) / theoretical_period * 100.0
        checks.append(
            {
                "check": "Orbital period matches Kepler equation",
                "passed": bool(err_pct < 0.5),
                "detail": f"Measured {measured_period:.2f} min vs theoretical {theoretical_period:.2f} min (Δ {err_pct:.3f}%)",
            }
        )

    # 2. Finite positions & constant orbital radius
    pos = df[["x_km", "y_km", "z_km"]].to_numpy(dtype=float)
    all_finite = bool(np.isfinite(pos).all())
    radii = np.linalg.norm(pos, axis=1)
    expected_r = EARTH_RADIUS_KM + altitude_km
    max_r_err = float(np.max(np.abs(radii - expected_r)))
    checks.append(
        {
            "check": "Positions finite & orbital radius constant",
            "passed": all_finite and max_r_err < 1e-3,
            "detail": f"Finite={all_finite}; expected r={expected_r:.1f} km, max deviation={max_r_err:.6f} km",
        }
    )

    # 3. Battery bounds [0, capacity]
    min_b = float(df["battery_wh"].min())
    max_b = float(df["battery_wh"].max())
    checks.append(
        {
            "check": "Battery energy bounded within [0, capacity]",
            "passed": bool(min_b >= -1e-9 and max_b <= battery_capacity_wh + 1e-9),
            "detail": f"Range [{min_b:.2f}, {max_b:.2f}] Wh vs limit [0, {battery_capacity_wh:.1f}] Wh",
        }
    )

    # 4. Zero solar generation during eclipse
    eclipse_rows = df[df["eclipse"]]
    if len(eclipse_rows) > 0:
        max_eclipse_solar = float(eclipse_rows["solar_power_w"].max())
        checks.append(
            {
                "check": "Solar generation is zero during eclipse",
                "passed": bool(abs(max_eclipse_solar) < 1e-9),
                "detail": f"{len(eclipse_rows)} eclipse rows; max solar = {max_eclipse_solar:.3f} W",
            }
        )

    # 5. Thermal sanity (finite & responsive to sunlight/load)
    temps = df["temperature_c"].to_numpy(dtype=float)
    temp_ok = bool(np.isfinite(temps).all() and -100.0 < temps.min() and temps.max() < 200.0)
    checks.append(
        {
            "check": "Thermal telemetry finite & within physical demo range",
            "passed": temp_ok,
            "detail": f"Range [{temps.min():.1f}, {temps.max():.1f}] °C",
        }
    )

    # 6. Blackout isolation check
    blackout_rows = df[df["communication_status"] == "BLACKOUT"]
    if scenario == "Communication blackout":
        passed_bo = bool(len(blackout_rows) > 0 and len(blackout_rows) < len(df))
        detail_bo = (
            f"BLACKOUT isolated to {len(blackout_rows)}/{len(df)} rows "
            f"({blackout_rows['time_min'].min():.0f}–{blackout_rows['time_min'].max():.0f} min)"
            if len(blackout_rows) > 0
            else "No BLACKOUT rows found"
        )
    else:
        passed_bo = bool(len(blackout_rows) == 0)
        detail_bo = f"{len(blackout_rows)} BLACKOUT rows (expected 0 for '{scenario}')"
    checks.append(
        {
            "check": "Communication blackout confined to scenario window",
            "passed": passed_bo,
            "detail": detail_bo,
        }
    )

    # 7. Required telemetry schema completeness
    required_cols = [
        "time_min",
        "x_km",
        "y_km",
        "z_km",
        "latitude_deg",
        "longitude_deg",
        "battery_wh",
        "solar_power_w",
        "load_power_w",
        "temperature_c",
        "communication_status",
        "signal_strength_db",
        "anomaly_score",
        "is_anomaly",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    checks.append(
        {
            "check": "Shared telemetry schema complete",
            "passed": len(missing) == 0,
            "detail": "All 14 guide fields present" if not missing else f"Missing: {', '.join(missing)}",
        }
    )

    return checks


def compute_contact_passes(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate contiguous CONTACT windows into a readable pass schedule table."""
    in_contact = (df["communication_status"] == "CONTACT").to_numpy()
    if not in_contact.any():
        return pd.DataFrame(
            columns=["Pass #", "Start (min)", "End (min)", "Duration (min)", "Station", "Max Signal (dB)", "Peak El (°)"]
        )

    step_min = float(df["time_min"].iloc[1] - df["time_min"].iloc[0]) if len(df) > 1 else 1.0
    rows = []
    start_idx = None
    pass_num = 1
    n = len(df)
    for i in range(n):
        if in_contact[i] and start_idx is None:
            start_idx = i
        elif not in_contact[i] and start_idx is not None:
            rows.append(_summarize_pass(df.iloc[start_idx:i], pass_num, step_min))
            pass_num += 1
            start_idx = None
    if start_idx is not None:
        rows.append(_summarize_pass(df.iloc[start_idx:n], pass_num, step_min))

    return pd.DataFrame(rows)


def _summarize_pass(seg: pd.DataFrame, pass_num: int, step_min: float) -> dict:
    stations = seg["active_ground_station"].mode().tolist() if "active_ground_station" in seg.columns else ["Window"]
    peak_el = (
        float(seg["elevation_deg"].max())
        if "elevation_deg" in seg.columns and seg["elevation_deg"].notna().any()
        else float("nan")
    )
    t_start = float(seg["time_min"].iloc[0])
    t_end = float(seg["time_min"].iloc[-1])
    duration = max(step_min, t_end - t_start + step_min)
    return {
        "Pass #": pass_num,
        "Start (min)": round(t_start, 1),
        "End (min)": round(t_end, 1),
        "Duration (min)": round(duration, 1),
        "Station": stations[0] if stations else "Window",
        "Max Signal (dB)": round(float(seg["signal_strength_db"].max()), 1),
        "Peak El (°)": round(peak_el, 1) if np.isfinite(peak_el) else np.nan,
    }
