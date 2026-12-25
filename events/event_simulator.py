"""Fault injection utilities for controlled, repeatable what-if mission scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.subsystems import simulate_data_buffer

SCENARIOS = [
    "Normal mission",
    "Communication blackout",
    "Battery degradation",
    "Thermal anomaly",
    "Solar panel degradation",
    "High payload demand",
    "Payload malfunction",
]


def inject_event(
    df: pd.DataFrame,
    scenario: str = "Normal mission",
    battery_capacity_wh: float = 40.0,
    step_seconds: int = 60,
    fault_start_pct: float | None = None,
    fault_end_pct: float | None = None,
    severity: float = 1.0,
) -> pd.DataFrame:
    """Apply a repeatable fault signature and record ground-truth fault labels."""
    out = df.reset_index(drop=True).copy()
    n = len(out)
    sev = float(np.clip(severity, 0.25, 2.0))

    if "is_injected_fault" not in out.columns:
        out["is_injected_fault"] = False
    if "fault_type" not in out.columns:
        out["fault_type"] = "Nominal"

    def _window(default_start: float, default_end: float) -> tuple[int, int]:
        s_pct = default_start if fault_start_pct is None else fault_start_pct
        e_pct = default_end if fault_end_pct is None else fault_end_pct
        s_idx = int(np.clip(round(n * s_pct), 0, max(n - 1, 0)))
        e_idx = int(np.clip(round(n * e_pct), s_idx, max(n - 1, 0)))
        return s_idx, e_idx

    if scenario == "Communication blackout":
        start, end = _window(0.35, 0.55)
        length = end - start + 1
        out.loc[start:end, "communication_status"] = "BLACKOUT"
        out.loc[start:end, "signal_strength_db"] = -130.0 - 5.0 * (sev - 1.0)
        out.loc[start:end, "active_ground_station"] = "BLACKOUT"
        out.loc[start:end, "elevation_deg"] = np.nan
        out.loc[start:end, "is_injected_fault"] = True
        out.loc[start:end, "fault_type"] = "Communication blackout"
        # Recompute store-and-forward buffer to reflect lost downlink during blackout.
        out = simulate_data_buffer(out, step_seconds=step_seconds)

    elif scenario == "Battery degradation":
        start, _ = _window(0.45, 1.0)
        length = n - start
        degrade_factor = max(0.35, 1.0 - 0.28 * sev)
        ramp = np.linspace(1.0, degrade_factor, length)
        out.loc[start:, "battery_wh"] = np.clip(
            out.loc[start:, "battery_wh"].to_numpy() * ramp, 0.0, battery_capacity_wh
        )
        out.loc[start:, "battery_pct"] = (
            out.loc[start:, "battery_wh"] / max(battery_capacity_wh, 1e-9)
        ) * 100.0
        out.loc[start:, "is_injected_fault"] = True
        out.loc[start:, "fault_type"] = "Battery degradation"

    elif scenario == "Thermal anomaly":
        start, end = _window(0.40, 0.65)
        length = end - start + 1
        peak_rise = 28.0 * sev
        # Ramp smoothly up during the fault window, then decay gradually afterward.
        out.loc[start:end, "temperature_c"] += np.linspace(0.0, peak_rise, length)
        if end < n - 1:
            tail = n - 1 - end
            decay = peak_rise * np.exp(-np.linspace(0.0, 3.0, tail + 1))[1:]
            out.loc[end + 1 :, "temperature_c"] += decay
        out.loc[start:end, "is_injected_fault"] = True
        out.loc[start:end, "fault_type"] = "Thermal anomaly"

    elif scenario == "Payload malfunction":
        start, _ = _window(0.50, 1.0)
        length = n - start
        extra_load = 5.0 * sev
        extra_drain = 8.0 * sev
        out.loc[start:, "load_power_w"] += extra_load
        out.loc[start:, "net_power_w"] = (
            out.loc[start:, "solar_power_w"] - out.loc[start:, "load_power_w"]
        )
        out.loc[start:, "battery_wh"] = np.clip(
            out.loc[start:, "battery_wh"].to_numpy() - np.linspace(0.0, extra_drain, length),
            0.0,
            battery_capacity_wh,
        )
        out.loc[start:, "battery_pct"] = (
            out.loc[start:, "battery_wh"] / max(battery_capacity_wh, 1e-9)
        ) * 100.0
        # Slight thermal impact from excessive payload draw.
        out.loc[start:, "temperature_c"] += np.linspace(0.0, 6.0 * sev, length)
        out.loc[start:, "is_injected_fault"] = True
        out.loc[start:, "fault_type"] = "Payload malfunction"

    elif scenario == "Solar panel degradation":
        # Full-duration degradation already modeled in subsystems.py.
        out["is_injected_fault"] = True
        out["fault_type"] = "Solar panel degradation"

    elif scenario == "High payload demand":
        # Full-duration elevated demand already modeled in subsystems.py.
        out["is_injected_fault"] = True
        out["fault_type"] = "High payload demand"

    return out
