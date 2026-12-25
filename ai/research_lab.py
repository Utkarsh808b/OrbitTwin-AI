"""Level 3 research-oriented digital twin utilities:
1) Compound multi-subsystem fault injection & cross-subsystem coupling analysis
2) Uncertainty-aware Monte Carlo ensemble prediction bands (P10 / P50 / P90)
3) Automated multi-objective what-if mitigation optimizer
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from events.event_simulator import inject_event
from simulation.orbit import GROUND_STATIONS
from simulation.subsystems import (
    DATA_BUFFER_CAPACITY_MB,
    DOWNLINK_RATE_MB_MIN,
    INITIAL_BUFFER_MB,
    PAYLOAD_DATA_RATE_MB_MIN,
    add_subsystem_telemetry,
    apply_comms_model,
    simulate_data_buffer,
)

COMPOUND_FAULT_OPTIONS = [
    "Battery degradation",
    "Thermal anomaly",
    "Communication blackout",
    "Solar panel degradation",
    "Payload malfunction",
]


def inject_compound_faults(
    orbit_df: pd.DataFrame,
    selected_faults: list[str],
    step_seconds: int = 60,
    battery_capacity_wh: float = 40.0,
    solar_power_w: float = 20.0,
    base_load_w: float = 8.0,
    comms_mode: str = "Ground-station visibility",
    selected_stations: list[str] | None = None,
    min_elevation_deg: float = 5.0,
    severity: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack multiple simultaneous faults and return (compound_df, impact_table)."""
    base_df = add_subsystem_telemetry(
        orbit_df,
        step_seconds=step_seconds,
        battery_capacity_wh=battery_capacity_wh,
        initial_battery_wh=min(0.80 * battery_capacity_wh, battery_capacity_wh),
        solar_power_w=solar_power_w,
        base_load_w=base_load_w,
        scenario="Normal mission",
        comms_mode=comms_mode,
        selected_stations=selected_stations,
        min_elevation_deg=min_elevation_deg,
    )

    if not selected_faults:
        return base_df, pd.DataFrame(
            columns=["Subsystem", "Baseline", "Compound", "Delta", "Coupling Impact"]
        )

    # First apply base subsystem-level degradation effects so battery & temp reflect combined power draw.
    solar_mult = 0.55 if "Solar panel degradation" in selected_faults else 1.0
    if "Battery degradation" in selected_faults:
        solar_mult *= 0.85

    df = base_df.copy()
    n = len(df)
    dt_h = step_seconds / 3600.0
    eclipse = df["eclipse"].to_numpy(dtype=bool)
    solar = np.where(eclipse, 0.0, float(solar_power_w) * solar_mult)
    load = np.full(n, float(base_load_w), dtype=float)
    if "Battery degradation" in selected_faults:
        load += np.linspace(0.0, 5.0 * severity, n)

    battery = np.zeros(n, dtype=float)
    battery[0] = min(0.80 * battery_capacity_wh, battery_capacity_wh)
    temp = np.zeros(n, dtype=float)
    temp[0] = 22.0
    for i in range(1, n):
        battery[i] = np.clip(battery[i - 1] + (solar[i - 1] - load[i - 1]) * dt_h, 0.0, battery_capacity_wh)
        sun_h = 0.08 * solar[i - 1]
        load_h = 0.18 * load[i - 1]
        cool = 0.11 * (temp[i - 1] - 12.0)
        temp[i] = temp[i - 1] + (sun_h + load_h - cool) * dt_h

    df["solar_power_w"] = solar
    df["load_power_w"] = load
    df["net_power_w"] = solar - load
    df["battery_wh"] = battery
    df["battery_pct"] = (battery / max(battery_capacity_wh, 1e-9)) * 100.0
    df["temperature_c"] = temp

    # Layer event-engine fault signatures sequentially and preserve union ground-truth mask.
    union_fault = np.zeros(n, dtype=bool)
    fault_tags: list[str] = []
    for fault in selected_faults:
        df = inject_event(
            df,
            scenario=fault,
            battery_capacity_wh=battery_capacity_wh,
            step_seconds=step_seconds,
            severity=severity,
        )
        union_fault |= df["is_injected_fault"].to_numpy(dtype=bool)
        fault_tags.append(fault)

    df["is_injected_fault"] = union_fault
    df["fault_type"] = " + ".join(fault_tags) if fault_tags else "Nominal"

    impact_rows = [
        {
            "Subsystem": "EPS — End Battery (Wh)",
            "Baseline": round(float(base_df["battery_wh"].iloc[-1]), 1),
            "Compound": round(float(df["battery_wh"].iloc[-1]), 1),
            "Delta": round(float(df["battery_wh"].iloc[-1] - base_df["battery_wh"].iloc[-1]), 1),
            "Coupling Impact": "Degraded" if df["battery_wh"].iloc[-1] < base_df["battery_wh"].iloc[-1] - 2 else "Nominal",
        },
        {
            "Subsystem": "EPS — Min Battery (Wh)",
            "Baseline": round(float(base_df["battery_wh"].min()), 1),
            "Compound": round(float(df["battery_wh"].min()), 1),
            "Delta": round(float(df["battery_wh"].min() - base_df["battery_wh"].min()), 1),
            "Coupling Impact": "Critical" if df["battery_wh"].min() < 12.0 else ("Degraded" if df["battery_wh"].min() < base_df["battery_wh"].min() - 2 else "Nominal"),
        },
        {
            "Subsystem": "Thermal — Peak Temp (°C)",
            "Baseline": round(float(base_df["temperature_c"].max()), 1),
            "Compound": round(float(df["temperature_c"].max()), 1),
            "Delta": round(float(df["temperature_c"].max() - base_df["temperature_c"].max()), 1),
            "Coupling Impact": "Overheating" if df["temperature_c"].max() > 55.0 else ("Elevated" if df["temperature_c"].max() > base_df["temperature_c"].max() + 3 else "Nominal"),
        },
        {
            "Subsystem": "Power — Peak Load (W)",
            "Baseline": round(float(base_df["load_power_w"].max()), 1),
            "Compound": round(float(df["load_power_w"].max()), 1),
            "Delta": round(float(df["load_power_w"].max() - base_df["load_power_w"].max()), 1),
            "Coupling Impact": "High draw" if df["load_power_w"].max() > base_df["load_power_w"].max() + 1 else "Nominal",
        },
        {
            "Subsystem": "Comms — Contact (%)",
            "Baseline": round(float((base_df["communication_status"] == "CONTACT").mean() * 100.0), 1),
            "Compound": round(float((df["communication_status"] == "CONTACT").mean() * 100.0), 1),
            "Delta": round(float(((df["communication_status"] == "CONTACT").mean() - (base_df["communication_status"] == "CONTACT").mean()) * 100.0), 1),
            "Coupling Impact": "Link loss" if (df["communication_status"] == "BLACKOUT").any() else "Nominal",
        },
        {
            "Subsystem": "Data — Peak Buffer (MB)",
            "Baseline": round(float(base_df["data_buffer_mb"].max()), 1),
            "Compound": round(float(df["data_buffer_mb"].max()), 1),
            "Delta": round(float(df["data_buffer_mb"].max() - base_df["data_buffer_mb"].max()), 1),
            "Coupling Impact": "Backlog" if df["data_buffer_mb"].max() > base_df["data_buffer_mb"].max() + 10 else "Nominal",
        },
    ]
    return df, pd.DataFrame(impact_rows)


def compute_subsystem_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Return pairwise Pearson correlation matrix across active telemetry channels."""
    cols = [
        "battery_wh",
        "temperature_c",
        "solar_power_w",
        "load_power_w",
        "signal_strength_db",
        "data_buffer_mb",
    ]
    present = [c for c in cols if c in df.columns]
    corr = df[present].corr(method="pearson").fillna(0.0)
    rename_map = {
        "battery_wh": "Battery",
        "temperature_c": "Temp",
        "solar_power_w": "Solar",
        "load_power_w": "Load",
        "signal_strength_db": "Signal",
        "data_buffer_mb": "Buffer",
    }
    return corr.rename(index=rename_map, columns=rename_map)


def run_monte_carlo_uncertainty(
    df: pd.DataFrame,
    battery_capacity_wh: float = 40.0,
    step_seconds: int = 60,
    n_runs: int = 60,
    solar_unc_pct: float = 10.0,
    load_unc_pct: float = 10.0,
    thermal_unc_pct: float = 12.0,
    data_rate_unc_pct: float = 15.0,
    seed: int = 42,
) -> dict:
    """Run a fast vectorized Monte Carlo ensemble around the active mission scenario."""
    rng = np.random.default_rng(seed)
    n = len(df)
    runs = int(np.clip(n_runs, 20, 200))
    dt_h = step_seconds / 3600.0
    dt_min = step_seconds / 60.0

    solar_base = df["solar_power_w"].to_numpy(dtype=float)
    load_base = df["load_power_w"].to_numpy(dtype=float)
    in_contact = (df["communication_status"].to_numpy() == "CONTACT")
    temp_base = df["temperature_c"].to_numpy(dtype=float)
    bat_base = df["battery_wh"].to_numpy(dtype=float)

    # Preserve post-subsystem injected battery/thermal deltas relative to clean physics trajectory.
    bat_clean = np.zeros(n, dtype=float)
    bat_clean[0] = float(bat_base[0])
    temp_clean = np.zeros(n, dtype=float)
    temp_clean[0] = float(temp_base[0])
    for i in range(1, n):
        bat_clean[i] = np.clip(bat_clean[i - 1] + (solar_base[i - 1] - load_base[i - 1]) * dt_h, 0.0, battery_capacity_wh)
        temp_clean[i] = temp_clean[i - 1] + (0.08 * solar_base[i - 1] + 0.18 * load_base[i - 1] - 0.11 * (temp_clean[i - 1] - 12.0)) * dt_h
    bat_fault_delta = bat_base - bat_clean
    temp_fault_delta = temp_base - temp_clean

    solar_m = np.clip(rng.normal(1.0, solar_unc_pct / 100.0, size=(runs, 1)), 0.5, 1.5)
    load_m = np.clip(rng.normal(1.0, load_unc_pct / 100.0, size=(runs, 1)), 0.5, 1.6)
    cool_m = np.clip(rng.normal(1.0, thermal_unc_pct / 100.0, size=(runs, 1)), 0.5, 1.6)
    data_m = np.clip(rng.normal(1.0, data_rate_unc_pct / 100.0, size=(runs, 1)), 0.5, 1.6)

    bat_ens = np.zeros((runs, n), dtype=float)
    temp_ens = np.zeros((runs, n), dtype=float)
    buf_ens = np.zeros((runs, n), dtype=float)
    bat_ens[:, 0] = bat_base[0]
    temp_ens[:, 0] = temp_base[0]
    buf_ens[:, 0] = INITIAL_BUFFER_MB

    s_mat = solar_m * solar_base[None, :]
    l_mat = load_m * load_base[None, :]
    cool_col = 0.11 * cool_m[:, 0]

    for i in range(1, n):
        bat_ens[:, i] = np.clip(bat_ens[:, i - 1] + (s_mat[:, i - 1] - l_mat[:, i - 1]) * dt_h, 0.0, battery_capacity_wh)
        temp_ens[:, i] = temp_ens[:, i - 1] + (
            0.08 * s_mat[:, i - 1] + 0.18 * l_mat[:, i - 1] - cool_col * (temp_ens[:, i - 1] - 12.0)
        ) * dt_h
        gen = PAYLOAD_DATA_RATE_MB_MIN * data_m[:, 0] * dt_min
        if in_contact[i]:
            dl = np.minimum(buf_ens[:, i - 1] + gen, DOWNLINK_RATE_MB_MIN * dt_min)
            buf_ens[:, i] = np.clip(buf_ens[:, i - 1] + gen - dl, 0.0, DATA_BUFFER_CAPACITY_MB)
        else:
            buf_ens[:, i] = np.clip(buf_ens[:, i - 1] + gen, 0.0, DATA_BUFFER_CAPACITY_MB)

    # Re-apply any event-engine fault offsets + small illustrative sensor noise.
    bat_ens = np.clip(bat_ens + bat_fault_delta[None, :] + rng.normal(0.0, 0.35, size=(runs, n)), 0.0, battery_capacity_wh)
    temp_ens = temp_ens + temp_fault_delta[None, :] + rng.normal(0.0, 0.45, size=(runs, n))
    buf_ens = np.clip(buf_ens + rng.normal(0.0, 2.0, size=(runs, n)), 0.0, DATA_BUFFER_CAPACITY_MB)

    summary = {
        "n_runs": runs,
        "p_bat_low": float(np.mean(np.min(bat_ens, axis=1) < 12.0)),
        "p_temp_high": float(np.mean(np.max(temp_ens, axis=1) > 55.0)),
        "p_buf_high": float(np.mean(np.max(buf_ens, axis=1) >= 0.90 * DATA_BUFFER_CAPACITY_MB)),
        "end_bat_p10": float(np.percentile(bat_ens[:, -1], 10)),
        "end_bat_p90": float(np.percentile(bat_ens[:, -1], 90)),
        "peak_temp_p90": float(np.percentile(np.max(temp_ens, axis=1), 90)),
    }

    bands_df = pd.DataFrame(
        {
            "time_min": df["time_min"].to_numpy(dtype=float),
            "bat_p10": np.percentile(bat_ens, 10, axis=0),
            "bat_p50": np.percentile(bat_ens, 50, axis=0),
            "bat_p90": np.percentile(bat_ens, 90, axis=0),
            "temp_p10": np.percentile(temp_ens, 10, axis=0),
            "temp_p50": np.percentile(temp_ens, 50, axis=0),
            "temp_p90": np.percentile(temp_ens, 90, axis=0),
            "buf_p10": np.percentile(buf_ens, 10, axis=0),
            "buf_p50": np.percentile(buf_ens, 50, axis=0),
            "buf_p90": np.percentile(buf_ens, 90, axis=0),
        }
    )
    return {"bands_df": bands_df, "summary": summary}


def _simulate_mitigated(
    df: pd.DataFrame,
    battery_capacity_wh: float,
    step_seconds: int,
    load_shed_pct: float,
    thermal_safe: bool,
    data_compress_pct: float,
    backup_station: bool,
    expanded_comms_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply a candidate operator mitigation policy on top of the active mission run."""
    out = df.copy()
    n = len(out)
    dt_h = step_seconds / 3600.0
    solar = out["solar_power_w"].to_numpy(dtype=float)
    load_orig = out["load_power_w"].to_numpy(dtype=float)
    load = load_orig * (1.0 - load_shed_pct / 100.0)

    # Preserve relative post-subsystem event offsets from the faulted scenario.
    bat_orig = out["battery_wh"].to_numpy(dtype=float)
    temp_orig = out["temperature_c"].to_numpy(dtype=float)
    bat_clean = np.zeros(n, dtype=float)
    temp_clean = np.zeros(n, dtype=float)
    bat_clean[0], temp_clean[0] = bat_orig[0], temp_orig[0]
    for i in range(1, n):
        bat_clean[i] = np.clip(bat_clean[i - 1] + (solar[i - 1] - load_orig[i - 1]) * dt_h, 0.0, battery_capacity_wh)
        temp_clean[i] = temp_clean[i - 1] + (0.08 * solar[i - 1] + 0.18 * load_orig[i - 1] - 0.11 * (temp_clean[i - 1] - 12.0)) * dt_h
    bat_delta = bat_orig - bat_clean
    temp_delta = temp_orig - temp_clean

    # If thermal-safe mode is enabled, dampen load/heating excursion once temperature passes 46 °C.
    bat_new = np.zeros(n, dtype=float)
    temp_new = np.zeros(n, dtype=float)
    bat_new[0], temp_new[0] = bat_orig[0], temp_orig[0]
    eff_load = load.copy()
    temp_scale = np.ones(n, dtype=float)
    for i in range(1, n):
        if thermal_safe and (temp_new[i - 1] + temp_delta[i - 1]) > 46.0:
            eff_load[i - 1] = min(eff_load[i - 1], 0.55 * load_orig[i - 1])
            temp_scale[i] = 0.58
        bat_new[i] = np.clip(bat_new[i - 1] + (solar[i - 1] - eff_load[i - 1]) * dt_h, 0.0, battery_capacity_wh)
        temp_new[i] = temp_new[i - 1] + (
            0.08 * solar[i - 1] + 0.18 * eff_load[i - 1] - 0.11 * (temp_new[i - 1] - 12.0)
        ) * dt_h

    # Apply event offsets (thermal-safe also attenuates active thermal anomaly excursion).
    if thermal_safe:
        damped_delta = temp_delta * np.where(temp_delta > 6.0, 0.62, 1.0)
    else:
        damped_delta = temp_delta

    out["load_power_w"] = eff_load
    out["net_power_w"] = solar - eff_load
    out["battery_wh"] = np.clip(bat_new + bat_delta * (1.0 - 0.35 * (load_shed_pct / 100.0)), 0.0, battery_capacity_wh)
    out["temperature_c"] = temp_new + damped_delta

    if backup_station and expanded_comms_df is not None:
        non_bo = out["communication_status"] != "BLACKOUT"
        out.loc[non_bo, "communication_status"] = expanded_comms_df.loc[non_bo, "communication_status"]
        out.loc[non_bo, "signal_strength_db"] = expanded_comms_df.loc[non_bo, "signal_strength_db"]

    out = simulate_data_buffer(
        out,
        step_seconds=step_seconds,
        generation_mb_min=PAYLOAD_DATA_RATE_MB_MIN * (1.0 - data_compress_pct / 100.0),
        downlink_mb_min=DOWNLINK_RATE_MB_MIN,
    )
    return out


def optimize_what_if_scenario(
    df: pd.DataFrame,
    battery_capacity_wh: float = 40.0,
    step_seconds: int = 60,
    selected_stations: list[str] | None = None,
    min_elevation_deg: float = 5.0,
) -> dict:
    """Grid-search feasible mitigation policies to balance safety margins and payload uptime."""
    stations = selected_stations or ["Bengaluru (ISTRAC)"]
    all_gs = list(dict.fromkeys(stations + list(GROUND_STATIONS.keys())))
    expanded_comms_df = apply_comms_model(
        df,
        comms_mode="Ground-station visibility",
        selected_stations=all_gs,
        min_elevation_deg=max(5.0, min_elevation_deg),
    )
    candidates = []
    best_score = -1e9
    best_df = df.copy()
    best_policy = None

    for load_shed in [0, 15, 25, 35, 45]:
        for thermal_safe in [False, True]:
            for compress in [0, 25, 40]:
                for backup_gs in [False, True]:
                    sim = _simulate_mitigated(
                        df,
                        battery_capacity_wh=battery_capacity_wh,
                        step_seconds=step_seconds,
                        load_shed_pct=float(load_shed),
                        thermal_safe=thermal_safe,
                        data_compress_pct=float(compress),
                        backup_station=backup_gs,
                        expanded_comms_df=expanded_comms_df,
                    )
                    end_bat = float(sim["battery_wh"].iloc[-1])
                    min_bat = float(sim["battery_wh"].min())
                    peak_temp = float(sim["temperature_c"].max())
                    peak_buf = float(sim["data_buffer_mb"].max())
                    feasible = (min_bat >= 12.0) and (peak_temp <= 55.0) and (peak_buf < 0.90 * DATA_BUFFER_CAPACITY_MB)

                    # Multi-objective score: reward safety margins and mission uptime while avoiding needless shutdowns.
                    score = (
                        1.4 * (end_bat / max(battery_capacity_wh, 1.0)) * 40.0
                        + 1.0 * max(0.0, 55.0 - peak_temp) * 1.2
                        + 0.4 * max(0.0, (DATA_BUFFER_CAPACITY_MB - peak_buf) / DATA_BUFFER_CAPACITY_MB) * 30.0
                        - 0.35 * load_shed
                        - (8.0 if thermal_safe else 0.0)
                        - 0.12 * compress
                        - (4.0 if backup_gs else 0.0)
                        + (45.0 if feasible else -35.0)
                    )
                    if min_bat < 12.0:
                        score -= 2.5 * (12.0 - min_bat)
                    if peak_temp > 55.0:
                        score -= 3.0 * (peak_temp - 55.0)

                    label_parts = []
                    if load_shed > 0:
                        label_parts.append(f"Shed {load_shed}%")
                    if thermal_safe:
                        label_parts.append("Thermal-safe")
                    if compress > 0:
                        label_parts.append(f"Compress {compress}%")
                    if backup_gs:
                        label_parts.append("Backup GS")
                    label = " + ".join(label_parts) if label_parts else "No mitigation (baseline)"

                    row = {
                        "Policy": label,
                        "Load Shed (%)": load_shed,
                        "Thermal-Safe": "Yes" if thermal_safe else "No",
                        "Compression (%)": compress,
                        "Backup GS": "Yes" if backup_gs else "No",
                        "End Battery (Wh)": round(end_bat, 1),
                        "Min Battery (Wh)": round(min_bat, 1),
                        "Peak Temp (°C)": round(peak_temp, 1),
                        "Peak Buffer (MB)": round(peak_buf, 1),
                        "Feasible": "PASS" if feasible else "RISK",
                        "Score": round(float(score), 1),
                    }
                    candidates.append(row)
                    if score > best_score:
                        best_score = score
                        best_df = sim
                        best_policy = row

    ranked_df = pd.DataFrame(candidates).sort_values("Score", ascending=False).reset_index(drop=True)
    return {
        "ranked_df": ranked_df,
        "best_policy": best_policy,
        "best_df": best_df,
    }
