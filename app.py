"""OrbitTwin AI — Interactive satellite mission digital twin dashboard.

Hackathon prototype for a hypothetical 12 kg Earth-observation CubeSat in LEO.
All models are simplified and physics-informed for demonstration purposes, not
flight software or a validated operational digital twin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai.anomaly_detection import (
    add_anomaly_scores,
    evaluate_anomaly_detection,
    structured_mission_advice,
)
from ai.forecasting import generate_ai_mission_briefing, run_level2_forecast
from ai.research_lab import (
    COMPOUND_FAULT_OPTIONS,
    compute_subsystem_correlation,
    inject_compound_faults,
    optimize_what_if_scenario,
    run_monte_carlo_uncertainty,
)
from events.event_simulator import SCENARIOS, inject_event
from simulation.orbit import (
    EARTH_RADIUS_KM,
    GROUND_STATIONS,
    ground_track_footprint_radius_deg,
    orbital_period_minutes,
    orbital_velocity_km_s,
    simulate_orbit,
    split_antimeridian,
)
from simulation.subsystems import (
    DATA_BUFFER_CAPACITY_MB,
    add_subsystem_telemetry,
)
from simulation.validation import compute_contact_passes, run_validation_checks

# ---------------------------------------------------------------------------
# Page setup & Aerospace Mission Control styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OrbitTwin AI — Satellite Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "bg": "#090F1D",
    "surface": "#111A2E",
    "border": "#22314F",
    "text": "#E6EDF7",
    "muted": "#94A3B8",
    "cyan": "#22D3EE",
    "emerald": "#34D399",
    "amber": "#FBBF24",
    "coral": "#F87171",
    "violet": "#A78BFA",
    "baseline": "#64748B",
}

st.markdown(
    f"""
    <style>
      .stApp {{
        background: radial-gradient(circle at 18% 0%, #101d38 0%, {COLORS['bg']} 48%);
        color: {COLORS['text']};
      }}
      section[data-testid="stSidebar"] {{
        background-color: #0D1527;
        border-right: 1px solid {COLORS['border']};
      }}
      .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1440px;
      }}
      .ot-hero {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        background: linear-gradient(125deg, rgba(17,26,46,0.96) 0%, rgba(12,32,56,0.92) 100%);
        border: 1px solid {COLORS['border']};
        border-radius: 14px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1.1rem;
      }}
      .ot-title {{
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: {COLORS['text']};
      }}
      .ot-sub {{
        color: {COLORS['muted']};
        font-size: 0.92rem;
        margin-top: 0.25rem;
      }}
      .ot-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
      }}
      .pill-nominal {{ background: rgba(52,211,153,0.14); color: #34D399; border: 1px solid rgba(52,211,153,0.4); }}
      .pill-warning {{ background: rgba(251,191,36,0.14); color: #FBBF24; border: 1px solid rgba(251,191,36,0.45); }}
      .pill-critical {{ background: rgba(248,113,113,0.16); color: #F87171; border: 1px solid rgba(248,113,113,0.5); }}
      div[data-testid="stMetric"] {{
        background: rgba(17,26,46,0.88);
        border: 1px solid {COLORS['border']};
        border-radius: 12px;
        padding: 0.85rem 1rem;
      }}
      div[data-testid="stMetricLabel"] {{
        color: {COLORS['muted']};
        font-size: 0.8rem;
      }}
      .ot-advice {{
        background: rgba(17,26,46,0.9);
        border: 1px solid {COLORS['border']};
        border-left: 4px solid {COLORS['cyan']};
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
      }}
      .ot-advice-CRITICAL {{ border-left-color: {COLORS['coral']}; }}
      .ot-advice-WARNING {{ border-left-color: {COLORS['amber']}; }}
      .ot-advice-ADVISORY {{ border-left-color: {COLORS['cyan']}; }}
      .ot-advice-NOMINAL {{ border-left-color: {COLORS['emerald']}; }}
      .ot-advice-head {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-weight: 600;
        font-size: 0.94rem;
        margin-bottom: 0.25rem;
      }}
      .ot-tag {{
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.14rem 0.48rem;
        border-radius: 5px;
        letter-spacing: 0.04em;
      }}
      .tag-CRITICAL {{ background: rgba(248,113,113,0.2); color: #FCA5A5; }}
      .tag-WARNING {{ background: rgba(251,191,36,0.2); color: #FDE68A; }}
      .tag-ADVISORY {{ background: rgba(34,211,238,0.18); color: #67E8F9; }}
      .tag-NOMINAL {{ background: rgba(52,211,153,0.18); color: #6EE7B7; }}
      .ot-check {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        background: rgba(17,26,46,0.85);
        border: 1px solid {COLORS['border']};
        border-radius: 9px;
        padding: 0.65rem 0.95rem;
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
      }}
      button[data-baseweb="tab"] {{
        font-weight: 600;
        font-size: 0.9rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Simulation runner (cached for instant scenario switching & comparison)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_mission(
    altitude_km: float,
    inclination_deg: float,
    duration_hours: int,
    step_seconds: int,
    scenario: str,
    battery_capacity_wh: float,
    solar_power_w: float,
    base_load_w: float,
    comms_mode: str,
    selected_stations: tuple[str, ...],
    min_elevation_deg: float,
    fault_severity: float,
    contamination: float,
    custom_window: bool,
    fault_start_pct: float,
    fault_end_pct: float,
    detection_mode: str = "Digital-twin residual (IForest + 3.5σ guard)",
) -> tuple[pd.DataFrame, float, float, pd.DataFrame]:
    orbit = simulate_orbit(
        duration_hours=duration_hours,
        step_seconds=step_seconds,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
    )
    baseline_raw = add_subsystem_telemetry(
        orbit,
        step_seconds=step_seconds,
        battery_capacity_wh=battery_capacity_wh,
        initial_battery_wh=min(0.80 * battery_capacity_wh, battery_capacity_wh),
        solar_power_w=solar_power_w,
        base_load_w=base_load_w,
        scenario="Normal mission",
        comms_mode=comms_mode,
        selected_stations=list(selected_stations),
        min_elevation_deg=min_elevation_deg,
    )
    telemetry = (
        baseline_raw.copy()
        if scenario == "Normal mission"
        else add_subsystem_telemetry(
            orbit,
            step_seconds=step_seconds,
            battery_capacity_wh=battery_capacity_wh,
            initial_battery_wh=min(0.80 * battery_capacity_wh, battery_capacity_wh),
            solar_power_w=solar_power_w,
            base_load_w=base_load_w,
            scenario=scenario,
            comms_mode=comms_mode,
            selected_stations=list(selected_stations),
            min_elevation_deg=min_elevation_deg,
        )
    )
    telemetry = inject_event(
        telemetry,
        scenario=scenario,
        battery_capacity_wh=battery_capacity_wh,
        step_seconds=step_seconds,
        fault_start_pct=fault_start_pct if custom_window else None,
        fault_end_pct=fault_end_pct if custom_window else None,
        severity=fault_severity,
    )
    ref_df = baseline_raw if detection_mode.startswith("Digital-twin") else None
    scored = add_anomaly_scores(telemetry, contamination=contamination, baseline_df=ref_df)
    threshold = float(scored.attrs.get("anomaly_threshold", 0.0))
    train_end = float(scored.attrs.get("train_window_end_min", 0.0))
    return scored, threshold, train_end, baseline_raw


@st.cache_data(show_spinner=False)
def compare_all_scenarios(
    altitude_km: float,
    inclination_deg: float,
    duration_hours: int,
    step_seconds: int,
    battery_capacity_wh: float,
    solar_power_w: float,
    base_load_w: float,
    comms_mode: str,
    selected_stations: tuple[str, ...],
    min_elevation_deg: float,
    fault_severity: float,
    contamination: float,
    detection_mode: str = "Digital-twin residual (IForest + 3.5σ guard)",
) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        df_sc, _, _, _ = run_mission(
            altitude_km=altitude_km,
            inclination_deg=inclination_deg,
            duration_hours=duration_hours,
            step_seconds=step_seconds,
            scenario=sc,
            battery_capacity_wh=battery_capacity_wh,
            solar_power_w=solar_power_w,
            base_load_w=base_load_w,
            comms_mode=comms_mode,
            selected_stations=selected_stations,
            min_elevation_deg=min_elevation_deg,
            fault_severity=fault_severity,
            contamination=contamination,
            custom_window=False,
            fault_start_pct=0.35,
            fault_end_pct=0.55,
            detection_mode=detection_mode,
        )
        ev = evaluate_anomaly_detection(df_sc)
        contact_pct = float((df_sc["communication_status"] == "CONTACT").mean() * 100.0)
        rows.append(
            {
                "Scenario": sc,
                "End Battery (Wh)": round(float(df_sc["battery_wh"].iloc[-1]), 1),
                "Min Battery (Wh)": round(float(df_sc["battery_wh"].min()), 1),
                "Peak Temp (°C)": round(float(df_sc["temperature_c"].max()), 1),
                "Contact (%)": round(contact_pct, 1),
                "Peak Buffer (MB)": round(float(df_sc["data_buffer_mb"].max()), 1),
                "Injected Rows": ev["injected_rows"],
                "Flagged Rows": ev["flagged_rows"],
                "True Pos.": ev["true_positives"],
                "False Pos.": ev["false_positives"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _cached_forecast(
    df_in: pd.DataFrame,
    horizon_hours: float,
    battery_capacity_wh: float,
) -> dict:
    return run_level2_forecast(
        df_in,
        horizon_hours=horizon_hours,
        battery_capacity_wh=battery_capacity_wh,
    )


@st.cache_data(show_spinner=False)
def _cached_monte_carlo(
    df_in: pd.DataFrame,
    battery_capacity_wh: float,
    step_seconds: int,
    n_runs: int,
    solar_unc_pct: float,
    load_unc_pct: float,
    thermal_unc_pct: float,
) -> dict:
    return run_monte_carlo_uncertainty(
        df_in,
        battery_capacity_wh=battery_capacity_wh,
        step_seconds=step_seconds,
        n_runs=n_runs,
        solar_unc_pct=solar_unc_pct,
        load_unc_pct=load_unc_pct,
        thermal_unc_pct=thermal_unc_pct,
    )


@st.cache_data(show_spinner=False)
def _cached_optimizer(
    df_in: pd.DataFrame,
    battery_capacity_wh: float,
    step_seconds: int,
    selected_stations: tuple[str, ...],
    min_elevation_deg: float,
) -> dict:
    return optimize_what_if_scenario(
        df_in,
        battery_capacity_wh=battery_capacity_wh,
        step_seconds=step_seconds,
        selected_stations=list(selected_stations),
        min_elevation_deg=min_elevation_deg,
    )


@st.cache_data(show_spinner=False)
def _cached_compound_run(
    altitude_km: float,
    inclination_deg: float,
    duration_hours: int,
    step_seconds: int,
    selected_faults: tuple[str, ...],
    battery_capacity_wh: float,
    solar_power_w: float,
    base_load_w: float,
    comms_mode: str,
    selected_stations: tuple[str, ...],
    min_elevation_deg: float,
    fault_severity: float,
    contamination: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orb = simulate_orbit(
        duration_hours=duration_hours,
        step_seconds=step_seconds,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
    )
    base = add_subsystem_telemetry(
        orb,
        step_seconds=step_seconds,
        battery_capacity_wh=battery_capacity_wh,
        initial_battery_wh=min(0.80 * battery_capacity_wh, battery_capacity_wh),
        solar_power_w=solar_power_w,
        base_load_w=base_load_w,
        scenario="Normal mission",
        comms_mode=comms_mode,
        selected_stations=list(selected_stations),
        min_elevation_deg=min_elevation_deg,
    )
    comp, impact = inject_compound_faults(
        orb,
        selected_faults=list(selected_faults),
        step_seconds=step_seconds,
        battery_capacity_wh=battery_capacity_wh,
        solar_power_w=solar_power_w,
        base_load_w=base_load_w,
        comms_mode=comms_mode,
        selected_stations=list(selected_stations),
        min_elevation_deg=min_elevation_deg,
        severity=fault_severity,
    )
    comp = add_anomaly_scores(comp, contamination=contamination, baseline_df=base)
    return comp, impact, base


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _apply_theme(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["text"]), x=0.01),
        height=height,
        paper_bgcolor="rgba(17,26,46,0.55)",
        plot_bgcolor="rgba(9,15,29,0.45)",
        font=dict(color=COLORS["text"], size=12),
        margin=dict(l=48, r=24, t=44, b=42),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="#1B2945", zerolinecolor="#22314F"),
        yaxis=dict(gridcolor="#1B2945", zerolinecolor="#22314F"),
        hovermode="x unified",
    )
    return fig


def _add_contiguous_vrects(
    fig: go.Figure,
    time_min: np.ndarray,
    mask: np.ndarray,
    fillcolor: str,
    max_rects: int = 18,
) -> None:
    """Shade contiguous boolean intervals cleanly while capping rect count for speed."""
    if not np.any(mask) or len(time_min) < 2:
        return
    in_seg = False
    start = 0.0
    count = 0
    for i in range(len(mask)):
        if mask[i] and not in_seg:
            in_seg = True
            start = float(time_min[i])
        elif not mask[i] and in_seg:
            in_seg = False
            fig.add_vrect(x0=start, x1=float(time_min[i - 1]), fillcolor=fillcolor, line_width=0, layer="below")
            count += 1
            if count >= max_rects:
                return
    if in_seg and count < max_rects:
        fig.add_vrect(x0=start, x1=float(time_min[-1]), fillcolor=fillcolor, line_width=0, layer="below")


def _circle_coords_latlon(center_lat: float, center_lon: float, radius_deg: float, n: int = 72):
    """Compute approximate spherical cap boundary on Earth for satellite footprint."""
    lat0 = np.deg2rad(center_lat)
    lon0 = np.deg2rad(center_lon)
    d = np.deg2rad(radius_deg)
    bearing = np.linspace(0, 2 * np.pi, n)
    lat = np.arcsin(np.sin(lat0) * np.cos(d) + np.cos(lat0) * np.sin(d) * np.cos(bearing))
    lon = lon0 + np.arctan2(
        np.sin(bearing) * np.sin(d) * np.cos(lat0),
        np.cos(d) - np.sin(lat0) * np.sin(lat),
    )
    lon_deg = (np.rad2deg(lon) + 180.0) % 360.0 - 180.0
    lat_deg = np.rad2deg(lat)
    return split_antimeridian(lon_deg, lat_deg, threshold=180.0)


def build_3d_orbit_figure(
    df: pd.DataFrame,
    idx: int,
    selected_stations: list[str],
    comms_mode: str = "Ground-station visibility",
    altitude_km: float = 500.0,
) -> go.Figure:
    fig = go.Figure()

    # Shaded Earth sphere
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    ex = EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    ey = EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    ez = EARTH_RADIUS_KM * np.outer(np.ones_like(u), np.cos(v))
    fig.add_trace(
        go.Surface(
            x=ex,
            y=ey,
            z=ez,
            colorscale=[[0.0, "#0E2847"], [0.45, "#154B7A"], [0.8, "#1F6F9F"], [1.0, "#63B3ED"]],
            showscale=False,
            opacity=0.92,
            hoverinfo="skip",
            name="Earth",
            lighting=dict(ambient=0.55, diffuse=0.65, specular=0.2),
        )
    )

    # Subtle equator line
    eq_u = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(
        go.Scatter3d(
            x=(EARTH_RADIUS_KM + 25) * np.cos(eq_u),
            y=(EARTH_RADIUS_KM + 25) * np.sin(eq_u),
            z=np.zeros_like(eq_u),
            mode="lines",
            line=dict(color="rgba(148,163,184,0.35)", width=2),
            name="Equator",
            hoverinfo="skip",
        )
    )

    # Orbit path: draw ~2 full orbits cleanly regardless of time step.
    step_min = float(df["time_min"].iloc[1] - df["time_min"].iloc[0]) if len(df) > 1 else 1.0
    two_orbit_rows = max(60, int(round(2.0 * orbital_period_minutes(altitude_km) / max(step_min, 0.1))))
    orbit_slice = df.iloc[: min(len(df), two_orbit_rows)]
    sun_x = np.where(~orbit_slice["eclipse"], orbit_slice["x_km"], np.nan)
    sun_y = np.where(~orbit_slice["eclipse"], orbit_slice["y_km"], np.nan)
    sun_z = np.where(~orbit_slice["eclipse"], orbit_slice["z_km"], np.nan)
    ecl_x = np.where(orbit_slice["eclipse"], orbit_slice["x_km"], np.nan)
    ecl_y = np.where(orbit_slice["eclipse"], orbit_slice["y_km"], np.nan)
    ecl_z = np.where(orbit_slice["eclipse"], orbit_slice["z_km"], np.nan)

    fig.add_trace(
        go.Scatter3d(
            x=sun_x,
            y=sun_y,
            z=sun_z,
            mode="lines",
            line=dict(color=COLORS["cyan"], width=4),
            name="Orbit (sunlight)",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=ecl_x,
            y=ecl_y,
            z=ecl_z,
            mode="lines",
            line=dict(color=COLORS["amber"], width=4, dash="dash"),
            name="Orbit (eclipse)",
        )
    )

    # Current spacecraft position & nadir vector
    row = df.iloc[idx]
    sx, sy, sz = float(row["x_km"]), float(row["y_km"]), float(row["z_km"])
    r = float(row["orbital_radius_km"])
    scale_nadir = EARTH_RADIUS_KM / max(r, 1.0)
    fig.add_trace(
        go.Scatter3d(
            x=[sx * scale_nadir, sx],
            y=[sy * scale_nadir, sy],
            z=[sz * scale_nadir, sz],
            mode="lines",
            line=dict(color="rgba(52,211,153,0.7)", width=2, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[sx],
            y=[sy],
            z=[sz],
            mode="markers+text",
            marker=dict(size=7, color="#FFFFFF", line=dict(color=COLORS["cyan"], width=2)),
            text=[f"OT-1 ({row['time_min']:.0f} min)"],
            textposition="top center",
            textfont=dict(color="#E6EDF7", size=11),
            name="Satellite OT-1",
            hovertemplate=(
                f"t = {row['time_min']:.0f} min<br>"
                f"Lat {row['latitude_deg']:.1f}°, Lon {row['longitude_deg']:.1f}°<br>"
                f"Battery {row['battery_wh']:.1f} Wh · Temp {row['temperature_c']:.1f} °C<extra></extra>"
            ),
        )
    )

    # Ground stations (only when visibility mode is active)
    if comms_mode == "Ground-station visibility" and selected_stations:
        gs_x, gs_y, gs_z, gs_names = [], [], [], []
        for name in selected_stations:
            lat, lon = GROUND_STATIONS[name]
            lr, pr = np.deg2rad(lat), np.deg2rad(lon)
            gs_x.append((EARTH_RADIUS_KM + 80) * np.cos(lr) * np.cos(pr))
            gs_y.append((EARTH_RADIUS_KM + 80) * np.cos(lr) * np.sin(pr))
            gs_z.append((EARTH_RADIUS_KM + 80) * np.sin(lr))
            gs_names.append(name.split(" ")[0])
        fig.add_trace(
            go.Scatter3d(
                x=gs_x,
                y=gs_y,
                z=gs_z,
                mode="markers+text",
                marker=dict(size=4.5, color=COLORS["emerald"], symbol="diamond"),
                text=gs_names,
                textfont=dict(size=9, color=COLORS["emerald"]),
                name="Ground stations (ref)",
            )
        )

    axis_lim = float(r * 1.18)
    hidden_axis = dict(
        showbackground=False,
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        title="",
        range=[-axis_lim, axis_lim],
    )
    fig.update_layout(
        title=dict(text="3D Inclined Orbit View (ECI simplified, Earth rotating in ground track)", font=dict(size=13, color=COLORS["text"])),
        height=490,
        paper_bgcolor="rgba(17,26,46,0.55)",
        margin=dict(l=0, r=0, t=38, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(9,15,29,0.7)",
            font=dict(size=10, color=COLORS["text"]),
        ),
        scene=dict(
            aspectmode="cube",
            xaxis=hidden_axis,
            yaxis=hidden_axis,
            zaxis=hidden_axis,
            bgcolor="rgba(9,15,29,0.35)",
            camera=dict(eye=dict(x=1.45, y=1.35, z=0.85)),
        ),
    )
    return fig


def build_ground_track_figure(
    df: pd.DataFrame,
    idx: int,
    altitude_km: float,
    selected_stations: list[str],
    min_elevation_deg: float,
    comms_mode: str,
) -> go.Figure:
    fig = go.Figure()

    # Always show ±3 hours around current time regardless of time step.
    step_min = float(df["time_min"].iloc[1] - df["time_min"].iloc[0]) if len(df) > 1 else 1.0
    window_half = max(30, int(round(180.0 / max(step_min, 0.1))))
    lo = max(0, idx - window_half)
    hi = min(len(df), idx + window_half)
    sub = df.iloc[lo:hi]

    lon_all, lat_all = split_antimeridian(sub["longitude_deg"].to_numpy(), sub["latitude_deg"].to_numpy())
    fig.add_trace(
        go.Scattergeo(
            lon=lon_all,
            lat=lat_all,
            mode="lines",
            line=dict(color=COLORS["cyan"], width=2.2),
            name="Ground track (±3 h)",
            hoverinfo="skip",
        )
    )

    # Highlight CONTACT and BLACKOUT points in the window
    contact_sub = sub[sub["communication_status"] == "CONTACT"]
    if len(contact_sub) > 0:
        fig.add_trace(
            go.Scattergeo(
                lon=contact_sub["longitude_deg"],
                lat=contact_sub["latitude_deg"],
                mode="markers",
                marker=dict(size=5, color=COLORS["emerald"], opacity=0.85),
                name="CONTACT",
                hovertemplate="CONTACT · t=%{customdata:.0f} min<br>Lat %{lat:.1f}°, Lon %{lon:.1f}°<extra></extra>",
                customdata=contact_sub["time_min"],
            )
        )

    blackout_sub = sub[sub["communication_status"] == "BLACKOUT"]
    if len(blackout_sub) > 0:
        fig.add_trace(
            go.Scattergeo(
                lon=blackout_sub["longitude_deg"],
                lat=blackout_sub["latitude_deg"],
                mode="markers",
                marker=dict(size=5.5, color=COLORS["coral"], symbol="x"),
                name="BLACKOUT",
                hovertemplate="BLACKOUT · t=%{customdata:.0f} min<br>Lat %{lat:.1f}°, Lon %{lon:.1f}°<extra></extra>",
                customdata=blackout_sub["time_min"],
            )
        )

    # Active ground stations
    if comms_mode == "Ground-station visibility" and selected_stations:
        gs_lats = [GROUND_STATIONS[s][0] for s in selected_stations]
        gs_lons = [GROUND_STATIONS[s][1] for s in selected_stations]
        fig.add_trace(
            go.Scattergeo(
                lon=gs_lons,
                lat=gs_lats,
                mode="markers+text",
                marker=dict(size=9, color=COLORS["amber"], symbol="triangle-up", line=dict(color="#090F1D", width=1)),
                text=[s.split(" ")[0] for s in selected_stations],
                textposition="top center",
                textfont=dict(size=10, color=COLORS["amber"]),
                name="Ground stations",
            )
        )

    # Footprint circle around current satellite position
    row = df.iloc[idx]
    fp_radius = ground_track_footprint_radius_deg(altitude_km, min_elevation_deg)
    fp_lon, fp_lat = _circle_coords_latlon(float(row["latitude_deg"]), float(row["longitude_deg"]), fp_radius)
    fig.add_trace(
        go.Scattergeo(
            lon=fp_lon,
            lat=fp_lat,
            mode="lines",
            line=dict(color="rgba(34,211,238,0.55)", width=1.4, dash="dot"),
            name=f"Visibility footprint ({min_elevation_deg:.0f}° el)",
            hoverinfo="skip",
        )
    )

    # Current satellite marker
    fig.add_trace(
        go.Scattergeo(
            lon=[row["longitude_deg"]],
            lat=[row["latitude_deg"]],
            mode="markers",
            marker=dict(size=12, color="#FFFFFF", line=dict(color=COLORS["cyan"], width=3)),
            name="OT-1 position",
            hovertemplate=(
                f"OT-1 @ t={row['time_min']:.0f} min<br>"
                f"Lat {row['latitude_deg']:.2f}°, Lon {row['longitude_deg']:.2f}°<br>"
                f"Status: {row['communication_status']}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(text="Approximate Ground Track & Visibility Footprint", font=dict(size=13, color=COLORS["text"])),
        height=490,
        paper_bgcolor="rgba(17,26,46,0.55)",
        margin=dict(l=6, r=6, t=38, b=8),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color=COLORS["text"]),
        ),
        geo=dict(
            projection_type="natural earth",
            showland=True,
            landcolor="#182742",
            showocean=True,
            oceancolor="#0A1324",
            showcoastlines=True,
            coastlinecolor="#334B72",
            showcountries=True,
            countrycolor="#24385A",
            showlakes=False,
            lataxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.14)"),
            lonaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.14)"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛰️ Mission Control")
    altitude = st.slider("Orbit altitude (km)", 350, 800, 500, 10)
    inclination = st.slider("Inclination (degrees)", 0, 98, 52, 1)
    duration = st.selectbox("Simulation duration (hours)", [6, 12, 24, 48], index=2)
    step_seconds = st.selectbox("Time step (seconds)", [30, 60, 120], index=1)

    st.divider()
    scenario = st.selectbox("What-if scenario", SCENARIOS, index=0)
    compare_baseline = st.checkbox(
        "Overlay Normal mission baseline",
        value=(scenario != "Normal mission"),
        disabled=(scenario == "Normal mission"),
    )

    with st.expander("Subsystem & Fault Tuning", expanded=False):
        battery_cap = st.slider("Battery capacity (Wh)", 20.0, 80.0, 40.0, 5.0)
        solar_peak = st.slider("Peak solar power (W)", 10.0, 40.0, 20.0, 1.0)
        base_load = st.slider("Base electrical load (W)", 4.0, 16.0, 8.0, 0.5)
        comms_mode = st.radio(
            "Communication model",
            ["Ground-station visibility", "Simplified periodic windows"],
            index=0,
        )
        selected_stations = st.multiselect(
            "Active ground stations",
            options=list(GROUND_STATIONS.keys()),
            default=[
                "Bengaluru (ISTRAC)",
                "Kourou (ESA)",
                "Goldstone (NASA)",
                "Hartebeesthoek (SANSA)",
                "Canberra (CDSCC)",
            ],
            disabled=(comms_mode != "Ground-station visibility"),
        )
        min_el = st.slider(
            "Min elevation angle (°)",
            5,
            30,
            5,
            1,
            disabled=(comms_mode != "Ground-station visibility"),
        )
        detection_mode = st.radio(
            "Anomaly detector mode",
            [
                "Digital-twin residual (IForest + 3.5σ guard)",
                "Early-window unsupervised IForest",
            ],
            index=0,
        )
        fault_severity = st.slider("Fault severity multiplier", 0.5, 1.8, 1.0, 0.1)
        contamination = st.slider("Isolation Forest contamination", 0.01, 0.15, 0.04, 0.01)
        custom_window = st.checkbox("Override fault window (% of mission)", value=False)
        fault_range = st.slider(
            "Fault window (%)",
            0,
            100,
            (35, 60),
            disabled=not custom_window,
        )

    st.divider()
    if st.button("↻ Re-run simulation", type="primary", width="stretch"):
        st.cache_data.clear()
    st.caption(
        "Reactive simulation updates automatically when controls change. "
        "All subsystem parameters are illustrative CubeSat assumptions."
    )

stations_tuple = tuple(selected_stations) if selected_stations else ("Bengaluru (ISTRAC)",)

# Run active mission
df, anom_threshold, train_end_min, raw_baseline_df = run_mission(
    altitude_km=float(altitude),
    inclination_deg=float(inclination),
    duration_hours=int(duration),
    step_seconds=int(step_seconds),
    scenario=scenario,
    battery_capacity_wh=float(battery_cap),
    solar_power_w=float(solar_peak),
    base_load_w=float(base_load),
    comms_mode=comms_mode,
    selected_stations=stations_tuple,
    min_elevation_deg=float(min_el),
    fault_severity=float(fault_severity),
    contamination=float(contamination),
    custom_window=bool(custom_window),
    fault_start_pct=fault_range[0] / 100.0,
    fault_end_pct=fault_range[1] / 100.0,
    detection_mode=detection_mode,
)

# Optional Normal baseline for delta KPIs and chart overlays
show_baseline = bool(compare_baseline and scenario != "Normal mission")
baseline_df: pd.DataFrame | None = raw_baseline_df if show_baseline else None

# Derived mission metrics
period_min = orbital_period_minutes(altitude)
velocity_kms = orbital_velocity_km_s(altitude)
end_bat = float(df["battery_wh"].iloc[-1])
min_bat = float(df["battery_wh"].min())
peak_temp = float(df["temperature_c"].max())
contact_pct = float((df["communication_status"] == "CONTACT").mean() * 100.0)
peak_buf = float(df["data_buffer_mb"].max())
n_anom = int(df["is_anomaly"].sum())
has_blackout = bool((df["communication_status"] == "BLACKOUT").any())
advice_items = structured_mission_advice(
    df,
    battery_capacity_wh=float(battery_cap),
    base_load_w=float(base_load),
)
severities = {a["severity"] for a in advice_items}

if "CRITICAL" in severities:
    status_label, status_cls = "ALERT · ACTION REVIEW", "pill-critical"
elif "WARNING" in severities or has_blackout:
    status_label, status_cls = "CAUTION · ANOMALY ACTIVE", "pill-warning"
else:
    status_label, status_cls = "NOMINAL MISSION", "pill-nominal"

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="ot-hero">
      <div>
        <div class="ot-title">🛰️ OrbitTwin AI</div>
        <div class="ot-sub">
          Physics-informed digital twin prototype · CubeSat (OT-1) · Scenario: <b>{scenario}</b>
          &nbsp;|&nbsp; <span style="color:#34D399;">L1 Basic Twin</span>
          · <span style="color:#22D3EE;">L2 AI Forecast</span>
          · <span style="color:#A78BFA;">L3 Research Lab</span>
        </div>
      </div>
      <div><span class="ot-pill {status_cls}">● {status_label}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# KPI strip
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Orbital period", f"{period_min:.1f} min", f"{velocity_kms:.2f} km/s circular")
k2.metric(
    "Battery at end",
    f"{end_bat:.1f} Wh ({end_bat / battery_cap * 100:.0f}%)",
    f"{end_bat - float(baseline_df['battery_wh'].iloc[-1]):+.1f} Wh vs normal"
    if baseline_df is not None
    else f"Min {min_bat:.1f} Wh",
    delta_color="normal",
)
k3.metric(
    "Peak temperature",
    f"{peak_temp:.1f} °C",
    f"{peak_temp - float(baseline_df['temperature_c'].max()):+.1f} °C vs normal"
    if baseline_df is not None
    else "Caution > 55 °C",
    delta_color="inverse",
)
k4.metric(
    "Contact availability",
    f"{contact_pct:.1f}%",
    f"{contact_pct - float((baseline_df['communication_status'] == 'CONTACT').mean() * 100.0):+.1f}% vs normal"
    if baseline_df is not None
    else f"Peak buffer {peak_buf:.0f} MB",
)
k5.metric(
    "AI anomaly flags",
    f"{n_anom}",
    f"{n_anom / max(len(df), 1) * 100:.1f}% of {len(df)} rows",
    delta_color="off",
)

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_orbit, tab_power, tab_comms, tab_ai, tab_lab, tab_data = st.tabs(
    [
        "🌍 Orbit & Ground Track",
        "⚡ Power & Thermal",
        "📡 Communications & Buffer",
        "🤖 AI & Operator Response",
        "🧠 Forecast & Level 3 Lab",
        "📋 Validation & Export",
    ]
)

# ==== TAB 1: ORBIT & GROUND TRACK ====
with tab_orbit:
    max_idx = len(df) - 1
    if "timeline_idx" not in st.session_state:
        st.session_state["timeline_idx"] = min(len(df) // 2, max_idx)
    else:
        st.session_state["timeline_idx"] = int(np.clip(st.session_state["timeline_idx"], 0, max_idx))
    sc_col1, sc_col2 = st.columns([3, 2])
    with sc_col1:
        sample_idx = st.slider(
            "Mission timeline scrubber (inspect spacecraft position)",
            min_value=0,
            max_value=max_idx,
            key="timeline_idx",
            format="Step %d",
        )
    cur = df.iloc[sample_idx]
    with sc_col2:
        st.info(
            f"**t = {cur['time_min']:.0f} min** ({cur['time_min']/60:.1f} h) · "
            f"{'Eclipse 🌑' if cur['eclipse'] else 'Sunlight ☀️'} · "
            f"**{cur['communication_status']}** · "
            f"Bat `{cur['battery_wh']:.1f} Wh` · "
            f"Temp `{cur['temperature_c']:.1f} °C`",
            icon="🛰️",
        )

    col_3d, col_2d = st.columns([1.0, 1.15])
    with col_3d:
        st.plotly_chart(
            build_3d_orbit_figure(
                df,
                sample_idx,
                list(stations_tuple),
                comms_mode=comms_mode,
                altitude_km=float(altitude),
            ),
            width="stretch",
        )
    with col_2d:
        st.plotly_chart(
            build_ground_track_figure(
                df,
                sample_idx,
                altitude_km=float(altitude),
                selected_stations=list(stations_tuple),
                min_elevation_deg=float(min_el),
                comms_mode=comms_mode,
            ),
            width="stretch",
        )

    m1, m2, m3, m4 = st.columns(4)
    orbits_total = duration * 60.0 / period_min
    eclipse_pct = float(df["eclipse"].mean() * 100.0)
    m1.metric("Orbital radius", f"{EARTH_RADIUS_KM + altitude:,.0f} km")
    m2.metric("Orbits in mission", f"{orbits_total:.1f}")
    m3.metric("Time in eclipse", f"{eclipse_pct:.1f}%")
    m4.metric("Current lat / lon", f"{cur['latitude_deg']:.1f}° / {cur['longitude_deg']:.1f}°")

# ==== TAB 2: POWER & THERMAL ====
with tab_power:
    p_left, p_right = st.columns(2)
    t_arr = df["time_min"].to_numpy()
    ecl_mask = df["eclipse"].to_numpy(dtype=bool)

    with p_left:
        fig_bat = go.Figure()
        _add_contiguous_vrects(fig_bat, t_arr, ecl_mask, "rgba(251,191,36,0.08)")
        if baseline_df is not None:
            fig_bat.add_trace(
                go.Scatter(
                    x=baseline_df["time_min"],
                    y=baseline_df["battery_wh"],
                    name="Normal baseline",
                    line=dict(color=COLORS["baseline"], width=1.8, dash="dash"),
                )
            )
        fig_bat.add_trace(
            go.Scatter(
                x=df["time_min"],
                y=df["battery_wh"],
                name=f"Battery ({scenario})",
                line=dict(color=COLORS["cyan"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(34,211,238,0.08)",
            )
        )
        fig_bat.add_hline(
            y=12.0,
            line_dash="dot",
            line_color=COLORS["coral"],
            annotation_text="Low reserve (12 Wh)",
            annotation_font_color=COLORS["coral"],
        )
        fig_bat.update_yaxes(title="Energy (Wh)", range=[0, battery_cap * 1.06])
        fig_bat.update_xaxes(title="Mission elapsed time (min)")
        st.plotly_chart(_apply_theme(fig_bat, "Battery Energy Balance (amber bands = eclipse)"), width="stretch")

    with p_right:
        fig_temp = go.Figure()
        _add_contiguous_vrects(fig_temp, t_arr, ecl_mask, "rgba(251,191,36,0.08)")
        if baseline_df is not None:
            fig_temp.add_trace(
                go.Scatter(
                    x=baseline_df["time_min"],
                    y=baseline_df["temperature_c"],
                    name="Normal baseline",
                    line=dict(color=COLORS["baseline"], width=1.8, dash="dash"),
                )
            )
        fig_temp.add_trace(
            go.Scatter(
                x=df["time_min"],
                y=df["temperature_c"],
                name=f"Temperature ({scenario})",
                line=dict(color=COLORS["amber"], width=2.4),
            )
        )
        fig_temp.add_hline(
            y=55.0,
            line_dash="dot",
            line_color=COLORS["coral"],
            annotation_text="Thermal caution (55 °C)",
            annotation_font_color=COLORS["coral"],
        )
        fig_temp.update_yaxes(title="Temperature (°C)")
        fig_temp.update_xaxes(title="Mission elapsed time (min)")
        st.plotly_chart(_apply_theme(fig_temp, "Component Temperature (lumped 1st-order model)"), width="stretch")

    fig_pwr = go.Figure()
    fig_pwr.add_trace(
        go.Scatter(
            x=df["time_min"],
            y=df["solar_power_w"],
            name="Solar generation (W)",
            line=dict(color=COLORS["emerald"], width=1.9),
        )
    )
    fig_pwr.add_trace(
        go.Scatter(
            x=df["time_min"],
            y=df["load_power_w"],
            name="Electrical load (W)",
            line=dict(color=COLORS["coral"], width=2.1),
        )
    )
    fig_pwr.add_trace(
        go.Scatter(
            x=df["time_min"],
            y=df["net_power_w"],
            name="Net power (solar − load)",
            line=dict(color=COLORS["violet"], width=1.5, dash="dot"),
        )
    )
    fig_pwr.add_hline(y=0, line_color="#475569", line_width=1)
    fig_pwr.update_yaxes(title="Power (W)")
    fig_pwr.update_xaxes(title="Mission elapsed time (min)")
    st.plotly_chart(_apply_theme(fig_pwr, "Solar Generation, Electrical Load & Net Power", height=320), width="stretch")

# ==== TAB 3: COMMUNICATIONS & BUFFER ====
with tab_comms:
    c_left, c_right = st.columns(2)
    bo_mask = (df["communication_status"] == "BLACKOUT").to_numpy(dtype=bool)

    with c_left:
        fig_sig = go.Figure()
        _add_contiguous_vrects(fig_sig, t_arr, bo_mask, "rgba(248,113,113,0.18)")
        for label, color, symbol in [
            ("CONTACT", COLORS["emerald"], "circle"),
            ("NO CONTACT", COLORS["muted"], "circle"),
            ("BLACKOUT", COLORS["coral"], "x"),
        ]:
            part = df[df["communication_status"] == label]
            if len(part) > 0:
                fig_sig.add_trace(
                    go.Scatter(
                        x=part["time_min"],
                        y=part["signal_strength_db"],
                        mode="markers",
                        name=label,
                        marker=dict(color=color, size=5 if label != "BLACKOUT" else 6, symbol=symbol),
                    )
                )
        fig_sig.update_yaxes(title="Signal strength (dB, illustrative)")
        fig_sig.update_xaxes(title="Mission elapsed time (min)")
        st.plotly_chart(_apply_theme(fig_sig, "Link Status & Signal Strength (red band = blackout)"), width="stretch")

    with c_right:
        fig_buf = go.Figure()
        _add_contiguous_vrects(fig_buf, t_arr, bo_mask, "rgba(248,113,113,0.18)")
        if baseline_df is not None:
            fig_buf.add_trace(
                go.Scatter(
                    x=baseline_df["time_min"],
                    y=baseline_df["data_buffer_mb"],
                    name="Normal baseline",
                    line=dict(color=COLORS["baseline"], width=1.8, dash="dash"),
                )
            )
        fig_buf.add_trace(
            go.Scatter(
                x=df["time_min"],
                y=df["data_buffer_mb"],
                name="Onboard buffer (MB)",
                line=dict(color=COLORS["violet"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(167,139,250,0.10)",
            )
        )
        fig_buf.add_hline(
            y=DATA_BUFFER_CAPACITY_MB,
            line_dash="dot",
            line_color=COLORS["coral"],
            annotation_text=f"Flash capacity ({DATA_BUFFER_CAPACITY_MB:.0f} MB)",
            annotation_font_color=COLORS["coral"],
        )
        fig_buf.update_yaxes(title="Buffered data (MB)", range=[0, DATA_BUFFER_CAPACITY_MB * 1.08])
        fig_buf.update_xaxes(title="Mission elapsed time (min)")
        st.plotly_chart(_apply_theme(fig_buf, "Store-and-Forward Onboard Data Buffer"), width="stretch")

    st.caption(
        "During **NO CONTACT** and **BLACKOUT** arcs, OT-1 buffers telemetry/payload data onboard "
        "(illustrative 0.28 MB/min) and downlinks during **CONTACT** passes (up to 8.0 MB/min)."
    )

    passes_df = compute_contact_passes(df)
    p1, p2, p3 = st.columns(3)
    p1.metric("Total contact passes", len(passes_df))
    p2.metric("Blackout samples", int(bo_mask.sum()))
    p3.metric("Total data downlinked", f"{df['downlink_rate_mb_min'].sum() * (step_seconds / 60.0):.0f} MB")
    with st.expander(f"View contact pass schedule ({len(passes_df)} passes)", expanded=True):
        st.dataframe(
            passes_df.head(30),
            width="stretch",
            hide_index=True,
            column_config={"Peak El (°)": st.column_config.NumberColumn(format="%.1f")},
        )

# ==== TAB 4: AI & OPERATOR RESPONSE ====
with tab_ai:
    eval_metrics = evaluate_anomaly_detection(df)
    gt_mask = df["is_injected_fault"].to_numpy(dtype=bool)

    fig_score = go.Figure()
    if detection_mode.startswith("Early-window"):
        fig_score.add_vrect(
            x0=float(df["time_min"].iloc[0]),
            x1=train_end_min,
            fillcolor="rgba(34,211,238,0.06)",
            line_width=0,
            annotation_text="Reference train window",
            annotation_position="top left",
            annotation_font_color=COLORS["muted"],
        )
    if gt_mask.any():
        _add_contiguous_vrects(fig_score, t_arr, gt_mask, "rgba(251,191,36,0.12)")
    fig_score.add_trace(
        go.Scatter(
            x=df["time_min"],
            y=df["anomaly_score"],
            name="Anomaly score",
            line=dict(color=COLORS["cyan"], width=2.0),
        )
    )
    anom_pts = df[df["is_anomaly"]]
    if len(anom_pts) > 0:
        fig_score.add_trace(
            go.Scatter(
                x=anom_pts["time_min"],
                y=anom_pts["anomaly_score"],
                mode="markers",
                name="Flagged rows",
                marker=dict(color=COLORS["coral"], size=6, symbol="circle-open", line=dict(width=1.8)),
                text=anom_pts["anomaly_reason"],
                hovertemplate="t=%{x:.0f} min · score=%{y:.3f}<br>Driver: %{text}<extra></extra>",
            )
        )
    fig_score.add_hline(
        y=anom_threshold,
        line_dash="dot",
        line_color=COLORS["amber"],
        annotation_text=f"Decision threshold ({anom_threshold:.3f})",
        annotation_font_color=COLORS["amber"],
    )
    fig_score.update_yaxes(title="Anomaly score (higher = more unusual)")
    fig_score.update_xaxes(title="Mission elapsed time (min)")
    st.plotly_chart(
        _apply_theme(fig_score, "Isolation Forest Anomaly Score (yellow bands = injected fault ground truth)", height=350),
        width="stretch",
    )

    # Honest measured metrics (per Build Guide Section 7/8)
    em1, em2, em3, em4, em5 = st.columns(5)
    em1.metric("Injected fault rows", eval_metrics["injected_rows"])
    em2.metric("Model flagged rows", eval_metrics["flagged_rows"])
    em3.metric("True positives", eval_metrics["true_positives"])
    em4.metric("False positives", eval_metrics["false_positives"])
    if eval_metrics["precision"] is not None:
        em5.metric(
            "Precision / Recall",
            f"{eval_metrics['precision']*100:.0f}% / {eval_metrics['recall']*100:.0f}%",
            f"F1 = {eval_metrics['f1']:.2f}",
        )
    else:
        em5.metric("Precision / Recall", "N/A", "No injected faults")

    n_iforest = int(df["is_iforest_anomaly"].sum()) if "is_iforest_anomaly" in df.columns else n_anom
    n_guard = int(df["is_channel_guard"].sum()) if "is_channel_guard" in df.columns else 0
    st.caption(
        f"**Mode:** `{detection_mode}` · Isolation Forest flags: **{n_iforest}** · "
        f"3.5σ channel-guard flags: **{n_guard}** · Combined unique flags: **{eval_metrics['flagged_rows']}**. "
        "Responsible AI note: anomaly flags highlight unusual deviations against the reference model — "
        "they are advisory indicators for operator review, not proof of confirmed hardware failure. "
        "Metrics above are measured live on this synthetic run."
    )

    col_adv, col_flag = st.columns([1.05, 1.0])
    with col_adv:
        st.markdown("#### Advisory Operator Actions")
        for item in advice_items:
            sev = item["severity"]
            st.markdown(
                f"""
                <div class="ot-advice ot-advice-{sev}">
                  <div class="ot-advice-head">
                    <span class="ot-tag tag-{sev}">{sev}</span>
                    <span>{item['subsystem']}</span>
                  </div>
                  <div style="font-size:0.9rem;color:#E6EDF7;">{item['action']}</div>
                  <div style="font-size:0.81rem;color:#94A3B8;margin-top:0.25rem;">{item['rationale']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_flag:
        st.markdown("#### Top Flagged Telemetry Events")
        if len(anom_pts) == 0:
            st.success("No telemetry rows exceeded the Isolation Forest threshold in this run.")
        else:
            top_flagged = (
                anom_pts.sort_values("anomaly_score", ascending=False)[
                    ["time_min", "battery_wh", "temperature_c", "communication_status", "anomaly_score", "anomaly_reason"]
                ]
                .head(15)
                .reset_index(drop=True)
            )
            st.dataframe(top_flagged, width="stretch", hide_index=True)

    st.markdown("#### Multi-Scenario Comparison (same orbit & subsystem settings)")
    cmp_df = compare_all_scenarios(
        altitude_km=float(altitude),
        inclination_deg=float(inclination),
        duration_hours=int(duration),
        step_seconds=int(step_seconds),
        battery_capacity_wh=float(battery_cap),
        solar_power_w=float(solar_peak),
        base_load_w=float(base_load),
        comms_mode=comms_mode,
        selected_stations=stations_tuple,
        min_elevation_deg=float(min_el),
        fault_severity=float(fault_severity),
        contamination=float(contamination),
        detection_mode=detection_mode,
    )
    st.dataframe(cmp_df, width="stretch", hide_index=True)

# ==== TAB 5: FORECAST & LEVEL 3 RESEARCH LAB ====
with tab_lab:
    st.markdown(
        "Integrated **Level 2** (AI forecasting, failure risk, offline briefing) and "
        "**Level 3** (compound multi-subsystem faults, Monte Carlo uncertainty bands, and automated what-if optimization)."
    )
    sub_l2, sub_comp, sub_mc, sub_opt = st.tabs(
        [
            "📈 L2 · AI Forecast & Risk",
            "🧩 L3 · Compound Faults",
            "🎲 L3 · Uncertainty (Monte Carlo)",
            "🎯 L3 · AI What-If Optimizer",
        ]
    )

    # Pre-compute lightweight Level 2 forecast + default Level 3 summaries for unified AI briefing.
    with sub_l2:
        horizon_h = st.selectbox("Forward forecast horizon (hours)", [2, 4, 6, 12], index=2)
        fc_res = _cached_forecast(df, float(horizon_h), float(battery_cap))
        fc_df = fc_res["forecast_df"]
        bt = fc_res["backtest"]
        cr = fc_res["crossings"]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Illustrative risk index", f"{fc_res['risk_score']:.0f} / 100", fc_res["risk_tier"])
        r2.metric(
            "Battery < 12 Wh",
            cr["battery_low"]["status"].replace(" IN RUN", "").replace(" IN HORIZON", ""),
            f"t={cr['battery_low']['time_min']:.0f} min"
            if cr["battery_low"]["time_min"] is not None
            else f"+{horizon_h}h clear",
        )
        r3.metric(
            "Temp > 55 °C",
            cr["thermal_caution"]["status"].replace(" IN RUN", "").replace(" IN HORIZON", ""),
            f"t={cr['thermal_caution']['time_min']:.0f} min"
            if cr["thermal_caution"]["time_min"] is not None
            else f"+{horizon_h}h clear",
        )
        r4.metric(
            "Buffer ≥ 90%",
            cr["buffer_full"]["status"].replace(" IN RUN", "").replace(" IN HORIZON", ""),
            f"t={cr['buffer_full']['time_min']:.0f} min"
            if cr["buffer_full"]["time_min"] is not None
            else f"+{horizon_h}h clear",
        )

        # Show last 6 hours of history + forward forecast for visual clarity
        tail_n = min(len(df), max(60, int(round(360.0 / max(step_seconds / 60.0, 0.1)))))
        hist_tail = df.iloc[-tail_n:]
        fc_cols = st.columns(3)
        for col, (title, hcol, pcol, lcol, ucol, color, fill_rgba, limit_y, limit_lbl, y_title) in zip(
            fc_cols,
            [
                ("Battery Forecast (Wh)", "battery_wh", "battery_wh_pred", "battery_wh_low", "battery_wh_high", COLORS["cyan"], "rgba(34,211,238,0.14)", 12.0, "Reserve (12 Wh)", "Wh"),
                ("Thermal Forecast (°C)", "temperature_c", "temperature_c_pred", "temperature_c_low", "temperature_c_high", COLORS["amber"], "rgba(251,191,36,0.14)", 55.0, "Caution (55 °C)", "°C"),
                ("Buffer Forecast (MB)", "data_buffer_mb", "data_buffer_mb_pred", "data_buffer_mb_low", "data_buffer_mb_high", COLORS["violet"], "rgba(167,139,250,0.14)", 0.9 * DATA_BUFFER_CAPACITY_MB, "90% Flash", "MB"),
            ],
        ):
            with col:
                ff = go.Figure()
                ff.add_trace(go.Scatter(x=hist_tail["time_min"], y=hist_tail[hcol], name="Simulated", line=dict(color=color, width=2.1)))
                ff.add_trace(go.Scatter(x=fc_df["time_min"], y=fc_df[ucol], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                ff.add_trace(
                    go.Scatter(
                        x=fc_df["time_min"],
                        y=fc_df[lcol],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=fill_rgba,
                        name="Forecast band",
                        hoverinfo="skip",
                    )
                )
                ff.add_trace(go.Scatter(x=fc_df["time_min"], y=fc_df[pcol], name="Ridge forecast", line=dict(color=color, width=2.0, dash="dash")))
                ff.add_hline(y=limit_y, line_dash="dot", line_color=COLORS["coral"], annotation_text=limit_lbl, annotation_font_color=COLORS["coral"])
                ff.update_xaxes(title="Time (min)")
                ff.update_yaxes(title=y_title)
                st.plotly_chart(_apply_theme(ff, title, height=300), width="stretch")

        st.caption(
            f"**Measured holdout backtest (last 18% of mission):** "
            f"Battery MAE `{bt['battery_mae_wh']:.2f} Wh` (RMSE `{bt['battery_rmse_wh']:.2f}`) · "
            f"Temp MAE `{bt['temp_mae_c']:.2f} °C` (RMSE `{bt['temp_rmse_c']:.2f}`) · "
            f"Buffer MAE `{bt['buffer_mae_mb']:.1f} MB` (RMSE `{bt['buffer_rmse_mb']:.1f}`). "
            "Forecast uses offline scikit-learn Ridge regression with lag, slope, and eclipse features — illustrative trends, not flight RUL guarantees."
        )

    with sub_comp:
        selected_compound = st.multiselect(
            "Stack simultaneous subsystem faults",
            options=COMPOUND_FAULT_OPTIONS,
            default=["Battery degradation", "Thermal anomaly", "Communication blackout"],
        )
        comp_df, impact_df, comp_base_df = _cached_compound_run(
            altitude_km=float(altitude),
            inclination_deg=float(inclination),
            duration_hours=int(duration),
            step_seconds=int(step_seconds),
            selected_faults=tuple(selected_compound),
            battery_capacity_wh=float(battery_cap),
            solar_power_w=float(solar_peak),
            base_load_w=float(base_load),
            comms_mode=comms_mode,
            selected_stations=stations_tuple,
            min_elevation_deg=float(min_el),
            fault_severity=float(fault_severity),
            contamination=float(contamination),
        )
        comp_ev = evaluate_anomaly_detection(comp_df)
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Active stacked faults", len(selected_compound))
        cc2.metric("Compound end battery", f"{comp_df['battery_wh'].iloc[-1]:.1f} Wh")
        cc3.metric("Compound peak temp", f"{comp_df['temperature_c'].max():.1f} °C")
        cc4.metric("Flagged rows", f"{comp_ev['flagged_rows']} / {len(comp_df)}")

        cf_left, cf_right = st.columns([1.15, 1.0])
        with cf_left:
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=comp_base_df["time_min"], y=comp_base_df["battery_wh"], name="Nominal battery (Wh)", line=dict(color=COLORS["baseline"], width=1.6, dash="dash")))
            fig_c.add_trace(go.Scatter(x=comp_df["time_min"], y=comp_df["battery_wh"], name="Compound battery (Wh)", line=dict(color=COLORS["cyan"], width=2.2)))
            fig_c.add_trace(go.Scatter(x=comp_df["time_min"], y=comp_df["temperature_c"], name="Compound temp (°C)", line=dict(color=COLORS["amber"], width=2.0)))
            fig_c.add_hline(y=55.0, line_dash="dot", line_color=COLORS["coral"], annotation_text="55 °C", annotation_font_color=COLORS["coral"])
            fig_c.update_xaxes(title="Mission elapsed time (min)")
            fig_c.update_yaxes(title="Wh / °C")
            st.plotly_chart(_apply_theme(fig_c, "Compound Multi-Subsystem Response vs. Nominal", height=340), width="stretch")

        with cf_right:
            corr_df = compute_subsystem_correlation(comp_df)
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=corr_df.to_numpy(),
                    x=list(corr_df.columns),
                    y=list(corr_df.index),
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu_r",
                    text=np.round(corr_df.to_numpy(), 2),
                    texttemplate="%{text}",
                    textfont=dict(size=10),
                )
            )
            st.plotly_chart(_apply_theme(fig_hm, "Cross-Subsystem Coupling (Pearson r)", height=340), width="stretch")

        if len(impact_df) > 0:
            st.dataframe(impact_df, width="stretch", hide_index=True)

    with sub_mc:
        u1, u2, u3, u4 = st.columns(4)
        mc_runs = u1.slider("Monte Carlo runs", 30, 150, 60, 10)
        solar_unc = u2.slider("Solar efficiency ±%", 2, 30, 12, 2)
        load_unc = u3.slider("Load variation ±%", 2, 30, 10, 2)
        thermal_unc = u4.slider("Thermal cooling ±%", 2, 30, 12, 2)

        mc_res = _cached_monte_carlo(
            df,
            battery_capacity_wh=float(battery_cap),
            step_seconds=int(step_seconds),
            n_runs=int(mc_runs),
            solar_unc_pct=float(solar_unc),
            load_unc_pct=float(load_unc),
            thermal_unc_pct=float(thermal_unc),
        )
        mc_sum = mc_res["summary"]
        bands = mc_res["bands_df"]

        m_k1, m_k2, m_k3, m_k4 = st.columns(4)
        m_k1.metric("P(Battery < 12 Wh)", f"{mc_sum['p_bat_low']*100:.0f}%", f"End P10–P90: {mc_sum['end_bat_p10']:.1f}–{mc_sum['end_bat_p90']:.1f} Wh")
        m_k2.metric("P(Temp > 55 °C)", f"{mc_sum['p_temp_high']*100:.0f}%", f"Peak P90: {mc_sum['peak_temp_p90']:.1f} °C")
        m_k3.metric("P(Buffer ≥ 90%)", f"{mc_sum['p_buf_high']*100:.0f}%", f"{mc_sum['n_runs']} perturbed runs")
        m_k4.metric("Ensemble size", f"{mc_sum['n_runs']}", "P10 / P50 / P90 bands")

        mc_cols = st.columns(3)
        for col, (title, p10c, p50c, p90c, color, fill_rgba, limit_y, limit_lbl, y_title) in zip(
            mc_cols,
            [
                ("Battery Uncertainty (Wh)", "bat_p10", "bat_p50", "bat_p90", COLORS["cyan"], "rgba(34,211,238,0.18)", 12.0, "12 Wh", "Wh"),
                ("Thermal Uncertainty (°C)", "temp_p10", "temp_p50", "temp_p90", COLORS["amber"], "rgba(251,191,36,0.18)", 55.0, "55 °C", "°C"),
                ("Buffer Uncertainty (MB)", "buf_p10", "buf_p50", "buf_p90", COLORS["violet"], "rgba(167,139,250,0.18)", 0.9 * DATA_BUFFER_CAPACITY_MB, "90% Flash", "MB"),
            ],
        ):
            with col:
                fm = go.Figure()
                fm.add_trace(go.Scatter(x=bands["time_min"], y=bands[p90c], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fm.add_trace(
                    go.Scatter(
                        x=bands["time_min"],
                        y=bands[p10c],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=fill_rgba,
                        name="P10–P90 band",
                    )
                )
                fm.add_trace(go.Scatter(x=bands["time_min"], y=bands[p50c], name="Median (P50)", line=dict(color=color, width=2.2)))
                fm.add_hline(y=limit_y, line_dash="dot", line_color=COLORS["coral"], annotation_text=limit_lbl, annotation_font_color=COLORS["coral"])
                fm.update_xaxes(title="Time (min)")
                fm.update_yaxes(title=y_title)
                st.plotly_chart(_apply_theme(fm, title, height=300), width="stretch")

    with sub_opt:
        opt_res = _cached_optimizer(
            df,
            battery_capacity_wh=float(battery_cap),
            step_seconds=int(step_seconds),
            selected_stations=stations_tuple,
            min_elevation_deg=float(min_el),
        )
        best = opt_res["best_policy"]
        best_df = opt_res["best_df"]
        ranked = opt_res["ranked_df"]

        st.success(
            f"**Best policy for `{scenario}`:** **`{best['Policy']}`** — "
            f"Feasible: **{best['Feasible']}** · "
            f"End Battery: `{best['End Battery (Wh)']:.1f} Wh` (was `{end_bat:.1f} Wh`) · "
            f"Peak Temp: `{best['Peak Temp (°C)']:.1f} °C` (was `{peak_temp:.1f} °C`) · "
            f"Peak Buffer: `{best['Peak Buffer (MB)']:.0f} MB` (was `{peak_buf:.0f} MB`)"
        )

        o_left, o_right = st.columns(2)
        with o_left:
            fo_b = go.Figure()
            fo_b.add_trace(go.Scatter(x=df["time_min"], y=df["battery_wh"], name="Unmitigated battery", line=dict(color=COLORS["coral"], width=1.9, dash="dash")))
            fo_b.add_trace(go.Scatter(x=best_df["time_min"], y=best_df["battery_wh"], name="Optimized battery", line=dict(color=COLORS["emerald"], width=2.3)))
            fo_b.add_hline(y=12.0, line_dash="dot", line_color=COLORS["amber"], annotation_text="12 Wh reserve", annotation_font_color=COLORS["amber"])
            fo_b.update_xaxes(title="Mission elapsed time (min)")
            fo_b.update_yaxes(title="Battery (Wh)", range=[0, battery_cap * 1.06])
            st.plotly_chart(_apply_theme(fo_b, "Battery: Before vs. Optimized Policy", height=310), width="stretch")

        with o_right:
            fo_t = go.Figure()
            fo_t.add_trace(go.Scatter(x=df["time_min"], y=df["temperature_c"], name="Unmitigated temp", line=dict(color=COLORS["coral"], width=1.9, dash="dash")))
            fo_t.add_trace(go.Scatter(x=best_df["time_min"], y=best_df["temperature_c"], name="Optimized temp", line=dict(color=COLORS["emerald"], width=2.3)))
            fo_t.add_hline(y=55.0, line_dash="dot", line_color=COLORS["amber"], annotation_text="55 °C caution", annotation_font_color=COLORS["amber"])
            fo_t.update_xaxes(title="Mission elapsed time (min)")
            fo_t.update_yaxes(title="Temperature (°C)")
            st.plotly_chart(_apply_theme(fo_t, "Temperature: Before vs. Optimized Policy", height=310), width="stretch")

        st.markdown("##### Top Ranked Mitigation Policies (out of 60 evaluated)")
        st.dataframe(ranked.head(12), width="stretch", hide_index=True)

    # Unified offline AI Mission Briefing pulling Level 1 + 2 + 3 metrics together
    st.divider()
    st.markdown("#### 🧠 Offline AI Mission Briefing (Data-Grounded Synthesis)")
    briefing_md = generate_ai_mission_briefing(
        df=df,
        scenario=scenario,
        forecast_res=fc_res,
        uncertainty_summary=mc_sum,
        optimizer_summary=opt_res,
    )
    st.info(briefing_md, icon="🤖")

# ==== TAB 6: VALIDATION & EXPORT ====
with tab_data:
    st.markdown("#### Live Physics & Schema Validation Checklist (Build Guide §8)")
    checks = run_validation_checks(df, altitude_km=float(altitude), battery_capacity_wh=float(battery_cap), scenario=scenario)
    passed_count = sum(1 for c in checks if c["passed"])
    if passed_count == len(checks):
        st.success(f"All {passed_count}/{len(checks)} automated validation checks passed on this run.")
    else:
        st.warning(f"{passed_count}/{len(checks)} validation checks passed. Inspect failing items below.")

    for chk in checks:
        badge = "✅ PASS" if chk["passed"] else "❌ FAIL"
        color = COLORS["emerald"] if chk["passed"] else COLORS["coral"]
        st.markdown(
            f"""
            <div class="ot-check">
              <span><b style="color:{color};margin-right:0.6rem;">{badge}</b><b>{chk['check']}</b></span>
              <span style="color:#94A3B8;font-size:0.82rem;">{chk['detail']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Telemetry Explorer & Downloads")
    filter_opt = st.radio(
        "Filter rows",
        ["All rows (last 50)", "Flagged anomalies only", "Injected fault rows only", "Contact windows only"],
        horizontal=True,
    )
    if filter_opt == "Flagged anomalies only":
        preview_df = df[df["is_anomaly"]]
    elif filter_opt == "Injected fault rows only":
        preview_df = df[df["is_injected_fault"]]
    elif filter_opt == "Contact windows only":
        preview_df = df[df["communication_status"] == "CONTACT"]
    else:
        preview_df = df.tail(50)

    display_cols = [
        "time_min",
        "latitude_deg",
        "longitude_deg",
        "battery_wh",
        "temperature_c",
        "solar_power_w",
        "load_power_w",
        "communication_status",
        "signal_strength_db",
        "data_buffer_mb",
        "anomaly_score",
        "is_anomaly",
        "anomaly_reason",
    ]
    st.dataframe(preview_df[display_cols], width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇ Download Full Telemetry CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"orbittwin_{scenario.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        report = {
            "project": "OrbitTwin AI",
            "prototype_notice": "Simplified physics-informed hackathon simulation; not flight software.",
            "config": {
                "altitude_km": altitude,
                "inclination_deg": inclination,
                "duration_hours": duration,
                "step_seconds": step_seconds,
                "scenario": scenario,
                "battery_capacity_wh": battery_cap,
                "solar_power_w": solar_peak,
                "base_load_w": base_load,
                "comms_mode": comms_mode,
                "active_stations": list(stations_tuple),
                "min_elevation_deg": min_el,
                "fault_severity": fault_severity,
            },
            "summary_metrics": {
                "orbital_period_min": round(period_min, 3),
                "orbital_velocity_km_s": round(velocity_kms, 4),
                "battery_end_wh": round(end_bat, 3),
                "battery_min_wh": round(min_bat, 3),
                "peak_temperature_c": round(peak_temp, 3),
                "contact_availability_pct": round(contact_pct, 2),
                "peak_buffer_mb": round(peak_buf, 2),
            },
            "ai_evaluation": evaluate_anomaly_detection(df),
            "operator_advice": advice_items,
            "validation_checks": checks,
        }
        st.download_button(
            "⬇ Download Mission Report JSON",
            data=json.dumps(report, indent=2).encode("utf-8"),
            file_name=f"orbittwin_report_{scenario.lower().replace(' ', '_')}.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown("#### System Architecture & Limitations")
    arch_col, note_col = st.columns([1.2, 1.0])
    arch_img = Path(__file__).parent / "assets" / "architecture.png"
    with arch_col:
        if arch_img.exists():
            st.image(str(arch_img), caption="OrbitTwin AI — High-level data flow", width="stretch")
    with note_col:
        st.markdown(
            """
            **Key simplified equations**
            - Circular orbit radius: $r = R_E + h$, $R_E = 6371\\text{ km}$
            - Angular rate & period: $\\omega = \\sqrt{\\mu/r^3}$, $T = 2\\pi/\\omega$
            - Energy balance: $E_{t+\\Delta t} = \\text{clip}[E_t + (P_{\\text{solar}} - P_{\\text{load}})\\Delta t,\\, 0,\\, C]$
            - Thermal response: $T_{t+\\Delta t} = T_t + (Q_{\\text{sun}} + Q_{\\text{load}} - Q_{\\text{cool}})\\Delta t$

            **Known prototype boundaries**
            - Two-body circular orbit (no J2 perturbation, drag, or TLE/SGP4 propagation).
            - Eclipse uses a phase-based rule rather than Sun–Earth–spacecraft geometry.
            - Lumped thermal response and link-strength curve are illustrative.
            - Isolation Forest is trained on early synthetic telemetry; advice is advisory heuristic logic.
            """
        )
