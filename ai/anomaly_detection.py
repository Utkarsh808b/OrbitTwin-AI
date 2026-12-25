"""Isolation Forest anomaly detection, channel guardrails, and advisory logic.

Combines unsupervised Isolation Forest on digital-twin residuals (actual minus
expected nominal baseline) with a transparent 3.5-sigma single-channel guard
(a simple hybrid FDIR demo). When no baseline is supplied, falls back to the
starter early-window Isolation Forest. Suggested actions are advisory
heuristics, not autonomous spacecraft commands.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = [
    "battery_wh",
    "temperature_c",
    "solar_power_w",
    "load_power_w",
    "signal_strength_db",
    "data_buffer_mb",
]

FEATURE_LABELS = {
    "battery_wh": "Battery",
    "temperature_c": "Temperature",
    "solar_power_w": "Solar power",
    "load_power_w": "Load power",
    "signal_strength_db": "Signal strength",
    "data_buffer_mb": "Data buffer",
}

# Illustrative sensor/model noise standard deviations per channel (used to
# standardize twin residuals into dimensionless sigma units).
RESIDUAL_NOISE_SCALE = {
    "battery_wh": 1.8,
    "temperature_c": 2.0,
    "solar_power_w": 1.5,
    "load_power_w": 0.8,
    "signal_strength_db": 2.8,
    "data_buffer_mb": 14.0,
}

CHANNEL_GUARD_SIGMA = 3.5


@lru_cache(maxsize=16)
def _fit_residual_iforest(
    n_samples: int,
    n_features: int,
    contamination: float,
    random_state: int,
) -> IsolationForest:
    """Cache nominal residual Isolation Forest models for instant UI updates."""
    rng = np.random.default_rng(random_state)
    x_train = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(x_train)
    return model


def add_anomaly_scores(
    df: pd.DataFrame,
    contamination: float = 0.04,
    train_fraction: float = 0.32,
    random_state: int = 42,
    baseline_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score mission telemetry using Isolation Forest + single-channel sigma guard."""
    out = df.reset_index(drop=True).copy()
    available_features = [f for f in FEATURES if f in out.columns]
    x = out[available_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    contam = float(np.clip(contamination, 0.01, 0.25))

    if baseline_df is not None and len(baseline_df) == len(out):
        base_x = (
            baseline_df.reset_index(drop=True)[available_features]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        scales = np.array([RESIDUAL_NOISE_SCALE.get(f, 1.0) for f in available_features], dtype=float)
        resid = (x.to_numpy(dtype=float) - base_x.to_numpy(dtype=float)) / scales

        model = _fit_residual_iforest(
            max(600, len(out)),
            len(available_features),
            round(contam, 4),
            random_state,
        )

        # In scikit-learn, decision_function(x) crosses 0.0 at the anomaly boundary.
        scores = -model.decision_function(resid)
        iforest_flags = scores > 0.0
        z_abs = np.abs(resid)
        guard_flags = np.max(z_abs, axis=1) >= CHANNEL_GUARD_SIGMA
        mode_used = "Twin residual (IForest + 3.5σ guard)"
        train_window_end_min = float(out["time_min"].iloc[0])
    else:
        train_n = min(len(x), max(30, int(len(x) * train_fraction)))
        x_train = x.iloc[:train_n]
        model = IsolationForest(
            n_estimators=150,
            contamination=contam,
            random_state=random_state,
        )
        model.fit(x_train)

        scores = -model.decision_function(x)
        iforest_flags = scores > 0.0
        mu = x_train.mean().to_numpy(dtype=float)
        sigma = x_train.std().replace(0.0, np.nan).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z_abs = np.where(np.isfinite(sigma) & (sigma > 0), np.abs((x.to_numpy(dtype=float) - mu) / sigma), 0.0)
        guard_flags = np.zeros(len(out), dtype=bool)
        mode_used = "Early-window unsupervised IForest"
        train_window_end_min = float(out["time_min"].iloc[train_n - 1])

    combined_flags = iforest_flags | guard_flags
    out["anomaly_score"] = scores
    out["is_iforest_anomaly"] = iforest_flags
    out["is_channel_guard"] = guard_flags
    out["is_anomaly"] = combined_flags

    reasons = []
    for idx in range(len(out)):
        if not combined_flags[idx]:
            reasons.append("Nominal")
            continue
        row_z = z_abs[idx]
        order = np.argsort(row_z)[::-1]
        top_list = [
            f"{FEATURE_LABELS.get(available_features[j], available_features[j])} ({row_z[j]:.1f}σ)"
            for j in order
            if row_z[j] >= 1.5
        ][:2]
        if top_list:
            reasons.append(", ".join(top_list))
        else:
            reasons.append("Multivariate shift")

    out["anomaly_reason"] = reasons
    # Because anomaly_score = -model.decision_function(x), the exact decision boundary is 0.0.
    out.attrs["anomaly_threshold"] = 0.0
    out.attrs["train_window_end_min"] = train_window_end_min
    out.attrs["detection_mode"] = mode_used
    out.attrs["features_used"] = available_features
    return out


def evaluate_anomaly_detection(df: pd.DataFrame) -> dict:
    """Report strictly measured counts (and precision/recall only when ground truth exists)."""
    flagged = df["is_anomaly"].to_numpy(dtype=bool)
    n_total = int(len(df))
    n_flagged = int(flagged.sum())

    if "is_injected_fault" not in df.columns:
        return {
            "total_rows": n_total,
            "flagged_rows": n_flagged,
            "injected_rows": None,
            "true_positives": None,
            "false_positives": None,
            "false_negatives": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    truth = df["is_injected_fault"].to_numpy(dtype=bool)
    n_injected = int(truth.sum())
    tp = int((flagged & truth).sum())
    fp = int((flagged & ~truth).sum())
    fn = int((~flagged & truth).sum())

    if n_injected == 0:
        return {
            "total_rows": n_total,
            "flagged_rows": n_flagged,
            "injected_rows": 0,
            "true_positives": 0,
            "false_positives": fp,
            "false_negatives": 0,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "total_rows": n_total,
        "flagged_rows": n_flagged,
        "injected_rows": n_injected,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def structured_mission_advice(
    df: pd.DataFrame,
    battery_capacity_wh: float = 40.0,
    base_load_w: float = 8.0,
) -> list[dict]:
    """Generate prioritized, human-reviewable advisory operator actions."""
    items: list[dict] = []

    end_bat = float(df["battery_wh"].iloc[-1])
    min_bat = float(df["battery_wh"].min())
    min_pct = (min_bat / max(battery_capacity_wh, 1e-9)) * 100.0
    max_temp = float(df["temperature_c"].max())
    has_blackout = bool((df["communication_status"] == "BLACKOUT").any())
    has_no_contact = bool((df["communication_status"] != "CONTACT").any())
    max_buf = float(df["data_buffer_mb"].max()) if "data_buffer_mb" in df.columns else 0.0
    peak_load = float(df["load_power_w"].max())
    n_anom = int(df["is_anomaly"].sum())

    if min_bat < 0.20 * battery_capacity_wh or end_bat < 12.0:
        items.append(
            {
                "severity": "CRITICAL" if min_bat < 0.12 * battery_capacity_wh else "WARNING",
                "subsystem": "EPS / Power",
                "action": "Initiate power-saving mode: shed non-essential payload and batch downlinks.",
                "rationale": f"Minimum battery dropped to {min_bat:.1f} Wh ({min_pct:.0f}% SoC); final reserve is {end_bat:.1f} Wh.",
            }
        )

    if max_temp > 55.0:
        items.append(
            {
                "severity": "CRITICAL" if max_temp > 65.0 else "WARNING",
                "subsystem": "Thermal",
                "action": "Enter thermal-safe mode and pause high-dissipation payload imaging.",
                "rationale": f"Peak illustrative temperature reached {max_temp:.1f} °C (threshold: 55.0 °C).",
            }
        )

    if has_blackout:
        blackout_mins = int((df["communication_status"] == "BLACKOUT").sum())
        items.append(
            {
                "severity": "WARNING",
                "subsystem": "Communications",
                "action": "Continue store-and-forward buffering; prioritize high-value telemetry on next pass.",
                "rationale": f"Link blackout spans {blackout_mins} samples; onboard buffer peaked at {max_buf:.0f} MB.",
            }
        )
    elif has_no_contact:
        items.append(
            {
                "severity": "ADVISORY",
                "subsystem": "Communications",
                "action": "Buffer science/telemetry data onboard during out-of-view arcs and downlink at pass acquisition.",
                "rationale": f"Intermittent contact windows leave gaps; peak buffer utilization reached {max_buf:.0f} MB.",
            }
        )

    if peak_load >= base_load_w + 4.5:
        items.append(
            {
                "severity": "WARNING",
                "subsystem": "Payload",
                "action": "Inspect payload duty cycle and power draw for stuck-on or runaway loads.",
                "rationale": f"Peak electrical load reached {peak_load:.1f} W above the configured {base_load_w:.1f} W baseline.",
            }
        )

    if n_anom > 0:
        items.append(
            {
                "severity": "ADVISORY",
                "subsystem": "AI Monitoring",
                "action": "Review flagged telemetry intervals and correlate against orbital eclipse/pass transitions.",
                "rationale": f"Hybrid detector flagged {n_anom} unusual row(s). Advisory indicators only — verify before commanding.",
            }
        )

    if not items:
        items.append(
            {
                "severity": "NOMINAL",
                "subsystem": "Mission Ops",
                "action": "No critical heuristic alerts in this run. Maintain nominal monitoring schedule.",
                "rationale": "All subsystem channels remained within illustrative operating bounds.",
            }
        )

    return items


def mission_advice(df: pd.DataFrame) -> list[str]:
    """Backwards-compatible plain-text list of operator advice messages."""
    return [f"{item['action']} ({item['rationale']})" for item in structured_mission_advice(df)]
