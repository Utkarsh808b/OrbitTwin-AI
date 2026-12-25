"""Level 2 AI module: forward performance forecasting, failure prediction, and briefing.

Uses lightweight scikit-learn Ridge regression on lag/slope/eclipse features for
honest, offline, fast multi-step telemetry forecasting plus a measured holdout
backtest (MAE / RMSE). Outputs are illustrative prototype projections, not
validated spacecraft remaining-useful-life guarantees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from simulation.subsystems import DATA_BUFFER_CAPACITY_MB


def _build_lag_features(series: np.ndarray, time_min: np.ndarray, eclipse: np.ndarray, window: int = 12):
    """Create simple rolling features for autoregressive Ridge trend forecasting."""
    n = len(series)
    rows = []
    targets = []
    for i in range(window, n):
        past = series[i - window : i]
        slope = (past[-1] - past[0]) / max(float(time_min[i - 1] - time_min[i - window]), 1e-6)
        rows.append(
            [
                past[-1],
                float(np.mean(past)),
                float(np.mean(past[-max(3, window // 3) :])),
                slope,
                float(np.std(past)),
                float(eclipse[i]),
            ]
        )
        targets.append(float(series[i]))
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


def _forecast_channel(
    values: np.ndarray,
    time_min: np.ndarray,
    eclipse: np.ndarray,
    horizon_steps: int,
    step_min: float,
    low_clip: float,
    high_clip: float,
) -> dict:
    """Fit Ridge on lag features, compute holdout backtest error, and project forward."""
    window = min(18, max(6, len(values) // 20))
    if len(values) < window + 20:
        last_val = float(values[-1])
        pred = np.full(horizon_steps, np.clip(last_val, low_clip, high_clip), dtype=float)
        return {
            "forecast": pred,
            "lower": pred.copy(),
            "upper": pred.copy(),
            "mae": float("nan"),
            "rmse": float("nan"),
            "residual_std": 0.0,
        }

    x_all, y_all = _build_lag_features(values, time_min, eclipse, window=window)
    split = max(window, int(len(x_all) * 0.82))
    x_tr, y_tr = x_all[:split], y_all[:split]
    x_va, y_va = x_all[split:], y_all[split:]

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    model = Ridge(alpha=5.0)
    model.fit(x_tr_s, y_tr)

    if len(x_va) > 0:
        val_pred = np.clip(model.predict(scaler.transform(x_va)), low_clip, high_clip)
        mae = float(mean_absolute_error(y_va, val_pred))
        rmse = float(root_mean_squared_error(y_va, val_pred))
        resid_std = float(np.std(y_va - val_pred))
    else:
        mae, rmse, resid_std = float("nan"), float("nan"), 0.0

    # Refit on full history before rolling forward.
    scaler_full = StandardScaler()
    model_full = Ridge(alpha=5.0)
    model_full.fit(scaler_full.fit_transform(x_all), y_all)

    # Estimate simple recent linear drift to guard against flat autoregressive collapse.
    lookback = min(len(values), max(24, window * 4))
    t_recent = time_min[-lookback:] - time_min[-lookback]
    y_recent = values[-lookback:]
    drift_per_min = float(np.polyfit(t_recent, y_recent, 1)[0]) if np.std(t_recent) > 0 else 0.0

    # Approximate repeating orbital eclipse phase pattern from recent history.
    orbit_like_len = min(len(eclipse), max(30, int(round(94.5 / max(step_min, 0.1)))))
    ecl_pattern = eclipse[-orbit_like_len:]

    history = list(values[-window:].astype(float))
    preds = np.zeros(horizon_steps, dtype=float)
    lows = np.zeros(horizon_steps, dtype=float)
    highs = np.zeros(horizon_steps, dtype=float)
    # Use a gentle non-zero uncertainty floor tied to backtest residual spread.
    band_base = max(resid_std, 0.01 * max(abs(high_clip - low_clip), 1.0))

    for k in range(horizon_steps):
        ecl_k = float(ecl_pattern[k % len(ecl_pattern)])
        past = np.asarray(history[-window:], dtype=float)
        slope = (past[-1] - past[0]) / max(float((window - 1) * step_min), 1e-6)
        feat = np.asarray(
            [
                [
                    past[-1],
                    float(np.mean(past)),
                    float(np.mean(past[-max(3, window // 3) :])),
                    slope,
                    float(np.std(past)),
                    ecl_k,
                ]
            ],
            dtype=float,
        )
        ar_pred = float(model_full.predict(scaler_full.transform(feat))[0])
        # Blend slightly with recent linear trend so persistent degradation stays visible.
        trend_pred = float(values[-1]) + drift_per_min * ((k + 1) * step_min)
        blended = float(np.clip(0.70 * ar_pred + 0.30 * trend_pred, low_clip, high_clip))
        history.append(blended)
        spread = 1.28 * band_base * np.sqrt(1.0 + (k + 1) / max(horizon_steps * 0.5, 1.0))
        preds[k] = blended
        lows[k] = np.clip(blended - spread, low_clip, high_clip)
        highs[k] = np.clip(blended + spread, low_clip, high_clip)

    return {
        "forecast": preds,
        "lower": lows,
        "upper": highs,
        "mae": mae,
        "rmse": rmse,
        "residual_std": resid_std,
    }


def _first_crossing_time(
    hist_t: np.ndarray,
    hist_v: np.ndarray,
    fut_t: np.ndarray,
    fut_v: np.ndarray,
    threshold: float,
    direction: str = "below",
) -> dict:
    """Find first observed or forecasted threshold crossing."""
    if direction == "below":
        h_hits = np.where(hist_v <= threshold)[0]
        f_hits = np.where(fut_v <= threshold)[0]
    else:
        h_hits = np.where(hist_v >= threshold)[0]
        f_hits = np.where(fut_v >= threshold)[0]

    end_t = float(hist_t[-1])
    if len(h_hits) > 0:
        t_hit = float(hist_t[h_hits[0]])
        return {"status": "BREACHED IN RUN", "time_min": t_hit, "eta_from_end_min": 0.0}
    if len(f_hits) > 0:
        t_hit = float(fut_t[f_hits[0]])
        return {"status": "PROJECTED BREACH", "time_min": t_hit, "eta_from_end_min": t_hit - end_t}
    return {"status": "NO BREACH IN HORIZON", "time_min": None, "eta_from_end_min": None}


def run_level2_forecast(
    df: pd.DataFrame,
    horizon_hours: float = 6.0,
    battery_capacity_wh: float = 40.0,
    battery_reserve_wh: float = 12.0,
    thermal_limit_c: float = 55.0,
    buffer_capacity_mb: float = DATA_BUFFER_CAPACITY_MB,
) -> dict:
    """Forecast battery, temperature, and buffer forward and estimate failure risk."""
    t_hist = df["time_min"].to_numpy(dtype=float)
    step_min = float(t_hist[1] - t_hist[0]) if len(t_hist) > 1 else 1.0
    eclipse = df["eclipse"].to_numpy(dtype=float) if "eclipse" in df.columns else np.zeros(len(df))
    horizon_steps = max(10, int(round((horizon_hours * 60.0) / max(step_min, 0.1))))
    t_fut = t_hist[-1] + np.arange(1, horizon_steps + 1, dtype=float) * step_min

    bat = _forecast_channel(
        df["battery_wh"].to_numpy(dtype=float),
        t_hist,
        eclipse,
        horizon_steps,
        step_min,
        low_clip=0.0,
        high_clip=float(battery_capacity_wh),
    )
    temp = _forecast_channel(
        df["temperature_c"].to_numpy(dtype=float),
        t_hist,
        eclipse,
        horizon_steps,
        step_min,
        low_clip=-20.0,
        high_clip=120.0,
    )
    buf = _forecast_channel(
        df["data_buffer_mb"].to_numpy(dtype=float),
        t_hist,
        eclipse,
        horizon_steps,
        step_min,
        low_clip=0.0,
        high_clip=float(buffer_capacity_mb),
    )

    forecast_df = pd.DataFrame(
        {
            "time_min": t_fut,
            "battery_wh_pred": bat["forecast"],
            "battery_wh_low": bat["lower"],
            "battery_wh_high": bat["upper"],
            "temperature_c_pred": temp["forecast"],
            "temperature_c_low": temp["lower"],
            "temperature_c_high": temp["upper"],
            "data_buffer_mb_pred": buf["forecast"],
            "data_buffer_mb_low": buf["lower"],
            "data_buffer_mb_high": buf["upper"],
        }
    )

    crossings = {
        "battery_low": _first_crossing_time(
            t_hist, df["battery_wh"].to_numpy(dtype=float), t_fut, bat["forecast"], battery_reserve_wh, "below"
        ),
        "battery_empty": _first_crossing_time(
            t_hist, df["battery_wh"].to_numpy(dtype=float), t_fut, bat["forecast"], 0.5, "below"
        ),
        "thermal_caution": _first_crossing_time(
            t_hist, df["temperature_c"].to_numpy(dtype=float), t_fut, temp["forecast"], thermal_limit_c, "above"
        ),
        "buffer_full": _first_crossing_time(
            t_hist, df["data_buffer_mb"].to_numpy(dtype=float), t_fut, buf["forecast"], 0.90 * buffer_capacity_mb, "above"
        ),
    }

    # Illustrative heuristic mission risk index [0..100] based on observed + projected margins.
    risk = 0.0
    min_bat_all = min(float(df["battery_wh"].min()), float(bat["forecast"].min()))
    max_temp_all = max(float(df["temperature_c"].max()), float(temp["forecast"].max()))
    max_buf_all = max(float(df["data_buffer_mb"].max()), float(buf["forecast"].max()))
    anom_frac = float(df["is_anomaly"].mean()) if "is_anomaly" in df.columns else 0.0

    if min_bat_all < battery_reserve_wh:
        risk += 35.0 * (1.0 - max(min_bat_all, 0.0) / max(battery_reserve_wh, 1.0))
        risk += 10.0
    elif min_bat_all < 0.45 * battery_capacity_wh:
        risk += 10.0

    if max_temp_all > thermal_limit_c:
        risk += min(35.0, 15.0 + 1.2 * (max_temp_all - thermal_limit_c))
    elif max_temp_all > 48.0:
        risk += 8.0

    if max_buf_all > 0.85 * buffer_capacity_mb:
        risk += 15.0
    elif max_buf_all > 0.50 * buffer_capacity_mb:
        risk += 6.0

    risk += min(15.0, anom_frac * 35.0)
    risk_score = float(np.clip(round(risk, 1), 0.0, 100.0))

    if risk_score >= 60:
        risk_tier = "HIGH"
    elif risk_score >= 25:
        risk_tier = "MODERATE"
    else:
        risk_tier = "LOW"

    return {
        "forecast_df": forecast_df,
        "backtest": {
            "battery_mae_wh": bat["mae"],
            "battery_rmse_wh": bat["rmse"],
            "temp_mae_c": temp["mae"],
            "temp_rmse_c": temp["rmse"],
            "buffer_mae_mb": buf["mae"],
            "buffer_rmse_mb": buf["rmse"],
        },
        "crossings": crossings,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "horizon_hours": float(horizon_hours),
    }


def generate_ai_mission_briefing(
    df: pd.DataFrame,
    scenario: str,
    forecast_res: dict,
    uncertainty_summary: dict | None = None,
    optimizer_summary: dict | None = None,
) -> str:
    """Build a concise, strictly data-grounded offline mission briefing."""
    end_bat = float(df["battery_wh"].iloc[-1])
    min_bat = float(df["battery_wh"].min())
    peak_temp = float(df["temperature_c"].max())
    peak_buf = float(df["data_buffer_mb"].max())
    n_anom = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0
    contact_pct = float((df["communication_status"] == "CONTACT").mean() * 100.0)

    top_driver = "none"
    if "anomaly_reason" in df.columns and n_anom > 0:
        drivers = df.loc[df["is_anomaly"], "anomaly_reason"].value_counts()
        if len(drivers) > 0:
            top_driver = str(drivers.index[0])

    risk_score = forecast_res["risk_score"]
    risk_tier = forecast_res["risk_tier"]
    horizon_h = forecast_res["horizon_hours"]
    crossings = forecast_res["crossings"]

    lines = [
        f"**Mission State ({scenario}) — Illustrative Risk Index: {risk_score:.0f}/100 ({risk_tier})**",
        (
            f"Telemetry summary: battery ended at **{end_bat:.1f} Wh** (min **{min_bat:.1f} Wh**), "
            f"peak temperature reached **{peak_temp:.1f} °C**, contact availability was **{contact_pct:.1f}%**, "
            f"and onboard buffer peaked at **{peak_buf:.0f} MB**."
        ),
    ]

    if n_anom > 0:
        lines.append(
            f"Anomaly analysis: **{n_anom} / {len(df)}** samples were flagged; most frequent deviation driver was **`{top_driver}`**."
        )
    else:
        lines.append("Anomaly analysis: **0** samples exceeded the anomaly threshold during this run.")

    breach_notes = []
    for label, key in [
        ("Battery < 12 Wh", "battery_low"),
        ("Temperature > 55 °C", "thermal_caution"),
        ("Buffer ≥ 90%", "buffer_full"),
    ]:
        info = crossings[key]
        if info["status"] == "BREACHED IN RUN":
            breach_notes.append(f"{label} already breached at t={info['time_min']:.0f} min")
        elif info["status"] == "PROJECTED BREACH":
            breach_notes.append(f"{label} projected in +{info['eta_from_end_min']:.0f} min")
    if breach_notes:
        lines.append(f"Forecast ({horizon_h:.0f} h horizon): " + "; ".join(breach_notes) + ".")
    else:
        lines.append(f"Forecast ({horizon_h:.0f} h horizon): no threshold breaches projected under the current trend.")

    if uncertainty_summary is not None:
        lines.append(
            f"Uncertainty check ({uncertainty_summary['n_runs']} Monte Carlo runs): "
            f"P(Battery < 12 Wh) = **{uncertainty_summary['p_bat_low']*100:.0f}%**, "
            f"P(Temp > 55 °C) = **{uncertainty_summary['p_temp_high']*100:.0f}%**, "
            f"P(Buffer ≥ 90%) = **{uncertainty_summary['p_buf_high']*100:.0f}%**."
        )

    if optimizer_summary is not None:
        best = optimizer_summary["best_policy"]
        lines.append(
            f"Recommended mitigation: **`{best['Policy']}`** "
            f"(end battery **{best['End Battery (Wh)']:.1f} Wh**, peak temp **{best['Peak Temp (°C)']:.1f} °C**, "
            f"peak buffer **{best['Peak Buffer (MB)']:.0f} MB**, feasible={best['Feasible']})."
        )

    return "\n\n".join(lines)
