"""Automated tests for OrbitTwin AI physics, fault injection, AI, and validation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ai.anomaly_detection import add_anomaly_scores, evaluate_anomaly_detection, structured_mission_advice
from ai.forecasting import generate_ai_mission_briefing, run_level2_forecast
from ai.research_lab import (
    compute_subsystem_correlation,
    inject_compound_faults,
    optimize_what_if_scenario,
    run_monte_carlo_uncertainty,
)
from events.event_simulator import SCENARIOS, inject_event
from simulation.orbit import EARTH_RADIUS_KM, orbital_period_minutes, orbital_velocity_km_s, simulate_orbit
from simulation.subsystems import DATA_BUFFER_CAPACITY_MB, add_subsystem_telemetry
from simulation.validation import compute_contact_passes, run_validation_checks


class TestOrbitTwinSimulation(unittest.TestCase):
    def test_orbital_period_and_velocity_500km(self):
        period = orbital_period_minutes(500)
        vel = orbital_velocity_km_s(500)
        self.assertAlmostEqual(period, 94.47, delta=0.1)
        self.assertAlmostEqual(vel, 7.61, delta=0.05)

    def test_orbit_radius_constancy_and_finiteness(self):
        df = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        radii = np.sqrt(df["x_km"] ** 2 + df["y_km"] ** 2 + df["z_km"] ** 2)
        self.assertTrue(np.isfinite(radii).all())
        self.assertLess(float(np.max(np.abs(radii - (EARTH_RADIUS_KM + 500.0)))), 1e-6)
        self.assertLessEqual(float(df["latitude_deg"].max()), 51.61)
        self.assertGreaterEqual(float(df["latitude_deg"].min()), -51.61)

    def test_all_scenarios_pass_validation_checks(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
                tel = add_subsystem_telemetry(orbit, step_seconds=60, scenario=scenario)
                tel = inject_event(tel, scenario=scenario)
                tel = add_anomaly_scores(tel)
                checks = run_validation_checks(tel, altitude_km=500.0, battery_capacity_wh=40.0, scenario=scenario)
                for chk in checks:
                    self.assertTrue(chk["passed"], f"Failed check in {scenario}: {chk}")

    def test_battery_and_buffer_bounds(self):
        orbit = simulate_orbit(duration_hours=48, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        tel = add_subsystem_telemetry(orbit, step_seconds=60, scenario="High payload demand")
        self.assertGreaterEqual(float(tel["battery_wh"].min()), 0.0)
        self.assertLessEqual(float(tel["battery_wh"].max()), 40.0)
        self.assertGreaterEqual(float(tel["data_buffer_mb"].min()), 0.0)
        self.assertLessEqual(float(tel["data_buffer_mb"].max()), DATA_BUFFER_CAPACITY_MB)

    def test_periodic_comms_mode_compatibility(self):
        orbit = simulate_orbit(duration_hours=12, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        tel = add_subsystem_telemetry(orbit, step_seconds=60, comms_mode="Simplified periodic windows")
        passes = compute_contact_passes(tel)
        self.assertGreater(len(passes), 0)
        self.assertTrue((tel["communication_status"].isin(["CONTACT", "NO CONTACT"])).all())

    def test_blackout_increases_buffer_and_is_repeatable(self):
        stations = ["Bengaluru (ISTRAC)", "Kourou (ESA)", "Goldstone (NASA)", "Hartebeesthoek (SANSA)", "Canberra (CDSCC)"]

        def run():
            orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
            base = add_subsystem_telemetry(
                orbit, step_seconds=60, scenario="Normal mission", selected_stations=stations, min_elevation_deg=5.0
            )
            tel = add_subsystem_telemetry(
                orbit, step_seconds=60, scenario="Communication blackout", selected_stations=stations, min_elevation_deg=5.0
            )
            tel = inject_event(tel, scenario="Communication blackout")
            return add_anomaly_scores(tel, baseline_df=base)

        r1, r2 = run(), run()
        self.assertTrue(r1.equals(r2))
        self.assertTrue((r1["communication_status"] == "BLACKOUT").any())
        self.assertEqual(float(r1.attrs["anomaly_threshold"]), 0.0)

        norm = add_subsystem_telemetry(
            simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6),
            step_seconds=60,
            scenario="Normal mission",
            selected_stations=stations,
            min_elevation_deg=5.0,
        )
        self.assertGreater(float(r1["data_buffer_mb"].max()), float(norm["data_buffer_mb"].max()))

    def test_thermal_anomaly_triggers_warning_advice(self):
        orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        base = add_subsystem_telemetry(orbit, step_seconds=60, scenario="Normal mission")
        tel = add_subsystem_telemetry(orbit, step_seconds=60, scenario="Thermal anomaly")
        tel = inject_event(tel, scenario="Thermal anomaly")
        tel = add_anomaly_scores(tel, baseline_df=base)
        self.assertGreater(float(tel["temperature_c"].max()), 55.0)
        self.assertGreater(int(tel["is_anomaly"].sum()), 100)
        advice = structured_mission_advice(tel)
        self.assertTrue(any(a["subsystem"] == "Thermal" for a in advice))

    def test_evaluation_metrics_honesty(self):
        orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        norm = add_anomaly_scores(inject_event(add_subsystem_telemetry(orbit), "Normal mission"))
        ev_norm = evaluate_anomaly_detection(norm)
        self.assertEqual(ev_norm["injected_rows"], 0)
        self.assertIsNone(ev_norm["precision"])

        therm = add_anomaly_scores(inject_event(add_subsystem_telemetry(orbit), "Thermal anomaly"))
        ev_therm = evaluate_anomaly_detection(therm)
        self.assertGreater(ev_therm["injected_rows"], 0)
        self.assertIsNotNone(ev_therm["precision"])
        self.assertIsNotNone(ev_therm["recall"])

    def test_contact_pass_durations_and_numeric_dtype(self):
        for step_s, expected_min in [(30, 0.5), (120, 2.0)]:
            with self.subTest(step_seconds=step_s):
                orbit = simulate_orbit(duration_hours=12, step_seconds=step_s, altitude_km=500, inclination_deg=51.6)
                tel = add_subsystem_telemetry(orbit, step_seconds=step_s, comms_mode="Simplified periodic windows")
                passes = compute_contact_passes(tel)
                self.assertGreater(len(passes), 0)
                # Peak El (°) must stay float (NaN, not "N/A" string) for PyArrow safety.
                self.assertTrue(np.issubdtype(passes["Peak El (°)"].dtype, np.floating))
                # Duration must align with step_s granularity.
                self.assertAlmostEqual(float(passes["Duration (min)"].iloc[0]) % expected_min, 0.0, places=5)

    def test_advice_respects_custom_base_load(self):
        orbit = simulate_orbit(duration_hours=12, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        tel = add_subsystem_telemetry(orbit, step_seconds=60, base_load_w=14.0, scenario="Normal mission")
        tel = add_anomaly_scores(tel, baseline_df=tel)
        advice = structured_mission_advice(tel, base_load_w=14.0)
        self.assertFalse(any(a["subsystem"] == "Payload" for a in advice))

    def test_level2_forecast_and_briefing(self):
        orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        base = add_subsystem_telemetry(orbit, step_seconds=60, scenario="Normal mission")
        tel = add_anomaly_scores(inject_event(add_subsystem_telemetry(orbit, 60, scenario="Solar panel degradation"), "Solar panel degradation"), baseline_df=base)
        fc = run_level2_forecast(tel, horizon_hours=6.0, battery_capacity_wh=40.0)
        self.assertEqual(len(fc["forecast_df"]), 360)
        self.assertGreaterEqual(fc["risk_score"], 0.0)
        self.assertLessEqual(fc["risk_score"], 100.0)
        self.assertTrue(np.isfinite(fc["backtest"]["battery_mae_wh"]))
        self.assertTrue(np.isfinite(fc["backtest"]["temp_mae_c"]))
        briefing = generate_ai_mission_briefing(tel, "Solar panel degradation", fc)
        self.assertIn("Solar panel degradation", briefing)

    def test_level3_compound_faults_and_correlation(self):
        orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        comp, impact = inject_compound_faults(
            orbit,
            selected_faults=["Battery degradation", "Thermal anomaly", "Communication blackout"],
            step_seconds=60,
        )
        self.assertEqual(len(impact), 6)
        self.assertTrue((comp["communication_status"] == "BLACKOUT").any())
        self.assertGreater(float(comp["temperature_c"].max()), 50.0)
        corr = compute_subsystem_correlation(comp)
        self.assertEqual(corr.shape, (6, 6))
        self.assertTrue(np.isfinite(corr.to_numpy()).all())

    def test_level3_monte_carlo_quantile_ordering(self):
        orbit = simulate_orbit(duration_hours=12, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        tel = inject_event(add_subsystem_telemetry(orbit, step_seconds=60, scenario="Thermal anomaly"), "Thermal anomaly")
        mc = run_monte_carlo_uncertainty(tel, battery_capacity_wh=40.0, step_seconds=60, n_runs=40)
        bands = mc["bands_df"]
        self.assertTrue((bands["bat_p10"] <= bands["bat_p50"] + 1e-9).all())
        self.assertTrue((bands["bat_p50"] <= bands["bat_p90"] + 1e-9).all())
        self.assertTrue((bands["temp_p10"] <= bands["temp_p50"] + 1e-9).all())
        self.assertTrue((bands["temp_p50"] <= bands["temp_p90"] + 1e-9).all())
        for k in ["p_bat_low", "p_temp_high", "p_buf_high"]:
            self.assertGreaterEqual(mc["summary"][k], 0.0)
            self.assertLessEqual(mc["summary"][k], 1.0)

    def test_level3_optimizer_returns_ranked_policies(self):
        orbit = simulate_orbit(duration_hours=24, step_seconds=60, altitude_km=500, inclination_deg=51.6)
        tel = inject_event(add_subsystem_telemetry(orbit, step_seconds=60, scenario="High payload demand"), "High payload demand")
        opt = optimize_what_if_scenario(tel, battery_capacity_wh=40.0, step_seconds=60)
        self.assertEqual(len(opt["ranked_df"]), 60)
        self.assertGreater(
            float(opt["best_policy"]["End Battery (Wh)"]),
            float(tel["battery_wh"].iloc[-1]),
        )


if __name__ == "__main__":
    unittest.main()
