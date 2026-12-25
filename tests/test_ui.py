"""Exhaustive Streamlit UI and edge-case test suite for OrbitTwin AI."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

APP_PATH = str(PROJECT_ROOT / "app.py")


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    return at


def _assert_healthy(testcase: unittest.TestCase, at: AppTest, context: str) -> None:
    testcase.assertFalse(at.exception, f"Exception during [{context}]: {at.exception}")
    testcase.assertFalse(at.error, f"st.error rendered during [{context}]: {[e.value for e in at.error]}")
    # No NaN or inf strings inside rendered KPI metrics
    for m in at.metric:
        val = str(m.value)
        testcase.assertNotIn("nan", val.lower(), f"NaN in metric '{m.label}' during [{context}]: {val}")
        testcase.assertNotIn("inf", val.lower(), f"Inf in metric '{m.label}' during [{context}]: {val}")


class TestOrbitTwinUI(unittest.TestCase):
    def test_initial_render_structure_and_widgets(self):
        at = _new_app()
        _assert_healthy(self, at, "initial render")
        # 6 main tabs + 4 Level 2/3 sub-tabs = 10 total tab panels
        self.assertEqual(len(at.tabs), 10)
        self.assertGreaterEqual(len(at.metric), 25)
        tab_labels = [t.label for t in at.tabs]
        self.assertTrue(any("Orbit" in lbl for lbl in tab_labels))
        self.assertTrue(any("Power" in lbl for lbl in tab_labels))
        self.assertTrue(any("Communications" in lbl for lbl in tab_labels))
        self.assertTrue(any("AI & Operator" in lbl for lbl in tab_labels))
        self.assertTrue(any("Forecast & Level 3" in lbl for lbl in tab_labels))
        self.assertTrue(any("Validation" in lbl for lbl in tab_labels))
        self.assertTrue(any("All 7/7" in s.value for s in at.success), "Expected all 7 validation checks to pass")

    def test_all_seven_scenarios_render_and_pass_checks(self):
        at = _new_app()
        scenario_sb = [sb for sb in at.selectbox if "scenario" in sb.label.lower()][0]
        scenarios = list(scenario_sb.options)
        self.assertEqual(len(scenarios), 7)

        for sc in scenarios:
            with self.subTest(scenario=sc):
                scenario_sb = [sb for sb in at.selectbox if "scenario" in sb.label.lower()][0]
                scenario_sb.select(sc).run()
                _assert_healthy(self, at, f"scenario={sc}")
                self.assertTrue(
                    any("All 7/7" in s.value for s in at.success),
                    f"Validation checks failed in UI for scenario={sc}: warnings={[w.value for w in at.warning]}",
                )

    def test_all_durations_and_time_steps(self):
        at = _new_app()
        for dur in [6, 12, 24, 48]:
            for step in [30, 60, 120]:
                with self.subTest(duration=dur, step=step):
                    dur_sb = [sb for sb in at.selectbox if "duration" in sb.label.lower()][0]
                    step_sb = [sb for sb in at.selectbox if "time step" in sb.label.lower()][0]
                    dur_sb.select(dur).run()
                    step_sb = [sb for sb in at.selectbox if "time step" in sb.label.lower()][0]
                    step_sb.select(step).run()
                    _assert_healthy(self, at, f"duration={dur}h, step={step}s")

    def test_comms_modes_and_empty_or_zero_contact_stations(self):
        at = _new_app()
        # 1) Periodic windows mode
        comms_radio = [r for r in at.radio if "communication model" in r.label.lower()][0]
        comms_radio.set_value("Simplified periodic windows").run()
        _assert_healthy(self, at, "periodic windows")

        # 2) Back to ground-station visibility with EMPTY station selection
        comms_radio = [r for r in at.radio if "communication model" in r.label.lower()][0]
        comms_radio.set_value("Ground-station visibility").run()
        gs_ms = [ms for ms in at.multiselect if "ground stations" in ms.label.lower()][0]
        gs_ms.set_value([]).run()
        _assert_healthy(self, at, "empty ground stations fallback")

        # 3) Zero-contact edge case: Svalbard only at 0 deg inclination
        gs_ms = [ms for ms in at.multiselect if "ground stations" in ms.label.lower()][0]
        gs_ms.set_value(["Svalbard (KSAT)"]).run()
        inc_sl = [sl for sl in at.slider if "inclination" in sl.label.lower()][0]
        inc_sl.set_value(0).run()
        _assert_healthy(self, at, "zero contact passes (Svalbard @ 0 deg inc)")

    def test_early_window_iforest_mode_all_scenarios(self):
        at = _new_app()
        det_radio = [r for r in at.radio if "anomaly detector" in r.label.lower()][0]
        det_radio.set_value("Early-window unsupervised IForest").run()
        _assert_healthy(self, at, "early-window Normal")

        for sc in ["Communication blackout", "Thermal anomaly", "Battery degradation"]:
            sb = [s for s in at.selectbox if "scenario" in s.label.lower()][0]
            sb.select(sc).run()
            _assert_healthy(self, at, f"early-window {sc}")

    def test_custom_fault_window_and_extremes(self):
        at = _new_app()
        sb = [s for s in at.selectbox if "scenario" in s.label.lower()][0]
        sb.select("Thermal anomaly").run()

        cb = [c for c in at.checkbox if "override fault window" in c.label.lower()][0]
        cb.check().run()

        for lo, hi in [(0, 100), (40, 40), (0, 0), (100, 100), (10, 90)]:
            with self.subTest(window=(lo, hi)):
                fw = [sl for sl in at.slider if "fault window" in sl.label.lower()][0]
                fw.set_value((lo, hi)).run()
                _assert_healthy(self, at, f"custom window {(lo, hi)}")

        # Test fault window edge cases across Battery degradation & Payload malfunction too
        for sc in ["Battery degradation", "Payload malfunction", "Communication blackout"]:
            sb = [s for s in at.selectbox if "scenario" in s.label.lower()][0]
            sb.select(sc).run()
            fw = [sl for sl in at.slider if "fault window" in sl.label.lower()][0]
            fw.set_value((100, 100)).run()
            _assert_healthy(self, at, f"{sc} window (100,100)")
            fw = [sl for sl in at.slider if "fault window" in sl.label.lower()][0]
            fw.set_value((0, 0)).run()
            _assert_healthy(self, at, f"{sc} window (0,0)")

    def test_timeline_scrubber_and_telemetry_filters(self):
        at = _new_app()
        scrubber = [sl for sl in at.slider if "timeline scrubber" in sl.label.lower()][0]
        scrubber.set_value(0).run()
        _assert_healthy(self, at, "scrubber at 0")

        scrubber = [sl for sl in at.slider if "timeline scrubber" in sl.label.lower()][0]
        scrubber.set_value(scrubber.max).run()
        _assert_healthy(self, at, "scrubber at max")

        # Exercise every filter option on Normal mission (empty anomaly/fault subsets)
        filt_opts = [
            "All rows (last 50)",
            "Flagged anomalies only",
            "Injected fault rows only",
            "Contact windows only",
        ]
        for opt in filt_opts:
            with self.subTest(filter=opt):
                fr = [r for r in at.radio if "filter rows" in r.label.lower()][0]
                fr.set_value(opt).run()
                _assert_healthy(self, at, f"filter={opt}")

        # Shrink duration from 24h -> 6h while scrubber is at old max!
        dur_sb = [sb for sb in at.selectbox if "duration" in sb.label.lower()][0]
        dur_sb.select(6).run()
        _assert_healthy(self, at, "duration shrink 24h -> 6h with scrubber at old max")

    def test_extreme_orbit_and_subsystem_sliders(self):
        at = _new_app()
        [sl for sl in at.slider if "altitude" in sl.label.lower()][0].set_value(350).run()
        [sl for sl in at.slider if "battery capacity" in sl.label.lower()][0].set_value(20.0).run()
        [sl for sl in at.slider if "peak solar" in sl.label.lower()][0].set_value(10.0).run()
        [sl for sl in at.slider if "base electrical load" in sl.label.lower()][0].set_value(16.0).run()
        [sl for sl in at.slider if "fault severity" in sl.label.lower()][0].set_value(1.8).run()
        [sl for sl in at.slider if "contamination" in sl.label.lower()][0].set_value(0.15).run()
        _assert_healthy(self, at, "low-power / high-load / high-severity extreme")

        [sl for sl in at.slider if "altitude" in sl.label.lower()][0].set_value(800).run()
        [sl for sl in at.slider if "inclination" in sl.label.lower()][0].set_value(98).run()
        [sl for sl in at.slider if "battery capacity" in sl.label.lower()][0].set_value(80.0).run()
        [sl for sl in at.slider if "peak solar" in sl.label.lower()][0].set_value(40.0).run()
        [sl for sl in at.slider if "base electrical load" in sl.label.lower()][0].set_value(4.0).run()
        [sl for sl in at.slider if "fault severity" in sl.label.lower()][0].set_value(0.5).run()
        [sl for sl in at.slider if "contamination" in sl.label.lower()][0].set_value(0.01).run()
        _assert_healthy(self, at, "high-power / polar / low-severity extreme")

    def test_level2_and_level3_lab_controls(self):
        at = _new_app()
        # Forecast horizon change
        hz_sb = [sb for sb in at.selectbox if "forecast horizon" in sb.label.lower()][0]
        hz_sb.select(12).run()
        _assert_healthy(self, at, "L2 forecast horizon=12h")

        # Empty compound faults
        comp_ms = [ms for ms in at.multiselect if "simultaneous subsystem faults" in ms.label.lower()][0]
        comp_ms.set_value([]).run()
        _assert_healthy(self, at, "L3 compound faults empty")

        # All 5 compound faults stacked simultaneously
        comp_ms = [ms for ms in at.multiselect if "simultaneous subsystem faults" in ms.label.lower()][0]
        comp_ms.set_value(list(comp_ms.options)).run()
        _assert_healthy(self, at, "L3 compound faults all 5 stacked")

        # Monte Carlo runs & uncertainty sliders
        [sl for sl in at.slider if "monte carlo" in sl.label.lower()][0].set_value(40).run()
        [sl for sl in at.slider if "solar efficiency" in sl.label.lower()][0].set_value(20).run()
        _assert_healthy(self, at, "L3 Monte Carlo adjusted")

    def test_baseline_toggle_and_rerun_button(self):
        at = _new_app()
        sb = [s for s in at.selectbox if "scenario" in s.label.lower()][0]
        sb.select("Battery degradation").run()
        _assert_healthy(self, at, "baseline ON")

        cb = [c for c in at.checkbox if "baseline" in c.label.lower()][0]
        cb.uncheck().run()
        _assert_healthy(self, at, "baseline OFF")

        btn = [b for b in at.button if "re-run" in b.label.lower()][0]
        btn.click().run()
        _assert_healthy(self, at, "re-run button click")


if __name__ == "__main__":
    unittest.main()
