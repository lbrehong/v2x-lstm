"""
Tests for scripts/feedback_loop.py - Closed-loop feedback simulation.

Tests cover:
- _actual_latency: ground-truth latency extraction per RAT
- _actual_pdr: ground-truth PDR extraction per RAT
- _simulate_tx: transmission simulation correctness and determinism
- run_feedback_loop: full integration with mocked API/models/queue simulator
- _perturb_state: per-vehicle signal noise
- _simulate_tx_with_contention: TX simulation with RB-based contention
- PHY contention functions: utilization, contention PDR/latency
- run_multi_vehicle_loop: multi-vehicle integration with mocked components

Uses mocking for model-dependent functionality to ensure tests run
without requiring trained models or real data files.
"""

import os
import sys
import random

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock, PropertyMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_types import (
    RATType,
    NetworkState,
    RATDecision,
    QueueContext,
    PacketSizeDecision,
)
from config import TIMESTEPS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_state():
    """NetworkState with measurements for all three RATs."""
    return NetworkState(
        timestamp_ms=1700000000000,
        latitude=43.560,
        longitude=1.467,
        dsrc_latency_ms=12.5,
        dsrc_pdr=0.97,
        dsrc_rsrp_1=-85.0,
        dsrc_rsrp_2=-90.0,
        pc5_latency_ms=9.3,
        pc5_pdr=0.995,
        fiveg_latency_ms=18.0,
        fiveg_pdr=0.99,
        fiveg_sinr=25.0,
        fiveg_rsrp=-95.0,
    )


@pytest.fixture
def partial_state():
    """NetworkState with only PC5 measurements (others None)."""
    return NetworkState(
        timestamp_ms=1700000000000,
        latitude=43.560,
        longitude=1.467,
        pc5_latency_ms=10.0,
        pc5_pdr=0.98,
    )


@pytest.fixture
def super_merged_csv(tmp_path):
    """Create a small CSV file in super_merged format with 25 rows."""
    n_rows = 25
    rng = np.random.RandomState(42)

    data = {
        "tx_latitude": rng.uniform(43.558, 43.564, n_rows),
        "tx_longitude": rng.uniform(1.462, 1.472, n_rows),
        "latency_ms_5g": rng.uniform(10, 30, n_rows),
        "sinr": rng.uniform(-5, 40, n_rows),
        "rsrp": rng.uniform(-127, -67, n_rows),
        "pdr_5g": rng.uniform(0.9, 1.0, n_rows),
        "latency_ms_pc5": rng.uniform(5, 15, n_rows),
        "pdr_pc5": rng.uniform(0.9, 1.0, n_rows),
        "rsrp_1": rng.uniform(-150, -45, n_rows),
        "rsrp_2": rng.uniform(-150, -45, n_rows),
        "latency_ms_dsrc": rng.uniform(3, 12, n_rows),
        "pdr_dsrc": rng.uniform(0.9, 1.0, n_rows),
    }
    csv_path = tmp_path / "super_merged_test.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)
    return str(csv_path)


# ---------------------------------------------------------------------------
# Tests for _actual_latency
# ---------------------------------------------------------------------------


class TestActualLatency:
    """Tests for _actual_latency helper."""

    def test_dsrc_latency(self, sample_state):
        """DSRC should return dsrc_latency_ms from the state."""
        from scripts.feedback_loop import _actual_latency

        result = _actual_latency(sample_state, RATType.DSRC)
        assert result == 12.5

    def test_pc5_latency(self, sample_state):
        """PC5 should return pc5_latency_ms from the state."""
        from scripts.feedback_loop import _actual_latency

        result = _actual_latency(sample_state, RATType.PC5)
        assert result == 9.3

    def test_fiveg_latency(self, sample_state):
        """FiveG should return fiveg_latency_ms from the state."""
        from scripts.feedback_loop import _actual_latency

        result = _actual_latency(sample_state, RATType.FiveG)
        assert result == 18.0

    def test_unavailable_returns_none(self, sample_state):
        """UNAVAILABLE RAT should return None."""
        from scripts.feedback_loop import _actual_latency

        result = _actual_latency(sample_state, RATType.UNAVAILABLE)
        assert result is None

    def test_missing_measurement_returns_none(self, partial_state):
        """RAT with no measurement in state should return None."""
        from scripts.feedback_loop import _actual_latency

        assert _actual_latency(partial_state, RATType.DSRC) is None
        assert _actual_latency(partial_state, RATType.FiveG) is None

    def test_present_measurement_in_partial_state(self, partial_state):
        """RAT that does have a measurement should still return it."""
        from scripts.feedback_loop import _actual_latency

        assert _actual_latency(partial_state, RATType.PC5) == 10.0


# ---------------------------------------------------------------------------
# Tests for _actual_pdr
# ---------------------------------------------------------------------------


class TestActualPdr:
    """Tests for _actual_pdr helper."""

    def test_dsrc_pdr(self, sample_state):
        """DSRC should return dsrc_pdr from the state."""
        from scripts.feedback_loop import _actual_pdr

        result = _actual_pdr(sample_state, RATType.DSRC)
        assert result == 0.97

    def test_pc5_pdr(self, sample_state):
        """PC5 should return pc5_pdr from the state."""
        from scripts.feedback_loop import _actual_pdr

        result = _actual_pdr(sample_state, RATType.PC5)
        assert result == 0.995

    def test_fiveg_pdr(self, sample_state):
        """FiveG should return fiveg_pdr from the state."""
        from scripts.feedback_loop import _actual_pdr

        result = _actual_pdr(sample_state, RATType.FiveG)
        assert result == 0.99

    def test_unavailable_returns_none(self, sample_state):
        """UNAVAILABLE RAT should return None."""
        from scripts.feedback_loop import _actual_pdr

        result = _actual_pdr(sample_state, RATType.UNAVAILABLE)
        assert result is None

    def test_missing_measurement_returns_none(self, partial_state):
        """RAT with no PDR in state should return None."""
        from scripts.feedback_loop import _actual_pdr

        assert _actual_pdr(partial_state, RATType.DSRC) is None
        assert _actual_pdr(partial_state, RATType.FiveG) is None

    def test_present_measurement_in_partial_state(self, partial_state):
        """RAT that does have a PDR should still return it."""
        from scripts.feedback_loop import _actual_pdr

        assert _actual_pdr(partial_state, RATType.PC5) == 0.98


# ---------------------------------------------------------------------------
# Tests for _simulate_tx
# ---------------------------------------------------------------------------


class TestSimulateTx:
    """Tests for _simulate_tx transmission simulation."""

    def test_returns_three_values(self):
        """_simulate_tx should return a (bool, float, float) tuple."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(42)
        delivered, latency, corrected_pdr = _simulate_tx(
            rat=RATType.PC5,
            packet_size=1024,
            predicted_pdr=0.95,
            base_packet_size=1024,
            correction_exponent=1.0,
        )
        assert isinstance(delivered, bool)
        assert isinstance(latency, float)
        assert isinstance(corrected_pdr, float)

    def test_delivered_is_bool(self):
        """delivered field should always be a boolean."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(99)
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            delivered, _, _ = _simulate_tx(rat, 1024, 0.95, 1000, 0.8)
            assert isinstance(delivered, bool)

    def test_latency_is_positive(self):
        """Simulated latency should always be positive."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(0)
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            for size in [512, 1024, 2048, 4096]:
                _, latency, _ = _simulate_tx(rat, size, 0.99, 1000, 0.8)
                assert (
                    latency > 0
                ), f"Latency should be positive for {rat.value}, size={size}"

    def test_corrected_pdr_bounded_zero_one(self):
        """Corrected PDR should be in [0, 1]."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(7)
        for pdr in [0.0, 0.5, 0.95, 0.99, 1.0]:
            for size in [500, 1000, 2000, 4096]:
                _, _, corrected_pdr = _simulate_tx(
                    RATType.FiveG,
                    size,
                    pdr,
                    1000,
                    0.8,
                )
                assert (
                    0.0 <= corrected_pdr <= 1.0
                ), f"Corrected PDR out of range for pdr={pdr}, size={size}"

    def test_deterministic_with_seed(self):
        """Same seed should produce the same results."""
        from scripts.feedback_loop import _simulate_tx

        results = []
        for _ in range(2):
            random.seed(123)
            result = _simulate_tx(RATType.PC5, 1024, 0.95, 1000, 0.8)
            results.append(result)

        assert results[0] == results[1], "Results should be identical with same seed"

    def test_different_seeds_differ(self):
        """Different seeds should (very likely) produce different results."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(1)
        r1 = _simulate_tx(RATType.PC5, 1024, 0.95, 1000, 0.8)
        random.seed(999)
        r2 = _simulate_tx(RATType.PC5, 1024, 0.95, 1000, 0.8)

        # At minimum the latency should differ since it includes random jitter
        assert r1[1] != r2[1], "Different seeds should produce different latencies"

    def test_dsrc_vs_non_dsrc_jitter(self):
        """DSRC and non-DSRC should use different jitter ranges."""
        from scripts.feedback_loop import _simulate_tx

        # Run many samples with the same seed and collect latencies
        dsrc_latencies = []
        fiveg_latencies = []
        for i in range(50):
            random.seed(i)
            _, lat_dsrc, _ = _simulate_tx(RATType.DSRC, 1024, 0.99, 1000, 0.8)
            random.seed(i)
            _, lat_5g, _ = _simulate_tx(RATType.FiveG, 1024, 0.99, 1000, 0.8)
            dsrc_latencies.append(lat_dsrc)
            fiveg_latencies.append(lat_5g)

        # They should differ because base latencies and jitter ranges differ
        assert np.mean(dsrc_latencies) != pytest.approx(
            np.mean(fiveg_latencies), abs=0.01
        )

    def test_larger_packet_increases_latency(self):
        """Larger packets should generally produce higher latency due to size_factor."""
        from scripts.feedback_loop import _simulate_tx

        random.seed(42)
        _, lat_small, _ = _simulate_tx(RATType.PC5, 500, 0.99, 1000, 0.8)
        random.seed(42)
        _, lat_large, _ = _simulate_tx(RATType.PC5, 4000, 0.99, 1000, 0.8)

        # lat_large should be higher because of both tx_time and size_factor
        assert lat_large > lat_small

    def test_zero_pdr_never_delivers(self):
        """A predicted PDR of 0 should result in corrected_pdr of 0 and never deliver."""
        from scripts.feedback_loop import _simulate_tx

        for i in range(20):
            random.seed(i)
            delivered, _, corrected_pdr = _simulate_tx(
                RATType.FiveG,
                1000,
                0.0,
                1000,
                0.8,
            )
            assert corrected_pdr == 0.0
            assert delivered is False


# ---------------------------------------------------------------------------
# Tests for _retrain_model
# ---------------------------------------------------------------------------


class TestRetrainModel:
    """Tests for PyTorch _retrain_model helper."""

    def _make_real_retrain_setup(self, rat, n_samples, n_features, model_type="lstm"):
        """Build a real tiny PyTorch RATPredictor + minimal API wrapper."""
        from config import create_latency_scaler
        from learning.model_torch import build_model_torch

        np.random.seed(42)
        model = build_model_torch(model_type, TIMESTEPS, n_features)

        mock_api = Mock()
        mock_api.models = {rat: model}
        mock_api.model_type = model_type
        mock_api.latency_scaler = create_latency_scaler(rat)

        x = np.random.rand(n_samples, TIMESTEPS, n_features).astype(np.float32)
        y_lat = np.random.rand(n_samples).astype(np.float32)
        y_pdr = np.random.rand(n_samples).astype(np.float32)
        return mock_api, model, x, y_lat, y_pdr

    def test_retrain_appends_to_log(self):
        """_retrain_model should append one entry to retrain_log with all metrics."""
        from scripts.feedback_loop import _retrain_model

        mock_api, _, x, y_lat, y_pdr = self._make_real_retrain_setup("pc5", 20, 4)
        retrain_log = []

        _retrain_model(
            mock_api, "pc5", x, y_lat, y_pdr, cycle=1, retrain_log=retrain_log
        )

        assert len(retrain_log) == 1
        entry = retrain_log[0]
        assert entry["cycle"] == 1
        assert entry["rat"] == "pc5"
        assert entry["n_samples"] == 20
        assert entry["loss_before"] >= 0
        assert entry["loss_after"] >= 0
        assert entry["train_time_s"] >= 0
        assert entry["learning_rate"] == pytest.approx(0.001)
        assert entry["latency_loss_before"] >= 0
        assert entry["pdr_loss_before"] >= 0
        assert entry["latency_rmse_before"] >= 0
        assert entry["pdr_rmse_before"] >= 0
        assert entry["latency_loss_after"] >= 0
        assert entry["pdr_loss_after"] >= 0
        assert entry["val_loss"] is not None
        assert entry["val_latency_loss"] is not None
        assert entry["val_pdr_loss"] is not None
        assert entry["latency_mae_ms"] >= 0
        assert entry["pdr_mae"] >= 0

    def test_retrain_calls_fit_not_save(self):
        """_retrain_model should train in-place and not save (save happens at end of loop)."""
        from scripts.feedback_loop import _retrain_model

        mock_api, _, x, y_lat, y_pdr = self._make_real_retrain_setup(
            "dsrc", 16, 6, model_type="gru"
        )

        with patch("scripts.feedback_loop.save_torch_model") as mock_save:
            _retrain_model(mock_api, "dsrc", x, y_lat, y_pdr, cycle=2, retrain_log=[])

        mock_save.assert_not_called()

    def test_retrain_rolls_back_on_loss_spike(self):
        """_retrain_model should restore state_dict if post-retrain loss spikes >2x."""
        import copy
        from scripts.feedback_loop import _retrain_model

        mock_api, model, x, y_lat, y_pdr = self._make_real_retrain_setup("5g", 20, 6)
        initial_weights = copy.deepcopy(model.state_dict())
        retrain_log = []

        # Force evaluate_torch to report a 3x loss spike after training
        eval_returns = [
            {
                "loss": 0.05,
                "latency_ms_loss": 0.02,
                "pdr_loss": 0.02,
                "latency_ms_rmse": 0.14,
                "pdr_rmse": 0.14,
            },
            {
                "loss": 0.15,
                "latency_ms_loss": 0.06,
                "pdr_loss": 0.06,
                "latency_ms_rmse": 0.24,
                "pdr_rmse": 0.24,
            },
        ]

        with patch("scripts.feedback_loop.evaluate_torch", side_effect=eval_returns):
            _retrain_model(
                mock_api, "5g", x, y_lat, y_pdr, cycle=1, retrain_log=retrain_log
            )

        assert retrain_log[0]["rolled_back"] is True
        for k, v in initial_weights.items():
            assert np.allclose(model.state_dict()[k].numpy(), v.numpy())


# ---------------------------------------------------------------------------
# Tests for run_feedback_loop (integration, heavily mocked)
# ---------------------------------------------------------------------------


class TestRunFeedbackLoop:
    """Integration tests for run_feedback_loop with mocked components."""

    def _make_mock_model(self, n_features):
        """Create a mock Keras model for a given feature count."""
        mock_model = Mock()
        # predict returns [latency_array, pdr_array]
        mock_model.predict.return_value = [
            np.array([[0.3]]),  # normalized latency
            np.array([[0.96]]),  # PDR
        ]
        mock_history = Mock()
        mock_history.history = {"loss": [0.05]}
        mock_model.fit.return_value = mock_history
        mock_model.evaluate.return_value = [0.06, 0.03, 0.03, 0.01, 0.01]
        mock_model.save = Mock()
        return mock_model

    def _make_mock_api(self):
        """Create a fully mocked RATSelectionAPI."""
        mock_api = Mock()
        mock_api.model_type = "lstm"

        # select_rat returns a RATDecision
        mock_api.select_rat.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=0.85,
            predicted_latency_ms=10.0,
            predicted_pdr=0.96,
            all_predictions={RATType.PC5: (10.0, 0.96)},
            model_type="lstm",
        )

        mock_api.select_rat_opportunistic.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=1.0,
            predicted_latency_ms=10.0,
            predicted_pdr=0.96,
            all_predictions={RATType.PC5: (10.0, 0.96)},
            model_type="opportunistic",
        )

        mock_api._previous_rat = RATType.FiveG

        # _history has enough entries for sequence building
        mock_api._history = {
            "dsrc": [np.zeros(6).tolist() for _ in range(TIMESTEPS)],
            "pc5": [np.zeros(4).tolist() for _ in range(TIMESTEPS)],
            "5g": [np.zeros(6).tolist() for _ in range(TIMESTEPS)],
        }

        # models dict
        mock_api.models = {
            "dsrc": self._make_mock_model(6),
            "pc5": self._make_mock_model(4),
            "5g": self._make_mock_model(6),
        }

        return mock_api

    def _make_mock_qsim(self):
        """Create a mock QueueSimulator."""
        mock_qsim = Mock()

        mock_qsim.get_queue_context.return_value = QueueContext(
            queue_depth=0,
            avg_packet_size_bytes=1024,
            urgency_level=0.0,
            recent_pdr_trend=0.0,
            target_latency_ms=20.0,
            target_pdr=0.99,
        )

        mock_qsim.decide_packet_size.return_value = PacketSizeDecision(
            packet_size_bytes=1024,
            fragment_count=1,
            priority_level=4,
            send_rate_hz=50.0,
        )

        # DTMC sizers per RAT with mock get_window_pdr and get_statistics
        mock_dtmc = Mock()
        mock_dtmc.current_state = 0
        mock_dtmc.current_size = 1024
        mock_dtmc.get_window_pdr.return_value = 0.97
        mock_dtmc.get_statistics.return_value = {
            "mean_state": 0.5,
            "stay_count": 10,
        }
        mock_dtmc.history = [(0, 0, 0.97, "stay"), (1, 1, 0.99, "increase")]
        mock_dtmc.size_levels = np.array([512, 1024, 2048, 4096])

        mock_qsim.dtmc_sizers = {
            RATType.DSRC: mock_dtmc,
            RATType.PC5: mock_dtmc,
            RATType.FiveG: mock_dtmc,
        }

        mock_qsim.queue_depth = 0
        mock_qsim.metrics = Mock()
        mock_qsim.metrics.total_packets = 0
        mock_qsim.metrics.successful_packets = 0

        mock_qsim.update_pdr_estimate = Mock()

        return mock_qsim

    def test_returns_summary_dict(self, super_merged_csv, tmp_path):
        """run_feedback_loop should return a summary dict with expected keys."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,  # large so no retrain in 25 rows
            )

        assert isinstance(summary, dict)
        expected_keys = [
            "input_file",
            "model_type",
            "seed",
            "total_rows",
            "processed",
            "successful",
            "achieved_pdr",
            "mean_sim_latency",
            "mean_pred_latency",
            "successful_bytes",
            "throughput_bytes_per_s",
            "mean_packet_size",
            "rat_switches",
            "retrain_cycles_total",
        ]
        for key in expected_keys:
            assert key in summary, f"Missing key: {key}"

    def test_creates_output_files(self, super_merged_csv, tmp_path):
        """run_feedback_loop should create feedback_loop_log.csv and summary CSV."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        log_path = os.path.join(output_dir, "feedback_loop_log.csv")
        summary_path = os.path.join(output_dir, "feedback_loop_summary.csv")

        assert os.path.exists(log_path), "feedback_loop_log.csv should be created"
        assert os.path.exists(
            summary_path
        ), "feedback_loop_summary.csv should be created"

        # Verify log has content
        log_df = pd.read_csv(log_path)
        # Option B: row 0 seeds initial observation; 24 transmissions for 25-row CSV
        assert len(log_df) == 24, "Log should have N-1 rows under causal Option B"

    def test_creates_dtmc_transitions_csv(self, super_merged_csv, tmp_path):
        """run_feedback_loop should create feedback_dtmc_transitions.csv."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        dtmc_path = os.path.join(output_dir, "feedback_dtmc_transitions.csv")
        assert os.path.exists(
            dtmc_path
        ), "feedback_dtmc_transitions.csv should be created"
        dtmc_df = pd.read_csv(dtmc_path)
        expected_cols = ["rat", "step", "state", "packet_size", "pdr", "action"]
        for col in expected_cols:
            assert col in dtmc_df.columns, f"Missing column: {col}"
        # Mock has 2 transitions per RAT x 3 RATs = 6 rows
        assert len(dtmc_df) == 6

    def test_throughput_fields_in_summary(self, super_merged_csv, tmp_path):
        """Summary should contain throughput fields with correct types."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        assert summary["successful_bytes"] >= 0
        assert summary["throughput_bytes_per_s"] >= 0
        assert summary["mean_packet_size"] > 0

    def test_total_rows_matches_input(self, super_merged_csv, tmp_path):
        """Summary total_rows should match the number of CSV rows."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        assert summary["total_rows"] == 25

    def test_seed_produces_deterministic_results(self, super_merged_csv, tmp_path):
        """Running with the same seed should produce the same summary."""
        from scripts.feedback_loop import run_feedback_loop

        summaries = []
        for run_idx in range(2):
            mock_api = self._make_mock_api()
            mock_qsim = self._make_mock_qsim()

            output_dir = str(tmp_path / f"output_{run_idx}")
            model_dir = str(tmp_path / f"models_{run_idx}")

            with patch(
                "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
            ), patch(
                "scripts.feedback_loop.QueueSimulator", return_value=mock_qsim
            ), patch(
                "config.OUTPUT_DIR", output_dir
            ), patch(
                "scripts.feedback_loop.MODEL_DIR", model_dir
            ):

                s = run_feedback_loop(
                    input_csv=super_merged_csv,
                    model_type="lstm",
                    seed=42,
                    retrain_interval=9999,
                )
                summaries.append(s)

        assert summaries[0]["achieved_pdr"] == summaries[1]["achieved_pdr"]
        assert summaries[0]["mean_sim_latency"] == summaries[1]["mean_sim_latency"]

    def test_unavailable_rat_skipped(self, super_merged_csv, tmp_path):
        """When API returns UNAVAILABLE, that row should be skipped gracefully."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        # Make the first 5 calls return UNAVAILABLE, rest return PC5
        call_count = {"n": 0}

        def side_effect_select_rat(state, queue_ctx=None):
            call_count["n"] += 1
            if call_count["n"] <= 5:
                return RATDecision(
                    selected_rat=RATType.UNAVAILABLE,
                    confidence=0.0,
                    predicted_latency_ms=0.0,
                    predicted_pdr=0.0,
                    all_predictions={},
                    model_type="lstm",
                )
            return RATDecision(
                selected_rat=RATType.PC5,
                confidence=0.85,
                predicted_latency_ms=10.0,
                predicted_pdr=0.96,
                all_predictions={RATType.PC5: (10.0, 0.96)},
                model_type="lstm",
            )

        mock_api.select_rat.side_effect = side_effect_select_rat
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        # Option B: 24 TX steps (row 0 seeds observation); 5 UNAVAILABLE counted as outages
        assert summary["processed"] == 24
        assert summary["unavailable_packets"] == 5
        assert summary["rat_NaN"] == 5
        assert summary["successful"] <= 19
        assert summary["achieved_pdr"] <= round(19 / 24, 4)
        log_df = pd.read_csv(
            os.path.join(output_dir, "feedback_loop_log.csv"), keep_default_na=False
        )
        assert (log_df["selected_rat"] == "NaN").sum() == 5
        assert summary["mean_sim_latency"] > 0.0

    def test_no_rat_switches_when_same_rat(self, super_merged_csv, tmp_path):
        """If API always selects the same RAT, rat_switches should be zero."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        # Always returns PC5 (default fixture behavior)
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        assert summary["rat_switches"] == 0

    def test_rat_switches_counted(self, super_merged_csv, tmp_path):
        """RAT switches should be counted when API alternates between RATs."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()

        call_idx = {"n": 0}

        def alternating_select_rat(state, queue_ctx=None):
            call_idx["n"] += 1
            rat = RATType.PC5 if call_idx["n"] % 2 == 0 else RATType.DSRC
            return RATDecision(
                selected_rat=rat,
                confidence=0.85,
                predicted_latency_ms=10.0,
                predicted_pdr=0.96,
                all_predictions={rat: (10.0, 0.96)},
                model_type="lstm",
            )

        mock_api.select_rat.side_effect = alternating_select_rat
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        # Option B: 24 transmissions alternating DSRC/PC5 -> 23 switches
        assert summary["rat_switches"] == 23

    def test_model_type_passed_through(self, super_merged_csv, tmp_path):
        """Summary model_type should match the argument passed in."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="gru",
                seed=0,
                retrain_interval=9999,
            )

        assert summary["model_type"] == "gru"

    def test_log_csv_columns(self, super_merged_csv, tmp_path):
        """The row-level log CSV should contain all expected columns."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        log_df = pd.read_csv(os.path.join(output_dir, "feedback_loop_log.csv"))
        expected_cols = [
            "idx",
            "sim_time",
            "latitude",
            "longitude",
            "selected_rat",
            "pred_latency",
            "pred_pdr",
            "actual_latency",
            "actual_pdr",
            "sim_latency",
            "delivered",
            "packet_size",
            "corrected_pdr",
            "dtmc_state",
            "dtmc_size",
            "confidence",
            "queue_depth",
        ]
        for col in expected_cols:
            assert col in log_df.columns, f"Missing column: {col}"

    def test_sim_time_increments(self, super_merged_csv, tmp_path):
        """Simulated time should increment by 0.1s per row."""
        from scripts.feedback_loop import run_feedback_loop

        mock_api = self._make_mock_api()
        mock_qsim = self._make_mock_qsim()

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.QueueSimulator", return_value=mock_qsim), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_feedback_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
            )

        log_df = pd.read_csv(os.path.join(output_dir, "feedback_loop_log.csv"))
        sim_times = log_df["sim_time"].values
        # Each step increments by max(TX_INTERVAL_MS) / 1000 (0.05s); first row starts at 0.0
        from config import TX_INTERVAL_MS

        step_s = max(TX_INTERVAL_MS.values()) / 1000.0
        expected_first = 0.0
        expected_last = step_s * 23  # 24 transmissions (idx 1..24): 0.0 .. 1.15
        assert sim_times[0] == pytest.approx(expected_first, abs=1e-3)
        assert sim_times[-1] == pytest.approx(expected_last, abs=1e-3)


# ---------------------------------------------------------------------------
# Tests for RAT_STR mapping
# ---------------------------------------------------------------------------


class TestRATStrMapping:
    """Tests for the RAT_STR constant."""

    def test_all_active_rats_present(self):
        """RAT_STR should map DSRC, PC5, and FiveG."""
        from scripts.feedback_loop import RAT_STR

        assert RATType.DSRC in RAT_STR
        assert RATType.PC5 in RAT_STR
        assert RATType.FiveG in RAT_STR

    def test_values_are_lowercase_strings(self):
        """RAT_STR values should be the lowercase config keys."""
        from scripts.feedback_loop import RAT_STR

        assert RAT_STR[RATType.DSRC] == "dsrc"
        assert RAT_STR[RATType.PC5] == "pc5"
        assert RAT_STR[RATType.FiveG] == "5g"

    def test_unavailable_not_in_mapping(self):
        """UNAVAILABLE should not appear in RAT_STR."""
        from scripts.feedback_loop import RAT_STR

        assert RATType.UNAVAILABLE not in RAT_STR


# ---------------------------------------------------------------------------
# Tests for _perturb_state
# ---------------------------------------------------------------------------


class TestPerturbState:
    """Tests for _perturb_state helper."""

    def test_returns_network_state(self, sample_state):
        """Should return a NetworkState object."""
        from scripts.feedback_loop import _perturb_state

        rng = np.random.RandomState(42)
        result = _perturb_state(sample_state, rng)
        assert isinstance(result, NetworkState)

    def test_perturbed_differs_from_original(self, sample_state):
        """Perturbed state should differ from original."""
        from scripts.feedback_loop import _perturb_state

        rng = np.random.RandomState(42)
        result = _perturb_state(sample_state, rng)
        # At least one field should differ
        assert (
            result.dsrc_latency_ms != sample_state.dsrc_latency_ms
            or result.pc5_latency_ms != sample_state.pc5_latency_ms
            or result.fiveg_pdr != sample_state.fiveg_pdr
        )

    def test_deterministic_with_seed(self, sample_state):
        """Same RNG seed should produce same perturbation."""
        from scripts.feedback_loop import _perturb_state

        r1 = _perturb_state(sample_state, np.random.RandomState(42))
        r2 = _perturb_state(sample_state, np.random.RandomState(42))
        assert r1.dsrc_latency_ms == r2.dsrc_latency_ms
        assert r1.fiveg_pdr == r2.fiveg_pdr

    def test_pdr_clamped_to_zero_one(self, sample_state):
        """Perturbed PDR should always be in [0, 1]."""
        from scripts.feedback_loop import _perturb_state

        for seed in range(50):
            result = _perturb_state(sample_state, np.random.RandomState(seed))
            for pdr in [result.dsrc_pdr, result.pc5_pdr, result.fiveg_pdr]:
                if pdr is not None:
                    assert 0.0 <= pdr <= 1.0, f"PDR out of bounds: {pdr}"

    def test_latency_stays_positive(self, sample_state):
        """Perturbed latency should always be positive."""
        from scripts.feedback_loop import _perturb_state

        for seed in range(50):
            result = _perturb_state(sample_state, np.random.RandomState(seed))
            for lat in [
                result.dsrc_latency_ms,
                result.pc5_latency_ms,
                result.fiveg_latency_ms,
            ]:
                if lat is not None:
                    assert lat > 0, f"Latency should be positive, got {lat}"

    def test_none_fields_stay_none(self, partial_state):
        """Fields that are None in original should stay None."""
        from scripts.feedback_loop import _perturb_state

        result = _perturb_state(partial_state, np.random.RandomState(42))
        assert result.dsrc_latency_ms is None
        assert result.fiveg_latency_ms is None
        assert result.dsrc_pdr is None

    def test_coordinates_unchanged(self, sample_state):
        """GPS coordinates should not be perturbed."""
        from scripts.feedback_loop import _perturb_state

        result = _perturb_state(sample_state, np.random.RandomState(42))
        assert result.latitude == sample_state.latitude
        assert result.longitude == sample_state.longitude


# ---------------------------------------------------------------------------
# Tests for _simulate_tx_with_contention
# ---------------------------------------------------------------------------


class TestSimulateTxWithContention:
    """Tests for _simulate_tx_with_contention (RB-based)."""

    def test_returns_three_values(self):
        """Should return (bool, float, float)."""
        from scripts.feedback_loop import _simulate_tx_with_contention

        random.seed(42)
        delivered, latency, pdr = _simulate_tx_with_contention(
            RATType.PC5,
            1000,
            0.95,
            1000,
            0.8,
            5,
            0.5,
        )
        assert isinstance(delivered, bool)
        assert isinstance(latency, float)
        assert isinstance(pdr, float)

    def test_single_vehicle_matches_base(self):
        """With 1 vehicle, should behave like _simulate_tx (no contention effect)."""
        from scripts.feedback_loop import _simulate_tx, _simulate_tx_with_contention

        random.seed(42)
        r1 = _simulate_tx(RATType.PC5, 1000, 0.95, 1000, 0.8)
        random.seed(42)
        r2 = _simulate_tx_with_contention(RATType.PC5, 1000, 0.95, 1000, 0.8, 1, 0.0)
        assert r1[1] == pytest.approx(r2[1], abs=1e-6)
        assert r1[2] == pytest.approx(r2[2], abs=1e-6)

    def test_more_vehicles_higher_latency(self):
        """More vehicles should increase latency."""
        from scripts.feedback_loop import _simulate_tx_with_contention

        random.seed(42)
        _, lat_2, _ = _simulate_tx_with_contention(
            RATType.DSRC, 1000, 0.99, 1000, 0.8, 2, 0.1
        )
        random.seed(42)
        _, lat_10, _ = _simulate_tx_with_contention(
            RATType.DSRC, 1000, 0.99, 1000, 0.8, 10, 0.5
        )
        assert lat_10 > lat_2

    def test_more_vehicles_lower_pdr(self):
        """More vehicles should reduce corrected PDR on DSRC."""
        from scripts.feedback_loop import _simulate_tx_with_contention

        random.seed(42)
        _, _, pdr_2 = _simulate_tx_with_contention(
            RATType.DSRC, 1000, 0.99, 1000, 0.8, 2, 0.1
        )
        random.seed(42)
        _, _, pdr_10 = _simulate_tx_with_contention(
            RATType.DSRC, 1000, 0.99, 1000, 0.8, 10, 0.5
        )
        assert pdr_10 < pdr_2

    def test_5g_pdr_unchanged_with_contention(self):
        """5G PDR should not change with more vehicles (scheduled access)."""
        from scripts.feedback_loop import _simulate_tx_with_contention

        random.seed(42)
        _, _, pdr_1 = _simulate_tx_with_contention(
            RATType.FiveG, 1000, 0.99, 1000, 0.8, 1, 0.0
        )
        random.seed(42)
        _, _, pdr_20 = _simulate_tx_with_contention(
            RATType.FiveG, 1000, 0.99, 1000, 0.8, 20, 0.001
        )
        assert pdr_1 == pytest.approx(pdr_20, abs=1e-6)


# ---------------------------------------------------------------------------
# Tests for run_multi_vehicle_loop (integration, heavily mocked)
# ---------------------------------------------------------------------------


class TestRunMultiVehicleLoop:
    """Integration tests for run_multi_vehicle_loop."""

    def _make_mock_model(self, n_features):
        mock_model = Mock()
        mock_model.predict.return_value = [
            np.array([[0.3]]),
            np.array([[0.96]]),
        ]
        mock_history = Mock()
        mock_history.history = {"loss": [0.05]}
        mock_model.fit.return_value = mock_history
        mock_model.evaluate.return_value = [0.06, 0.03, 0.03, 0.01, 0.01]
        mock_model.save = Mock()
        return mock_model

    def _make_mock_api(self):
        mock_api = Mock()
        mock_api.model_type = "lstm"

        mock_api.select_rat.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=0.85,
            predicted_latency_ms=10.0,
            predicted_pdr=0.96,
            all_predictions={RATType.PC5: (10.0, 0.96)},
            model_type="lstm",
        )

        mock_api.select_rat_opportunistic.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=1.0,
            predicted_latency_ms=10.0,
            predicted_pdr=0.96,
            all_predictions={RATType.PC5: (10.0, 0.96)},
            model_type="opportunistic",
        )

        mock_api._previous_rat = RATType.FiveG

        mock_api._history = {
            "dsrc": [np.zeros(6).tolist() for _ in range(TIMESTEPS)],
            "pc5": [np.zeros(4).tolist() for _ in range(TIMESTEPS)],
            "5g": [np.zeros(6).tolist() for _ in range(TIMESTEPS)],
        }

        mock_api.models = {
            "dsrc": self._make_mock_model(6),
            "pc5": self._make_mock_model(4),
            "5g": self._make_mock_model(6),
        }

        return mock_api

    def _make_mock_qsim(self):
        mock_qsim = Mock()
        mock_qsim.get_queue_context.return_value = QueueContext(
            queue_depth=0,
            avg_packet_size_bytes=1024,
            urgency_level=0.0,
            recent_pdr_trend=0.0,
            target_latency_ms=20.0,
            target_pdr=0.99,
        )
        mock_qsim.decide_packet_size.return_value = PacketSizeDecision(
            packet_size_bytes=1024,
            fragment_count=1,
            priority_level=4,
            send_rate_hz=50.0,
        )
        mock_dtmc = Mock()
        mock_dtmc.current_state = 0
        mock_dtmc.current_size = 1024
        mock_dtmc.get_window_pdr.return_value = 0.97
        mock_dtmc.get_statistics.return_value = {
            "mean_state": 0.5,
            "stay_count": 10,
        }
        mock_dtmc.history = [(0, 0, 0.97, "stay"), (1, 1, 0.99, "increase")]
        mock_dtmc.size_levels = np.array([512, 1024, 2048, 4096])
        mock_qsim.dtmc_sizers = {
            RATType.DSRC: mock_dtmc,
            RATType.PC5: mock_dtmc,
            RATType.FiveG: mock_dtmc,
        }
        mock_qsim.queue_depth = 0
        mock_qsim.metrics = Mock()
        mock_qsim.metrics.total_packets = 0
        mock_qsim.metrics.successful_packets = 0
        mock_qsim.update_pdr_estimate = Mock()
        return mock_qsim

    def test_returns_summary_dict(self, super_merged_csv, tmp_path):
        """run_multi_vehicle_loop should return a summary dict."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        assert isinstance(summary, dict)
        assert summary["num_vehicles"] == 3
        assert "total_packets" in summary
        assert "achieved_pdr" in summary

    def test_creates_output_files(self, super_merged_csv, tmp_path):
        """Should create log, contention, and summary CSVs."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        assert os.path.exists(os.path.join(output_dir, "feedback_multi_log.csv"))
        assert os.path.exists(os.path.join(output_dir, "feedback_multi_summary.csv"))
        assert os.path.exists(os.path.join(output_dir, "feedback_multi_contention.csv"))
        assert os.path.exists(
            os.path.join(output_dir, "feedback_multi_per_vehicle.csv")
        )

    def test_creates_dtmc_transitions_csv(self, super_merged_csv, tmp_path):
        """Should create feedback_multi_dtmc_transitions.csv with vehicle_id column."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        dtmc_path = os.path.join(output_dir, "feedback_multi_dtmc_transitions.csv")
        assert os.path.exists(
            dtmc_path
        ), "feedback_multi_dtmc_transitions.csv should be created"
        dtmc_df = pd.read_csv(dtmc_path)
        expected_cols = [
            "vehicle_id",
            "rat",
            "step",
            "state",
            "packet_size",
            "pdr",
            "action",
        ]
        for col in expected_cols:
            assert col in dtmc_df.columns, f"Missing column: {col}"
        # 3 vehicles x 3 RATs x 2 transitions = 18 rows
        assert len(dtmc_df) == 18

    def test_throughput_in_summary_and_per_vehicle(self, super_merged_csv, tmp_path):
        """Summary and per-vehicle CSVs should contain throughput fields."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        assert "successful_bytes" in summary
        assert "throughput_bytes_per_s" in summary
        assert summary["successful_bytes"] >= 0
        assert summary["throughput_bytes_per_s"] >= 0

        # Per-vehicle CSV should have throughput columns
        pv_df = pd.read_csv(os.path.join(output_dir, "feedback_multi_per_vehicle.csv"))
        assert "successful_bytes" in pv_df.columns
        assert "throughput_bytes_per_s" in pv_df.columns

    def test_log_has_vehicle_id_column(self, super_merged_csv, tmp_path):
        """Row log should contain vehicle_id, contention_n_vehicles, contention_utilization."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        log_df = pd.read_csv(os.path.join(output_dir, "feedback_multi_log.csv"))
        assert "vehicle_id" in log_df.columns
        assert "contention_n_vehicles" in log_df.columns
        assert "contention_utilization" in log_df.columns
        # Option B: (25 - 1) TX steps x 3 vehicles = 72 log entries
        assert len(log_df) == 72

    def test_total_packets_is_vehicles_times_rows(self, super_merged_csv, tmp_path):
        """Total packets should be num_vehicles * num_rows."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=5,
            )

        assert summary["total_packets"] == 24 * 5

    def test_contention_log_has_all_timesteps(self, super_merged_csv, tmp_path):
        """Contention log should have one row per time step."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        ct_df = pd.read_csv(os.path.join(output_dir, "feedback_multi_contention.csv"))
        assert len(ct_df) == 24
        assert "n_dsrc" in ct_df.columns
        assert "n_pc5" in ct_df.columns
        assert "n_5g" in ct_df.columns
        assert "utilization_dsrc" in ct_df.columns
        assert "utilization_pc5" in ct_df.columns
        assert "utilization_5g" in ct_df.columns

    def test_seed_deterministic(self, super_merged_csv, tmp_path):
        """Same seed should produce same results."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        summaries = []
        for run_idx in range(2):
            mock_api = self._make_mock_api()
            output_dir = str(tmp_path / f"output_{run_idx}")
            model_dir = str(tmp_path / f"models_{run_idx}")

            with patch(
                "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
            ), patch(
                "scripts.feedback_loop.QueueSimulator",
                side_effect=lambda **kw: self._make_mock_qsim(),
            ), patch(
                "config.OUTPUT_DIR", output_dir
            ), patch(
                "scripts.feedback_loop.MODEL_DIR", model_dir
            ):

                s = run_multi_vehicle_loop(
                    input_csv=super_merged_csv,
                    model_type="lstm",
                    seed=42,
                    retrain_interval=9999,
                    num_vehicles=3,
                )
                summaries.append(s)

        assert summaries[0]["achieved_pdr"] == summaries[1]["achieved_pdr"]
        assert summaries[0]["mean_sim_latency"] == summaries[1]["mean_sim_latency"]

    def test_unavailable_vehicles_skipped(self, super_merged_csv, tmp_path):
        """When API returns UNAVAILABLE for some calls, those are skipped."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        call_count = {"n": 0}

        def side_effect_select_rat(state, queue_ctx=None):
            call_count["n"] += 1
            # Make every 3rd call UNAVAILABLE
            if call_count["n"] % 3 == 0:
                return RATDecision(
                    selected_rat=RATType.UNAVAILABLE,
                    confidence=0.0,
                    predicted_latency_ms=0.0,
                    predicted_pdr=0.0,
                    all_predictions={},
                    model_type="lstm",
                )
            return RATDecision(
                selected_rat=RATType.PC5,
                confidence=0.85,
                predicted_latency_ms=10.0,
                predicted_pdr=0.96,
                all_predictions={RATType.PC5: (10.0, 0.96)},
                model_type="lstm",
            )

        mock_api.select_rat.side_effect = side_effect_select_rat
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            summary = run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
            )

        # Option B: 24 TX steps * 3 vehicles = 72 calls; every 3rd is UNAVAILABLE
        assert summary["total_packets"] == 72
        assert summary["unavailable_packets"] == 24
        assert summary["rat_NaN"] == 24
        assert summary["successful_packets"] <= 48
        assert summary["achieved_pdr"] <= 48 / 72

    def test_phase25_incremental_offload_below_unity_utilization(
        self, super_merged_csv, tmp_path
    ):
        """Phase 2.5 should trigger when contention degrades PDR < 0.99 (even if u < 1.0)
        and offload incrementally rather than dumping all vehicles to 5G at once."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = self._make_mock_api()
        reselect_calls = []

        def side_effect_select(
            state,
            queue_ctx=None,
            contention_context=None,
            tx_interval_ms=None,
            update_history=True,
        ):
            if contention_context is not None:
                reselect_calls.append(dict(contention_context))
                return RATDecision(
                    selected_rat=RATType.FiveG,
                    confidence=0.9,
                    predicted_latency_ms=15.0,
                    predicted_pdr=0.995,
                    all_predictions={RATType.FiveG: (15.0, 0.995)},
                    model_type="lstm",
                )
            # Pass 1: put all 18 vehicles on PC5 (18 * 1024 / 21000 = 0.878 < 1.0,
            # but SB-SPS collision > 1% so effective PDR < 0.99)
            return RATDecision(
                selected_rat=RATType.PC5,
                confidence=0.9,
                predicted_latency_ms=8.0,
                predicted_pdr=0.995,
                all_predictions={RATType.PC5: (8.0, 0.995)},
                model_type="lstm",
            )

        mock_api.select_rat.side_effect = side_effect_select
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: self._make_mock_qsim(),
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):

            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=18,
                enable_contention=True,
                enable_dtmc=False,
            )

        # Phase 2.5 must have triggered despite u = 0.878 < 1.0
        assert len(reselect_calls) > 0
        # Incremental offloading: PC5 should retain some vehicles once load drops
        # below contention threshold (NOT all 18 dumped to 5G!)
        ct_df = pd.read_csv(
            os.path.join(output_dir, "feedback_multi_no_dtmc_contention.csv")
        )
        assert (
            ct_df["n_pc5"] > 0
        ).all(), "Incremental offload should keep uncontended vehicles on PC5"
        assert (ct_df["n_5g"] > 0).all(), "Excess vehicles should offload to 5G"

    def test_stateful_sps_allocation_in_simulate_tx(self):
        """_simulate_tx_with_contention should honor stateful ChannelAllocation collisions on PC5."""
        from scripts.feedback_loop import _simulate_tx_with_contention
        from queuesim.phy_layer import ChannelAllocation

        random.seed(42)
        collided_alloc = ChannelAllocation(
            0, transmitted=False, collision=True, deferred=False, reselected=True
        )
        delivered, lat_coll, _ = _simulate_tx_with_contention(
            RATType.PC5,
            1024,
            1.0,
            1024,
            1.0,
            10,
            0.5,
            sps_allocation=collided_alloc,
        )
        assert delivered is False

        random.seed(42)
        clean_alloc = ChannelAllocation(
            0, transmitted=True, collision=False, deferred=False, reselected=False
        )
        delivered_ok, lat_clean, _ = _simulate_tx_with_contention(
            RATType.PC5,
            1024,
            1.0,
            1024,
            1.0,
            10,
            0.5,
            sps_allocation=clean_alloc,
        )
        assert delivered_ok is True
        assert lat_coll > lat_clean


# ---------------------------------------------------------------------------
# Regression tests for Issue #2: target leakage, single perturbation, independent noise
# ---------------------------------------------------------------------------


class TestFeedbackLoopCausalityAndPerturbation:
    """Regression tests verifying causal retraining targets and consistent per-step perturbation."""

    def test_perturb_state_independent_noise_across_rats(self, sample_state):
        """Each RAT and antenna should receive an independent noise draw, not one shared scalar."""
        from scripts.feedback_loop import _perturb_state

        perturbed = _perturb_state(sample_state, np.random.RandomState(42))

        d_lat_dsrc = perturbed.dsrc_latency_ms - sample_state.dsrc_latency_ms
        d_lat_pc5 = perturbed.pc5_latency_ms - sample_state.pc5_latency_ms
        d_lat_5g = perturbed.fiveg_latency_ms - sample_state.fiveg_latency_ms
        assert d_lat_dsrc != pytest.approx(d_lat_pc5, abs=1e-9)
        assert d_lat_pc5 != pytest.approx(d_lat_5g, abs=1e-9)

        d_pdr_dsrc = perturbed.dsrc_pdr - sample_state.dsrc_pdr
        d_pdr_pc5 = perturbed.pc5_pdr - sample_state.pc5_pdr
        d_pdr_5g = perturbed.fiveg_pdr - sample_state.fiveg_pdr
        assert d_pdr_dsrc != pytest.approx(d_pdr_pc5, abs=1e-9)
        assert d_pdr_pc5 != pytest.approx(d_pdr_5g, abs=1e-9)

        d_rsrp_5g = perturbed.fiveg_rsrp - sample_state.fiveg_rsrp
        d_rsrp_1 = perturbed.dsrc_rsrp_1 - sample_state.dsrc_rsrp_1
        d_rsrp_2 = perturbed.dsrc_rsrp_2 - sample_state.dsrc_rsrp_2
        assert d_rsrp_5g != pytest.approx(d_rsrp_1, abs=1e-9)
        assert d_rsrp_1 != pytest.approx(d_rsrp_2, abs=1e-9)

    def test_single_vehicle_retraining_no_target_leakage(self, tmp_path):
        """Single-vehicle retraining must pair [t-TIMESTEPS..t-1] with y(t), never leaking t into seq[-1]."""
        from config import create_latency_scaler
        from selection.api import RATSelectionAPI
        from scripts.feedback_loop import run_feedback_loop

        n_retrain = 5
        n_rows = TIMESTEPS + n_retrain
        idx = np.arange(n_rows, dtype=float)
        csv_path = tmp_path / "causal_single.csv"
        pd.DataFrame(
            {
                "tx_latitude": 43.558 + idx * 0.0002,
                "tx_longitude": 1.462 + idx * 0.0003,
                "latency_ms_5g": 50.0 + idx * 2.0,
                "sinr": 20.0 + idx * 0.5,
                "rsrp": -90.0 + idx * 0.5,
                "pdr_5g": np.full(n_rows, 0.90),
                # Distinct monotonically increasing PC5 latency & PDR per row
                "latency_ms_pc5": 10.0 + idx * 4.0,
                "pdr_pc5": 0.80 + idx * 0.01,
                "rsrp_1": np.full(n_rows, -80.0),
                "rsrp_2": np.full(n_rows, -82.0),
                "latency_ms_dsrc": 15.0 + idx * 0.5,
                "pdr_dsrc": np.full(n_rows, 0.85),
            }
        ).to_csv(csv_path, index=False)

        # Build real RATSelectionAPI (real _state_to_features & _build_sequence)
        # with lightweight mock Keras models so PC5 is deterministically selected.
        with patch("selection.api.get_latest_model", return_value=None):
            real_api = RATSelectionAPI(model_type="lstm")

        def _make_stub_model(lat_norm, pdr_val):
            m = Mock()
            m.predict.side_effect = lambda seq, verbose=0: [
                np.array([[lat_norm]], dtype=np.float32),
                np.array([[pdr_val]], dtype=np.float32),
            ]
            return m

        real_api.models = {
            "dsrc": _make_stub_model(0.8, 0.90),
            "pc5": _make_stub_model(
                0.05, 0.995
            ),  # Lowest latency & reliable -> selected
            "5g": _make_stub_model(0.5, 0.995),
        }

        captured_batches = []

        def fake_retrain(
            api, rat_str, x_batch, y_lat, y_pdr, cycle, retrain_log, latency_scaler=None
        ):
            captured_batches.append(
                (rat_str, x_batch.copy(), y_lat.copy(), y_pdr.copy())
            )

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=real_api
        ), patch(
            "scripts.feedback_loop._retrain_model", side_effect=fake_retrain
        ), patch(
            "scripts.feedback_loop.save_torch_model"
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            run_feedback_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                retrain_interval=n_retrain,
                enable_dtmc=False,
            )

        assert len(captured_batches) == 1
        rat_str, x_batch, y_lat, y_pdr = captured_batches[0]
        assert rat_str == "pc5"
        assert x_batch.shape == (n_retrain, TIMESTEPS, 4)

        pc5_scaler = create_latency_scaler("pc5")
        for k in range(n_retrain):
            t = TIMESTEPS + k
            expected_y_lat = pc5_scaler.transform([[10.0 + t * 4.0]])[0, 0]
            expected_y_pdr = 0.80 + t * 0.01
            expected_prev_lat = pc5_scaler.transform([[10.0 + (t - 1) * 4.0]])[0, 0]
            expected_prev_pdr = 0.80 + (t - 1) * 0.01
            expected_first_lat = pc5_scaler.transform([[10.0 + (t - TIMESTEPS) * 4.0]])[
                0, 0
            ]

            # Targets are step t
            assert y_lat[k] == pytest.approx(expected_y_lat, abs=1e-5)
            assert y_pdr[k] == pytest.approx(expected_y_pdr, abs=1e-5)

            # Sequence ends at t-1 (strictly NOT t!) and starts at t-TIMESTEPS
            assert x_batch[k, -1, 2] == pytest.approx(expected_prev_lat, abs=1e-5)
            assert x_batch[k, -1, 3] == pytest.approx(expected_prev_pdr, abs=1e-5)
            assert x_batch[k, 0, 2] == pytest.approx(expected_first_lat, abs=1e-5)
            assert not np.isclose(x_batch[k, -1, 2], y_lat[k], atol=1e-3)
            assert not np.isclose(x_batch[k, -1, 3], y_pdr[k], atol=1e-3)

    def test_multi_vehicle_consistent_state_no_leakage_no_phase25_duplicate(
        self, tmp_path
    ):
        """Multi-vehicle loop must:
        1. Use the exact same perturbed state_v across Phase 1, Phase 2.5, and Phase 3.
        2. Not duplicate step t in Phase 2.5's input sequence.
        3. Pair [t-TIMESTEPS..t-1] with y(t) during retraining (no target leakage).
        """
        from selection.api import RATSelectionAPI
        from scripts.feedback_loop import run_multi_vehicle_loop

        num_vehicles = 10
        n_rows = TIMESTEPS + 3
        idx = np.arange(n_rows, dtype=float)
        csv_path = tmp_path / "causal_multi.csv"
        pd.DataFrame(
            {
                "tx_latitude": 43.558 + idx * 0.0002,
                "tx_longitude": 1.462 + idx * 0.0003,
                "latency_ms_5g": 45.0 + idx * 2.0,
                "sinr": 20.0 + idx * 0.5,
                "rsrp": -90.0 + idx * 0.5,
                "pdr_5g": np.full(n_rows, 0.995),
                "latency_ms_pc5": 20.0 + idx * 3.0,
                "pdr_pc5": np.full(n_rows, 0.995),
                "rsrp_1": np.full(n_rows, -80.0),
                "rsrp_2": np.full(n_rows, -82.0),
                # Distinct monotonically increasing DSRC latency so any duplicate or leakage is obvious
                "latency_ms_dsrc": 2.0 + idx * 1.5,
                "pdr_dsrc": np.full(n_rows, 0.995),
            }
        ).to_csv(csv_path, index=False)

        with patch("selection.api.get_latest_model", return_value=None):
            real_api = RATSelectionAPI(model_type="lstm")

        # Track per-vehicle states across Phase 1 and Phase 2.5
        phase1_states = []
        phase25_states = []
        phase25_sequences = []

        orig_select_rat = real_api.select_rat

        def spy_select_rat(
            state, queue_context=None, contention_context=None, **kwargs
        ):
            state_snap = {
                "ts": state.timestamp_ms,
                "dsrc": state.dsrc_latency_ms,
                "pc5": state.pc5_latency_ms,
                "5g": state.fiveg_latency_ms,
            }
            if contention_context is not None:
                phase25_states.append(state_snap)
            else:
                phase1_states.append(state_snap)
            return orig_select_rat(
                state,
                queue_context=queue_context,
                contention_context=contention_context,
                **kwargs,
            )

        # Force Phase 1 to pick DSRC (lowest latency + reliable); with 10 vehicles
        # at 2048 B on DSRC, utilization > 1.0 so Phase 2.5 triggers on every step.
        in_phase25 = {"flag": False}

        def _dsrc_predict(seq, verbose=0):
            if in_phase25["flag"]:
                phase25_sequences.append(seq.copy())
            return [
                np.array([[0.1]], dtype=np.float32),
                np.array([[0.995]], dtype=np.float32),
            ]

        def _stub_predict(lat_norm, pdr_val):
            return lambda seq, verbose=0: [
                np.array([[lat_norm]], dtype=np.float32),
                np.array([[pdr_val]], dtype=np.float32),
            ]

        m_dsrc = Mock()
        m_dsrc.predict.side_effect = _dsrc_predict
        m_pc5 = Mock()
        m_pc5.predict.side_effect = _stub_predict(0.4, 0.995)
        m_5g = Mock()
        m_5g.predict.side_effect = _stub_predict(0.5, 0.995)
        real_api.models = {"dsrc": m_dsrc, "pc5": m_pc5, "5g": m_5g}

        def spy_select_rat_wrapped(
            state, queue_context=None, contention_context=None, **kwargs
        ):
            in_phase25["flag"] = contention_context is not None
            try:
                return spy_select_rat(
                    state,
                    queue_context=queue_context,
                    contention_context=contention_context,
                    **kwargs,
                )
            finally:
                in_phase25["flag"] = False

        real_api.select_rat = spy_select_rat_wrapped

        captured_retrains = []

        def fake_retrain(
            api, rat_str, x_batch, y_lat, y_pdr, cycle, retrain_log, latency_scaler=None
        ):
            captured_retrains.append(
                (rat_str, x_batch.copy(), y_lat.copy(), y_pdr.copy())
            )

        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        orig_run_multi = run_multi_vehicle_loop
        call_depth = {"n": 0}

        def single_pass_guard(*args, **kwargs):
            call_depth["n"] += 1
            if call_depth["n"] > 1:
                return {}
            return orig_run_multi(*args, **kwargs)

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=real_api
        ), patch(
            "scripts.feedback_loop._retrain_model", side_effect=fake_retrain
        ), patch(
            "scripts.feedback_loop.save_torch_model"
        ), patch(
            "scripts.feedback_loop.run_multi_vehicle_loop",
            side_effect=single_pass_guard,
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            single_pass_guard(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                retrain_interval=4,
                base_packet_size=2048,
                num_vehicles=num_vehicles,
                enable_contention=True,
                enable_dtmc=False,
                enable_pqos=True,
            )

        # 1. Phase 2.5 triggered and every state_v in Phase 2.5 matched Phase 1's state_v
        assert (
            len(phase25_states) > 0
        ), "Expected Phase 2.5 to trigger with 10 vehicles @ 2048 B on DSRC"
        phase1_by_ts = {}
        for snap in phase1_states:
            phase1_by_ts.setdefault(snap["ts"], []).append(snap["dsrc"])
        for snap in phase25_states:
            assert any(
                np.isclose(snap["dsrc"], p1_lat, atol=1e-12)
                for p1_lat in phase1_by_ts[snap["ts"]]
            ), f"Phase 2.5 state {snap} did not match any Phase 1 vehicle state"

        # 2. Phase 2.5 did NOT duplicate step t-1 in the last two timesteps of seq
        #    (skip step 1 where edge-padding intentionally repeats row 0 across all slots)
        later_seqs = [
            s for s in phase25_sequences if not np.allclose(s[0, 0, :], s[0, -1, :])
        ]
        assert len(later_seqs) > 0
        for s in later_seqs:
            assert not np.allclose(
                s[0, -1, :], s[0, -2, :]
            ), "Phase 2.5 duplicated timestep t-1 into both seq[-2] and seq[-1]"

        # 3. Option B: row_log has (n_rows - 1) * num_vehicles transmissions (idx 1..n_rows-1).
        #    Step t's logged actual_latency (curr_vehicle_states[v] at t) must match
        #    step t+1's Phase 1 observed state (obs_states[v] at t+1)!
        log_df = pd.read_csv(os.path.join(output_dir, "feedback_multi_no_dtmc_log.csv"))
        assert len(log_df) == (n_rows - 1) * num_vehicles
        for _, r in log_df.iterrows():
            step_idx = int(r["idx"])
            v_id = int(r["vehicle_id"])
            sel = r["selected_rat"]
            if step_idx < n_rows - 1:
                # Phase 1 at next TX step (0-based call index = step_idx) observed curr_state(step_idx)
                next_p1_lat = phase1_states[step_idx * num_vehicles + v_id][sel]
                assert r["actual_latency"] == pytest.approx(
                    round(next_p1_lat, 4), abs=1e-4
                )

        # 4. Retraining targets y(t) do NOT match seq[-1] (which is t-1) -> no target leakage
        assert len(captured_retrains) > 0
        lat_col_by_rat = {"dsrc": 4, "pc5": 2, "5g": 2}
        for rat_str, x_batch, y_lat, y_pdr in captured_retrains:
            lat_col = lat_col_by_rat[rat_str]
            assert not np.allclose(
                x_batch[:, -1, lat_col], y_lat, atol=1e-3
            ), f"Target leakage detected for {rat_str}: seq[-1] matches y_lat!"


# ---------------------------------------------------------------------------
# Regression tests for Catastrophic #3: ablation matrix, 0.0 PDR, opportunistic
# isolation, single DTMC transition, +1 marginal load, sim_dt, queue backlog
# ---------------------------------------------------------------------------


class TestFeedbackLoopCatastrophic3:
    """Regression tests covering all Catastrophic #3 validity & ablation fixes."""

    def test_exact_six_unique_variant_passes_no_duplicates(
        self, super_merged_csv, tmp_path
    ):
        """Full multi-vehicle run must invoke exactly 6 unique ablation variants (including
        both no-prediction + DTMC negative control and no-prediction + fixed size)."""
        import scripts.feedback_loop as fl

        orig_run = fl.run_multi_vehicle_loop
        invocations = []

        def spy_run(*args, **kwargs):
            c = kwargs.get("enable_contention", True)
            d = kwargs.get("enable_dtmc", True)
            p = kwargs.get("enable_pqos", True)
            invocations.append((c, d, p))
            return orig_run(*args, **kwargs)

        mock_api = TestRunMultiVehicleLoop()._make_mock_api()
        output_dir = str(tmp_path / "output")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator",
            side_effect=lambda **kw: TestRunMultiVehicleLoop()._make_mock_qsim(),
        ), patch(
            "scripts.feedback_loop.run_multi_vehicle_loop", side_effect=spy_run
        ), patch(
            "config.OUTPUT_DIR", output_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            spy_run(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=2,
            )

        expected_variants = {
            (True, True, True),  # Full pQoS + contention mitigation + DTMC
            (False, True, True),  # _baseline: pQoS + no contention mitigation + DTMC
            (True, False, True),  # _no_dtmc: pQoS + contention mitigation + fixed
            (
                False,
                False,
                True,
            ),  # _baseline_no_dtmc: pQoS + no contention mitigation + fixed
            (
                False,
                True,
                False,
            ),  # _nopqos_baseline: no prediction + DTMC (negative control)
            (False, False, False),  # _nopqos_baseline_no_dtmc: no prediction + fixed
        }
        assert (
            len(invocations) == 6
        ), f"Expected 6 runs, got {len(invocations)}: {invocations}"
        assert set(invocations) == expected_variants

        # Verify distinct CSV outputs were generated for both no-prediction baselines
        assert os.path.exists(
            os.path.join(output_dir, "feedback_multi_nopqos_baseline_summary.csv")
        )
        assert os.path.exists(
            os.path.join(
                output_dir, "feedback_multi_nopqos_baseline_no_dtmc_summary.csv"
            )
        )

    def test_zero_actual_pdr_not_masked_by_predicted_pdr(self, tmp_path):
        """actual_pdr == 0.0 (total outage) must NOT fall back to predicted_pdr."""
        from scripts.feedback_loop import run_feedback_loop, run_multi_vehicle_loop

        n_rows = 8
        csv_path = tmp_path / "zero_pdr.csv"
        pd.DataFrame(
            {
                "tx_latitude": np.full(n_rows, 43.560),
                "tx_longitude": np.full(n_rows, 1.467),
                "latency_ms_5g": np.full(n_rows, 20.0),
                "sinr": np.full(n_rows, 15.0),
                "rsrp": np.full(n_rows, -90.0),
                "pdr_5g": np.zeros(n_rows),
                "latency_ms_pc5": np.full(n_rows, 10.0),
                "pdr_pc5": np.zeros(n_rows),  # Total outage!
                "rsrp_1": np.full(n_rows, -90.0),
                "rsrp_2": np.full(n_rows, -90.0),
                "latency_ms_dsrc": np.full(n_rows, 8.0),
                "pdr_dsrc": np.zeros(n_rows),
            }
        ).to_csv(csv_path, index=False)

        mock_api = TestRunFeedbackLoop()._make_mock_api()
        # Model optimistically predicts 0.995 PDR despite actual outage of 0.0
        mock_api.select_rat.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=0.95,
            predicted_latency_ms=10.0,
            predicted_pdr=0.995,
            all_predictions={RATType.PC5: (10.0, 0.995)},
            model_type="lstm",
        )

        out1 = str(tmp_path / "out_1v")
        out2 = str(tmp_path / "out_mv")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("config.OUTPUT_DIR", out1), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            s1 = run_feedback_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                enable_dtmc=False,
            )

        assert s1["achieved_pdr"] == 0.0
        assert s1["successful"] == 0

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("config.OUTPUT_DIR", out2), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            s2 = run_multi_vehicle_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=3,
                enable_contention=False,
                enable_dtmc=False,
                run_variants=False,
            )

        assert s2["achieved_pdr"] == 0.0
        assert s2["successful_packets"] == 0

    def test_opportunistic_sticky_state_isolated_per_vehicle(self, tmp_path):
        """Vehicle 0's opportunistic _previous_rat must not leak into Vehicle 1."""
        from selection.api import RATSelectionAPI
        from scripts.feedback_loop import run_multi_vehicle_loop

        n_rows = 4
        csv_path = tmp_path / "opp_iso.csv"
        pd.DataFrame(
            {
                "tx_latitude": np.full(n_rows, 43.560),
                "tx_longitude": np.full(n_rows, 1.467),
                "latency_ms_5g": np.full(n_rows, 30.0),
                "sinr": np.full(n_rows, 20.0),
                "rsrp": np.full(n_rows, -85.0),
                "pdr_5g": np.full(n_rows, 0.99),
                "latency_ms_pc5": np.full(n_rows, 15.0),
                "pdr_pc5": np.full(n_rows, 0.95),
                "rsrp_1": np.full(n_rows, -80.0),
                "rsrp_2": np.full(n_rows, -80.0),
                "latency_ms_dsrc": np.full(n_rows, 10.0),
                "pdr_dsrc": np.full(n_rows, 0.95),
            }
        ).to_csv(csv_path, index=False)

        with patch("selection.api.get_latest_model", return_value=None):
            real_api = RATSelectionAPI(model_type="lstm")

        # On row 0: give Vehicle 0 only PC5 viable (lat=10, pdr=0.95; DSRC pdr=0.0),
        # and Vehicle 1 only DSRC viable (lat=10, pdr=0.95; PC5 pdr=0.0).
        # On rows 1..3: both PC5 and DSRC are viable — sticky policy MUST keep
        # Vehicle 0 on PC5 and Vehicle 1 on DSRC!
        call_counter = {"n": 0}

        def custom_perturb(state, rng):
            idx_call = call_counter["n"]
            call_counter["n"] += 1
            step = idx_call // 2
            vid = idx_call % 2
            d = state.to_dict()
            if step == 0:
                if vid == 0:
                    d["dsrc_pdr"] = 0.0
                    d["pc5_pdr"] = 0.95
                else:
                    d["pc5_pdr"] = 0.0
                    d["dsrc_pdr"] = 0.95
            else:
                d["dsrc_pdr"] = 0.95
                d["pc5_pdr"] = 0.95
            return NetworkState.from_dict(d)

        out_dir = str(tmp_path / "out_opp")
        model_dir = str(tmp_path / "models")

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=real_api
        ), patch(
            "scripts.feedback_loop._perturb_state", side_effect=custom_perturb
        ), patch(
            "config.OUTPUT_DIR", out_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            run_multi_vehicle_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=2,
                enable_contention=False,
                enable_dtmc=True,  # Also confirms no-pQoS + DTMC negative control works!
                enable_pqos=False,
                run_variants=False,
            )

        log_df = pd.read_csv(
            os.path.join(out_dir, "feedback_multi_nopqos_baseline_log.csv")
        )
        v0_rats = log_df[log_df["vehicle_id"] == 0]["selected_rat"].tolist()
        v1_rats = log_df[log_df["vehicle_id"] == 1]["selected_rat"].tolist()
        assert v0_rats == ["pc5"] * (
            n_rows - 1
        ), f"Vehicle 0 lost sticky PC5: {v0_rats}"
        assert v1_rats == ["dsrc"] * (
            n_rows - 1
        ), f"Vehicle 1 lost sticky DSRC: {v1_rats}"

    def test_phase25_single_dtmc_transition_marginal_load_and_unavailable_vacates(
        self, super_merged_csv, tmp_path
    ):
        """Phase 2.5 must:
        1. Call DTMC transition at most ONCE per vehicle per step (no double transition).
        2. Pass +1 marginal vehicle count for alternative RATs in contention_context.
        3. Vacate the contended RAT when re-selection returns UNAVAILABLE.
        """
        from queuesim.queue_simulator import QueueSimulator
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = TestRunMultiVehicleLoop()._make_mock_api()
        seen_contexts = []
        created_qsims = []
        orig_qsim_cls = QueueSimulator

        def make_real_qsim(**kw):
            qs = orig_qsim_cls(**kw)
            created_qsims.append(qs)
            return qs

        reselect_counter = {"n": 0}

        def side_effect_select(
            state,
            queue_ctx=None,
            contention_context=None,
            tx_interval_ms=None,
            update_history=True,
        ):
            if contention_context is not None:
                seen_contexts.append(dict(contention_context))
                reselect_counter["n"] += 1
                # Make the very first Phase 2.5 call return UNAVAILABLE to test vacating
                if reselect_counter["n"] == 1:
                    return RATDecision(
                        selected_rat=RATType.UNAVAILABLE,
                        confidence=0.0,
                        predicted_latency_ms=float("inf"),
                        predicted_pdr=0.0,
                        all_predictions={},
                        model_type="lstm",
                    )
                return RATDecision(
                    selected_rat=RATType.FiveG,
                    confidence=0.9,
                    predicted_latency_ms=15.0,
                    predicted_pdr=0.995,
                    all_predictions={RATType.FiveG: (15.0, 0.995)},
                    model_type="lstm",
                )
            return RATDecision(
                selected_rat=RATType.PC5,
                confidence=0.9,
                predicted_latency_ms=8.0,
                predicted_pdr=0.995,
                all_predictions={RATType.PC5: (8.0, 0.995)},
                model_type="lstm",
            )

        mock_api.select_rat.side_effect = side_effect_select
        out_dir = str(tmp_path / "out_p25")
        model_dir = str(tmp_path / "models")
        num_vehicles = 18

        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop.QueueSimulator", side_effect=make_real_qsim
        ), patch(
            "config.OUTPUT_DIR", out_dir
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            summary = run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=num_vehicles,
                enable_contention=True,
                enable_dtmc=True,
                run_variants=False,
            )

        # 1. Phase 2.5 ran and passed +1 marginal count on alternative RATs (5G & DSRC)
        assert len(seen_contexts) > 0
        first_ctx = seen_contexts[0]
        assert first_ctx[RATType.PC5][0] == num_vehicles
        assert first_ctx[RATType.FiveG][0] == 1  # 0 current + 1 migrating vehicle
        assert first_ctx[RATType.DSRC][0] == 1  # 0 current + 1 migrating vehicle

        # 2. UNAVAILABLE in Phase 2.5 vacated the contended RAT and counted as 1 outage
        assert summary["total_packets"] == 24 * num_vehicles
        assert summary["unavailable_packets"] == 1
        assert summary["rat_NaN"] == 1
        ct_df = pd.read_csv(os.path.join(out_dir, "feedback_multi_contention.csv"))
        # Step 0 had 1 vehicle vacate -> active vehicles across all RATs = num_vehicles - 1
        assert (
            ct_df.loc[0, "n_dsrc"] + ct_df.loc[0, "n_pc5"] + ct_df.loc[0, "n_5g"]
            == num_vehicles - 1
        )

        # 3. Every vehicle's total DTMC transitions across all RATs <= number of TX steps (24)
        for v, qs in enumerate(created_qsims):
            total_transitions = sum(len(d.history) for d in qs.dtmc_sizers.values())
            assert (
                total_transitions <= 24
            ), f"Vehicle {v} had {total_transitions} DTMC transitions in 24 steps (double-transition bug!)"

    def test_sim_dt_default_matches_50ms_override(self, super_merged_csv, tmp_path):
        """Default sim_tx_interval_ms=None should align with 50ms CSV cadence (not 0.1s)."""
        from scripts.feedback_loop import run_feedback_loop

        results = []
        for override in (None, 50):
            mock_api = TestRunFeedbackLoop()._make_mock_api()
            out_dir = str(tmp_path / f"out_{override}")
            model_dir = str(tmp_path / f"models_{override}")
            with patch(
                "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
            ), patch("config.OUTPUT_DIR", out_dir), patch(
                "scripts.feedback_loop.MODEL_DIR", model_dir
            ):
                s = run_feedback_loop(
                    input_csv=super_merged_csv,
                    model_type="lstm",
                    seed=42,
                    retrain_interval=9999,
                    sim_tx_interval_ms=override,
                    enable_dtmc=False,
                )
            results.append(s)

        assert results[0]["throughput_bytes_per_s"] == pytest.approx(
            results[1]["throughput_bytes_per_s"], rel=1e-6
        )

    def test_queue_backlog_and_overflow_active_in_feedback_loop(self, tmp_path):
        """With real QueueSimulator, queue_depth is active (>=1), rises on failures, and drops on overflow."""
        from collections import deque
        from queuesim.queue_simulator import QueueSimulator
        from scripts.feedback_loop import _step_queue_backlog

        qsim = QueueSimulator(base_packet_size=1024, enforce_phy_limits=True)
        pending = {RATType.DSRC: deque(), RATType.PC5: deque(), RATType.FiveG: deque()}

        # Step 1: TX succeeds -> logged depth is 1, then drained back to 0
        delivered, _, _, depth1 = _step_queue_backlog(
            qsim, pending, RATType.PC5, 1024, lambda: (True, 10.0, 0.99)
        )
        assert delivered is True
        assert depth1 == 1
        assert qsim.queue_depth == 0

        # Step 2: TX fails -> retained for 1 retry so queue_depth == 1 entering Step 3
        delivered2, _, _, depth2 = _step_queue_backlog(
            qsim, pending, RATType.PC5, 1024, lambda: (False, 10.0, 0.5)
        )
        assert delivered2 is False
        assert depth2 == 1
        assert qsim.queue_depth == 1
        assert qsim.get_queue_context().urgency_level > 0.0

        # Step 3: TX succeeds -> logged depth is 2 (current + backlogged), drains both to 0
        delivered3, _, _, depth3 = _step_queue_backlog(
            qsim, pending, RATType.PC5, 1024, lambda: (True, 10.0, 0.99)
        )
        assert delivered3 is True
        assert depth3 == 2
        assert qsim.queue_depth == 0

        # Overflow: oversized packet exceeding PC5 PHY queue capacity is dropped without TX
        tx_called = {"flag": False}

        def should_not_run():
            tx_called["flag"] = True
            return (True, 5.0, 1.0)

        delivered_ovf, lat_ovf, pdr_ovf, _ = _step_queue_backlog(
            qsim, pending, RATType.PC5, 100_000, should_not_run
        )
        assert delivered_ovf is False
        assert lat_ovf == 0.0
        assert pdr_ovf == 0.0
        assert tx_called["flag"] is False
        assert qsim.metrics.dropped_packets == 1

    def test_retrain_log_reports_post_epoch_eval_and_rollback_loss(self):
        """_retrain_model must log eval_after on accept, eval_before on rollback, plus train_epoch_loss."""
        from scripts.feedback_loop import _retrain_model

        helper = TestRetrainModel()
        mock_api, _, x, y_lat, y_pdr = helper._make_real_retrain_setup("5g", 20, 6)

        # Case 1: Normal update (loss decreases 0.10 -> 0.06)
        log_ok = []
        eval_ok = [
            {
                "loss": 0.10,
                "latency_ms_loss": 0.04,
                "pdr_loss": 0.04,
                "latency_ms_rmse": 0.2,
                "pdr_rmse": 0.2,
            },
            {
                "loss": 0.06,
                "latency_ms_loss": 0.02,
                "pdr_loss": 0.027,
                "latency_ms_rmse": 0.14,
                "pdr_rmse": 0.16,
            },
        ]
        with patch("scripts.feedback_loop.evaluate_torch", side_effect=eval_ok):
            _retrain_model(mock_api, "5g", x, y_lat, y_pdr, cycle=1, retrain_log=log_ok)
        assert log_ok[0]["rolled_back"] is False
        assert log_ok[0]["loss_after"] == pytest.approx(0.06)
        assert "train_epoch_loss" in log_ok[0]

        # Case 2: Rollback (loss spikes 0.05 -> 0.20) -> loss_after must match restored eval_before
        log_rb = []
        eval_rb = [
            {
                "loss": 0.05,
                "latency_ms_loss": 0.02,
                "pdr_loss": 0.02,
                "latency_ms_rmse": 0.14,
                "pdr_rmse": 0.14,
            },
            {
                "loss": 0.20,
                "latency_ms_loss": 0.08,
                "pdr_loss": 0.08,
                "latency_ms_rmse": 0.28,
                "pdr_rmse": 0.28,
            },
        ]
        with patch("scripts.feedback_loop.evaluate_torch", side_effect=eval_rb):
            _retrain_model(mock_api, "5g", x, y_lat, y_pdr, cycle=2, retrain_log=log_rb)
        assert log_rb[0]["rolled_back"] is True
        assert log_rb[0]["loss_after"] == pytest.approx(0.05)

    def test_multi_vehicle_tx_uses_perturbed_state_v_and_non_negative_time(
        self, super_merged_csv, tmp_path
    ):
        """Multi-vehicle TX must use perturbed state_v PDR (not base_state) and clamp sim_time >= 0."""
        from scripts.feedback_loop import run_multi_vehicle_loop

        mock_api = TestRunMultiVehicleLoop()._make_mock_api()
        seen_pdrs = []

        def spy_tx(
            rat,
            packet_size,
            predicted_pdr,
            base_packet_size,
            correction_exponent,
            n_vehicles_on_rat,
            utilization,
            tx_interval_ms=None,
            sps_allocation=None,
        ):
            seen_pdrs.append(predicted_pdr)
            return True, 10.0, predicted_pdr

        out_dir = str(tmp_path / "out_pert")
        model_dir = str(tmp_path / "models")
        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch(
            "scripts.feedback_loop._simulate_tx_with_contention", side_effect=spy_tx
        ), patch(
            "scripts.feedback_loop.MODEL_DIR", model_dir
        ):
            run_multi_vehicle_loop(
                input_csv=super_merged_csv,
                model_type="lstm",
                seed=42,
                retrain_interval=9999,
                num_vehicles=5,
                enable_contention=False,
                enable_dtmc=False,
                run_variants=False,
                output_dir=out_dir,
            )

        log_df = pd.read_csv(
            os.path.join(out_dir, "feedback_multi_baseline_no_dtmc_log.csv")
        )
        # First 5 TXs (step 0 across 5 vehicles) must see perturbed per-vehicle PDRs (not all identical)
        assert len(set(round(p, 6) for p in seen_pdrs[:5])) > 1
        # Timestamps at sim_time=0.0 must be clamped >= 0.0
        assert (log_df["sim_time"] >= 0.0).all()

    def test_opportunistic_baseline_has_one_step_reactive_lag(self, tmp_path):
        """Under Option B, opportunistic (--no-pqos) observes t-1 and reacts 1 step after a drop at t."""
        from selection.api import RATSelectionAPI
        from scripts.feedback_loop import run_feedback_loop

        # Rows 0, 1: DSRC healthy (low latency -> selected at idx=1 from obs row 0)
        # Row 2: DSRC suddenly drops to 0.0 PDR while 5G is 0.99.
        #   - At idx=2, opportunistic only saw row 1 (DSRC=0.99) -> STILL transmits on DSRC (suffers outage!)
        #   - At idx=3, opportunistic sees row 2 (DSRC=0.0) -> switches to 5G!
        csv_path = tmp_path / "reactive_lag.csv"
        pd.DataFrame(
            {
                "tx_latitude": [43.560] * 4,
                "tx_longitude": [1.467] * 4,
                "latency_ms_5g": [30.0, 30.0, 30.0, 30.0],
                "sinr": [20.0] * 4,
                "rsrp": [-85.0] * 4,
                "pdr_5g": [0.99, 0.99, 0.99, 0.99],
                "latency_ms_pc5": [25.0, 25.0, 25.0, 25.0],
                "pdr_pc5": [0.0, 0.0, 0.0, 0.0],
                "rsrp_1": [-70.0] * 4,
                "rsrp_2": [-72.0] * 4,
                "latency_ms_dsrc": [5.0, 5.0, 5.0, 5.0],
                "pdr_dsrc": [0.99, 0.99, 0.0, 0.0],
            }
        ).to_csv(csv_path, index=False)

        with patch("selection.api.get_latest_model", return_value=None):
            real_api = RATSelectionAPI(model_type="lstm")

        out_dir = str(tmp_path / "out_lag")
        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=real_api
        ), patch("scripts.feedback_loop.MODEL_DIR", str(tmp_path / "models")):
            run_feedback_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                enable_dtmc=False,
                enable_pqos=False,
                output_dir=out_dir,
            )

        log_df = pd.read_csv(os.path.join(out_dir, "feedback_loop_log.csv"))
        # idx=1 (obs row 0): DSRC; idx=2 (obs row 1, before seeing row 2 drop): STILL DSRC (fails!);
        # idx=3 (obs row 2, now sees drop): switches to 5G!
        assert list(log_df["idx"]) == [1, 2, 3]
        assert list(log_df["selected_rat"]) == ["dsrc", "dsrc", "5g"]
        assert bool(log_df.loc[1, "delivered"]) is False
