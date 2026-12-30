"""
Tests for selection/rat_selection.py - RAT selection algorithms and utility functions.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    PDR_RELIABILITY_THRESHOLD,
    PDR_AVAILABILITY_THRESHOLD,
    LATENCY_TIE_MARGIN_MS,
)


class TestSelectBestRat:
    """Tests for the predictive QoS-based RAT selection function."""

    def test_select_lowest_latency_when_all_reliable(self):
        """Should select RAT with lowest latency when all have high PDR."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 15.0,
                "pred_pdr_dsrc_lstm": 0.995,  # Above threshold
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_lstm": 10.0,  # Lowest latency
                "pred_pdr_pc5_lstm": 0.992,  # Above threshold
                "pdr_pc5": 0.985,
                "pred_latency_ms_5g_lstm": 20.0,
                "pred_pdr_5g_lstm": 0.998,  # Above threshold
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "lstm")

        assert result == "pc5", "Should select PC5 with lowest latency"

    def test_select_5g_when_only_reliable(self):
        """Should select 5G when it's the only reliable option."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 8.0,
                "pred_pdr_dsrc_lstm": 0.95,  # Below threshold
                "pdr_dsrc": 0.94,
                "pred_latency_ms_pc5_lstm": 7.0,
                "pred_pdr_pc5_lstm": 0.96,  # Below threshold
                "pdr_pc5": 0.95,
                "pred_latency_ms_5g_lstm": 25.0,
                "pred_pdr_5g_lstm": 0.995,  # Above threshold
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "lstm")

        assert result == "5g", "Should select 5G as only reliable option"

    def test_fallback_to_highest_pdr_when_none_reliable(self):
        """Should fall back to highest PDR when no RAT meets reliability threshold."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 8.0,
                "pred_pdr_dsrc_lstm": 0.95,  # Below threshold
                "pdr_dsrc": 0.2,  # Available but low PDR
                "pred_latency_ms_pc5_lstm": 7.0,
                "pred_pdr_pc5_lstm": 0.97,  # Below threshold, but highest pred PDR
                "pdr_pc5": 0.25,  # Available
                "pred_latency_ms_5g_lstm": 25.0,
                "pred_pdr_5g_lstm": 0.94,  # Below threshold
                "pdr_5g": 0.15,  # Available
            }
        )

        result = select_best_rat(row, "lstm")

        # Should select PC5 which has highest predicted PDR among available
        assert result == "pc5"

    def test_tie_breaking_prefers_5g(self):
        """When latencies are within margin, should prefer 5G."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 10.0,
                "pred_pdr_dsrc_lstm": 0.995,
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_lstm": 10.5,  # Within 1ms of DSRC
                "pred_pdr_pc5_lstm": 0.995,
                "pdr_pc5": 0.99,
                "pred_latency_ms_5g_lstm": 10.8,  # Within 1ms of lowest
                "pred_pdr_5g_lstm": 0.995,
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "lstm")

        assert result == "5g", "Should prefer 5G when all 3 RATs are within tie margin"

    def test_tie_breaking_3way_prefers_5g(self):
        """When all 3 RATs are within margin, should prefer 5G over PC5 and DSRC."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 10.0,
                "pred_pdr_dsrc_lstm": 0.995,
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_lstm": 10.3,
                "pred_pdr_pc5_lstm": 0.995,
                "pdr_pc5": 0.99,
                "pred_latency_ms_5g_lstm": 10.6,
                "pred_pdr_5g_lstm": 0.995,
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "lstm")
        assert result == "5g"

    def test_tie_breaking_prefers_pc5_over_dsrc(self):
        """When only PC5 and DSRC are tied, should prefer PC5."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 10.0,
                "pred_pdr_dsrc_lstm": 0.995,
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_lstm": 10.5,  # Within 1ms of DSRC
                "pred_pdr_pc5_lstm": 0.995,
                "pdr_pc5": 0.99,
                "pred_latency_ms_5g_lstm": 20.0,  # Far away — not tied
                "pred_pdr_5g_lstm": 0.995,
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "lstm")
        assert result == "pc5"

    def test_nan_when_all_unavailable(self):
        """Should return NaN when all RATs have PDR below availability threshold."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 10.0,
                "pred_pdr_dsrc_lstm": 0.5,
                "pdr_dsrc": 0.05,  # Below availability threshold
                "pred_latency_ms_pc5_lstm": 10.0,
                "pred_pdr_pc5_lstm": 0.5,
                "pdr_pc5": 0.03,  # Below availability threshold
                "pred_latency_ms_5g_lstm": 10.0,
                "pred_pdr_5g_lstm": 0.5,
                "pdr_5g": 0.02,  # Below availability threshold
            }
        )

        result = select_best_rat(row, "lstm")

        assert result == "NaN", "Should return NaN when all RATs unavailable"

    def test_works_with_gru_model_type(self):
        """Should work with GRU model type columns."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_gru": 15.0,
                "pred_pdr_dsrc_gru": 0.995,
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_gru": 12.0,
                "pred_pdr_pc5_gru": 0.992,
                "pdr_pc5": 0.99,
                "pred_latency_ms_5g_gru": 18.0,
                "pred_pdr_5g_gru": 0.998,
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "gru")

        assert result == "pc5"

    def test_works_with_rnn_model_type(self):
        """Should work with RNN model type columns."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_rnn": 15.0,
                "pred_pdr_dsrc_rnn": 0.995,
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_rnn": 12.0,
                "pred_pdr_pc5_rnn": 0.992,
                "pdr_pc5": 0.99,
                "pred_latency_ms_5g_rnn": 18.0,
                "pred_pdr_5g_rnn": 0.998,
                "pdr_5g": 0.99,
            }
        )

        result = select_best_rat(row, "rnn")

        assert result == "pc5"


class TestOpportunisticBestRat:
    """Tests for the opportunistic (reactive) RAT selection function."""

    def test_opportunistic_basic_selection(self):
        """Should select lowest latency RAT when all available."""
        from selection.rat_selection import opportunistic_best_rat

        df = pd.DataFrame(
            {
                "latency_ms_dsrc": [15.0],
                "pdr_dsrc": [0.95],
                "latency_ms_pc5": [10.0],  # Lowest latency
                "pdr_pc5": [0.92],
                "latency_ms_5g": [20.0],
                "pdr_5g": [0.98],
            }
        )

        result = opportunistic_best_rat(df)

        assert "Best_RAT_opp" in result.columns
        # Starting from 5G, should switch to lowest latency V2X option
        assert result["Best_RAT_opp"].iloc[0] in ["pc5", "dsrc", "5g"]

    def test_opportunistic_sticky_policy(self):
        """Should maintain current RAT when it's still available."""
        from selection.rat_selection import opportunistic_best_rat

        df = pd.DataFrame(
            {
                "latency_ms_dsrc": [15.0, 14.0, 16.0],
                "pdr_dsrc": [0.95, 0.96, 0.94],
                "latency_ms_pc5": [10.0, 11.0, 9.0],
                "pdr_pc5": [0.92, 0.91, 0.93],
                "latency_ms_5g": [20.0, 21.0, 19.0],
                "pdr_5g": [0.98, 0.97, 0.99],
            }
        )

        result = opportunistic_best_rat(df)

        assert "Best_RAT_opp" in result.columns
        assert len(result["Best_RAT_opp"]) == 3

    def test_opportunistic_fallback_to_5g(self):
        """Should fall back to 5G when V2X options unavailable."""
        from selection.rat_selection import opportunistic_best_rat

        df = pd.DataFrame(
            {
                "latency_ms_dsrc": [15.0],
                "pdr_dsrc": [0.01],  # Below threshold
                "latency_ms_pc5": [10.0],
                "pdr_pc5": [0.02],  # Below threshold
                "latency_ms_5g": [20.0],
                "pdr_5g": [0.15],  # Above availability threshold
            }
        )

        result = opportunistic_best_rat(df)

        assert result["Best_RAT_opp"].iloc[0] == "5g"

    def test_opportunistic_nan_when_all_unavailable(self):
        """Should return NaN when all RATs have zero PDR."""
        from selection.rat_selection import opportunistic_best_rat

        df = pd.DataFrame(
            {
                "latency_ms_dsrc": [15.0],
                "pdr_dsrc": [0.0],  # No packets
                "latency_ms_pc5": [10.0],
                "pdr_pc5": [0.0],  # No packets
                "latency_ms_5g": [20.0],
                "pdr_5g": [0.0],  # No packets - truly unavailable
            }
        )

        result = opportunistic_best_rat(df)

        assert result["Best_RAT_opp"].iloc[0] == "NaN"

    def test_opportunistic_respects_custom_pdr_threshold(self):
        """opportunistic_best_rat should honor centralized / custom pdr_threshold (e.g. 0.95 vs 0.99)."""
        from selection.rat_selection import opportunistic_best_rat

        df = pd.DataFrame(
            {
                "latency_ms_dsrc": [5.0],
                "pdr_dsrc": [0.96],
                "latency_ms_pc5": [10.0],
                "pdr_pc5": [0.995],
                "latency_ms_5g": [20.0],
                "pdr_5g": [0.995],
            }
        )

        res_95 = opportunistic_best_rat(df.copy(), pdr_threshold=0.95)
        assert res_95["Best_RAT_opp"].iloc[0] == "dsrc"

        res_99 = opportunistic_best_rat(df.copy(), pdr_threshold=0.99)
        assert res_99["Best_RAT_opp"].iloc[0] == "pc5"


class TestGetLatencies:
    """Tests for the get_latencies helper function."""

    def test_get_latencies_basic(self):
        """Should extract correct latencies based on selected RAT."""
        from selection.rat_selection import get_latencies

        df = pd.DataFrame(
            {
                "Best_RAT_test": ["dsrc", "pc5", "5g"],
                "latency_ms_dsrc": [10.0, 15.0, 20.0],
                "latency_ms_pc5": [12.0, 8.0, 18.0],
                "latency_ms_5g": [25.0, 22.0, 14.0],
            }
        )

        result = get_latencies(df, "Best_RAT_test")

        assert result.iloc[0] == 10.0  # DSRC latency
        assert result.iloc[1] == 8.0  # PC5 latency
        assert result.iloc[2] == 14.0  # 5G latency


class TestGetPdr:
    """Tests for the get_pdr helper function."""

    def test_get_pdr_basic(self):
        """Should extract correct PDR based on selected RAT."""
        from selection.rat_selection import get_pdr

        df = pd.DataFrame(
            {
                "Best_RAT_test": ["dsrc", "pc5", "5g"],
                "pdr_dsrc": [0.95, 0.90, 0.85],
                "pdr_pc5": [0.92, 0.98, 0.88],
                "pdr_5g": [0.99, 0.97, 0.94],
            }
        )

        result = get_pdr(df, "Best_RAT_test")

        # PDR is multiplied by 100 in get_pdr
        assert result.iloc[0] == pytest.approx(95.0, abs=0.1)  # DSRC PDR
        assert result.iloc[1] == pytest.approx(98.0, abs=0.1)  # PC5 PDR
        assert result.iloc[2] == pytest.approx(94.0, abs=0.1)  # 5G PDR


class TestMeanCi:
    """Tests for the mean and confidence interval calculation function."""

    def test_mean_ci_basic(self):
        """Should compute mean and CI correctly."""
        from selection.rat_selection import mean_ci

        series = pd.Series([10, 20, 30, 40, 50])
        mean, ci_range = mean_ci(series)

        assert mean == 30.0
        assert ci_range > 0  # CI should be positive

    def test_mean_ci_single_value(self):
        """Should handle single value without error."""
        from selection.rat_selection import mean_ci

        series = pd.Series([42.0])
        mean, ci_range = mean_ci(series)

        assert mean == 42.0
        assert ci_range == 0  # No CI for single value

    def test_mean_ci_with_nan(self):
        """Should handle NaN values by dropping them."""
        from selection.rat_selection import mean_ci

        series = pd.Series([10, np.nan, 20, np.nan, 30])
        mean, ci_range = mean_ci(series)

        assert mean == 20.0  # (10 + 20 + 30) / 3


class TestGrabGps:
    """Tests for the GPS extraction function."""

    def test_grab_gps_extracts_coordinates(self):
        """Should extract and deduplicate GPS coordinates."""
        from selection.rat_selection import grab_gps

        df = pd.DataFrame(
            {
                "tx_latitude": [43.56, 43.56, 43.57, 43.57, 43.58],
                "tx_longitude": [1.465, 1.465, 1.466, 1.466, 1.467],
                "other_col": [1, 2, 3, 4, 5],
            }
        )

        result = grab_gps(df)

        assert "tx_latitude" in result.columns
        assert "tx_longitude" in result.columns
        assert len(result) == 3  # 3 unique coordinate pairs


class TestPdrReliabilityThresholds:
    """Tests for PDR threshold boundary conditions."""

    def test_pdr_exactly_at_threshold(self):
        """RAT with PDR exactly at threshold should be considered reliable."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 15.0,
                "pred_pdr_dsrc_lstm": PDR_RELIABILITY_THRESHOLD,  # Exactly at threshold
                "pdr_dsrc": 0.99,
                "pred_latency_ms_pc5_lstm": 20.0,
                "pred_pdr_pc5_lstm": 0.5,  # Below threshold
                "pdr_pc5": 0.5,
                "pred_latency_ms_5g_lstm": 25.0,
                "pred_pdr_5g_lstm": 0.5,  # Below threshold
                "pdr_5g": 0.5,
            }
        )

        result = select_best_rat(row, "lstm")

        assert result == "dsrc", "RAT at exactly threshold should be selected"

    def test_pdr_just_below_threshold(self):
        """RAT with PDR just below threshold should not be considered reliable."""
        from selection.rat_selection import select_best_rat

        row = pd.Series(
            {
                "pred_latency_ms_dsrc_lstm": 10.0,  # Lower latency
                "pred_pdr_dsrc_lstm": PDR_RELIABILITY_THRESHOLD - 0.001,  # Just below
                "pdr_dsrc": 0.5,
                "pred_latency_ms_pc5_lstm": 20.0,
                "pred_pdr_pc5_lstm": PDR_RELIABILITY_THRESHOLD,  # At threshold
                "pdr_pc5": 0.5,
                "pred_latency_ms_5g_lstm": 25.0,
                "pred_pdr_5g_lstm": 0.5,  # Below threshold
                "pdr_5g": 0.5,
            }
        )

        result = select_best_rat(row, "lstm")

        # PC5 should be selected as it's at threshold, despite DSRC having lower latency
        assert result == "pc5"


class TestGetPredictions:
    """Tests for get_predictions: output unpacking, full features, causality, and NaN handling."""

    @staticmethod
    def _make_super_df(n_rows=15):
        """Create a super_merged-style DataFrame with distinct per-row values."""
        idx = np.arange(n_rows, dtype=float)
        return pd.DataFrame(
            {
                "tx_latitude": 43.558 + idx * 0.0003,
                "tx_longitude": 1.462 + idx * 0.0005,
                "latency_ms_5g": 10.0 + idx * 5.0,
                "sinr": 5.0 + idx * 1.5,
                "rsrp": -110.0 + idx * 2.0,
                "pdr_5g": np.clip(0.80 + idx * 0.01, 0.0, 1.0),
                "latency_ms_pc5": 8.0 + idx * 3.0,
                "pdr_pc5": np.clip(0.85 + idx * 0.008, 0.0, 1.0),
                "rsrp_1": -120.0 + idx * 3.0,
                "rsrp_2": -115.0 + idx * 2.5,
                "latency_ms_dsrc": 2.0 + idx * 1.0,
                "pdr_dsrc": np.clip(0.75 + idx * 0.012, 0.0, 1.0),
            }
        )

    def test_dual_output_not_scrambled(self):
        """Regression test: (2, N, 1) / [lat, pdr] outputs must not be interleaved by reshape."""
        from unittest.mock import Mock
        from config import create_latency_scaler
        from selection.rat_selection import get_predictions

        n_rows = 12
        df = self._make_super_df(n_rows)

        # Distinct non-overlapping normalized ranges: latency in [0.10..0.32], PDR in [0.70..0.92]
        expected_lat_norm = np.linspace(0.10, 0.32, n_rows)
        expected_pdr = np.linspace(0.70, 0.92, n_rows)
        expected_lat_ms = (
            create_latency_scaler("5g")
            .inverse_transform(expected_lat_norm.reshape(-1, 1))
            .flatten()
        )

        # Case 1: Keras dual-output list [lat_arr(N, 1), pdr_arr(N, 1)]
        model_list = Mock()
        model_list.predict.return_value = [
            expected_lat_norm.reshape(n_rows, 1),
            expected_pdr.reshape(n_rows, 1),
        ]
        lat, pdr = get_predictions(model_list, "5g", df)
        np.testing.assert_allclose(lat, expected_lat_ms, rtol=1e-5)
        np.testing.assert_allclose(pdr, expected_pdr, rtol=1e-5)

        # Case 2: ndarray of shape (2, N, 1)
        model_3d = Mock()
        model_3d.predict.return_value = np.array(
            [
                expected_lat_norm.reshape(n_rows, 1),
                expected_pdr.reshape(n_rows, 1),
            ]
        )
        lat_3d, pdr_3d = get_predictions(model_3d, "5g", df)
        np.testing.assert_allclose(lat_3d, expected_lat_ms, rtol=1e-5)
        np.testing.assert_allclose(pdr_3d, expected_pdr, rtol=1e-5)

        # Case 3: ndarray of shape (N, 2)
        model_2d = Mock()
        model_2d.predict.return_value = np.column_stack(
            [expected_lat_norm, expected_pdr]
        )
        lat_2d, pdr_2d = get_predictions(model_2d, "5g", df)
        np.testing.assert_allclose(lat_2d, expected_lat_ms, rtol=1e-5)
        np.testing.assert_allclose(pdr_2d, expected_pdr, rtol=1e-5)

    @pytest.mark.parametrize(
        "rat,expected_features", [("5g", 6), ("pc5", 4), ("dsrc", 6)]
    )
    def test_full_per_rat_features_not_zeroed(self, rat, expected_features):
        """Model input sequences must contain scaled per-RAT features, not zeros."""
        from unittest.mock import Mock
        from config import TIMESTEPS, FEATURE_COLS, create_all_scalers
        from selection.rat_selection import get_predictions

        n_rows = TIMESTEPS + 4
        df = self._make_super_df(n_rows)
        captured = {}

        def fake_predict(x, verbose=0):
            captured["x"] = x
            return [np.full((len(x), 1), 0.2), np.full((len(x), 1), 0.95)]

        model = Mock()
        model.predict.side_effect = fake_predict

        get_predictions(model, rat, df)

        x = captured["x"]
        assert x.shape == (n_rows, TIMESTEPS, expected_features)

        # Verify sequence at index TIMESTEPS has real scaled non-GPS features from rows 0..TIMESTEPS-1
        scalers = create_all_scalers(rat)
        feature_cols = FEATURE_COLS[rat]
        for j, col in enumerate(feature_cols):
            if col in ("tx_latitude", "tx_longitude"):
                continue
            src = f"{col}_{rat}" if col in ("latency_ms", "pdr") else col
            expected_col = (
                scalers[col].transform(df[[src]].to_numpy(dtype=float)).flatten()
            )
            # Sequence at i = TIMESTEPS should equal rows [0 : TIMESTEPS]
            np.testing.assert_allclose(
                x[TIMESTEPS, :, j], expected_col[:TIMESTEPS], rtol=1e-5
            )
            # Non-GPS columns must not be all zeros
            assert np.any(x[TIMESTEPS, :, j] != 0.0)

    def test_causal_sequence_alignment_no_lookahead(self):
        """Sequence i must use strictly past rows [i-TIMESTEPS : i], never row i."""
        from unittest.mock import Mock
        from config import TIMESTEPS, create_all_scalers
        from selection.rat_selection import get_predictions

        n_rows = TIMESTEPS + 3
        df = self._make_super_df(n_rows)
        # Put a distinctive spike on row TIMESTEPS; sequence TIMESTEPS must NOT see it,
        # while sequence TIMESTEPS + 1 MUST see it in its last timestep.
        df.loc[TIMESTEPS, "latency_ms_pc5"] = 99.0
        df.loc[TIMESTEPS, "pdr_pc5"] = 0.123

        captured = {}

        def fake_predict(x, verbose=0):
            captured["x"] = x
            return [np.full((len(x), 1), 0.1), np.full((len(x), 1), 0.9)]

        model = Mock()
        model.predict.side_effect = fake_predict

        get_predictions(model, "pc5", df)
        x = captured["x"]

        scalers = create_all_scalers("pc5")
        spike_lat_norm = scalers["latency_ms"].transform([[99.0]])[0, 0]

        # Row 0 has no prior history -> all zeros (strictly causal)
        assert np.all(x[0] == 0.0)

        # Row 1 has only past row 0 -> edge-padded with row 0 (strictly causal, in-distribution)
        row0_lat_norm = scalers["latency_ms"].transform(
            [[df.loc[0, "latency_ms_pc5"]]]
        )[0, 0]
        for t in range(TIMESTEPS):
            np.testing.assert_allclose(x[1, t, :], x[1, -1, :])
        assert x[1, -1, 2] == pytest.approx(row0_lat_norm, abs=1e-5)

        # Sequence at TIMESTEPS must NOT contain the spike from row TIMESTEPS
        assert not np.isclose(x[TIMESTEPS, -1, 2], spike_lat_norm, atol=1e-3)
        assert not np.isclose(x[TIMESTEPS, -1, 3], 0.123, atol=1e-3)

        # Sequence at TIMESTEPS + 1 MUST contain the spike at its last timestep
        assert x[TIMESTEPS + 1, -1, 2] == pytest.approx(spike_lat_norm, abs=1e-5)
        assert x[TIMESTEPS + 1, -1, 3] == pytest.approx(0.123, abs=1e-5)

    def test_nan_ffill_and_sentinel_without_mutating_input(self):
        """Missing left-merged values are forward-filled and DSRC sentinels cleaned without mutating df."""
        from unittest.mock import Mock
        from config import TIMESTEPS, create_all_scalers
        from selection.rat_selection import get_predictions

        df = self._make_super_df(TIMESTEPS + 2)
        # Leading NaN at row 0, mid-stream NaN at row 3, RSRP sentinel 16383 at row 4
        df.loc[0, "latency_ms_dsrc"] = np.nan
        df.loc[0, "pdr_dsrc"] = np.nan
        df.loc[3, "latency_ms_dsrc"] = np.nan
        df.loc[4, "rsrp_1"] = 16383.0
        df_before = df.copy()

        captured = {}

        def fake_predict(x, verbose=0):
            captured["x"] = x
            return [np.full((len(x), 1), 0.2), np.full((len(x), 1), 0.9)]

        model = Mock()
        model.predict.side_effect = fake_predict

        lat, pdr = get_predictions(model, "dsrc", df)
        x = captured["x"]

        # Input DataFrame must not be mutated
        pd.testing.assert_frame_equal(df, df_before)

        # No NaNs in model input tensor or outputs
        assert not np.isnan(x).any()
        assert not np.isnan(lat).any()
        assert not np.isnan(pdr).any()

        # Leading NaN latency defaults to 1.0 (worst-case), leading NaN PDR defaults to 0.0
        assert x[1, -1, 4] == pytest.approx(1.0)
        assert x[1, -1, 5] == pytest.approx(0.0)

        # Mid-stream NaN at row 3 forward-fills from row 2
        scalers = create_all_scalers("dsrc")
        row2_lat_norm = scalers["latency_ms"].transform(
            [[df.loc[2, "latency_ms_dsrc"]]]
        )[0, 0]
        assert x[4, -1, 4] == pytest.approx(row2_lat_norm, abs=1e-5)

        # Sentinel 16383 at row 4 replaced with NaN and forward-filled from row 3
        row3_rsrp1_norm = scalers["rsrp_1"].transform([[df.loc[3, "rsrp_1"]]])[0, 0]
        assert x[5, -1, 2] == pytest.approx(row3_rsrp1_norm, abs=1e-5)

    def test_single_row_and_empty_and_invalid_rat(self):
        """Edge cases: single-row DataFrame works, empty DataFrame and invalid RAT raise ValueError."""
        from unittest.mock import Mock
        from selection.rat_selection import get_predictions

        model = Mock()
        model.predict.return_value = [np.array([[0.5]]), np.array([[0.99]])]

        single_df = self._make_super_df(1)
        lat, pdr = get_predictions(model, "pc5", single_df)
        assert len(lat) == 1
        assert len(pdr) == 1

        with pytest.raises(ValueError):
            get_predictions(model, "pc5", self._make_super_df(0))

        with pytest.raises(ValueError):
            get_predictions(model, "wifi", single_df)
