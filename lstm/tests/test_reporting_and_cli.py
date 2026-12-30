"""
Tests for Phase 5 reporting, visualization, and CLI path fixes:
- selection/rat_selection.py (process_file, make_histogram_latency, make_histogram_pdr,
  make_rmse_table, make_rmse_plot, make_table, grab_gps from CSV)
- scripts/plot_history.py (PyTorch *_pt.json loading, legacy fallback, missing val_loss)
"""

import json
import os
import sys
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selection import rat_selection
from scripts.plot_history import load_training_history, plot_losses


def _make_best_rat_super(path, include_all_models=True):
    """Create a realistic bestRAT_super.csv for reporting & RMSE tests."""
    n = 20
    data = {
        "tx_latitude": np.linspace(43.558, 43.564, n),
        "tx_longitude": np.linspace(1.464, 1.470, n),
        "latency_ms_5g": np.linspace(18.0, 35.0, n),
        "pdr_5g": np.full(n, 0.995),
        "latency_ms_pc5": np.linspace(0.0, 19.0, n),  # includes 0.0 edge case
        "pdr_pc5": np.concatenate(
            [[0.0], np.full(n - 1, 1.0)]
        ),  # includes 0.0% & 100.0%
        "latency_ms_dsrc": np.linspace(5.0, 15.0, n),
        "pdr_dsrc": np.full(n, 0.98),
        "pred_latency_ms_5g_lstm": np.linspace(19.0, 36.0, n),  # exact +1.0 ms error
        "pred_pdr_5g_lstm": np.full(n, 0.995),
        "pred_latency_ms_pc5_lstm": np.linspace(2.0, 21.0, n),  # exact +2.0 ms error
        "pred_pdr_pc5_lstm": np.concatenate([[0.1], np.full(n - 1, 0.99)]),
        "pred_latency_ms_dsrc_lstm": np.linspace(5.0, 15.0, n),  # exact 0.0 ms error
        "pred_pdr_dsrc_lstm": np.full(n, 0.98),
        "Best_RAT_lstm": ["pc5"] * 10 + ["5g"] * 10,
        "Best_RAT_opp": ["dsrc"] * 10 + ["pc5"] * 10,
    }
    if include_all_models:
        for mt in ("gru", "rnn"):
            for rat in ("5g", "pc5", "dsrc"):
                data[f"pred_latency_ms_{rat}_{mt}"] = data[
                    f"pred_latency_ms_{rat}_lstm"
                ]
                data[f"pred_pdr_{rat}_{mt}"] = data[f"pred_pdr_{rat}_lstm"]
            data[f"Best_RAT_{mt}"] = data["Best_RAT_lstm"]

    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return df


class TestRatSelectionProcessFile:
    """Tests for fixed single-file process_file()."""

    def test_process_file_runs_end_to_end_and_writes_output_csv(self, tmp_path):
        """process_file should work on GPS-only CSV without crashing and write to output_csv."""
        in_csv = tmp_path / "route.csv"
        out_csv = tmp_path / "custom_out.csv"
        pd.DataFrame(
            {
                "tx_latitude": [43.559, 43.560, 43.561],
                "tx_longitude": [1.465, 1.466, 1.467],
            }
        ).to_csv(in_csv, index=False)

        fake_preds = {
            "dsrc": (np.array([15.0, 15.0, 15.0]), np.array([0.95, 0.95, 0.95])),
            "pc5": (np.array([8.0, 8.0, 8.0]), np.array([0.995, 0.995, 0.995])),
            "5g": (np.array([25.0, 25.0, 25.0]), np.array([0.995, 0.995, 0.995])),
        }

        with patch.object(
            rat_selection,
            "get_latest_model",
            side_effect=lambda mt, r: f"/fake/{mt}_{r}.pt",
        ), patch.object(
            rat_selection, "load_torch_model", return_value="dummy_model"
        ), patch.object(
            rat_selection, "get_predictions", side_effect=lambda m, r, d: fake_preds[r]
        ):
            res = rat_selection.process_file(
                str(in_csv), "lstm", str(out_csv), device="cpu"
            )

        assert out_csv.is_file()
        saved = pd.read_csv(out_csv)
        assert len(saved) == 3
        assert list(saved["Best_RAT_lstm"]) == ["pc5", "pc5", "pc5"]
        assert len(res) == 3


class TestRatSelectionReporting:
    """Tests for Phase 5 statistical, histogram, and RMSE reporting fixes."""

    def test_histograms_include_lowest_and_binomial_ci(self, tmp_path):
        """pd.cut includes 0.0 values; make_histogram_pdr uses exact binomial Wald CI."""
        csv_path = tmp_path / "bestRAT_super.csv"
        out_dir = tmp_path / "plots"
        _make_best_rat_super(csv_path, include_all_models=False)

        lat_hist = rat_selection.make_histogram_latency(
            str(csv_path), output_dir=str(out_dir), show=False
        )
        assert (out_dir / "latency_histogram.png").is_file()
        # Only available schemes (LSTM, No pQoS) are plotted without KeyError
        assert list(lat_hist.columns) == ["LSTM", "No pQoS"]
        # Percentages sum to 100% (0.0 ms row was NOT dropped)
        assert lat_hist["LSTM"].sum() == pytest.approx(100.0)

        pdr_hist, ci_ranges = rat_selection.make_histogram_pdr(
            str(csv_path), output_dir=str(out_dir), show=False
        )
        assert (out_dir / "pdr_histogram.png").is_file()
        # 0.0% PDR row included in "<95%" bucket -> sum is 100%
        assert pdr_hist["LSTM"].sum() == pytest.approx(100.0)
        assert pdr_hist.loc["<95%", "LSTM"] == pytest.approx(5.0)  # 1 / 20

        # Check exact binomial 95% Wald CI formula: z * sqrt(p*(1-p)/N) * 100
        z = float(st.norm.ppf(0.975))
        p_lt95 = 1.0 / 20.0
        expected_ci = z * np.sqrt(p_lt95 * (1.0 - p_lt95) / 20.0) * 100.0
        assert ci_ranges.loc["<95%", "LSTM"] == pytest.approx(expected_ci, rel=1e-6)
        # Empty category (p == 0) has CI == 0.0
        assert ci_ranges.loc["99-95%", "LSTM"] == pytest.approx(0.0)

    def test_rmse_table_and_plot_from_best_rat_super_csv(self, tmp_path):
        """make_rmse_table & make_rmse_plot compute exact MAE/RMSE directly from bestRAT_super.csv."""
        csv_path = tmp_path / "bestRAT_super.csv"
        out_dir = tmp_path / "stats"
        _make_best_rat_super(csv_path, include_all_models=False)

        table = rat_selection.make_rmse_table(str(csv_path), output_dir=str(out_dir))
        assert (out_dir / "best_rmse_table.csv").is_file()
        # 5G LSTM had exact +1.0 ms error on every row -> MAE 1.000, RMSE 1.000
        assert "MAE: 1.000±0.000 | RMSE: 1.000" in str(table.loc["5G", "LSTM"])
        # PC5 LSTM had exact +2.0 ms error on every row -> MAE 2.000, RMSE 2.000
        assert "MAE: 2.000±0.000 | RMSE: 2.000" in str(table.loc["PC5", "LSTM"])
        # Missing GRU/RNN models render as N/A instead of FileNotFoundError
        assert table.loc["5G", "GRU"] == ("N/A", "N/A")

        rat_selection.make_rmse_plot(str(csv_path), output_dir=str(out_dir), show=False)
        assert (out_dir / "rmse_pred_plot.png").is_file()

    def test_make_rmse_table_legacy_final_log_fallback(self, tmp_path):
        """make_rmse_table still falls back to legacy final_log_{model}_{rat}.csv when given a dir."""
        log_dir = tmp_path / "legacy"
        log_dir.mkdir()
        pd.DataFrame(
            {
                "mae_latency": [1.0, 3.0],
                "rmse_latency": [2.0, 2.0],
                "mae_pdr": [0.01, 0.03],
                "rmse_pdr": [0.02, 0.02],
            }
        ).to_csv(log_dir / "final_log_lstm_5g.csv", index=False)

        table = rat_selection.make_rmse_table(str(log_dir), output_dir=str(log_dir))
        assert "MAE: 2.000" in str(table.loc["5G", "LSTM"])
        assert "RMSE: 2.000" in str(table.loc["5G", "LSTM"])

    def test_make_table_partial_schemes_and_empty_df(self, tmp_path):
        """make_table handles partial scheme columns and empty DataFrames cleanly."""
        csv_path = tmp_path / "bestRAT_super.csv"
        out_dir = tmp_path / "table_out"
        _make_best_rat_super(csv_path, include_all_models=False)

        summary = rat_selection.make_table(str(csv_path), output_dir=str(out_dir))
        assert (out_dir / "best_perf_table.csv").is_file()
        assert list(summary.columns) == ["LSTM", "OPP"]

        empty_csv = tmp_path / "empty.csv"
        pd.DataFrame(columns=["latency_ms_5g", "pdr_5g", "Best_RAT_lstm"]).to_csv(
            empty_csv, index=False
        )
        empty_summary = rat_selection.make_table(
            str(empty_csv), output_dir=str(out_dir)
        )
        assert list(empty_summary.columns) == ["LSTM"]

    def test_grab_gps_on_loaded_csv_dataframe(self, tmp_path):
        """MODE == 'test' path loads CSV into DataFrame before calling grab_gps."""
        csv_path = tmp_path / "gps.csv"
        pd.DataFrame(
            {
                "tx_latitude": [43.56, 43.56, 43.561],
                "tx_longitude": [1.465, 1.465, 1.466],
            }
        ).to_csv(csv_path, index=False)

        gps_df = rat_selection.grab_gps(pd.read_csv(csv_path))
        assert len(gps_df) == 2


class TestPlotHistory:
    """Tests for PyTorch-compatible scripts/plot_history.py."""

    def test_load_training_history_prefers_pt_and_falls_back(self, tmp_path):
        """load_training_history prefers *_pt.json and falls back to legacy .json."""
        legacy_path = tmp_path / "lstm_5g_training_history.json"
        pt_path = tmp_path / "lstm_5g_training_history_pt.json"
        legacy_path.write_text(json.dumps({"loss": [0.5, 0.4]}))

        # Only legacy exists -> loads legacy
        assert load_training_history(str(tmp_path), "lstm", "5g") == {
            "loss": [0.5, 0.4]
        }

        # Both exist -> prefers _pt.json
        pt_path.write_text(json.dumps({"loss": [0.3, 0.2], "val_loss": [0.35, 0.25]}))
        assert load_training_history(str(tmp_path), "lstm", "5g") == {
            "loss": [0.3, 0.2],
            "val_loss": [0.35, 0.25],
        }

        # Missing file -> returns None
        assert load_training_history(str(tmp_path), "gru", "5g") is None

    def test_plot_losses_with_and_without_val_loss(self, tmp_path):
        """plot_losses saves PNG cleanly both with and without val_loss."""
        out1 = tmp_path / "with_val.png"
        plot_losses(
            {"loss": [0.4, 0.3, 0.2], "val_loss": [0.45, 0.35, 0.28]},
            title="LSTM",
            save_path=str(out1),
            show=False,
        )
        assert out1.is_file()

        out2 = tmp_path / "no_val.png"
        plot_losses(
            {"loss": [0.4, 0.3, 0.2]},
            title="GRU",
            save_path=str(out2),
            show=False,
        )
        assert out2.is_file()
