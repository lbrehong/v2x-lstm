"""
Tests for Phase 1 pipeline wiring: run_pipeline.py, run_batch.py,
explicit output_dir threading, relative path preservation, and CLI aliases.
"""

import os
import sys
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import run_pipeline
import run_batch


class TestRunPipelineCLIAndPaths:
    """CLI validation, flag aliases, relative path handling, and CWD safety."""

    def test_parse_args_rejects_invalid_rat(self):
        with pytest.raises(SystemExit):
            run_pipeline.parse_args(["--data", "/tmp/x", "--rats", "wifi"])

    @pytest.mark.parametrize(
        "tx_flag,corr_flag",
        [
            ("--tx-interval", "--correction_exp"),
            ("--tx_interval", "--correction-exp"),
            ("--tx_interval", "--correction_exponent"),
        ],
    )
    def test_parse_args_aliases(self, tx_flag, corr_flag):
        args = run_pipeline.parse_args(
            ["--data", "/tmp/x", tx_flag, "25", corr_flag, "0.8"]
        )
        assert args.tx_interval == 25
        assert args.correction_exp == pytest.approx(0.8)

    def test_create_run_dir_handles_same_second_collisions(self, tmp_path):
        args = run_pipeline.parse_args(["--data", str(tmp_path), "--model", "lstm"])
        d1 = run_pipeline._create_run_dir(
            args, base_output_dir=str(tmp_path), stamp="20261230_093000"
        )
        d2 = run_pipeline._create_run_dir(
            args, base_output_dir=str(tmp_path), stamp="20261230_093000"
        )
        assert d1 != d2
        assert os.path.isdir(d1)
        assert os.path.isdir(d2)
        assert d1.endswith("run_20261230_093000_lstm_1v")
        assert d2.endswith("run_20261230_093000_lstm_1v_1")

    def test_main_preserves_config_output_dir_and_restores_cwd(
        self, tmp_path, monkeypatch
    ):
        orig_output_dir = config.OUTPUT_DIR
        rel_data = tmp_path / "rel_data"
        rel_data.mkdir()
        (rel_data / "super_merged.csv").write_text("tx_latitude,tx_longitude\n")
        rel_out = tmp_path / "rel_out"

        monkeypatch.chdir(tmp_path)
        captured = {}

        def fake_train(args, output_dir=None):
            captured["train_data"] = args.data
            captured["train_out"] = output_dir

        def fake_feedback(args, merged_csv, output_dir=None):
            captured["fb_merged"] = merged_csv
            captured["fb_out"] = output_dir

        with patch.object(run_pipeline, "stage_trim"), patch.object(
            run_pipeline, "stage_match"
        ), patch.object(
            run_pipeline, "stage_train", side_effect=fake_train
        ), patch.object(
            run_pipeline, "stage_selection"
        ), patch.object(
            run_pipeline, "stage_feedback", side_effect=fake_feedback
        ):
            run_pipeline.main(
                ["--data", "rel_data", "--output_dir", "rel_out", "--model", "gru"]
            )

        assert os.getcwd() == str(tmp_path)
        assert config.OUTPUT_DIR == orig_output_dir
        assert captured["train_data"] == str(rel_data.resolve())
        assert captured["fb_merged"] == str((rel_data / "super_merged.csv").resolve())
        assert captured["train_out"] == str(rel_out.resolve())
        assert captured["fb_out"] == str(rel_out.resolve())


class TestExplicitOutputDirPlumbing:
    """Explicit output_dir overrides write cleanly without mutating config.OUTPUT_DIR."""

    def test_torch_metrics_logger_explicit_output_dir(self, tmp_path):
        from learning.main_torch import TorchMetricsLogger

        orig_output_dir = config.OUTPUT_DIR
        custom_dir = tmp_path / "custom_logs"
        custom_dir.mkdir()

        logger = TorchMetricsLogger("lstm", "5g", output_dir=str(custom_dir))
        logger.on_train_begin()
        logger.on_epoch_begin(0)
        logger.on_epoch_end(
            0,
            {
                "loss": 0.0,
                "latency_ms_loss": 0.0,
                "pdr_loss": 0.0,
                "latency_ms_rmse": 0.0,
                "pdr_rmse": 0.0,
                "val_loss": 0.0,
                "val_latency_ms_loss": 0.0,
                "val_pdr_loss": 0.0,
                "val_latency_ms_rmse": 0.0,
                "val_pdr_rmse": 0.0,
            },
        )

        csv_path = custom_dir / "lstm_5g_training_log_pt.csv"
        assert csv_path.is_file()
        df = pd.read_csv(csv_path)
        assert len(df) == 1
        # Zero loss must log 0.0 RMSE (not NaN/empty)
        assert df.loc[0, "Total Train RMSE"] == pytest.approx(0.0)
        assert df.loc[0, "Total Val RMSE"] == pytest.approx(0.0)
        assert config.OUTPUT_DIR == orig_output_dir

    def test_run_feedback_loop_explicit_output_dir(self, tmp_path):
        from api_types import RATDecision, RATType
        from scripts.feedback_loop import run_feedback_loop

        orig_output_dir = config.OUTPUT_DIR
        csv_path = tmp_path / "super_merged.csv"
        pd.DataFrame(
            {
                "tx_latitude": np.linspace(43.559, 43.561, 5),
                "tx_longitude": np.linspace(1.464, 1.466, 5),
                "latency_ms_5g": [25.0] * 5,
                "pdr_5g": [0.99] * 5,
                "sinr": [20.0] * 5,
                "rsrp": [-85.0] * 5,
                "latency_ms_pc5": [15.0] * 5,
                "pdr_pc5": [0.99] * 5,
                "latency_ms_dsrc": [10.0] * 5,
                "pdr_dsrc": [0.99] * 5,
                "rsrp_1": [-70.0] * 5,
                "rsrp_2": [-72.0] * 5,
            }
        ).to_csv(csv_path, index=False)

        mock_api = Mock()
        mock_api.models = {}
        mock_api._history = {"dsrc": [], "pc5": [], "5g": []}
        mock_api.select_rat.return_value = RATDecision(
            selected_rat=RATType.DSRC,
            confidence=0.95,
            predicted_latency_ms=10.0,
            predicted_pdr=0.99,
            all_predictions={RATType.DSRC: (10.0, 0.99)},
            model_type="lstm",
        )

        custom_out = tmp_path / "fb_out"
        with patch(
            "scripts.feedback_loop.RATSelectionAPI", return_value=mock_api
        ), patch("scripts.feedback_loop.MODEL_DIR", str(tmp_path / "models")):
            run_feedback_loop(
                input_csv=str(csv_path),
                model_type="lstm",
                seed=42,
                enable_dtmc=False,
                output_dir=str(custom_out),
            )

        assert (custom_out / "feedback_loop_log.csv").is_file()
        assert (custom_out / "feedback_loop_summary.csv").is_file()
        assert config.OUTPUT_DIR == orig_output_dir


class TestRunBatchOrchestration:
    """run_batch.py CLI aliases and Phase 1.5 single-pass selection & auto-matching."""

    @pytest.mark.parametrize(
        "tx_flag,corr_flag",
        [
            ("--tx_interval", "--correction_exp"),
            ("--tx-interval", "--correction-exp"),
            ("--tx-interval", "--correction_exponent"),
        ],
    )
    def test_run_batch_parse_args_aliases(self, tx_flag, corr_flag):
        args = run_batch.parse_args(
            ["--train_data", "/tmp/t", tx_flag, "20", corr_flag, "0.9"]
        )
        assert args.tx_interval == 20
        assert args.correction_exp == pytest.approx(0.9)

    def test_phase15_runs_single_selection_pass_and_auto_matches(
        self, tmp_path, monkeypatch
    ):
        train_dir = tmp_path / "train"
        infer_dir = tmp_path / "infer"
        train_dir.mkdir()
        infer_dir.mkdir()
        monkeypatch.chdir(tmp_path)

        pipeline_calls = []

        def fake_run_pipeline(argv, label, step=0, total=0, batch_start=0.0):
            pipeline_calls.append((label, argv))
            return True

        mock_match = Mock()
        mock_select = Mock()

        with patch.object(
            run_batch, "run_pipeline", side_effect=fake_run_pipeline
        ), patch("scripts.prepare_data.match_data", mock_match), patch(
            "selection.rat_selection.run_selection_directory", mock_select
        ):
            run_batch.main(
                [
                    "--train_data",
                    "train",
                    "--infer_data",
                    "infer",
                    "--models",
                    "lstm",
                    "gru",
                    "--vehicles",
                    "1",
                    "--device",
                    "cpu",
                ]
            )

        # Auto-matching runs once on infer_data since matched_*.csv are absent
        mock_match.assert_called_once_with(str(infer_dir.resolve()))
        # Selection runs ONCE with both requested models (no per-model overwrite)
        mock_select.assert_called_once_with(
            str(infer_dir.resolve()), ["lstm", "gru"], device="cpu"
        )
        # 2 train runs + 2 feedback runs (Phase 1.5 ran directly, not 2x via run_pipeline)
        labels = [lbl for lbl, _ in pipeline_calls]
        assert labels == [
            "TRAIN LSTM",
            "TRAIN GRU",
            "FEEDBACK LSTM 1v",
            "FEEDBACK GRU 1v",
        ]
        assert os.getcwd() == str(tmp_path)
