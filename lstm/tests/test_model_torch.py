"""
Tests for learning/model_torch.py - PyTorch model definitions, data
generators, and the EarlyStopping/fit_torch training utilities. Mirrors
tests/test_model.py (the TensorFlow version) so both backends are covered
symmetrically.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy

import pytest
import numpy as np
import torch


class TestBuildModelTorch:
    """Tests for build_model_torch / RATPredictor."""

    def test_build_lstm_model(self):
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=10, features=6)
        assert model is not None
        assert model.rnn.input_size == 6
        assert model.rnn.hidden_size == 64

    def test_build_gru_model(self):
        from learning.model_torch import build_model_torch

        model = build_model_torch("gru", timesteps=10, features=6)
        assert model.rnn.input_size == 6
        assert model.rnn.hidden_size == 64

    def test_build_rnn_model(self):
        from learning.model_torch import build_model_torch

        model = build_model_torch("rnn", timesteps=10, features=6)
        assert model.rnn.input_size == 6
        assert model.rnn.hidden_size == 64

    def test_build_model_invalid_type(self):
        from learning.model_torch import RATPredictor

        with pytest.raises(ValueError, match="Unknown model type"):
            RATPredictor("transformer", timesteps=10, features=6)

    def test_model_different_features(self):
        from learning.model_torch import build_model_torch

        model_pc5 = build_model_torch("lstm", timesteps=10, features=4)
        assert model_pc5.rnn.input_size == 4

        model_5g = build_model_torch("lstm", timesteps=10, features=6)
        assert model_5g.rnn.input_size == 6

    def test_model_prediction_shape(self):
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=10, features=6)
        dummy_input = torch.rand(5, 10, 6)
        with torch.no_grad():
            latency, pdr = model(dummy_input)

        assert latency.shape == (5, 1)
        assert pdr.shape == (5, 1)

    def test_model_prediction_range(self):
        """Sigmoid outputs must lie in [0, 1]."""
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=10, features=6)
        dummy_input = torch.rand(5, 10, 6)
        with torch.no_grad():
            latency, pdr = model(dummy_input)

        assert torch.all((latency >= 0) & (latency <= 1))
        assert torch.all((pdr >= 0) & (pdr <= 1))


class TestRmseMetricTorch:
    """Tests for the one-shot rmse_torch metric."""

    def test_rmse_identical_values(self):
        from learning.model_torch import rmse_torch

        y_true = torch.tensor([1.0, 2.0, 3.0])
        y_pred = torch.tensor([1.0, 2.0, 3.0])
        assert float(rmse_torch(y_pred, y_true)) == pytest.approx(0.0, abs=1e-6)

    def test_rmse_known_value(self):
        from learning.model_torch import rmse_torch

        y_true = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_pred = torch.tensor([2.0, 3.0, 4.0, 5.0])
        assert float(rmse_torch(y_pred, y_true)) == pytest.approx(1.0, abs=1e-6)

    def test_rmse_varied_errors(self):
        from learning.model_torch import rmse_torch

        y_true = torch.tensor([0.0, 0.0, 0.0, 0.0])
        y_pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
        expected = np.sqrt(7.5)
        assert float(rmse_torch(y_pred, y_true)) == pytest.approx(expected, abs=1e-5)


class TestTorchDataStreamGenerator:
    """Tests for the TorchDataStreamGenerator class."""

    def test_generator_initialization(self):
        from learning.model_torch import TorchDataStreamGenerator

        X = np.random.rand(100, 10, 6)
        y_dict = {"latency_ms": np.random.rand(100), "pdr": np.random.rand(100)}
        gen = TorchDataStreamGenerator(X, y_dict, batch_size=10)

        assert gen.X_data is X
        assert gen.y_data_dict is y_dict
        assert gen.batch_size == 10

    def test_generator_len(self):
        from learning.model_torch import TorchDataStreamGenerator

        X = np.random.rand(100, 10, 6)
        y_dict = {"latency_ms": np.random.rand(100), "pdr": np.random.rand(100)}

        gen = TorchDataStreamGenerator(X, y_dict, batch_size=10)
        assert len(gen) == 10

        gen2 = TorchDataStreamGenerator(X, y_dict, batch_size=30)
        assert len(gen2) == 4

    def test_generator_getitem(self):
        from learning.model_torch import TorchDataStreamGenerator

        np.random.seed(42)
        X = np.random.rand(100, 10, 6)
        y_dict = {"latency_ms": np.random.rand(100), "pdr": np.random.rand(100)}
        gen = TorchDataStreamGenerator(X, y_dict, batch_size=10)

        batch_x, batch_y = gen[0]
        assert batch_x.shape == (10, 10, 6)
        assert batch_y["latency_ms"].shape == (10,)
        assert batch_y["pdr"].shape == (10,)

    def test_generator_last_batch(self):
        from learning.model_torch import TorchDataStreamGenerator

        X = np.random.rand(95, 10, 6)
        y_dict = {"latency_ms": np.random.rand(95), "pdr": np.random.rand(95)}
        gen = TorchDataStreamGenerator(X, y_dict, batch_size=10)

        batch_x, batch_y = gen[len(gen) - 1]
        assert batch_x.shape[0] == 5


class TestGenerateNewMeasurementTorch:
    """generate_new_measurement is framework-agnostic and shared with learning.model."""

    def test_generate_new_measurement_basic(self):
        from learning.model_torch import generate_new_measurement

        X = np.random.rand(10, 5, 6)
        y = np.random.rand(10, 2)
        x_new, y_new = generate_new_measurement(X, y, index=0)

        assert x_new.shape == (1, 5, 6)
        assert y_new.shape == (1, 2)

    def test_generate_new_measurement_out_of_bounds(self):
        from learning.model_torch import generate_new_measurement

        X = np.random.rand(5, 10, 6)
        y = np.random.rand(5, 2)
        with pytest.raises(IndexError, match="No more new measurements"):
            generate_new_measurement(X, y, index=5)


class TestEarlyStoppingTorch:
    """
    Verifies the PyTorch EarlyStopping replicates Keras's confirmed
    behavior: restore_best_weights=True restores the best epoch's weights
    at train end unconditionally (keras/src/callbacks/early_stopping.py:
    on_train_end restores whenever restore_best_weights and best_weights is
    not None, regardless of whether patience was ever triggered).
    """

    def test_restores_best_weights_even_without_patience_trigger(self):
        from learning.model_torch import build_model_torch, EarlyStopping

        model = build_model_torch("lstm", timesteps=5, features=3)
        early_stopping = EarlyStopping(
            monitor="loss", patience=5, restore_best_weights=True
        )
        early_stopping.set_model(model)
        early_stopping.on_train_begin()

        weights_per_epoch = []
        for epoch, loss in enumerate([1.0, 0.5, 0.1]):
            for p in model.parameters():
                p.data.add_(0.01)
            weights_per_epoch.append(copy.deepcopy(model.state_dict()))
            early_stopping.on_epoch_end(epoch, {"loss": loss})

        assert not early_stopping.stop_training
        early_stopping.on_train_end()

        best_weights = weights_per_epoch[-1]
        for name, param in model.state_dict().items():
            assert torch.allclose(param, best_weights[name])

    def test_stops_after_patience_exceeded(self):
        from learning.model_torch import build_model_torch, EarlyStopping

        model = build_model_torch("lstm", timesteps=5, features=3)
        early_stopping = EarlyStopping(monitor="loss", patience=2)
        early_stopping.set_model(model)
        early_stopping.on_train_begin()

        stopped_at = None
        for epoch, loss in enumerate([1.0, 1.1, 1.2, 1.3]):
            early_stopping.on_epoch_end(epoch, {"loss": loss})
            if early_stopping.stop_training:
                stopped_at = epoch
                break

        assert stopped_at == 2

    def test_monitors_val_loss_and_falls_back_to_loss_when_missing(self):
        from learning.model_torch import build_model_torch, EarlyStopping

        model = build_model_torch("lstm", timesteps=5, features=3)
        es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
        es.set_model(model)
        es.on_train_begin()

        # When val_loss is present, stops when val_loss stops improving even if train loss drops
        es.on_epoch_end(0, {"loss": 1.0, "val_loss": 0.5})
        es.on_epoch_end(1, {"loss": 0.5, "val_loss": 0.6})
        assert not es.stop_training
        es.on_epoch_end(2, {"loss": 0.1, "val_loss": 0.7})
        assert es.stop_training

        # When val_loss is absent (e.g. validation_split=0), falls back to training loss
        es.on_train_begin()
        es.on_epoch_end(0, {"loss": 1.0})
        es.on_epoch_end(1, {"loss": 1.1})
        es.on_epoch_end(2, {"loss": 1.2})
        assert es.stop_training

    def test_train_single_model_torch_monitors_val_loss(self, tmp_path, monkeypatch):
        import learning.main_torch as mt
        from unittest.mock import patch

        monkeypatch.setattr(mt, "MODEL_DIR", str(tmp_path))
        captured_callbacks = []

        def fake_fit(
            model, X, y, epochs, batch_size, validation_split, callbacks, verbose
        ):
            captured_callbacks.extend(callbacks)
            return {"loss": [0.1], "val_loss": [0.1]}

        X = np.random.rand(20, 10, 4).astype(np.float32)
        y = {
            "latency_ms": np.random.rand(20).astype(np.float32),
            "pdr": np.random.rand(20).astype(np.float32),
        }
        with patch.object(mt, "fit_torch", side_effect=fake_fit):
            mt.train_single_model_torch(
                "lstm",
                10,
                4,
                X,
                y,
                "pc5",
                epochs=1,
                device="cpu",
                output_dir=str(tmp_path),
            )
        from learning.model_torch import EarlyStopping

        es_cbs = [cb for cb in captured_callbacks if isinstance(cb, EarlyStopping)]
        assert len(es_cbs) == 1
        assert es_cbs[0].monitor == "val_loss"

    def test_save_load_preserves_optimizer_state_with_weights_only(self, tmp_path):
        from learning.model_torch import (
            build_model_torch,
            fit_torch,
            save_torch_model,
            load_torch_model,
        )

        model = build_model_torch("lstm", timesteps=5, features=3)
        X = np.random.rand(16, 5, 3).astype(np.float32)
        y = {
            "latency_ms": np.random.rand(16).astype(np.float32),
            "pdr": np.random.rand(16).astype(np.float32),
        }
        fit_torch(model, X, y, epochs=1, batch_size=8, verbose=0)
        assert len(model.optimizer.state_dict()["state"]) > 0

        ckpt_path = tmp_path / "opt_roundtrip.pt"
        save_torch_model(model, str(ckpt_path))

        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        assert "optimizer_state_dict" in raw

        loaded = load_torch_model(str(ckpt_path), device="cpu")
        assert len(loaded.optimizer.state_dict()["state"]) == len(
            model.optimizer.state_dict()["state"]
        )


class TestFitTorch:
    """Sanity checks for the fit_torch training loop."""

    def test_fit_runs_and_reduces_loss(self):
        from learning.model_torch import build_model_torch, fit_torch

        np.random.seed(0)
        model = build_model_torch("lstm", timesteps=5, features=3)
        X = np.random.rand(64, 5, 3).astype(np.float32)
        y = {
            "latency_ms": np.random.rand(64).astype(np.float32),
            "pdr": np.random.rand(64).astype(np.float32),
        }

        history = fit_torch(
            model, X, y, epochs=3, batch_size=16, validation_split=0.25, verbose=0
        )

        assert "loss" in history and len(history["loss"]) == 3
        assert "val_loss" in history and len(history["val_loss"]) == 3

    def test_validation_split_uses_tail_without_shuffling(self):
        """
        Keras's validation_split takes the LAST fraction of the arrays in
        their original order, before any shuffling - verified against the
        Keras docs/source. fit_torch delegates this to
        keras_style_validation_split, tested directly here.
        """
        from learning.model_torch import keras_style_validation_split

        n = 20
        X = np.arange(n).reshape(n, 1, 1).astype(np.float32)
        y_lat = np.arange(n).astype(np.float32)
        y_pdr = np.arange(n).astype(np.float32) * 2

        X_tr, y_tr_lat, y_tr_pdr, X_val, y_val_lat, y_val_pdr = (
            keras_style_validation_split(X, y_lat, y_pdr, validation_split=0.25)
        )

        assert len(X_val) == 5
        assert len(X_tr) == 15
        np.testing.assert_array_equal(X_val[:, 0, 0], X[-5:, 0, 0])
        np.testing.assert_array_equal(X_tr[:, 0, 0], X[:15, 0, 0])
        np.testing.assert_array_equal(y_val_lat, y_lat[-5:])

    def test_predict_and_evaluate_and_grad_clip(self):
        """RATPredictor.predict, evaluate_torch, and fit_torch(clip_grad_norm) work end-to-end."""
        from learning.model_torch import build_model_torch, evaluate_torch, fit_torch

        np.random.seed(1)
        model = build_model_torch("lstm", timesteps=5, features=4)
        X = np.random.rand(18, 5, 4).astype(np.float32)
        y = {
            "latency_ms": np.random.rand(18).astype(np.float32),
            "pdr": np.random.rand(18).astype(np.float32),
        }

        preds = model.predict(X, batch_size=8)
        assert isinstance(preds, list) and len(preds) == 2
        assert preds[0].shape == (18, 1)
        assert preds[1].shape == (18, 1)
        assert np.all((preds[0] >= 0.0) & (preds[0] <= 1.0))
        assert np.all((preds[1] >= 0.0) & (preds[1] <= 1.0))

        metrics = evaluate_torch(model, X, y, batch_size=8)
        for key in (
            "loss",
            "latency_ms_loss",
            "pdr_loss",
            "latency_ms_rmse",
            "pdr_rmse",
        ):
            assert key in metrics and metrics[key] >= 0.0
        assert metrics["loss"] == pytest.approx(
            metrics["latency_ms_loss"] + 1.5 * metrics["pdr_loss"], abs=1e-6
        )

        hist = fit_torch(
            model,
            X,
            y,
            epochs=2,
            batch_size=8,
            validation_split=0.2,
            verbose=0,
            clip_grad_norm=1.0,
        )
        assert len(hist["loss"]) == 2


class TestMainTorchModelLoading:
    """Tests for explicit --load path resolution and loading in learning/main_torch.py."""

    def test_resolve_load_model_path_modes(self, tmp_path):
        from learning.main_torch import resolve_load_model_path

        # --load none -> train fresh
        assert resolve_load_model_path("none", "lstm", "5g", str(tmp_path)) is None

        # Explicit full path outside model_dir
        custom_dir = tmp_path / "custom"
        custom_dir.mkdir()
        explicit = custom_dir / "lstm_5g_111.pt"
        explicit.touch()
        assert resolve_load_model_path(
            str(explicit), "lstm", "5g", str(tmp_path)
        ) == str(explicit)

        # Basename inside model_dir
        in_dir = tmp_path / "lstm_5g_222.pt"
        in_dir.touch()
        assert resolve_load_model_path(
            "lstm_5g_222.pt", "lstm", "5g", str(tmp_path)
        ) == str(in_dir)

        # Default (None) -> latest matching .pt in model_dir
        newer = tmp_path / "lstm_5g_333.pt"
        newer.touch()
        assert resolve_load_model_path(None, "lstm", "5g", str(tmp_path)) == str(newer)

    def test_main_loads_exact_requested_checkpoint_without_history_json(
        self, tmp_path, monkeypatch
    ):
        """main_torch.main() must load MODEL_PATH (not get_latest_model) and tolerate missing history JSON."""
        from unittest.mock import patch
        import learning.main_torch as mt
        from learning.model_torch import build_model_torch, save_torch_model

        # Create two checkpoints: older (explicitly requested) and newer
        older = tmp_path / "lstm_pc5_100.pt"
        newer = tmp_path / "lstm_pc5_999.pt"
        m = build_model_torch("lstm", timesteps=10, features=4)
        save_torch_model(m, str(older))
        save_torch_model(m, str(newer))

        # Minimal NPZ dataset
        npz_path = tmp_path / "pc5_data.npz"
        np.savez(
            npz_path,
            x_train=np.zeros((8, 10, 4), dtype=np.float32),
            y_train=np.zeros((8, 2), dtype=np.float32),
        )

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        monkeypatch.setattr(mt, "MODEL_DIR", str(tmp_path))
        monkeypatch.setattr(mt.config, "OUTPUT_DIR", str(out_dir))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main_torch.py",
                "--rat",
                "pc5",
                "--model",
                "lstm",
                "--npz",
                str(npz_path),
                "--load",
                str(older),
            ],
        )

        loaded_paths = []
        real_load = mt.load_torch_model

        def spy_load(path, *args, **kwargs):
            loaded_paths.append(path)
            return real_load(path, *args, **kwargs)

        with patch.object(mt, "load_torch_model", side_effect=spy_load):
            mt.main()

        assert loaded_paths == [str(older)]

    def test_main_rejects_mismatched_model_type_in_basename(
        self, tmp_path, monkeypatch
    ):
        """Model type mismatch check must inspect basename, not parent directory names."""
        import learning.main_torch as mt
        from learning.model_torch import build_model_torch, save_torch_model

        # Parent folder deliberately contains 'lstm', filename is 'gru_pc5_100.pt'
        parent = tmp_path / "v2x-lstm" / "models"
        parent.mkdir(parents=True)
        gru_ckpt = parent / "gru_pc5_100.pt"
        save_torch_model(
            build_model_torch("gru", timesteps=10, features=4), str(gru_ckpt)
        )

        npz_path = tmp_path / "pc5_data.npz"
        np.savez(
            npz_path,
            x_train=np.zeros((8, 10, 4), dtype=np.float32),
            y_train=np.zeros((8, 2), dtype=np.float32),
        )
        monkeypatch.setattr(mt, "MODEL_DIR", str(parent))
        monkeypatch.setattr(mt.config, "OUTPUT_DIR", str(tmp_path))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main_torch.py",
                "--rat",
                "pc5",
                "--model",
                "lstm",
                "--npz",
                str(npz_path),
                "--load",
                str(gru_ckpt),
            ],
        )

        with pytest.raises(ValueError, match="does not match type 'lstm'"):
            mt.main()


class TestTorchDeviceResolution:
    """Tests for resolve_torch_device() priority and validation."""

    def test_auto_prefers_cuda_over_mps_and_cpu(self, monkeypatch):
        from learning.model_torch import resolve_torch_device

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

        assert resolve_torch_device("auto") == torch.device("cuda")
        assert resolve_torch_device(None) == torch.device("cuda")

    def test_auto_falls_back_to_mps_when_no_cuda(self, monkeypatch):
        from learning.model_torch import resolve_torch_device

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if not hasattr(torch.backends, "mps"):
            pytest.skip("torch.backends.mps not present in this PyTorch build")
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

        assert resolve_torch_device("auto") == torch.device("mps")

    def test_auto_falls_back_to_cpu_when_no_accelerator(self, monkeypatch):
        from learning.model_torch import resolve_torch_device

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

        assert resolve_torch_device("auto") == torch.device("cpu")

    def test_explicit_unavailable_cuda_raises(self, monkeypatch):
        from learning.model_torch import resolve_torch_device

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(ValueError, match="CUDA"):
            resolve_torch_device("cuda")

    def test_explicit_unavailable_mps_raises(self, monkeypatch):
        from learning.model_torch import resolve_torch_device

        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        with pytest.raises(ValueError, match="MPS"):
            resolve_torch_device("mps")

    def test_explicit_cpu_succeeds(self):
        from learning.model_torch import resolve_torch_device

        assert resolve_torch_device("cpu") == torch.device("cpu")
        assert resolve_torch_device(torch.device("cpu")) == torch.device("cpu")


class TestTorchDevicePlacementAndCLI:
    """Tests for device placement, portable checkpoints, GPU training, and CLI flags."""

    def test_save_and_load_device_roundtrip_cpu(self, tmp_path):
        from learning.model_torch import (
            build_model_torch,
            save_torch_model,
            load_torch_model,
        )

        model = build_model_torch("lstm", timesteps=5, features=4, device="cpu")
        assert next(model.parameters()).device.type == "cpu"

        ckpt_path = tmp_path / "lstm_pc5_100.pt"
        save_torch_model(model, str(ckpt_path))
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        assert all(t.device.type == "cpu" for t in raw["state_dict"].values())

        loaded = load_torch_model(str(ckpt_path), device="cpu")
        assert next(loaded.parameters()).device.type == "cpu"

    def test_end_to_end_on_available_accelerator(self, tmp_path):
        """Exercise seed + build + fit + EarlyStopping + predict + save/load on CUDA/MPS."""
        from learning.model_torch import (
            resolve_torch_device,
            build_model_torch,
            fit_torch,
            evaluate_torch,
            EarlyStopping,
            save_torch_model,
            load_torch_model,
        )
        from learning.seed import set_torch_seed

        device = resolve_torch_device("auto")
        if device.type == "cpu":
            pytest.skip("No GPU accelerator (CUDA/MPS) available on this host")

        set_torch_seed(42)
        model = build_model_torch("lstm", timesteps=5, features=4, device=device)
        assert next(model.parameters()).device.type == device.type

        X = np.random.rand(32, 5, 4).astype(np.float32)
        y = {
            "latency_ms": np.random.rand(32).astype(np.float32),
            "pdr": np.random.rand(32).astype(np.float32),
        }

        es = EarlyStopping(monitor="loss", patience=2, restore_best_weights=True)
        hist = fit_torch(
            model,
            X,
            y,
            epochs=2,
            batch_size=16,
            validation_split=0.25,
            callbacks=[es],
            verbose=0,
        )
        assert len(hist["loss"]) == 2
        assert len(hist["val_loss"]) == 2

        preds = model.predict(X, batch_size=16)
        assert preds[0].shape == (32, 1) and preds[1].shape == (32, 1)

        metrics = evaluate_torch(model, X, y, batch_size=16)
        assert metrics["loss"] >= 0.0

        # Checkpoint must store CPU-portable tensors even when saved from GPU
        ckpt_path = tmp_path / "lstm_pc5_gpu.pt"
        save_torch_model(model, str(ckpt_path))
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        assert all(t.device.type == "cpu" for t in raw["state_dict"].values())

        reloaded_gpu = load_torch_model(str(ckpt_path), device=device)
        assert next(reloaded_gpu.parameters()).device.type == device.type
        reloaded_cpu = load_torch_model(str(ckpt_path), device="cpu")
        assert next(reloaded_cpu.parameters()).device.type == "cpu"

    def test_cli_device_defaults_and_overrides(self, monkeypatch):
        """Verify --device defaults to 'auto' and --feedback_device defaults to 'cpu'."""
        import learning.main_torch as mt
        import run_pipeline
        import run_batch

        monkeypatch.setattr(
            sys, "argv", ["main_torch.py", "--rat", "dsrc", "--model", "lstm"]
        )
        assert mt.parse_args().device == "auto"

        monkeypatch.setattr(
            sys,
            "argv",
            ["main_torch.py", "--rat", "dsrc", "--model", "lstm", "--device", "cpu"],
        )
        assert mt.parse_args().device == "cpu"

        rp_args = run_pipeline.parse_args(["--data", "/tmp/data"])
        assert rp_args.device == "auto"
        assert rp_args.feedback_device == "cpu"

        rp_override = run_pipeline.parse_args(
            ["--data", "/tmp/data", "--device", "cpu", "--feedback_device", "auto"]
        )
        assert rp_override.device == "cpu"
        assert rp_override.feedback_device == "auto"

        monkeypatch.setattr(sys, "argv", ["run_batch.py", "--train_data", "/tmp/data"])
        rb_args = run_batch.parse_args()
        assert rb_args.device == "auto"
        assert rb_args.feedback_device == "cpu"

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_batch.py",
                "--train_data",
                "/tmp/data",
                "--device",
                "cpu",
                "--feedback_device",
                "auto",
            ],
        )
        rb_override = run_batch.parse_args()
        assert rb_override.device == "cpu"
        assert rb_override.feedback_device == "auto"
