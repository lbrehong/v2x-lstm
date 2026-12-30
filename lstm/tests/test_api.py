"""
Tests for selection/api.py - RATSelectionAPI and JointController.

Tests cover:
- RATSelectionAPI initialization and configuration
- State to features conversion
- Sequence building with history management
- RAT selection logic and thresholds
- Packet size recommendations
- Confidence computation
- JointController orchestration

Uses mocking for model-dependent functionality to ensure tests run
without requiring trained models.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_types import (
    RATType,
    NetworkState,
    QueueContext,
    RATDecision,
    PacketSizeDecision,
    TransmissionOutcome,
)
from config import (
    PDR_RELIABILITY_THRESHOLD,
    PDR_AVAILABILITY_THRESHOLD,
    OPPORTUNISTIC_PDR_THRESHOLD,
    LATENCY_TIE_MARGIN_MS,
    TIMESTEPS,
    PACKET_SIZE_BOUNDS,
    MIN_SINR_5G,
    MAX_SINR_5G,
)


class TestRATSelectionAPIInitialization:
    """Tests for RATSelectionAPI initialization."""

    @patch("selection.api.get_latest_model")
    @patch("selection.api.load_torch_model")
    def test_api_initialization(self, mock_load_model, mock_get_latest_model):
        """API should initialize with model type and load models."""
        mock_get_latest_model.return_value = None  # No models available

        from selection.api import RATSelectionAPI

        api = RATSelectionAPI(model_type="lstm")

        assert api.model_type == "lstm"
        assert api.pdr_threshold == PDR_RELIABILITY_THRESHOLD
        assert api.pdr_availability == PDR_AVAILABILITY_THRESHOLD
        assert api.latency_margin == LATENCY_TIE_MARGIN_MS
        assert api.retrain_interval == 500

    @patch("selection.api.get_latest_model")
    @patch("selection.api.load_torch_model")
    def test_api_initialization_with_gru(self, mock_load_model, mock_get_latest_model):
        """API should support gru model type."""
        mock_get_latest_model.return_value = None

        from selection.api import RATSelectionAPI

        api = RATSelectionAPI(model_type="gru")

        assert api.model_type == "gru"

    @patch("selection.api.get_latest_model")
    @patch("selection.api.load_torch_model")
    def test_api_history_initialized_empty(
        self, mock_load_model, mock_get_latest_model
    ):
        """API history should be initialized as empty for all RATs."""
        mock_get_latest_model.return_value = None

        from selection.api import RATSelectionAPI

        api = RATSelectionAPI(model_type="lstm")

        assert "dsrc" in api._history
        assert "pc5" in api._history
        assert "5g" in api._history
        assert len(api._history["dsrc"]) == 0
        assert len(api._history["pc5"]) == 0
        assert len(api._history["5g"]) == 0


class TestRATSelectionAPIThresholds:
    """Tests for threshold configuration."""

    @patch("selection.api.get_latest_model")
    @patch("selection.api.load_torch_model")
    def test_set_thresholds(self, mock_load_model, mock_get_latest_model):
        """set_thresholds should update threshold values."""
        mock_get_latest_model.return_value = None

        from selection.api import RATSelectionAPI

        api = RATSelectionAPI(model_type="lstm")

        api.set_thresholds(
            pdr_reliability=0.95, pdr_availability=0.2, latency_tie_margin_ms=2.0
        )

        assert api.pdr_threshold == 0.95
        assert api.pdr_availability == 0.2
        assert api.latency_margin == 2.0

    @patch("selection.api.get_latest_model")
    @patch("selection.api.load_torch_model")
    def test_set_thresholds_partial(self, mock_load_model, mock_get_latest_model):
        """set_thresholds should only update provided values."""
        mock_get_latest_model.return_value = None

        from selection.api import RATSelectionAPI

        api = RATSelectionAPI(model_type="lstm")

        original_pdr_availability = api.pdr_availability
        api.set_thresholds(pdr_reliability=0.95)

        assert api.pdr_threshold == 0.95
        assert api.pdr_availability == original_pdr_availability  # Unchanged


class TestStateToFeatures:
    """Tests for _state_to_features conversion."""

    @pytest.fixture
    def api_instance(self):
        """Create API instance with mocked model loading."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = None
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    @pytest.fixture
    def sample_state(self):
        """Create sample NetworkState."""
        return NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            dsrc_latency_ms=12.0,
            dsrc_pdr=0.98,
            dsrc_rsrp_1=-85.0,
            dsrc_rsrp_2=-90.0,
            pc5_latency_ms=10.0,
            pc5_pdr=0.99,
            fiveg_latency_ms=15.0,
            fiveg_pdr=0.995,
            fiveg_sinr=25.0,
            fiveg_rsrp=-95.0,
        )

    def test_state_to_features_5g(self, api_instance, sample_state):
        """5G features should have 6 elements: lat, lon, latency, sinr, rsrp, pdr."""
        features = api_instance._state_to_features(sample_state, "5g")

        assert len(features) == 6
        assert isinstance(features, np.ndarray)
        # Check PDR is last element
        assert features[5] == 0.995

    def test_state_to_features_pc5(self, api_instance, sample_state):
        """PC5 features should have 4 elements: lat, lon, latency, pdr."""
        features = api_instance._state_to_features(sample_state, "pc5")

        assert len(features) == 4
        # Check PDR is last element
        assert features[3] == 0.99

    def test_state_to_features_dsrc(self, api_instance, sample_state):
        """DSRC features should have 6 elements: lat, lon, rsrp_1, rsrp_2, latency, pdr."""
        features = api_instance._state_to_features(sample_state, "dsrc")

        assert len(features) == 6
        # RSRP values (normalized via DSRC RSRP scaler: [-150, -45])
        assert features[2] == pytest.approx((-85.0 - (-150)) / (-45 - (-150)), abs=1e-6)
        assert features[3] == pytest.approx((-90.0 - (-150)) / (-45 - (-150)), abs=1e-6)
        # PDR is last element
        assert features[5] == 0.98

    def test_state_to_features_invalid_rat(self, api_instance, sample_state):
        """Invalid RAT should raise ValueError."""
        with pytest.raises(ValueError):
            api_instance._state_to_features(sample_state, "wifi")

    def test_state_to_features_none_values(self, api_instance):
        """None values should map to worst-case normalized bounds, not best-case 0 dBm / 0 ms."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            # All RAT-specific values are None
        )
        # 5G: [lat, lon, latency_norm, sinr_norm, rsrp_norm, pdr]
        f5g = api_instance._state_to_features(state, "5g")
        assert f5g[2] == pytest.approx(1.0)  # max latency
        assert f5g[3] == pytest.approx(0.0)  # min SINR (-10 dB)
        assert f5g[4] == pytest.approx(0.0)  # min RSRP (-127 dBm)
        assert f5g[5] == pytest.approx(0.0)  # 0 PDR

        # PC5: [lat, lon, latency_norm, pdr]
        fpc5 = api_instance._state_to_features(state, "pc5")
        assert fpc5[2] == pytest.approx(1.0)  # max latency
        assert fpc5[3] == pytest.approx(0.0)  # 0 PDR

        # DSRC: [lat, lon, rsrp_1_norm, rsrp_2_norm, latency_norm, pdr]
        fdsrc = api_instance._state_to_features(state, "dsrc")
        assert fdsrc[2] == pytest.approx(0.0)  # min RSRP (-150 dBm)
        assert fdsrc[3] == pytest.approx(0.0)  # min RSRP (-150 dBm)
        assert fdsrc[4] == pytest.approx(1.0)  # max latency
        assert fdsrc[5] == pytest.approx(0.0)  # 0 PDR

    def test_state_to_features_nan_values(self, api_instance):
        """NaN values should also fall back to worst-case bounds without producing NaNs."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            fiveg_latency_ms=float("nan"),
            fiveg_sinr=float("nan"),
            fiveg_rsrp=float("nan"),
            fiveg_pdr=float("nan"),
        )
        f5g = api_instance._state_to_features(state, "5g")
        assert not np.any(np.isnan(f5g))
        assert f5g[2] == pytest.approx(1.0)
        assert f5g[3] == pytest.approx(0.0)
        assert f5g[4] == pytest.approx(0.0)
        assert f5g[5] == pytest.approx(0.0)

    def test_state_to_features_preserves_valid_zero_values(self, api_instance):
        """Genuine 0.0 measurements (e.g. SINR=0 dB, latency=0 ms) must not be treated as missing."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            fiveg_latency_ms=0.0,
            fiveg_sinr=0.0,
            fiveg_rsrp=-97.0,
            fiveg_pdr=0.0,
        )
        f5g = api_instance._state_to_features(state, "5g")
        assert f5g[2] == pytest.approx(0.0)  # genuine 0 ms latency
        assert f5g[3] == pytest.approx(
            (0.0 - MIN_SINR_5G) / (MAX_SINR_5G - MIN_SINR_5G), abs=1e-6
        )
        assert f5g[5] == pytest.approx(0.0)


class TestSequenceBuilding:
    """Tests for sequence building with history management."""

    @pytest.fixture
    def api_instance(self):
        """Create API instance with mocked model loading."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = None
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    @pytest.fixture
    def sample_state(self):
        """Create sample NetworkState."""
        return NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            pc5_latency_ms=10.0,
            pc5_pdr=0.99,
        )

    def test_build_sequence_initial(self, api_instance, sample_state):
        """First call should build sequence with causal edge-padding (no OOD zeros)."""
        sequence = api_instance._build_sequence(sample_state, "pc5")

        assert sequence.shape == (1, TIMESTEPS, 4)  # PC5 has 4 features
        # Leading TIMESTEPS-1 slots are edge-padded with the earliest observed feature vector
        for t in range(TIMESTEPS - 1):
            np.testing.assert_allclose(sequence[0, t, :], sequence[0, -1, :])

    def test_select_rat_update_history_false_does_not_mutate_history(
        self, api_instance, sample_state
    ):
        """update_history=False must reuse existing history without duplicating the latest step."""
        from learning.model_torch import build_model_torch

        api_instance.models["pc5"] = build_model_torch("lstm", TIMESTEPS, 4)
        api_instance.select_rat(sample_state, update_history=True)
        hist_len_after_1 = len(api_instance._history["pc5"])
        assert hist_len_after_1 == 1

        state2 = NetworkState(
            timestamp_ms=1699999999050,
            latitude=43.561,
            longitude=1.468,
            pc5_latency_ms=25.0,
            pc5_pdr=0.95,
        )
        api_instance.select_rat(state2, update_history=False)
        assert len(api_instance._history["pc5"]) == hist_len_after_1
        # Stored feature still matches sample_state, not state2
        expected_f1 = api_instance._state_to_features(sample_state, "pc5")
        np.testing.assert_allclose(api_instance._history["pc5"][-1], expected_f1)

    def test_build_sequence_accumulates_history(self, api_instance, sample_state):
        """Multiple calls should accumulate history."""
        # Build 5 sequences
        for i in range(5):
            api_instance._build_sequence(sample_state, "pc5")

        assert len(api_instance._history["pc5"]) == 5

    def test_build_sequence_max_history(self, api_instance, sample_state):
        """History should be capped at TIMESTEPS."""
        # Build more than TIMESTEPS sequences
        for i in range(TIMESTEPS + 5):
            api_instance._build_sequence(sample_state, "pc5")

        assert len(api_instance._history["pc5"]) == TIMESTEPS

    def test_build_sequence_shape_consistency(self, api_instance, sample_state):
        """Sequence shape should be consistent regardless of history length."""
        for i in range(TIMESTEPS + 3):
            sequence = api_instance._build_sequence(sample_state, "pc5")
            assert sequence.shape == (1, TIMESTEPS, 4)

    def test_reset_history(self, api_instance, sample_state):
        """reset_history should clear all history."""
        # Build some history
        for i in range(5):
            api_instance._build_sequence(sample_state, "pc5")
            api_instance._build_sequence(sample_state, "dsrc")

        api_instance.reset_history()

        assert len(api_instance._history["pc5"]) == 0
        assert len(api_instance._history["dsrc"]) == 0
        assert len(api_instance._history["5g"]) == 0


class TestPacketSizeRecommendation:
    """Tests for packet size recommendation logic."""

    @pytest.fixture
    def api_instance(self):
        """Create API instance with mocked model loading."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = None
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    def test_recommend_packet_size_high_pdr(self, api_instance):
        """High PDR (>=0.99) should recommend maximum packet size."""
        size = api_instance._recommend_packet_size(RATType.PC5, 0.99)
        assert size == PACKET_SIZE_BOUNDS["pc5"]["max"]

        size = api_instance._recommend_packet_size(RATType.PC5, 1.0)
        assert size == PACKET_SIZE_BOUNDS["pc5"]["max"]

    def test_recommend_packet_size_low_pdr(self, api_instance):
        """Low PDR (<=0.85) should recommend minimum packet size."""
        size = api_instance._recommend_packet_size(RATType.PC5, 0.85)
        assert size == PACKET_SIZE_BOUNDS["pc5"]["min"]

        size = api_instance._recommend_packet_size(RATType.PC5, 0.5)
        assert size == PACKET_SIZE_BOUNDS["pc5"]["min"]

    def test_recommend_packet_size_mid_pdr(self, api_instance):
        """Mid-range PDR should interpolate between min and max."""
        size = api_instance._recommend_packet_size(RATType.PC5, 0.92)
        min_size = PACKET_SIZE_BOUNDS["pc5"]["min"]
        max_size = PACKET_SIZE_BOUNDS["pc5"]["max"]

        assert min_size < size < max_size

    def test_recommend_packet_size_unavailable_rat(self, api_instance):
        """UNAVAILABLE RAT should return None."""
        size = api_instance._recommend_packet_size(RATType.UNAVAILABLE, 0.99)
        assert size is None

    def test_recommend_packet_size_each_rat(self, api_instance):
        """Each RAT should have different size bounds."""
        for rat in [RATType.DSRC, RATType.PC5, RATType.FiveG]:
            size = api_instance._recommend_packet_size(rat, 0.99)
            assert size == PACKET_SIZE_BOUNDS[rat.value]["max"]


class TestRATSelectionWithMockedModels:
    """Tests for RAT selection logic with mocked models."""

    @pytest.fixture
    def api_with_mock_models(self):
        """Create API with mocked models that return predictable values."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:

            # Create mock models
            mock_model = Mock()
            # Model returns [latency_output, pdr_output]
            mock_model.predict.return_value = [
                np.array([[0.3]]),  # normalized latency
                np.array([[0.995]]),  # pdr
            ]

            mock_get.return_value = "/fake/model/path.pt"
            mock_load.return_value = mock_model

            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")

            # Set models manually since they're loaded via mocks
            api.models = {
                "dsrc": mock_model,
                "pc5": mock_model,
                "5g": mock_model,
            }

            return api

    @pytest.fixture
    def sample_state(self):
        """Create sample NetworkState with all RATs available."""
        return NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            dsrc_latency_ms=12.0,
            dsrc_pdr=0.98,
            dsrc_rsrp_1=-85.0,
            dsrc_rsrp_2=-90.0,
            pc5_latency_ms=10.0,
            pc5_pdr=0.99,
            fiveg_latency_ms=15.0,
            fiveg_pdr=0.995,
            fiveg_sinr=25.0,
            fiveg_rsrp=-95.0,
        )

    def test_select_rat_returns_decision(self, api_with_mock_models, sample_state):
        """select_rat should return a RATDecision object."""
        decision = api_with_mock_models.select_rat(sample_state)

        assert isinstance(decision, RATDecision)
        assert decision.model_type == "lstm"

    def test_select_rat_with_queue_context(self, api_with_mock_models, sample_state):
        """select_rat should accept queue context."""
        queue_ctx = QueueContext(
            queue_depth=10,
            avg_packet_size_bytes=800,
            urgency_level=0.5,
            recent_pdr_trend=0.0,
            target_latency_ms=50.0,
            target_pdr=0.99,
        )

        decision = api_with_mock_models.select_rat(sample_state, queue_ctx)
        assert isinstance(decision, RATDecision)

    def test_select_rat_with_contention_context(
        self, api_with_mock_models, sample_state
    ):
        """select_rat should accept contention context and adjust PDR filtering."""
        # Contention context: PC5 is heavily overloaded (5 vehicles, util=3.0)
        contention_ctx = {
            RATType.DSRC: (1, 0.5),
            RATType.PC5: (5, 3.0),
            RATType.FiveG: (1, 0.05),
        }
        decision = api_with_mock_models.select_rat(
            sample_state,
            contention_context=contention_ctx,
        )
        assert isinstance(decision, RATDecision)
        # With heavy PC5 contention, PC5 should not be selected
        # (contention-corrected PDR will be very low)
        assert decision.selected_rat != RATType.PC5

    def test_select_rat_without_contention_context(
        self, api_with_mock_models, sample_state
    ):
        """select_rat without contention context should use raw pred_pdr."""
        decision = api_with_mock_models.select_rat(sample_state)
        assert isinstance(decision, RATDecision)
        # Without contention, all RATs are candidates (raw pred_pdr is high)

    def test_fallback_with_contention_prefers_5g(self, sample_state):
        """When contention context is provided and no RAT passes threshold, 5G is selected.

        Even if 5G has low predicted PDR, the contention-aware fallback
        should unconditionally prefer 5G (scheduled access, contention-free)
        because low predictions early in simulation are model warm-up artifacts.
        """
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = "/fake/model/path.pt"

            # All models predict low PDR (below threshold of 0.99)
            mock_model_low = Mock()
            mock_model_low.predict.return_value = [
                np.array([[0.1]]),  # normalized latency
                np.array([[0.50]]),  # PDR well below 0.99 threshold
            ]

            mock_load.return_value = mock_model_low

            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")
            api.models = {
                "dsrc": mock_model_low,
                "pc5": mock_model_low,
                "5g": mock_model_low,
            }

            contention_ctx = {
                RATType.DSRC: (3, 0.8),
                RATType.PC5: (3, 0.8),
                RATType.FiveG: (3, 0.1),
            }

            decision = api.select_rat(sample_state, contention_context=contention_ctx)

            assert decision.selected_rat == RATType.FiveG

    def test_fallback_without_contention_uses_max_effective_pdr(self, sample_state):
        """Without contention context, fallback picks RAT with highest effective PDR.

        When no RAT passes the PDR threshold and contention_context is None,
        the original fallback logic applies: select the RAT with the highest
        effective_pdr among those whose actual_pdr >= pdr_availability.
        """
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = "/fake/model/path.pt"

            # DSRC predicts highest PDR (but still below threshold)
            mock_dsrc = Mock()
            mock_dsrc.predict.return_value = [
                np.array([[0.1]]),
                np.array([[0.95]]),  # highest among the three, still < 0.99
            ]
            mock_pc5 = Mock()
            mock_pc5.predict.return_value = [
                np.array([[0.1]]),
                np.array([[0.90]]),
            ]
            mock_5g = Mock()
            mock_5g.predict.return_value = [
                np.array([[0.1]]),
                np.array([[0.85]]),  # lowest
            ]

            mock_load.return_value = mock_dsrc  # default for loading

            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")
            api.models = {"dsrc": mock_dsrc, "pc5": mock_pc5, "5g": mock_5g}

            # No contention context — original fallback
            decision = api.select_rat(sample_state, contention_context=None)

            # DSRC has highest effective_pdr (0.95) and actual_pdr >= availability
            assert decision.selected_rat == RATType.DSRC

    def test_fallback_with_contention_no_5g_model(self, sample_state):
        """With contention context but no 5G model, falls through to generic fallback.

        If contention_context is provided but no 5G model is loaded,
        the 5G-preferred path cannot be taken, so the code falls through
        to the generic max(effective_pdr) fallback among available RATs.
        """
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = "/fake/model/path.pt"

            # Only DSRC and PC5 models, no 5G
            mock_dsrc = Mock()
            mock_dsrc.predict.return_value = [
                np.array([[0.1]]),
                np.array([[0.90]]),  # below threshold
            ]
            mock_pc5 = Mock()
            mock_pc5.predict.return_value = [
                np.array([[0.1]]),
                np.array([[0.93]]),  # below threshold, but highest
            ]

            mock_load.return_value = mock_dsrc

            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")
            # No 5G model loaded
            api.models = {"dsrc": mock_dsrc, "pc5": mock_pc5}

            contention_ctx = {
                RATType.DSRC: (3, 0.5),
                RATType.PC5: (3, 0.5),
            }

            decision = api.select_rat(sample_state, contention_context=contention_ctx)

            # 5G is not available, so fallback picks max effective_pdr
            assert decision.selected_rat != RATType.FiveG
            assert decision.selected_rat in (RATType.DSRC, RATType.PC5)

    def test_select_rat_uses_contention_latency_and_tx_interval(self, sample_state):
        """Contention-aware selection should rank by contention latency and respect tx_interval_ms."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = "/fake/model/path.pt"

            # Both DSRC and 5G pass high PDR, DSRC has slightly lower raw latency
            # than 5G, but heavy 5G queueing vs uncontended DSRC (or vice versa) flips ranking.
            mock_dsrc = Mock()
            mock_dsrc.predict.return_value = [
                np.array([[0.30]]),  # 7.5 ms on [0, 25]
                np.array([[0.999]]),
            ]
            mock_pc5 = Mock()
            mock_pc5.predict.return_value = [
                np.array([[0.09]]),  # 9.0 ms on [0, 100]
                np.array([[0.999]]),
            ]
            mock_5g = Mock()
            mock_5g.predict.return_value = [
                np.array([[0.05]]),  # 10.0 ms on [0, 200]
                np.array([[0.999]]),
            ]
            mock_load.return_value = mock_dsrc

            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")
            api.models = {"dsrc": mock_dsrc, "pc5": mock_pc5, "5g": mock_5g}

            # DSRC is heavily loaded (N=20, u=1.4 -> PDR drops well below 0.99),
            # PC5 has 10 vehicles at tx_interval=10ms (10 CSRs -> high SB-SPS collision),
            # while 5G is lightly loaded -> 5G must be selected.
            contention_ctx = {
                RATType.DSRC: (20, 1.4),
                RATType.PC5: (10, 1.0),
                RATType.FiveG: (20, 0.05),
            }
            decision = api.select_rat(
                sample_state,
                contention_context=contention_ctx,
                tx_interval_ms=10,
            )
            assert decision.selected_rat == RATType.FiveG


class TestOutcomeReporting:
    """Tests for transmission outcome reporting."""

    @pytest.fixture
    def api_instance(self):
        """Create API instance with mocked model loading."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = None
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    def test_report_outcome_buffers(self, api_instance):
        """report_outcome should buffer outcomes."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )
        outcome = TransmissionOutcome(
            timestamp_ms=1699999999100,
            rat_used=RATType.PC5,
            packet_size_bytes=800,
            actual_latency_ms=11.0,
            delivered=True,
            network_state=state,
        )

        api_instance.report_outcome(outcome)

        assert len(api_instance.outcome_buffer) == 1
        assert api_instance.outcome_buffer[0] == outcome

    def test_report_outcome_triggers_retrain(self, api_instance):
        """report_outcome should trigger retraining when buffer is full."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )

        # Fill buffer to retrain threshold
        api_instance.retrain_interval = 3  # Small for testing

        for i in range(3):
            outcome = TransmissionOutcome(
                timestamp_ms=1699999999000 + i * 100,
                rat_used=RATType.PC5,
                packet_size_bytes=800,
                actual_latency_ms=11.0,
                delivered=True,
                network_state=state,
            )
            api_instance.report_outcome(outcome)

        # Buffer should be cleared after retrain
        assert len(api_instance.outcome_buffer) == 0

    def test_retrain_models_updates_torch_weights_causally(self, api_instance):
        """_retrain_models should run real PyTorch retraining on causal windows."""
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=TIMESTEPS, features=4)
        api_instance.models["pc5"] = model
        api_instance.min_retrain_samples = TIMESTEPS + 6
        api_instance.retrain_interval = TIMESTEPS + 6

        weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        for i in range(TIMESTEPS + 6):
            state = NetworkState(
                timestamp_ms=1000 + i * 50,
                latitude=43.560,
                longitude=1.467,
                pc5_latency_ms=10.0 + (i % 5),
                pc5_pdr=0.95,
            )
            api_instance.report_outcome(
                TransmissionOutcome(
                    timestamp_ms=1000 + i * 50,
                    rat_used=RATType.PC5,
                    packet_size_bytes=1024,
                    actual_latency_ms=12.0,
                    delivered=True,
                    network_state=state,
                )
            )

        assert len(api_instance.outcome_buffer) == 0
        changed = any(
            not np.allclose(weights_before[k].cpu().numpy(), v.detach().cpu().numpy())
            for k, v in model.state_dict().items()
        )
        assert changed, "PyTorch model weights should have updated after retraining"

    def test_retrain_models_rolls_back_on_loss_spike(self, api_instance):
        """_retrain_models should restore weights if post-retrain loss spikes >2x."""
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=TIMESTEPS, features=4)
        api_instance.models["pc5"] = model
        api_instance.min_retrain_samples = TIMESTEPS + 4
        api_instance.retrain_interval = TIMESTEPS + 4

        weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        with patch(
            "selection.api.evaluate_torch",
            side_effect=[{"loss": 0.1}, {"loss": 0.5}],
        ):
            for i in range(TIMESTEPS + 4):
                state = NetworkState(
                    timestamp_ms=1000 + i * 50,
                    latitude=43.560,
                    longitude=1.467,
                    pc5_latency_ms=10.0,
                    pc5_pdr=0.98,
                )
                api_instance.report_outcome(
                    TransmissionOutcome(
                        timestamp_ms=1000 + i * 50,
                        rat_used=RATType.PC5,
                        packet_size_bytes=1024,
                        actual_latency_ms=10.0,
                        delivered=True,
                        network_state=state,
                    )
                )

        for k, v in model.state_dict().items():
            np.testing.assert_allclose(
                weights_before[k].cpu().numpy(), v.detach().cpu().numpy()
            )

    def test_retrain_models_does_not_stitch_across_rat_switches(self, api_instance):
        """Standalone report_outcome() must split contiguous runs rather than stitching across RAT switches."""
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=TIMESTEPS, features=4)
        api_instance.models["pc5"] = model
        api_instance.min_retrain_samples = TIMESTEPS + 2
        api_instance.retrain_interval = 2 * (TIMESTEPS + 2)

        with patch("selection.api.fit_torch") as mock_fit:
            # Interleave PC5 and 5G on every step -> max contiguous PC5 run length is 1 (< TIMESTEPS)
            for i in range(2 * (TIMESTEPS + 2)):
                rat = RATType.PC5 if i % 2 == 0 else RATType.FiveG
                state = NetworkState(
                    timestamp_ms=1000 + i * 20,
                    latitude=43.560,
                    longitude=1.467,
                    pc5_latency_ms=12.0,
                    pc5_pdr=0.95,
                    fiveg_latency_ms=25.0,
                    fiveg_pdr=0.99,
                )
                api_instance.report_outcome(
                    TransmissionOutcome(
                        timestamp_ms=1000 + i * 20,
                        rat_used=rat,
                        packet_size_bytes=1024,
                        actual_latency_ms=12.0,
                        delivered=True,
                        network_state=state,
                    )
                )
            mock_fit.assert_not_called()

    def test_retrain_models_uses_captured_sequences_and_link_level_latency(
        self, api_instance
    ):
        """Live select_rat -> report_outcome uses captured causal windows and link-level network_state latency."""
        from learning.model_torch import build_model_torch

        model = build_model_torch("lstm", timesteps=TIMESTEPS, features=4)
        api_instance.models["pc5"] = model
        api_instance.min_retrain_samples = TIMESTEPS + 2
        api_instance.retrain_interval = TIMESTEPS + 4

        captured = {}

        def spy_fit(m, x_win, y_dict, **kw):
            captured["x"] = x_win.copy()
            captured["y_lat"] = y_dict["latency_ms"].copy()
            return {"loss": [0.01]}

        with patch("selection.api.fit_torch", side_effect=spy_fit):
            for i in range(TIMESTEPS + 4):
                obs = NetworkState(
                    timestamp_ms=1000 + i * 20,
                    latitude=43.560,
                    longitude=1.467,
                    pc5_latency_ms=10.0,
                    pc5_pdr=0.99,
                )
                api_instance.select_rat(obs)
                # Target network_state has link-level pc5_latency_ms=20.0 while simulated E2E is 90.0
                next_state = NetworkState(
                    timestamp_ms=1000 + (i + 1) * 20,
                    latitude=43.560,
                    longitude=1.467,
                    pc5_latency_ms=20.0,
                    pc5_pdr=0.99,
                )
                api_instance.report_outcome(
                    TransmissionOutcome(
                        timestamp_ms=1000 + (i + 1) * 20,
                        rat_used=RATType.PC5,
                        packet_size_bytes=1024,
                        actual_latency_ms=90.0,
                        delivered=True,
                        network_state=next_state,
                    )
                )

        assert "y_lat" in captured
        # Normalized target must correspond to link-level 20.0 ms (0.2 for PC5 [0, 100]), not 90.0 ms (0.9)
        expected_norm = api_instance.latency_scalers["pc5"].transform([[20.0]])[0, 0]
        np.testing.assert_allclose(captured["y_lat"], expected_norm, atol=1e-5)


class TestJointController:
    """Tests for JointController orchestration."""

    @pytest.fixture
    def mock_rat_selector(self):
        """Create a mock RAT selector."""
        mock = Mock()
        mock.select_rat.return_value = RATDecision(
            selected_rat=RATType.PC5,
            confidence=0.9,
            predicted_latency_ms=10.0,
            predicted_pdr=0.99,
            all_predictions={RATType.PC5: (10.0, 0.99)},
            model_type="lstm",
        )
        return mock

    @pytest.fixture
    def mock_queue_sim(self):
        """Create a mock queue simulator."""
        mock = Mock()
        mock.get_queue_context.return_value = QueueContext(
            queue_depth=10,
            avg_packet_size_bytes=800,
            urgency_level=0.5,
            recent_pdr_trend=0.0,
            target_latency_ms=50.0,
            target_pdr=0.99,
        )
        mock.decide_packet_size.return_value = PacketSizeDecision(
            packet_size_bytes=1000,
            fragment_count=1,
            priority_level=4,
            send_rate_hz=50.0,
        )
        return mock

    def test_joint_controller_creation(self, mock_rat_selector):
        """JointController should be created with RAT selector."""
        from selection.api import JointController

        controller = JointController(mock_rat_selector)

        assert controller.rat_selector == mock_rat_selector
        assert controller.queue_sim is None

    def test_joint_controller_with_queue_sim(self, mock_rat_selector, mock_queue_sim):
        """JointController should accept queue simulator."""
        from selection.api import JointController

        controller = JointController(mock_rat_selector, mock_queue_sim)

        assert controller.queue_sim == mock_queue_sim

    def test_process_transmission_without_queue_sim(self, mock_rat_selector):
        """process_transmission should work without queue simulator."""
        from selection.api import JointController

        controller = JointController(mock_rat_selector)

        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )

        rat_decision, packet_decision = controller.process_transmission(state)

        assert rat_decision is not None
        assert packet_decision is None
        mock_rat_selector.select_rat.assert_called_once()

    def test_process_transmission_with_queue_sim(
        self, mock_rat_selector, mock_queue_sim
    ):
        """process_transmission should coordinate with queue simulator."""
        from selection.api import JointController

        controller = JointController(mock_rat_selector, mock_queue_sim)

        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )

        rat_decision, packet_decision = controller.process_transmission(state)

        assert rat_decision is not None
        assert packet_decision is not None
        mock_queue_sim.get_queue_context.assert_called_once()
        mock_queue_sim.decide_packet_size.assert_called_once_with(
            rat_decision, state.timestamp_ms / 1000.0
        )

    def test_joint_controller_with_real_queue_simulator_multiple_steps(
        self, mock_rat_selector
    ):
        """JointController + real QueueSimulator must not raise TypeError once pdr_history is populated."""
        from selection.api import JointController
        from queuesim.queue_simulator import QueueSimulator

        qsim = QueueSimulator(base_packet_size=1024, enable_dtmc=True)
        controller = JointController(mock_rat_selector, qsim)

        for step in range(5):
            state = NetworkState(
                timestamp_ms=1000 + step * 50,
                latitude=43.560,
                longitude=1.467,
                pc5_latency_ms=10.0,
                pc5_pdr=0.99,
            )
            rat_dec, pkt_dec = controller.process_transmission(state)
            assert rat_dec.selected_rat == RATType.PC5
            assert pkt_dec is not None and pkt_dec.packet_size_bytes >= 1024
            controller.report_outcome(
                TransmissionOutcome(
                    timestamp_ms=state.timestamp_ms,
                    rat_used=rat_dec.selected_rat,
                    packet_size_bytes=pkt_dec.packet_size_bytes,
                    actual_latency_ms=10.0,
                    delivered=True,
                    network_state=state,
                )
            )

    def test_report_outcome_to_both(self, mock_rat_selector, mock_queue_sim):
        """report_outcome should report to both RAT selector and queue sim."""
        from selection.api import JointController

        controller = JointController(mock_rat_selector, mock_queue_sim)

        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )
        outcome = TransmissionOutcome(
            timestamp_ms=1699999999100,
            rat_used=RATType.PC5,
            packet_size_bytes=800,
            actual_latency_ms=11.0,
            delivered=True,
            network_state=state,
        )

        controller.report_outcome(outcome)

        mock_rat_selector.report_outcome.assert_called_once_with(outcome)
        mock_queue_sim.update_pdr_estimate.assert_called_once_with(outcome)


class TestConfidenceComputation:
    """Tests for confidence score computation."""

    @pytest.fixture
    def api_instance(self):
        """Create API instance with mocked model loading."""
        with patch("selection.api.get_latest_model") as mock_get, patch(
            "selection.api.load_torch_model"
        ) as mock_load:
            mock_get.return_value = None
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    def test_confidence_unavailable_rat(self, api_instance):
        """UNAVAILABLE RAT should have zero confidence."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
        )

        confidence = api_instance._compute_confidence(RATType.UNAVAILABLE, {}, state)

        assert confidence == 0.0

    def test_confidence_with_high_pdr(self, api_instance):
        """High PDR predictions should increase confidence."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            pc5_pdr=0.995,
        )

        all_predictions = {
            RATType.PC5: (10.0, 0.999),  # High PDR
        }

        confidence = api_instance._compute_confidence(
            RATType.PC5, all_predictions, state
        )

        # Confidence should be relatively high
        assert confidence > 0.5

    def test_confidence_bounded_0_to_1(self, api_instance):
        """Confidence should always be between 0 and 1."""
        state = NetworkState(
            timestamp_ms=1699999999000,
            latitude=43.560,
            longitude=1.467,
            pc5_pdr=0.5,  # Low actual PDR
        )

        # Various prediction scenarios
        for pdr in [0.0, 0.5, 0.99, 1.0]:
            all_predictions = {RATType.PC5: (10.0, pdr)}
            confidence = api_instance._compute_confidence(
                RATType.PC5, all_predictions, state
            )
            assert 0.0 <= confidence <= 1.0


class TestContentionFallbackGuard:
    """Regression tests: contention fallback must not pick unavailable or overloaded 5G."""

    def _make_low_pdr_api(self):
        with patch("selection.api.get_latest_model", return_value=None):
            from selection.api import RATSelectionAPI

            api = RATSelectionAPI(model_type="lstm")

        def _stub(lat_norm, pdr_val):
            m = Mock()
            m.predict.return_value = [
                np.array([[lat_norm]], dtype=np.float32),
                np.array([[pdr_val]], dtype=np.float32),
            ]
            return m

        api.models = {
            "dsrc": _stub(0.2, 0.90),
            "pc5": _stub(0.2, 0.95),
            "5g": _stub(0.3, 0.80),
        }
        return api

    def test_contention_fallback_skips_unavailable_5g(self):
        """When 5G actual_pdr == 0.0 (outage), fallback must NOT blindly select 5G."""
        api = self._make_low_pdr_api()
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=10.0,
            dsrc_pdr=0.95,
            dsrc_rsrp_1=-80.0,
            dsrc_rsrp_2=-82.0,
            pc5_latency_ms=12.0,
            pc5_pdr=0.96,
            fiveg_latency_ms=25.0,
            fiveg_pdr=0.0,  # 5G total outage!
            fiveg_sinr=-5.0,
            fiveg_rsrp=-125.0,
        )
        contention_ctx = {
            RATType.DSRC: (2, 0.2),
            RATType.PC5: (2, 0.2),
            RATType.FiveG: (2, 0.1),
        }

        decision = api.select_rat(state, contention_context=contention_ctx)
        assert decision.selected_rat != RATType.FiveG
        assert decision.selected_rat in (RATType.PC5, RATType.DSRC)

    def test_contention_fallback_skips_overloaded_5g(self):
        """When 5G utilization > 1.0 (overloaded), fallback should pick best available effective PDR."""
        api = self._make_low_pdr_api()
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=10.0,
            dsrc_pdr=0.95,
            dsrc_rsrp_1=-80.0,
            dsrc_rsrp_2=-82.0,
            pc5_latency_ms=12.0,
            pc5_pdr=0.96,
            fiveg_latency_ms=25.0,
            fiveg_pdr=0.98,
            fiveg_sinr=20.0,
            fiveg_rsrp=-90.0,
        )
        # 5G is overloaded (util=2.5 -> effective PDR = 0.80 / 2.5 = 0.32),
        # while PC5 has low load (effective PDR ~0.95)
        contention_ctx = {
            RATType.DSRC: (2, 0.2),
            RATType.PC5: (2, 0.1),
            RATType.FiveG: (50, 2.5),
        }

        decision = api.select_rat(state, contention_context=contention_ctx)
        assert decision.selected_rat == RATType.PC5


class TestSelectRatOpportunistic:
    """Tests for select_rat_opportunistic threshold, missing latency, and fallback."""

    @pytest.fixture
    def api_instance(self):
        with patch("selection.api.get_latest_model", return_value=None):
            from selection.api import RATSelectionAPI

            return RATSelectionAPI(model_type="lstm")

    def test_uses_centralized_opportunistic_threshold_by_default(self, api_instance):
        """Default threshold comes from config.OPPORTUNISTIC_PDR_THRESHOLD (0.05)."""
        assert api_instance.opportunistic_pdr_threshold == OPPORTUNISTIC_PDR_THRESHOLD
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=5.0,
            dsrc_pdr=0.20,  # > 0.05 (previously rejected by hardcoded 0.5)
            pc5_latency_ms=10.0,
            pc5_pdr=0.0,
            fiveg_latency_ms=20.0,
            fiveg_pdr=0.95,
        )
        decision = api_instance.select_rat_opportunistic(state)
        assert decision.selected_rat == RATType.DSRC

    def test_opportunistic_threshold_configurable_for_95_and_99_runs(
        self, api_instance
    ):
        """Changing opportunistic_pdr via set_thresholds controls viability cleanly."""
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=5.0,
            dsrc_pdr=0.96,  # passes 0.95, fails 0.99
            pc5_latency_ms=10.0,
            pc5_pdr=0.995,  # passes both
            fiveg_latency_ms=20.0,
            fiveg_pdr=0.995,
        )
        api_instance.set_thresholds(opportunistic_pdr=0.95)
        dec_95 = api_instance.select_rat_opportunistic(state)
        assert dec_95.selected_rat == RATType.DSRC

        api_instance._previous_rat = RATType.FiveG
        api_instance.set_thresholds(opportunistic_pdr=0.99)
        dec_99 = api_instance.select_rat_opportunistic(state)
        assert dec_99.selected_rat == RATType.PC5

    def test_missing_latency_does_not_win_over_finite_latency(self, api_instance):
        """A RAT with None latency must default to inf, not 0.0 ms."""
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=None,  # missing latency
            dsrc_pdr=0.98,
            pc5_latency_ms=12.0,
            pc5_pdr=0.98,
            fiveg_latency_ms=20.0,
            fiveg_pdr=0.98,
        )
        decision = api_instance.select_rat_opportunistic(state)
        assert decision.selected_rat == RATType.PC5

    def test_all_zero_pdr_returns_unavailable(self, api_instance):
        """All-zero PDR must return UNAVAILABLE cleanly."""
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=5.0,
            dsrc_pdr=0.0,
            pc5_latency_ms=8.0,
            pc5_pdr=0.0,
            fiveg_latency_ms=15.0,
            fiveg_pdr=0.0,
        )
        decision = api_instance.select_rat_opportunistic(state)
        assert decision.selected_rat == RATType.UNAVAILABLE

    def test_fallback_selects_viable_v2x_when_previous_and_5g_drop(self, api_instance):
        """When sticky RAT drops and 5G is below threshold, pick remaining viable RAT."""
        api_instance.set_thresholds(opportunistic_pdr=0.95)
        api_instance._previous_rat = RATType.DSRC
        state = NetworkState(
            timestamp_ms=1000,
            latitude=43.56,
            longitude=1.467,
            dsrc_latency_ms=5.0,
            dsrc_pdr=0.50,  # dropped below 0.95
            pc5_latency_ms=9.0,
            pc5_pdr=0.98,  # viable
            fiveg_latency_ms=20.0,
            fiveg_pdr=0.80,  # also below 0.95
        )
        decision = api_instance.select_rat_opportunistic(state)
        assert decision.selected_rat == RATType.PC5
