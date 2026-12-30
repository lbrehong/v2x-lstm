"""
RAT Selection API for Queue Simulator Integration.

This module provides the RATSelectionAPI class that wraps existing RAT selection
functionality and exposes it through a clean API interface for integration with
an external packet queue simulator.

Architecture:
    - RAT Selection (This Project): Decides WHICH network to use (strategic layer)
    - Queue Simulator (External): Decides HOW to size packets (tactical layer)
"""

from typing import Optional, Dict, Tuple, List
import numpy as np

from api_types import (
    RATType,
    NetworkState,
    QueueContext,
    RATDecision,
    PacketSizeDecision,
    TransmissionOutcome,
)
from config import (
    MODEL_DIR,
    TIMESTEPS,
    LATENCY_BOUNDS,
    MIN_SINR_5G,
    MIN_RSRP_5G,
    MIN_RSRP_DSRC,
    PDR_RELIABILITY_THRESHOLD,
    PDR_AVAILABILITY_THRESHOLD,
    OPPORTUNISTIC_PDR_THRESHOLD,
    LATENCY_TIE_MARGIN_MS,
    PACKET_SIZE_BOUNDS,
    get_tx_interval_ms,
    create_gps_scaler,
    create_latency_scaler,
    create_sinr_5g_scaler,
    create_rsrp_5g_scaler,
    create_rsrp_dsrc_scaler,
)
from queuesim.phy_layer import compute_contention_qos
from utils import get_latest_model
from learning.model_torch import load_torch_model, fit_torch, evaluate_torch


_RAT_PAIRS = (
    ("dsrc", RATType.DSRC),
    ("pc5", RATType.PC5),
    ("5g", RATType.FiveG),
)


def _scale_1d(scaler, value: float) -> float:
    """Fast scalar equivalent of MinMaxScaler(clip=True).transform([[value]])[0][0]."""
    scaled = float(value) * float(scaler.scale_[0]) + float(scaler.min_[0])
    return 0.0 if scaled < 0.0 else (1.0 if scaled > 1.0 else scaled)


def _inv_scale_1d(scaler, value: float) -> float:
    """Fast scalar equivalent of MinMaxScaler.inverse_transform([[value]])[0][0]."""
    return (float(value) - float(scaler.min_[0])) / float(scaler.scale_[0])


def _scale_gps(scaler, latitude: float, longitude: float) -> Tuple[float, float]:
    """Fast scalar equivalent of 2D GPS MinMaxScaler(clip=True).transform([[lat, lon]])[0]."""
    lat_s = float(latitude) * float(scaler.scale_[0]) + float(scaler.min_[0])
    lon_s = float(longitude) * float(scaler.scale_[1]) + float(scaler.min_[1])
    lat_s = 0.0 if lat_s < 0.0 else (1.0 if lat_s > 1.0 else lat_s)
    lon_s = 0.0 if lon_s < 0.0 else (1.0 if lon_s > 1.0 else lon_s)
    return lat_s, lon_s


def _value_or_default(value: Optional[float], default: float) -> float:
    """Return value as float if present and not NaN, otherwise default."""
    if value is None:
        return default
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return default
    return float(value)


class RATSelectionAPI:
    """
    API for RAT selection with queue-aware decision support.

    This class wraps the existing RAT selection logic and provides a clean
    interface for integration with an external packet queue simulator.

    Attributes:
        model_type: RNN architecture type ('lstm', 'gru', 'rnn')
        models: Dictionary of loaded PyTorch models {rat: model}
        gps_scaler: Scaler for GPS coordinate normalization
        latency_scaler: Scaler for latency value normalization
        outcome_buffer: Buffer for transmission outcomes awaiting retraining
        pdr_threshold: PDR reliability threshold for RAT selection
        pdr_availability: Minimum PDR to consider RAT available
        latency_margin: Latency tie-breaking margin in ms
    """

    def __init__(
        self,
        model_type: str = "lstm",
        model_dir: str = MODEL_DIR,
        device: str = "cpu",
    ):
        """
        Initialize the RAT Selection API.

        Args:
            model_type: RNN model architecture ('lstm', 'gru', 'rnn')
            model_dir: Directory containing saved model files
            device: PyTorch device for loaded models (default: 'cpu' for low-latency
                single-sample inference; pass 'auto', 'cuda', or 'mps' to override)
        """
        self.model_type = model_type
        self.model_dir = model_dir
        self.device = device
        self.models: Dict[str, object] = {}
        self.gps_scaler = create_gps_scaler()
        self.latency_scaler = create_latency_scaler()  # global fallback
        self.latency_scalers = {
            rat: create_latency_scaler(rat) for rat in ("5g", "pc5", "dsrc")
        }
        self.sinr_5g_scaler = create_sinr_5g_scaler()
        self.rsrp_5g_scaler = create_rsrp_5g_scaler()
        self.rsrp_dsrc_scaler = create_rsrp_dsrc_scaler()

        # Configurable thresholds
        self.pdr_threshold = PDR_RELIABILITY_THRESHOLD
        self.pdr_availability = PDR_AVAILABILITY_THRESHOLD
        self.opportunistic_pdr_threshold = OPPORTUNISTIC_PDR_THRESHOLD
        self.latency_margin = LATENCY_TIE_MARGIN_MS

        # Outcome buffer for incremental learning
        self.outcome_buffer: List[TransmissionOutcome] = []
        self._outcome_sequences: List[Optional[np.ndarray]] = []
        self.retrain_interval = 500
        self.min_retrain_samples = 50

        # Opportunistic: previous RAT for sticky policy
        self._previous_rat: RATType = RATType.FiveG

        # Sequence history and latest full causal sequence per RAT
        self._history: Dict[str, List[np.ndarray]] = {
            "dsrc": [],
            "pc5": [],
            "5g": [],
        }
        self._last_sequences: Dict[str, Optional[np.ndarray]] = {
            "dsrc": None,
            "pc5": None,
            "5g": None,
        }

        # Load models
        self._load_models()

    def _load_models(self) -> None:
        """Load all RAT PyTorch models for the specified model type."""
        for rat in ["dsrc", "pc5", "5g"]:
            model_path = get_latest_model(self.model_type, rat, self.model_dir)
            if model_path:
                self.models[rat] = load_torch_model(model_path, device=self.device)
                print(f"Loaded {self.model_type} model for {rat}")
            else:
                print(f"Warning: No model found for {self.model_type}_{rat}")

    def _state_to_features(self, state: NetworkState, rat: str) -> np.ndarray:
        """
        Convert NetworkState to feature array for a specific RAT.

        Args:
            state: Current network state
            rat: RAT type ('dsrc', 'pc5', '5g')

        Returns:
            Numpy array of normalized features
        """
        lat_s, lon_s = _scale_gps(self.gps_scaler, state.latitude, state.longitude)
        lat_scaler = self.latency_scalers.get(rat, self.latency_scaler)

        if rat == "5g":
            # Features: lat, lon, latency, sinr, rsrp, pdr
            latency = _value_or_default(state.fiveg_latency_ms, LATENCY_BOUNDS["5g"][1])
            sinr = _value_or_default(state.fiveg_sinr, MIN_SINR_5G)
            rsrp = _value_or_default(state.fiveg_rsrp, MIN_RSRP_5G)
            pdr = max(0.0, min(1.0, _value_or_default(state.fiveg_pdr, 0.0)))
            return np.array(
                [
                    lat_s,
                    lon_s,
                    _scale_1d(lat_scaler, latency),
                    _scale_1d(self.sinr_5g_scaler, sinr),
                    _scale_1d(self.rsrp_5g_scaler, rsrp),
                    pdr,
                ]
            )

        elif rat == "pc5":
            # Features: lat, lon, latency, pdr
            latency = _value_or_default(state.pc5_latency_ms, LATENCY_BOUNDS["pc5"][1])
            pdr = max(0.0, min(1.0, _value_or_default(state.pc5_pdr, 0.0)))
            return np.array([lat_s, lon_s, _scale_1d(lat_scaler, latency), pdr])

        elif rat == "dsrc":
            # Features: lat, lon, rsrp_1, rsrp_2, latency, pdr
            rsrp_1 = _value_or_default(state.dsrc_rsrp_1, MIN_RSRP_DSRC)
            rsrp_2 = _value_or_default(state.dsrc_rsrp_2, MIN_RSRP_DSRC)
            latency = _value_or_default(
                state.dsrc_latency_ms, LATENCY_BOUNDS["dsrc"][1]
            )
            pdr = max(0.0, min(1.0, _value_or_default(state.dsrc_pdr, 0.0)))
            return np.array(
                [
                    lat_s,
                    lon_s,
                    _scale_1d(self.rsrp_dsrc_scaler, rsrp_1),
                    _scale_1d(self.rsrp_dsrc_scaler, rsrp_2),
                    _scale_1d(lat_scaler, latency),
                    pdr,
                ]
            )

        else:
            raise ValueError(f"Unknown RAT: {rat}")

    def _build_sequence(
        self, state: NetworkState, rat: str, update_history: bool = True
    ) -> np.ndarray:
        """
        Build input sequence for model prediction.

        Maintains a sliding window of features for each RAT to enable
        sequence-based predictions. Uses edge-padding (repeating the earliest
        observed vector) during warm-up (< TIMESTEPS) so inputs stay in-distribution.

        Args:
            state: Current network state
            rat: RAT type
            update_history: If True (default), append *state* to internal history.
                Pass False to re-evaluate the current history without duplicating
                the latest timestep (e.g. Phase 2.5 contention re-selection).

        Returns:
            Input sequence array of shape (1, TIMESTEPS, num_features)
        """
        if update_history:
            features = self._state_to_features(state, rat)
            self._history[rat].append(features)
            if len(self._history[rat]) > TIMESTEPS:
                self._history[rat] = self._history[rat][-TIMESTEPS:]
            history = self._history[rat]
        else:
            history = self._history[rat]
            if not history:
                history = [self._state_to_features(state, rat)]

        # Edge-pad warm-up steps with earliest observed feature vector
        if len(history) < TIMESTEPS:
            padding_count = TIMESTEPS - len(history)
            sequence = np.array([history[0]] * padding_count + history)
        else:
            sequence = np.array(history)

        return sequence.reshape(1, TIMESTEPS, -1)

    def get_predictions(
        self,
        state: NetworkState,
        update_history: bool = True,
    ) -> Dict[RATType, Tuple[float, float]]:
        """
        Get (latency, pdr) predictions for all RATs.

        Args:
            state: Current network state
            update_history: If True (default), append *state* to per-RAT history
                before predicting.

        Returns:
            Dictionary mapping RATType to (predicted_latency, predicted_pdr)
        """
        predictions = {}

        for rat_str, rat_enum in _RAT_PAIRS:
            if rat_str not in self.models:
                continue

            model = self.models[rat_str]
            sequence = self._build_sequence(
                state, rat_str, update_history=update_history
            )
            if len(self._history[rat_str]) >= TIMESTEPS:
                self._last_sequences[rat_str] = sequence[0].copy()

            pred = model.predict(sequence, verbose=0)
            pred_latency = max(0.0, min(1.0, float(pred[0].flatten()[0])))
            lat_scaler = self.latency_scalers.get(rat_str, self.latency_scaler)
            pred_latency = _inv_scale_1d(lat_scaler, pred_latency)
            pred_pdr = max(0.0, min(1.0, float(pred[1].flatten()[0])))

            predictions[rat_enum] = (pred_latency, pred_pdr)

        return predictions

    def _compute_confidence(
        self,
        selected_rat: RATType,
        all_predictions: Dict[RATType, Tuple[float, float]],
        state: NetworkState,
    ) -> float:
        """
        Compute confidence score for RAT selection.

        Confidence is based on:
        - PDR margin above threshold
        - Latency margin vs alternatives
        - Data availability for the selected RAT

        Args:
            selected_rat: The selected RAT
            all_predictions: Predictions for all RATs
            state: Current network state

        Returns:
            Confidence score between 0.0 and 1.0
        """
        if selected_rat == RATType.UNAVAILABLE:
            return 0.0

        pred_lat, pred_pdr = all_predictions.get(selected_rat, (float("inf"), 0.0))

        # PDR-based confidence (0.5 weight)
        pdr_margin = pred_pdr - self.pdr_threshold
        pdr_confidence = min(1.0, max(0.0, 0.5 + pdr_margin * 5))

        # Latency-based confidence (0.3 weight)
        other_latencies = [
            lat
            for rat, (lat, pdr) in all_predictions.items()
            if rat != selected_rat and pdr >= self.pdr_threshold
        ]
        if other_latencies:
            best_alternative = min(other_latencies)
            latency_margin = best_alternative - pred_lat
            latency_confidence = min(1.0, max(0.0, 0.5 + latency_margin / 10))
        else:
            latency_confidence = 1.0

        # Data availability confidence (0.2 weight)
        actual_pdr = self._get_actual_pdr(state, selected_rat)
        availability_confidence = (
            1.0
            if actual_pdr is not None and actual_pdr > self.pdr_availability
            else 0.5
        )

        return (
            0.5 * pdr_confidence
            + 0.3 * latency_confidence
            + 0.2 * availability_confidence
        )

    def _get_actual_pdr(self, state: NetworkState, rat: RATType) -> Optional[float]:
        """Get actual PDR from network state for a specific RAT."""
        if rat == RATType.DSRC:
            return state.dsrc_pdr
        elif rat == RATType.PC5:
            return state.pc5_pdr
        elif rat == RATType.FiveG:
            return state.fiveg_pdr
        return None

    def _get_actual_latency(self, state: NetworkState, rat: RATType) -> Optional[float]:
        """Get actual link-level latency from network state for a specific RAT."""
        if rat == RATType.DSRC:
            return state.dsrc_latency_ms
        elif rat == RATType.PC5:
            return state.pc5_latency_ms
        elif rat == RATType.FiveG:
            return state.fiveg_latency_ms
        return None

    def _recommend_packet_size(
        self, selected_rat: RATType, predicted_pdr: float
    ) -> Optional[int]:
        """
        Recommend maximum packet size based on RAT and predicted PDR.

        Uses a conservative approach: lower PDR predictions result in
        smaller recommended packet sizes.

        Args:
            selected_rat: The selected RAT
            predicted_pdr: Predicted PDR for the selected RAT

        Returns:
            Recommended max packet size in bytes, or None if no recommendation
        """
        if selected_rat == RATType.UNAVAILABLE:
            return None

        bounds = PACKET_SIZE_BOUNDS.get(selected_rat.value, {"min": 100, "max": 1400})
        min_size = bounds["min"]
        max_size = bounds["max"]

        # Scale packet size recommendation based on PDR
        # High PDR (>0.99) -> max size
        # Low PDR (<0.85) -> min size
        if predicted_pdr >= 0.99:
            return max_size
        elif predicted_pdr <= 0.85:
            return min_size
        else:
            # Linear interpolation
            ratio = (predicted_pdr - 0.85) / (0.99 - 0.85)
            return int(min_size + ratio * (max_size - min_size))

    def select_rat(
        self,
        state: NetworkState,
        queue_context: Optional[QueueContext] = None,
        contention_context: Optional[Dict[RATType, Tuple[int, float]]] = None,
        tx_interval_ms: Optional[int] = None,
        update_history: bool = True,
    ) -> RATDecision:
        """
        Select optimal RAT based on state and optional queue context.

        Implements a reliability-first, latency-optimized selection algorithm:
        1. Get predictions for all RATs
        2. Apply contention correction (PDR & latency) if context provided
        3. Filter by PDR reliability threshold
        4. Select lowest latency among qualified RATs
        5. Apply queue-aware adjustments if context provided

        Args:
            state: Current network state with measurements
            queue_context: Optional queue state for queue-aware selection
            contention_context: Optional dict mapping RATType to
                (n_vehicles, utilization) for contention-adjusted filtering
            tx_interval_ms: Optional TX interval override in ms
            update_history: If True (default), append *state* to per-RAT history.
                Pass False to re-score without duplicating the latest timestep.

        Returns:
            RATDecision with selected RAT and predictions
        """
        # Get predictions for all RATs
        all_predictions = self.get_predictions(state, update_history=update_history)

        # Build options list: (rat_enum, effective_latency, effective_pdr, actual_pdr)
        # effective_* = contention-corrected if context provided, else raw predictions
        options = []
        for rat_str, rat_enum in _RAT_PAIRS:
            if rat_enum in all_predictions:
                pred_lat, pred_pdr = all_predictions[rat_enum]
                actual_pdr = self._get_actual_pdr(state, rat_enum)

                effective_lat = pred_lat
                effective_pdr = pred_pdr
                if contention_context and rat_enum in contention_context:
                    n_veh, util = contention_context[rat_enum]
                    effective_pdr, effective_lat = compute_contention_qos(
                        pred_pdr,
                        pred_lat,
                        util,
                        rat_enum,
                        n_veh,
                        tx_interval_ms=tx_interval_ms,
                    )

                options.append((rat_enum, effective_lat, effective_pdr, actual_pdr))

        if not options:
            return RATDecision(
                selected_rat=RATType.UNAVAILABLE,
                confidence=0.0,
                predicted_latency_ms=float("inf"),
                predicted_pdr=0.0,
                all_predictions=all_predictions,
                model_type=self.model_type,
            )

        # Adjust thresholds based on queue context
        pdr_threshold = self.pdr_threshold
        if queue_context:
            # High urgency -> accept slightly lower PDR
            if queue_context.urgency_level > 0.7:
                pdr_threshold = max(0.95, pdr_threshold - 0.02)
            # Declining PDR trend -> be more conservative
            if queue_context.recent_pdr_trend < -0.3:
                pdr_threshold = min(0.999, pdr_threshold + 0.005)

        # Filter by PDR threshold (uses effective_pdr which may be contention-corrected)
        valid_options = [opt for opt in options if opt[2] >= pdr_threshold]

        if not valid_options:
            # When contention context is active, prefer 5G (scheduled access,
            # contention-free) as safe fallback — low predicted PDR early in
            # the simulation is a model warm-up artifact, not a real signal.
            if contention_context:
                fiveg_opt = next(
                    (opt for opt in options if opt[0] == RATType.FiveG),
                    None,
                )
                fiveg_util = contention_context.get(RATType.FiveG, (0, 0.0))[1]
                fiveg_viable = (
                    fiveg_opt is not None
                    and fiveg_util <= 1.0
                    and (fiveg_opt[3] is None or fiveg_opt[3] >= self.pdr_availability)
                )
                if fiveg_viable:
                    selected_rat = RATType.FiveG
                else:
                    # 5G missing, unavailable, or overloaded — fall through to generic fallback
                    keep = [
                        opt
                        for opt in options
                        if opt[3] is not None and opt[3] >= self.pdr_availability
                    ]
                    selected_rat = (
                        max(keep, key=lambda x: x[2])[0]
                        if keep
                        else RATType.UNAVAILABLE
                    )
            else:
                # Original fallback (no contention context — single vehicle)
                keep = [
                    opt
                    for opt in options
                    if opt[3] is not None and opt[3] >= self.pdr_availability
                ]
                if keep:
                    best = max(keep, key=lambda x: x[2])
                    selected_rat = best[0]
                elif options:
                    fiveg_opt = next(
                        (opt for opt in options if opt[0] == RATType.FiveG),
                        None,
                    )
                    if fiveg_opt and (
                        fiveg_opt[3] is None or fiveg_opt[3] >= self.pdr_availability
                    ):
                        selected_rat = RATType.FiveG
                    else:
                        selected_rat = RATType.UNAVAILABLE
                else:
                    selected_rat = RATType.UNAVAILABLE
        else:
            # Select lowest latency
            valid_options.sort(key=lambda x: x[1])
            best_latency = valid_options[0][1]
            selected_rat = valid_options[0][0]

            # Gather all options within margin of the best, then apply priority
            tied = [
                opt
                for opt in valid_options
                if abs(opt[1] - best_latency) < self.latency_margin
            ]
            priority = {RATType.FiveG: 0, RATType.PC5: 1, RATType.DSRC: 2}
            selected_rat = min(tied, key=lambda opt: priority.get(opt[0], 99))[0]

        # Get predictions for selected RAT
        if selected_rat in all_predictions:
            pred_lat, pred_pdr = all_predictions[selected_rat]
        else:
            pred_lat, pred_pdr = float("inf"), 0.0

        # Compute confidence
        confidence = self._compute_confidence(selected_rat, all_predictions, state)

        # Recommend packet size
        recommended_size = self._recommend_packet_size(selected_rat, pred_pdr)

        return RATDecision(
            selected_rat=selected_rat,
            confidence=confidence,
            predicted_latency_ms=pred_lat,
            predicted_pdr=pred_pdr,
            all_predictions=all_predictions,
            recommended_max_packet_size=recommended_size,
            model_type=self.model_type,
        )

    def select_rat_opportunistic(
        self,
        state: NetworkState,
    ) -> RATDecision:
        """
        Select RAT using reactive/opportunistic logic — no model inference.

        Uses actual observed metrics from NetworkState with a sticky policy
        to reduce handovers. Mirrors the opportunistic_best_rat algorithm
        from rat_selection.py.

        Algorithm:
            1. Filter RATs with actual PDR > opportunistic_pdr_threshold
               (default: config.OPPORTUNISTIC_PDR_THRESHOLD)
            2. If on 5G and V2X available, switch to lowest latency
            3. Sticky: stay on current RAT if still viable
            4. Fall back to 5G if viable, else lowest-latency viable RAT

        Args:
            state: Current network state with measurements

        Returns:
            RATDecision with actual (not predicted) values
        """
        # Build options from actual observed metrics: (rat_str, rat_enum, latency, pdr)
        options = []
        for rat_str, rat_enum, lat_val, pdr_val in [
            ("dsrc", RATType.DSRC, state.dsrc_latency_ms, state.dsrc_pdr),
            ("pc5", RATType.PC5, state.pc5_latency_ms, state.pc5_pdr),
            ("5g", RATType.FiveG, state.fiveg_latency_ms, state.fiveg_pdr),
        ]:
            latency = _value_or_default(lat_val, float("inf"))
            pdr = _value_or_default(pdr_val, 0.0)
            options.append((rat_str, rat_enum, latency, pdr))

        # Build all_predictions dict with actual values (not model predictions)
        all_predictions: Dict[RATType, Tuple[float, float]] = {
            opt[1]: (opt[2], opt[3]) for opt in options
        }

        threshold = self.opportunistic_pdr_threshold
        valid_options = [opt for opt in options if opt[3] > threshold]

        if not valid_options:
            # Try any with PDR > 0
            keep = [opt for opt in options if opt[3] > 0.0]
            if keep:
                best = min(keep, key=lambda x: x[2])
                selected_rat = best[1]
            else:
                selected_rat = RATType.UNAVAILABLE
        elif len(valid_options) == 1 and valid_options[0][0] == "5g":
            selected_rat = RATType.FiveG
        elif self._previous_rat == RATType.FiveG and any(
            opt[0] in ("dsrc", "pc5") for opt in valid_options
        ):
            # On 5G and V2X available → switch to lowest latency
            best = min(valid_options, key=lambda x: x[2])
            selected_rat = best[1]
        elif any(opt[1] == self._previous_rat for opt in valid_options):
            # Sticky: stay on current RAT
            selected_rat = self._previous_rat
        else:
            fiveg = next((opt for opt in options if opt[0] == "5g"), None)
            if fiveg and fiveg[3] > threshold:
                selected_rat = RATType.FiveG
            else:
                best = min(valid_options, key=lambda x: x[2])
                selected_rat = best[1]

        self._previous_rat = selected_rat

        # Get actual values for selected RAT
        if selected_rat in all_predictions:
            sel_lat, sel_pdr = all_predictions[selected_rat]
        else:
            sel_lat, sel_pdr = float("inf"), 0.0

        return RATDecision(
            selected_rat=selected_rat,
            confidence=1.0,
            predicted_latency_ms=sel_lat,
            predicted_pdr=sel_pdr,
            all_predictions=all_predictions,
            model_type="opportunistic",
        )

    def report_outcome(self, outcome: TransmissionOutcome) -> None:
        """
        Report transmission outcome for model retraining.

        Outcomes are buffered (alongside the active causal sequence when
        ``select_rat`` was called) and models are retrained every N samples.

        Args:
            outcome: The transmission outcome to report
        """
        rat_str = outcome.rat_used.value
        captured_seq = self._last_sequences.get(rat_str)
        if rat_str in self._last_sequences:
            self._last_sequences[rat_str] = None
        self.outcome_buffer.append(outcome)
        self._outcome_sequences.append(captured_seq)

        if len(self.outcome_buffer) >= self.retrain_interval:
            self._retrain_models()
            self.outcome_buffer = []
            self._outcome_sequences = []

    def _retrain_models(self) -> None:
        """Trigger causal PyTorch online retraining with buffered outcomes.

        Uses captured pre-step causal sequences when outcomes follow live
        ``select_rat`` calls; otherwise builds sliding windows only within
        contiguous same-RAT runs (never stitching across RAT switches or large
        timestamp gaps). Prefers link-level observed latency from
        ``network_state`` over simulated E2E latency, runs 1 epoch of
        ``fit_torch(..., clip_grad_norm=1.0)``, and rolls back weights if
        post-update loss spikes by more than 2x.
        """
        indexed_by_rat: Dict[
            str, List[Tuple[int, TransmissionOutcome, Optional[np.ndarray]]]
        ] = {
            "dsrc": [],
            "pc5": [],
            "5g": [],
        }
        seqs = (
            self._outcome_sequences
            if len(self._outcome_sequences) == len(self.outcome_buffer)
            else [None] * len(self.outcome_buffer)
        )
        for idx, (outcome, seq) in enumerate(zip(self.outcome_buffer, seqs)):
            rat_str = outcome.rat_used.value
            if rat_str in indexed_by_rat:
                indexed_by_rat[rat_str].append((idx, outcome, seq))

        min_samples = max(self.min_retrain_samples, TIMESTEPS + 2)
        for rat, entries in indexed_by_rat.items():
            if len(entries) < min_samples or rat not in self.models:
                continue

            model = self.models[rat]
            lat_scaler = self.latency_scalers.get(rat, self.latency_scaler)
            rat_enum = RATType.from_string(rat)

            paired_x: List[np.ndarray] = []
            paired_targets: List[TransmissionOutcome] = []
            for _, outcome, seq in entries:
                if seq is not None:
                    paired_x.append(seq)
                    paired_targets.append(outcome)

            if paired_x:
                x_windows = np.asarray(paired_x, dtype=np.float32)
                target_outcomes = paired_targets
            else:
                # Standalone report_outcome() path: split into contiguous same-RAT runs
                max_gap_ms = 10 * get_tx_interval_ms(rat)
                runs: List[List[TransmissionOutcome]] = []
                cur_run: List[TransmissionOutcome] = []
                prev_idx: Optional[int] = None
                prev_ts: Optional[int] = None
                for buf_idx, outcome, _ in entries:
                    ts = outcome.timestamp_ms
                    is_contiguous = (
                        prev_idx is not None
                        and buf_idx == prev_idx + 1
                        and prev_ts is not None
                        and 0 <= (ts - prev_ts) <= max_gap_ms
                    )
                    if not is_contiguous:
                        if cur_run:
                            runs.append(cur_run)
                        cur_run = [outcome]
                    else:
                        cur_run.append(outcome)
                    prev_idx = buf_idx
                    prev_ts = ts
                if cur_run:
                    runs.append(cur_run)

                win_list: List[np.ndarray] = []
                target_outcomes = []
                for run in runs:
                    if len(run) <= TIMESTEPS:
                        continue
                    feats = np.array(
                        [self._state_to_features(o.network_state, rat) for o in run],
                        dtype=np.float32,
                    )
                    for i in range(len(run) - TIMESTEPS):
                        win_list.append(feats[i : i + TIMESTEPS])
                        target_outcomes.append(run[i + TIMESTEPS])

                if not win_list:
                    continue
                x_windows = np.asarray(win_list, dtype=np.float32)

            n_windows = len(target_outcomes)
            y_lat = np.empty(n_windows, dtype=np.float32)
            y_pdr = np.empty(n_windows, dtype=np.float32)
            for i, target_outcome in enumerate(target_outcomes):
                obs_lat = self._get_actual_latency(
                    target_outcome.network_state, rat_enum
                )
                if obs_lat is not None and not (
                    isinstance(obs_lat, (float, np.floating)) and np.isnan(obs_lat)
                ):
                    lat_val = float(obs_lat)
                else:
                    lat_val = _value_or_default(
                        target_outcome.actual_latency_ms,
                        LATENCY_BOUNDS[rat][1],
                    )
                y_lat[i] = _scale_1d(lat_scaler, lat_val)
                obs_pdr = self._get_actual_pdr(target_outcome.network_state, rat_enum)
                if obs_pdr is not None and not (
                    isinstance(obs_pdr, (float, np.floating)) and np.isnan(obs_pdr)
                ):
                    y_pdr[i] = float(np.clip(obs_pdr, 0.0, 1.0))
                else:
                    y_pdr[i] = 1.0 if target_outcome.delivered else 0.0

            y_dict = {"latency_ms": y_lat, "pdr": y_pdr}
            weights_before = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            eval_before = evaluate_torch(model, x_windows, y_dict, batch_size=32)
            loss_before = eval_before["loss"]

            print(
                f"Retraining {self.model_type}_{rat} with {n_windows} causal windows "
                f"(from {len(entries)} outcomes)"
            )
            fit_torch(
                model,
                x_windows,
                y_dict,
                epochs=1,
                batch_size=32,
                validation_split=0.15,
                verbose=0,
                clip_grad_norm=1.0,
            )

            eval_after = evaluate_torch(model, x_windows, y_dict, batch_size=32)
            loss_after = eval_after["loss"]
            if loss_before > 0 and loss_after > loss_before * 2.0:
                model.load_state_dict(weights_before)
                print(
                    f"  WARNING: Rolled back {self.model_type}_{rat}: "
                    f"loss spiked {loss_before:.5f} -> {loss_after:.5f} (>2.0x)"
                )

    def set_thresholds(
        self,
        pdr_reliability: Optional[float] = None,
        pdr_availability: Optional[float] = None,
        latency_tie_margin_ms: Optional[float] = None,
        opportunistic_pdr: Optional[float] = None,
    ) -> None:
        """
        Update selection thresholds dynamically.

        Args:
            pdr_reliability: Minimum PDR for reliable transmission
            pdr_availability: Minimum PDR to consider RAT available
            latency_tie_margin_ms: Latency difference to trigger tie-breaking
            opportunistic_pdr: Minimum observed PDR for opportunistic selection
        """
        if pdr_reliability is not None:
            self.pdr_threshold = pdr_reliability
        if pdr_availability is not None:
            self.pdr_availability = pdr_availability
        if latency_tie_margin_ms is not None:
            self.latency_margin = latency_tie_margin_ms
        if opportunistic_pdr is not None:
            self.opportunistic_pdr_threshold = opportunistic_pdr

    def reset_history(self) -> None:
        """Reset sequence history and cached causal windows for all RATs."""
        for rat in self._history:
            self._history[rat] = []
            self._last_sequences[rat] = None


class JointController:
    """
    Orchestrator for RAT selection and queue simulator integration.

    This class coordinates between the RAT selector and an external
    queue simulator, managing the bidirectional state exchange.

    Attributes:
        rat_selector: RATSelectionAPI instance
        queue_sim: External queue simulator API (duck-typed)
    """

    def __init__(self, rat_selector: RATSelectionAPI, queue_sim=None):
        """
        Initialize the joint controller.

        Args:
            rat_selector: RATSelectionAPI instance for RAT decisions
            queue_sim: Optional queue simulator implementing QueueSimulatorAPI
        """
        self.rat_selector = rat_selector
        self.queue_sim = queue_sim

    def process_transmission(
        self, state: NetworkState
    ) -> Tuple[RATDecision, Optional[PacketSizeDecision]]:
        """
        Main entry point for joint RAT/packet size decisions.

        Workflow:
        1. Get queue context from simulator (if available)
        2. Select RAT (considering queue context)
        3. Decide packet size (considering RAT decision)

        Args:
            state: Current network state

        Returns:
            Tuple of (RATDecision, PacketSizeDecision or None)
        """
        # Get queue context if simulator available
        queue_context = None
        if self.queue_sim is not None:
            queue_context = self.queue_sim.get_queue_context()

        # Make RAT decision
        rat_decision = self.rat_selector.select_rat(state, queue_context)

        # Get packet size decision if simulator available
        packet_decision = None
        if self.queue_sim is not None:
            current_time = state.timestamp_ms / 1000.0
            packet_decision = self.queue_sim.decide_packet_size(
                rat_decision, current_time
            )

        return rat_decision, packet_decision

    def report_outcome(self, outcome: TransmissionOutcome) -> None:
        """
        Report outcome to both RAT selector and queue simulator.

        Args:
            outcome: The transmission outcome to report
        """
        # Report to RAT selector for model retraining
        self.rat_selector.report_outcome(outcome)

        # Report to queue simulator for PDR estimate update
        if self.queue_sim is not None:
            self.queue_sim.update_pdr_estimate(outcome)
