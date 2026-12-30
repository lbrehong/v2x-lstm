"""
Data preprocessing utilities for RAT prediction models.

This module provides functions for:
- Computing rolling PDR from packet timestamps
- Normalizing features with predefined scalers
- Generating LSTM-compatible time series sequences
- Inverse transforming predictions back to original scale
"""

import numpy as np
import pandas as pd
from collections import deque
from tqdm import tqdm

from config import (
    MIN_LAT,
    MIN_LON,
    FEATURE_COLS,
    TARGET_COLS,
    create_all_scalers,
)


def _compute_segment_pdr(
    timestamps: np.ndarray,
    window_size: float,
    dt_sec: float,
    expected_per_window: float,
    normalize_warmup: bool,
) -> np.ndarray:
    """Compute rolling PDR for a single session segment (no backward jumps > window_size)."""
    n = len(timestamps)
    if n == 0:
        return np.zeros(0, dtype=float)

    if n == 1 or np.all(timestamps[1:] >= timestamps[:-1]):
        # Vectorized O(N log N) path for monotonically non-decreasing timestamps
        left_idx = np.searchsorted(timestamps, timestamps - window_size, side="left")
        counts = (np.arange(n) - left_idx + 1).astype(float)
    else:
        # Exact deque path for minor in-session packet reordering (|dt| <= window_size)
        rolling_window = deque()
        counts = np.zeros(n, dtype=float)
        for i, t in enumerate(timestamps):
            while rolling_window and rolling_window[0] < t - window_size:
                rolling_window.popleft()
            rolling_window.append(t)
            counts[i] = len(rolling_window)

    if normalize_warmup:
        # Inclusive elapsed time from session start: [t0, t] spans (t - t0) + dt_sec.
        # Once elapsed + dt_sec >= window_size, expected equals steady-state
        # expected_per_window, so genuine mid-drive outage recovery ramps are preserved.
        elapsed = np.maximum(0.0, timestamps - timestamps[0])
        eff_window = np.minimum(window_size, elapsed + dt_sec)
        expected = eff_window / dt_sec
    else:
        expected = expected_per_window

    return np.minimum(counts / expected, 1.0)


def compute_pdr_rolling(
    df,
    time_column,
    window_size=1,
    packet_interval_ms=20,
    normalize_warmup=True,
):
    """
    Compute rolling Packet Delivery Rate (PDR) based on expected transmission rate.

    PDR is calculated as the ratio of received packets to expected packets
    within a sliding time window. This provides a localized reliability metric
    that accounts for varying network conditions over time.

    Handled timestamp regimes (robust for both legacy captures and clean datasets):
        1. Clean monotonic timestamps: runs as a single O(N log N) vectorized segment
           via ``np.searchsorted``.
        2. Minor in-session packet reordering (backward jump ``|dt| <= window_size``,
           e.g. UDP jitter of tens of ms): kept inside the same session segment and
           evaluated with an exact deque window.
        3. Genuine mid-drive outage recovery (forward gap after the initial
           ``window_size`` prefix): once ``t - t_session_start >= window_size - dt``,
           the denominator equals the full steady-state ``window_size / dt`` so
           post-outage recovery ramps are faithfully preserved.
        4. Concatenated multi-RSU / capture boundaries (backward jump exceeding
           ``window_size``, ``t[i] < t[i - 1] - window_size``): starts a fresh
           session segment so stale future timestamps cannot remain stuck in the
           rolling window and inflate PDR.

    Args:
        df: DataFrame containing received packet data with timestamps
        time_column: Name of the timestamp column (in milliseconds)
        window_size: Size of rolling window in seconds (default: 1)
        packet_interval_ms: Expected interval between transmissions in ms (default: 20)
        normalize_warmup: If True (default), normalize the initial cold-start prefix
            of each session segment (``elapsed < window_size``) by the inclusive
            elapsed window ``min(window_size, elapsed + dt)`` so lossless captures
            do not start with artificial low-PDR ramps. Set False for raw
            fixed-denominator behavior.

    Returns:
        DataFrame with 'pdr' column added (values in [0, 1])

    Note:
        PDR is clamped to 1.0 maximum to handle any timing irregularities.
    """
    if window_size <= 0 or packet_interval_ms <= 0:
        raise ValueError("window_size and packet_interval_ms must be positive")

    # Convert timestamps from milliseconds to seconds
    df["tx_timestamp_sec"] = df[time_column] / 1000

    # Calculate expected packets based on transmission rate
    dt_sec = packet_interval_ms / 1000.0
    expected_packets_per_window = window_size / dt_sec

    timestamps = df["tx_timestamp_sec"].to_numpy(dtype=float)
    n = len(timestamps)

    if n == 0:
        pdr_values = np.zeros(0, dtype=float)
    else:
        # Split sessions ONLY on backward jumps exceeding the full rolling window
        split_indices = np.flatnonzero(np.diff(timestamps) < -window_size) + 1
        boundaries = np.concatenate(([0], split_indices, [n]))
        pdr_values = np.empty(n, dtype=float)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            pdr_values[start:end] = _compute_segment_pdr(
                timestamps[start:end],
                window_size=window_size,
                dt_sec=dt_sec,
                expected_per_window=expected_packets_per_window,
                normalize_warmup=normalize_warmup,
            )

    df["pdr"] = pd.Series(pdr_values, index=df.index)
    return df


def generate_lstm_sequences(
    data, feature_cols, target_cols, seq_length, batch_size=1024
):
    """
    Generate LSTM-compatible sequences in memory-efficient batches.

    Creates sliding window sequences where each sample consists of
    seq_length timesteps of features, with the target being the values
    at the next timestep.

    Example (seq_length=3):
        Input:  [t0, t1, t2] -> Target: t3
        Input:  [t1, t2, t3] -> Target: t4

    Args:
        data: DataFrame with normalized network data
        feature_cols: List of input feature column names
        target_cols: List of target column names (typically ['latency_ms', 'pdr'])
        seq_length: Number of timesteps per input sequence
        batch_size: Number of sequences per batch for memory efficiency (default: 1024)

    Yields:
        Tuple of (x_batch, y_batch) numpy arrays where:
        - x_batch shape: (batch_size, seq_length, n_features)
        - y_batch shape: (batch_size, n_targets)
    """
    num_samples = len(data) - seq_length
    if num_samples <= 0:
        return

    # Extract numpy arrays once and build zero-copy sliding window view
    features = data[feature_cols].to_numpy()
    targets = data[target_cols].to_numpy()
    all_windows = np.lib.stride_tricks.sliding_window_view(
        features[:-1], window_shape=seq_length, axis=0
    ).transpose(0, 2, 1)

    for i in tqdm(
        range(0, num_samples, batch_size),
        desc="Generating sequences",
        unit="batch",
        disable=None,
    ):
        end = min(i + batch_size, num_samples)
        yield np.ascontiguousarray(all_windows[i:end]), targets[
            i + seq_length : end + seq_length
        ]


def preprocess_lstm_input(df, new, rat, target_cols, seq_length, max_gap_ms=None):
    """
    Full preprocessing pipeline for LSTM input preparation.

    Pipeline steps:
        1. Filter to RAT-specific feature columns (retaining timestamps if gap-splitting)
        2. Remove rows with missing values or invalid GPS
        3. Normalize all features using predefined scalers
        4. Generate sliding window sequences for LSTM (splitting on temporal gaps
           when ``max_gap_ms`` is set and ``tx_timestamp_ms`` is available)

    Args:
        df: DataFrame with raw network data (must include PDR column)
        new: Flag indicating new model training (always True in current implementation)
        rat: RAT type identifier ('5g', 'pc5', or 'dsrc')
        target_cols: Target column names, typically ['latency_ms', 'pdr']
        seq_length: Number of timesteps per input sequence (TIMESTEPS constant)
        max_gap_ms: Optional maximum allowed timestamp jump (ms) between consecutive
            rows within a single LSTM window. When provided and ``tx_timestamp_ms``
            is present in ``df``, sequences are split wherever ``|dt| > max_gap_ms``
            so windows never bridge multi-second capture gaps or concatenated
            session jumps while still tolerating minor in-session UDP reordering.
            Defaults to ``None`` (single contiguous sequence over filtered rows).

    Returns:
        Tuple of:
        - X_sequences: Input array of shape (n_samples, seq_length, n_features)
        - y_sequences: Target array of shape (n_samples, n_targets)
        - scalers: Dictionary of fitted scalers for inverse transformation

    Raises:
        ValueError: If RAT type is not recognized
    """
    if rat not in FEATURE_COLS:
        raise ValueError(f"Invalid RAT type: {rat}. Must be '5g', 'pc5', or 'dsrc'.")

    feature_cols = FEATURE_COLS[rat]
    scalers = create_all_scalers(rat)
    gps_scaler = scalers["tx_latitude"]

    use_gap_split = max_gap_ms is not None and "tx_timestamp_ms" in df.columns
    selected_cols = list(feature_cols)
    if use_gap_split and "tx_timestamp_ms" not in selected_cols:
        selected_cols.append("tx_timestamp_ms")

    # Select only the columns needed for this RAT (plus timestamp when gap-splitting)
    df = df[selected_cols].copy()

    # Replace RSRP sentinel values (16383 = modem error) with NaN before dropna
    for rsrp_col in ("rsrp_1", "rsrp_2"):
        if rsrp_col in df.columns:
            df[rsrp_col] = df[rsrp_col].where(df[rsrp_col] <= 0)

    df = df.dropna()

    # Filter out rows with default/invalid GPS coordinates
    df = df[~((df["tx_latitude"] == MIN_LAT) & (df["tx_longitude"] == MIN_LON))]

    timestamps = df["tx_timestamp_ms"].to_numpy(dtype=float) if use_gap_split else None

    # Normalize all features to [0, 1] range using predefined bounds
    # Pass numpy arrays to avoid sklearn feature-name warnings
    gps_flag = False
    for col in feature_cols:
        if col in ("tx_latitude", "tx_longitude"):
            if not gps_flag:
                try:
                    df[["tx_latitude", "tx_longitude"]] = gps_scaler.transform(
                        df[["tx_latitude", "tx_longitude"]].to_numpy()
                    )
                except ValueError:
                    print(
                        "Warning: NaN GPS values detected, skipping GPS normalization"
                    )
                gps_flag = True
        else:
            df[col] = scalers[col].transform(df[[col]].to_numpy())

    # Generate 3D sequences for LSTM: (samples, timesteps, features)
    x_sequences_train, y_sequences_train = [], []
    if new:
        if use_gap_split and len(df) > 0:
            dt = np.diff(timestamps)
            split_indices = np.flatnonzero((dt > max_gap_ms) | (dt < -max_gap_ms)) + 1
            boundaries = np.concatenate(([0], split_indices, [len(df)]))
            segments = [
                df.iloc[start:end]
                for start, end in zip(boundaries[:-1], boundaries[1:])
            ]
        else:
            segments = [df]

        n_expected = sum(max(0, len(seg) - seq_length) for seg in segments)
        print(
            f"Generating {n_expected} sequences for {rat}"
            + (
                f" across {len(segments)} contiguous segment(s)..."
                if use_gap_split
                else "..."
            )
        )
        for seg in segments:
            for x_batch, y_batch in generate_lstm_sequences(
                seg, feature_cols, target_cols, seq_length
            ):
                x_sequences_train.append(x_batch)
                y_sequences_train.append(y_batch)

        if x_sequences_train:
            x_sequences_train = np.concatenate(x_sequences_train, axis=0)
            y_sequences_train = np.concatenate(y_sequences_train, axis=0)
        else:
            x_sequences_train = np.empty((0, seq_length, len(feature_cols)))
            y_sequences_train = np.empty((0, len(target_cols)))

    return np.asarray(x_sequences_train), np.asarray(y_sequences_train), scalers


def inverse_transform(scalers, csv):
    """
    Convert scaled prediction log values back to original units.

    Reads a legacy prediction log CSV containing normalized values (with header
    row) and writes a new file with denormalized values. Note that
    ``automatic_train_torch`` already logs predictions in physical units.

    Args:
        scalers: Dictionary of fitted MinMaxScaler objects
        csv: Path to the prediction log CSV file (with header row)

    Output:
        Creates a new file at '{csv}_scaled' with denormalized values
    """
    log_df = pd.read_csv(csv, header=0)

    # Inverse transform GPS coordinates
    log_df[["latitude", "longitude"]] = scalers["tx_latitude"].inverse_transform(
        log_df[["latitude", "longitude"]]
    )

    # Inverse transform latency values (both predicted and actual)
    log_df["pred_latency"] = scalers["latency_ms"].inverse_transform(
        log_df[["pred_latency"]]
    )
    log_df["actual_latency"] = scalers["latency_ms"].inverse_transform(
        log_df[["actual_latency"]]
    )

    # Inverse transform PDR values
    log_df["pred_pdr"] = scalers["pdr"].inverse_transform(log_df[["pred_pdr"]])
    log_df["actual_pdr"] = scalers["pdr"].inverse_transform(log_df[["actual_pdr"]])

    # MAE and RMSE columns are already in original units — leave as-is

    log_df.to_csv(csv + "_scaled", index=False)
