"""
RAT (Radio Access Technology) selection and analysis module.

This module implements:
- Predictive QoS-based RAT selection algorithm
- Opportunistic (reactive) RAT selection baseline
- Map visualization with Folium
- Performance statistics and histogram generation
- RMSE analysis and comparison tables

Usage:
    python -m selection.rat_selection --input /path/to/csv_folder --model_type all
    python -m selection.rat_selection --input /path/to/csv --mode view
    python -m selection.rat_selection --input /path/to/csv --mode data
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from tabulate import tabulate
import folium

import config
from config import (
    MODEL_DIR,
    TIMESTEPS,
    TARGET_COLS,
    FEATURE_COLS,
    RATS,
    MODELS,
    PDR_RELIABILITY_THRESHOLD,
    PDR_AVAILABILITY_THRESHOLD,
    OPPORTUNISTIC_PDR_THRESHOLD,
    LATENCY_TIE_MARGIN_MS,
    create_all_scalers,
)
from utils import get_latest_model
from learning.model_torch import (
    load_torch_model,
    automatic_train_torch,
    resolve_torch_device,
)
from learning.data_preprocessing import preprocess_lstm_input
from selection.file_integration import process_batch


def grab_gps(df):
    """Extract unique GPS coordinates from dataframe."""
    latitude = df["tx_latitude"]
    longitude = df["tx_longitude"]
    dfr = pd.DataFrame()
    dfr["tx_latitude"] = latitude
    dfr["tx_longitude"] = longitude
    dfr = dfr.drop_duplicates()
    print(f"Loaded {len(dfr)} GPS points")
    return dfr


def _extract_rat_features(data: pd.DataFrame, rat: str, scalers: dict) -> np.ndarray:
    """Extract and scale FEATURE_COLS[rat] from a merged or per-RAT DataFrame.

    Does not mutate ``data``. Forward-fills missing values (e.g. from left-merged
    super_merged rows), then fills any remaining leading NaNs with worst-case
    normalized defaults (1.0 for latency, 0.0 for PDR/signal/GPS).
    """
    feature_cols = FEATURE_COLS[rat]
    n_rows = len(data)
    feat_df = pd.DataFrame(index=data.index)

    for col in feature_cols:
        if col == "tx_latitude":
            src = "tx_latitude" if "tx_latitude" in data.columns else "latitude"
        elif col == "tx_longitude":
            src = "tx_longitude" if "tx_longitude" in data.columns else "longitude"
        elif col == "latency_ms":
            src = (
                f"latency_ms_{rat}"
                if f"latency_ms_{rat}" in data.columns
                else "latency_ms"
            )
        elif col == "pdr":
            src = f"pdr_{rat}" if f"pdr_{rat}" in data.columns else "pdr"
        else:
            src = col

        if src in data.columns:
            feat_df[col] = pd.to_numeric(data[src], errors="coerce")
        else:
            feat_df[col] = np.nan

    # Replace DSRC RSRP sentinel values (> 0 dBm modem errors) before ffill
    for rsrp_col in ("rsrp_1", "rsrp_2"):
        if rsrp_col in feat_df.columns:
            feat_df[rsrp_col] = feat_df[rsrp_col].where(feat_df[rsrp_col] <= 0)

    # Forward-fill gaps without look-ahead (GPS also back-filled for leading NaNs)
    feat_df = feat_df.ffill()
    feat_df["tx_latitude"] = feat_df["tx_latitude"].bfill()
    feat_df["tx_longitude"] = feat_df["tx_longitude"].bfill()

    scaled = np.empty((n_rows, len(feature_cols)), dtype=np.float32)

    # Scale GPS together using the 2D GPS scaler
    gps_vals = feat_df[["tx_latitude", "tx_longitude"]].to_numpy(dtype=float)
    gps_scaled = scalers["tx_latitude"].transform(gps_vals)
    gps_scaled = np.nan_to_num(gps_scaled, nan=0.0)

    for j, col in enumerate(feature_cols):
        if col == "tx_latitude":
            scaled[:, j] = gps_scaled[:, 0]
        elif col == "tx_longitude":
            scaled[:, j] = gps_scaled[:, 1]
        else:
            col_vals = feat_df[[col]].to_numpy(dtype=float)
            col_scaled = scalers[col].transform(col_vals).flatten()
            nan_fill = 1.0 if col == "latency_ms" else 0.0
            scaled[:, j] = np.nan_to_num(col_scaled, nan=nan_fill)

    return scaled


def get_predictions(model, rat, data):
    """Get causal 1-step-ahead latency and PDR predictions for a RAT.

    Builds strictly causal input sequences of length ``TIMESTEPS`` using full
    per-RAT normalized features (``FEATURE_COLS[rat]``): sequence ``i`` contains
    past rows ``[max(0, i - TIMESTEPS) : i]`` (left-padded with zeros for
    ``i < TIMESTEPS``), matching training (``[t-TIMESTEPS..t-1] -> t``).
    """
    if rat not in FEATURE_COLS:
        raise ValueError(
            f"Unknown RAT type: {rat}. Must be one of {list(FEATURE_COLS)}."
        )

    n_rows = len(data)
    if n_rows == 0:
        raise ValueError(
            "Error: No input sequences generated. Check input preprocessing."
        )

    print(f"Prediction over {n_rows} rows for {rat}")

    scalers = create_all_scalers(rat)
    features_scaled = _extract_rat_features(data, rat, scalers)
    num_features = features_scaled.shape[1]

    # Build strictly causal sequences: sequence i uses rows [i - TIMESTEPS : i].
    # Row 0 has no prior observation (all zeros); rows 1..TIMESTEPS-1 edge-pad
    # with past row 0 so warm-up inputs remain in-distribution without lookahead.
    edge_pad = np.repeat(features_scaled[:1], TIMESTEPS, axis=0)
    padded = np.vstack((edge_pad, features_scaled))
    input_sequences = (
        np.lib.stride_tricks.sliding_window_view(
            padded[:-1], window_shape=TIMESTEPS, axis=0
        )
        .transpose(0, 2, 1)
        .copy()
    )
    input_sequences[0] = 0.0

    print("Input Sequences Shape:", input_sequences.shape)

    predictions = model.predict(input_sequences, verbose=0)
    if isinstance(predictions, (list, tuple)) and len(predictions) == 2:
        pred_latency = np.asarray(predictions[0]).flatten()
        pred_pdr = np.asarray(predictions[1]).flatten()
    else:
        predictions_arr = np.asarray(predictions)
        if predictions_arr.ndim == 3 and predictions_arr.shape[0] == 2:
            pred_latency = predictions_arr[0].flatten()
            pred_pdr = predictions_arr[1].flatten()
        elif predictions_arr.ndim == 2 and predictions_arr.shape[1] == 2:
            pred_latency = predictions_arr[:, 0].flatten()
            pred_pdr = predictions_arr[:, 1].flatten()
        else:
            raise ValueError(f"Unexpected prediction shape: {predictions_arr.shape}")

    pred_latency = np.clip(pred_latency, 0.0, 1.0)
    latency = (
        scalers["latency_ms"].inverse_transform(pred_latency.reshape(-1, 1)).flatten()
    )
    pdr = np.clip(pred_pdr, 0.0, 1.0)

    print("First few latency predictions:", latency[:5])
    print("First few PDR predictions:", pdr[:5])

    return latency, pdr


def merge_csvs(directory):
    """Merge base CSV files with matched DSRC and PC5 data, including signal columns."""
    df_super = pd.read_csv(os.path.join(directory, "super.csv"))

    # DSRC: include signal quality columns for feedback loop feature vectors
    dsrc_cols = ["tx_latitude", "tx_longitude", "latency_ms", "pdr"]
    dsrc_path = os.path.join(directory, "matched_dsrc.csv")
    dsrc_available = pd.read_csv(dsrc_path, nrows=0).columns.tolist()
    for col in ("rsrp_1", "rsrp_2"):
        if col in dsrc_available:
            dsrc_cols.append(col)
    df_base_dsrc = pd.read_csv(dsrc_path, usecols=dsrc_cols)
    df_base_dsrc.rename(
        columns={"latency_ms": "latency_ms_dsrc", "pdr": "pdr_dsrc"}, inplace=True
    )

    # PC5
    df_base_pc5 = pd.read_csv(
        os.path.join(directory, "matched_pc5.csv"),
        usecols=["tx_latitude", "tx_longitude", "latency_ms", "pdr"],
    )
    df_base_pc5.rename(
        columns={"latency_ms": "latency_ms_pc5", "pdr": "pdr_pc5"}, inplace=True
    )

    # 5G: include signal quality columns
    fiveg_path = os.path.join(directory, "matched_5g.csv")
    fiveg_available = pd.read_csv(fiveg_path, nrows=0).columns.tolist()
    fiveg_signal_cols = [c for c in ("sinr", "rsrp") if c in fiveg_available]
    if fiveg_signal_cols:
        df_5g_signal = pd.read_csv(
            fiveg_path, usecols=["tx_latitude", "tx_longitude"] + fiveg_signal_cols
        )
        df_super = df_super.merge(
            df_5g_signal, on=["tx_latitude", "tx_longitude"], how="left"
        )

    df_super = df_super.merge(
        df_base_dsrc, on=["tx_latitude", "tx_longitude"], how="left"
    )
    df_super = df_super.merge(
        df_base_pc5, on=["tx_latitude", "tx_longitude"], how="left"
    )

    df_super.to_csv(os.path.join(directory, "super_merged.csv"), index=False)
    return df_super


def add_predictions(df, directory, model_types=None, output_dir=None):
    """Add model predictions to the dataframe.

    Args:
        df: Super-merged DataFrame with tx_latitude/tx_longitude columns.
        directory: Data directory (checked first for final_log files).
        model_types: List of model types to include.
        output_dir: Fallback directory for final_log files (defaults to config.OUTPUT_DIR).
    """
    fallback_dir = output_dir or config.OUTPUT_DIR

    # Round GPS in the super dataframe for robust matching
    GPS_DECIMALS = 6
    df["_lat_r"] = df["tx_latitude"].round(GPS_DECIMALS)
    df["_lon_r"] = df["tx_longitude"].round(GPS_DECIMALS)

    for model_type in model_types or MODELS:
        for rat in RATS:
            filename = os.path.join(directory, f"final_log_{model_type}_{rat}.csv")

            try:
                df_pred = pd.read_csv(
                    filename,
                    usecols=["latitude", "longitude", "pred_latency", "pred_pdr"],
                )
            except FileNotFoundError:
                df_pred = pd.read_csv(
                    os.path.join(fallback_dir, f"final_log_{model_type}_{rat}.csv"),
                    usecols=["latitude", "longitude", "pred_latency", "pred_pdr"],
                )
            df_pred.rename(
                columns={
                    "latitude": "tx_latitude",
                    "longitude": "tx_longitude",
                    "pred_latency": f"pred_latency_ms_{rat}_{model_type}",
                    "pred_pdr": f"pred_pdr_{rat}_{model_type}",
                },
                inplace=True,
            )

            # Round GPS for matching, then drop duplicates to avoid row explosion
            df_pred["_lat_r"] = df_pred["tx_latitude"].round(GPS_DECIMALS)
            df_pred["_lon_r"] = df_pred["tx_longitude"].round(GPS_DECIMALS)
            pred_cols = [
                f"pred_latency_ms_{rat}_{model_type}",
                f"pred_pdr_{rat}_{model_type}",
            ]
            df_pred = df_pred.drop_duplicates(subset=["_lat_r", "_lon_r"], keep="first")

            df = df.merge(
                df_pred[["_lat_r", "_lon_r"] + pred_cols],
                on=["_lat_r", "_lon_r"],
                how="left",
            )

    df.drop(columns=["_lat_r", "_lon_r"], inplace=True)
    return df


def select_best_rat(row, model_type):
    """
    Select the optimal RAT based on predicted QoS metrics.

    Implements a reliability-first, latency-optimized selection algorithm:

    Algorithm:
        1. Filter RATs with predicted PDR >= reliability threshold (0.99)
        2. If none qualify, fall back to RAT with highest actual PDR
        3. Among qualified RATs, select the one with lowest predicted latency
        4. Break latency ties (within 1ms) by preferring 5G > PC5 > DSRC

    Args:
        row: DataFrame row containing prediction columns for all RATs
        model_type: Model architecture name (lstm, gru, rnn)

    Returns:
        String identifier of selected RAT: 'dsrc', 'pc5', '5g', or 'NaN'
    """
    options = [
        (
            "dsrc",
            row[f"pred_latency_ms_dsrc_{model_type}"],
            row[f"pred_pdr_dsrc_{model_type}"],
            row["pdr_dsrc"],
        ),
        (
            "pc5",
            row[f"pred_latency_ms_pc5_{model_type}"],
            row[f"pred_pdr_pc5_{model_type}"],
            row["pdr_pc5"],
        ),
        (
            "5g",
            row[f"pred_latency_ms_5g_{model_type}"],
            row[f"pred_pdr_5g_{model_type}"],
            row["pdr_5g"],
        ),
    ]

    # Filter out options with NaN predictions
    options = [
        opt
        for opt in options
        if pd.notna(opt[1]) and pd.notna(opt[2]) and pd.notna(opt[3])
    ]
    if not options:
        return "NaN"

    # Filter by PDR reliability threshold
    valid_options = [opt for opt in options if opt[2] >= PDR_RELIABILITY_THRESHOLD]
    if not valid_options:
        # Fallback: filter out unavailable RATs
        keep = [opt for opt in options if opt[3] >= PDR_AVAILABILITY_THRESHOLD]
        if keep:
            best_rat = max(keep, key=lambda x: x[2])[0]
        else:
            fiveg = next((opt for opt in options if opt[0] == "5g"), None)
            if fiveg and fiveg[3] >= PDR_AVAILABILITY_THRESHOLD:
                best_rat = "5g"
            else:
                best_rat = "NaN"
    else:
        # Select lowest latency
        valid_options.sort(key=lambda x: x[1])
        best_latency = valid_options[0][1]
        best_rat = valid_options[0][0]

        # Gather all options within margin of the best, then apply priority
        tied = [
            opt
            for opt in valid_options
            if abs(opt[1] - best_latency) < LATENCY_TIE_MARGIN_MS
        ]
        priority = {"5g": 0, "pc5": 1, "dsrc": 2}
        best_rat = min(tied, key=lambda opt: priority.get(opt[0], 99))[0]

    return best_rat


def opportunistic_best_rat(df, pdr_threshold=None):
    """
    Select RAT using opportunistic (reactive) algorithm without prediction.

    Baseline algorithm that selects RAT based on current observed metrics
    rather than predictions. Implements a sticky policy to reduce handovers.

    Algorithm:
        1. Filter RATs with PDR > pdr_threshold (default: OPPORTUNISTIC_PDR_THRESHOLD)
        2. If currently on 5G and V2X options available, switch to lowest latency
        3. Otherwise, stay on current RAT if still available
        4. Fall back to 5G if viable, else best viable RAT (or NaN if none)

    Args:
        df: DataFrame with actual latency and PDR columns for all RATs
        pdr_threshold: Minimum observed PDR for viability
            (defaults to config.OPPORTUNISTIC_PDR_THRESHOLD)

    Returns:
        DataFrame with 'Best_RAT_opp' column added
    """
    threshold = OPPORTUNISTIC_PDR_THRESHOLD if pdr_threshold is None else pdr_threshold
    best_rat_list = []
    previous_rat = "5g"
    for row in df.itertuples():
        options = [
            (
                "dsrc",
                float("inf") if pd.isna(row.latency_ms_dsrc) else row.latency_ms_dsrc,
                0.0 if pd.isna(row.pdr_dsrc) else row.pdr_dsrc,
            ),
            (
                "pc5",
                float("inf") if pd.isna(row.latency_ms_pc5) else row.latency_ms_pc5,
                0.0 if pd.isna(row.pdr_pc5) else row.pdr_pc5,
            ),
            (
                "5g",
                float("inf") if pd.isna(row.latency_ms_5g) else row.latency_ms_5g,
                0.0 if pd.isna(row.pdr_5g) else row.pdr_5g,
            ),
        ]
        # Filter by centralized opportunistic PDR viability threshold
        valid_options = [opt for opt in options if opt[2] > threshold]
        if not valid_options:
            keep = [opt for opt in options if opt[2] > 0.0]
            if keep:
                best_rat = min(keep, key=lambda x: x[1])[0]
            else:
                best_rat = "NaN"
            best_rat_list.append(best_rat)
            previous_rat = best_rat
            continue

        if len(valid_options) == 1 and valid_options[0][0] == "5g":
            best_rat = "5g"
        elif previous_rat == "5g" and any(
            rat[0] in ["dsrc", "pc5"] for rat in valid_options
        ):
            best_rat = min(valid_options, key=lambda x: x[1])[0]
        elif any(rat[0] == previous_rat for rat in valid_options):
            best_rat = previous_rat
        else:
            fiveg = next((opt for opt in options if opt[0] == "5g"), None)
            if fiveg and fiveg[2] > threshold:
                best_rat = "5g"
            else:
                best_rat = min(valid_options, key=lambda x: x[1])[0]

        best_rat_list.append(best_rat)
        previous_rat = best_rat

    df["Best_RAT_opp"] = best_rat_list
    return df


def run_selection_directory(input_dir, model_types, device="auto"):
    """Merge matched CSVs, run predictions for *model_types*, select best RATs, and save bestRAT_super.csv."""
    target_device = resolve_torch_device(device)
    print(
        f"Processing matched CSVs with model type(s): {model_types} (device: {target_device})"
    )
    super_df = merge_csvs(input_dir)

    for mt in model_types:
        for rat in RATS:
            model_path = get_latest_model(mt, rat)
            if model_path is None:
                print(f"  Warning: no {mt} model found for {rat}, skipping")
                continue
            model_f = load_torch_model(model_path, device=target_device)
            latency, pdr = get_predictions(model_f, rat, super_df)
            super_df[f"pred_latency_ms_{rat}_{mt}"] = latency
            super_df[f"pred_pdr_{rat}_{mt}"] = pdr
            print(f"  {rat}: {mt} predictions done.")

    for mt in model_types:
        super_df[f"Best_RAT_{mt}"] = super_df.apply(select_best_rat, args=(mt,), axis=1)
    super_df = opportunistic_best_rat(super_df)
    out_path = os.path.join(input_dir, "bestRAT_super.csv")
    super_df.to_csv(out_path, index=False)
    print(f"Saved RAT selection results to {out_path}")
    return super_df


def process_all(input_dir, device="auto", output_dir=None):
    """Process all RATs and models."""
    out_dir = output_dir or config.OUTPUT_DIR
    for rat in RATS:
        dfl = pd.read_csv(os.path.join(input_dir, f"matched_{rat}.csv"))

        print("___ Starting data preprocessing.")
        print("______ Final set.")
        (X_new, y_new, scalers) = preprocess_lstm_input(
            dfl, new=True, rat=rat, target_cols=TARGET_COLS, seq_length=TIMESTEPS
        )
        print("___ Preprocessing complete.")

        for model_type in MODELS:
            model_f = load_torch_model(get_latest_model(model_type, rat), device=device)

            print("____________________________________________________")
            print("Automatic retraining.")
            automatic_train_torch(
                model_f,
                X_new,
                y_new,
                32,
                200,
                0.15,
                os.path.join(out_dir, f"final_log_{model_type}_{rat}.csv"),
                rat,
                model_type,
            )

            print(f"{rat}: {model_type} predictions done.")


def process_file(input_csv, model_type, output_csv=None, input_dir=None, device="auto"):
    """Process a single CSV file with the specified model type and save RAT selections."""
    if (
        input_dir is not None
        and not os.path.isabs(input_csv)
        and not os.path.isfile(input_csv)
    ):
        csv_path = os.path.join(input_dir, input_csv)
    else:
        csv_path = input_csv

    dfl = pd.read_csv(csv_path)
    target_device = resolve_torch_device(device)

    for rat in RATS:
        model_path = get_latest_model(model_type, rat)
        if model_path is None:
            print(f"  Warning: no {model_type} model found for {rat}, skipping")
            dfl[f"pred_latency_ms_{rat}_{model_type}"] = np.nan
            dfl[f"pred_pdr_{rat}_{model_type}"] = np.nan
        else:
            model = load_torch_model(model_path, device=target_device)
            lat_pred, pdr_pred = get_predictions(model, rat, dfl)
            dfl[f"pred_latency_ms_{rat}_{model_type}"] = lat_pred
            dfl[f"pred_pdr_{rat}_{model_type}"] = pdr_pred

        # Preserve actual pdr_{rat} when present; fall back to predicted PDR otherwise
        if f"pdr_{rat}" not in dfl.columns:
            dfl[f"pdr_{rat}"] = dfl[f"pred_pdr_{rat}_{model_type}"]

    dfl[f"Best_RAT_{model_type}"] = dfl.apply(
        lambda row: select_best_rat(row, model_type), axis=1
    )

    if output_csv:
        if (
            input_dir is not None
            and os.path.isdir(input_dir)
            and not os.path.isabs(output_csv)
        ):
            output_path = os.path.join(input_dir, output_csv)
        else:
            output_path = output_csv
    else:
        output_path = os.path.join(
            os.path.dirname(csv_path) or ".", f"output_{os.path.basename(csv_path)}"
        )

    out_parent = os.path.dirname(output_path)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    dfl.to_csv(output_path, index=False)
    print(f"Processed file saved to {output_path}")
    return dfl


def visualize_rat_map(output_csv, map_output="rat_map", output_dir=None):
    """Generate map visualization of RAT selection."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    color_map = {"dsrc": "blue", "pc5": "orange", "5g": "green"}
    models_with_opp = MODELS + ["opp"]
    df = pd.read_csv(output_csv)

    for model_type in models_with_opp:
        col = f"Best_RAT_{model_type}"
        if col not in df.columns:
            continue
        start_location = [df.iloc[0]["tx_latitude"], df.iloc[0]["tx_longitude"]]
        m = folium.Map(location=start_location, zoom_start=14, tiles="OpenStreetMap")

        lats = df["tx_latitude"].to_numpy()
        lons = df["tx_longitude"].to_numpy()
        rats = df[col].to_numpy()
        for i in range(len(df) - 1):
            folium.PolyLine(
                [(lats[i], lons[i]), (lats[i + 1], lons[i + 1])],
                color=color_map.get(rats[i], "gray"),
                weight=5,
                opacity=0.8,
            ).add_to(m)

        m.save(os.path.join(out_dir, f"{map_output}_{model_type}.html"))
        print(f"Map saved to {map_output}_{model_type}.html")


def get_latencies(df, scheme_column):
    """Extract latencies based on selected RAT for each scheme."""
    return get_metric(df, scheme_column, "latency_ms")


def get_pdr(df, scheme_column):
    """Extract PDR (percentage) based on selected RAT for each scheme."""
    return pd.to_numeric(get_metric(df, scheme_column, "pdr"), errors="coerce") * 100


_SCHEME_LABELS = [
    ("LSTM", "Best_RAT_lstm"),
    ("GRU", "Best_RAT_gru"),
    ("RNN", "Best_RAT_rnn"),
    ("No pQoS", "Best_RAT_opp"),
]


def make_histogram_latency(input_csv, output_dir=None, show=False):
    """Generate latency distribution histogram across available selection schemes."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_csv)

    bins = [0, 10, 20, 50, float("inf")]
    labels = ["<10ms", "10-20ms", "20-50ms", ">50ms"]

    available = [(label, col) for label, col in _SCHEME_LABELS if col in df.columns]
    if not available:
        raise ValueError(f"No Best_RAT_* columns found in {input_csv}")

    category_data = pd.DataFrame(
        {
            label: pd.cut(
                get_latencies(df, col), bins=bins, labels=labels, include_lowest=True
            )
            for label, col in available
        }
    )

    hist_data = category_data.apply(
        lambda x: x.value_counts(normalize=True) * 100
    ).reindex(labels)

    fig, ax = plt.subplots(figsize=(10, 6))
    hist_data.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title("Latency Distribution by Scheme")
    ax.set_xlabel("Latency Category")
    ax.set_ylabel("Percentage of Total Transmissions")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Selection Scheme")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    fig.savefig(os.path.join(out_dir, "latency_histogram.png"))
    if show:
        plt.show()
    plt.close(fig)
    return hist_data


def make_histogram_pdr(input_csv, output_dir=None, show=False):
    """Generate PDR distribution histogram with 95% binomial proportion CIs."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_csv)

    bins = [0.0, 95.0, 99.0, 99.9, 100.0]
    labels = ["<95%", "99-95%", "99.9-99%", ">99.9%"]

    available = [(label, col) for label, col in _SCHEME_LABELS if col in df.columns]
    if not available:
        raise ValueError(f"No Best_RAT_* columns found in {input_csv}")

    category_data = pd.DataFrame(
        {
            label: pd.cut(
                get_pdr(df, col), bins=bins, labels=labels, include_lowest=True
            )
            for label, col in available
        }
    )

    hist_data = category_data.apply(
        lambda x: x.value_counts(normalize=True) * 100
    ).reindex(labels[::-1])
    count_data = category_data.apply(lambda x: x.value_counts()).reindex(labels[::-1])

    # Binomial proportion 95% Wald CI half-width: z * sqrt(p * (1 - p) / N) * 100
    z = float(st.norm.ppf(0.975))
    ci_ranges = pd.DataFrame(
        index=count_data.index, columns=count_data.columns, dtype=float
    )
    for col in count_data.columns:
        total = float(count_data[col].sum())
        if total > 0:
            p = count_data[col].to_numpy(dtype=float) / total
            ci_ranges[col] = z * np.sqrt(p * (1.0 - p) / total) * 100.0
        else:
            ci_ranges[col] = 0.0

    fig, ax = plt.subplots(figsize=(20, 12))
    hist_data.plot(
        kind="bar",
        yerr=ci_ranges,
        capsize=5,
        ax=ax,
        width=0.8,
        error_kw={"elinewidth": 2, "alpha": 0.6},
    )

    ax.set_title("PDR Distribution by Model Type", fontsize=28)
    ax.set_xlabel("PDR Category", fontsize=24)
    ax.set_ylabel("Percentage of Total Transmissions (%)", fontsize=28)
    ax.tick_params(axis="x", rotation=0, labelsize=22)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.tick_params(axis="y", labelsize=22)
    ax.legend(title="Model Type", fontsize=22, title_fontsize=24)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    fig.savefig(os.path.join(out_dir, "pdr_histogram.png"))
    if show:
        plt.show()
    plt.close(fig)
    return hist_data, ci_ranges


def mean_ci(series, confidence=0.95):
    """Calculate mean and confidence interval."""
    series = series.dropna()
    if len(series) == 0:
        return np.nan, 0.0
    mean = float(np.mean(series))
    if len(series) > 1:
        sem = st.sem(series)
        if sem > 0:
            ci = st.t.interval(confidence, len(series) - 1, loc=mean, scale=sem)
            ci_range = float(ci[1] - mean)
        else:
            ci_range = 0.0
    else:
        ci_range = 0.0
    return mean, ci_range


def get_metric(df, scheme_column, metric):
    """Extract metric based on selected RAT."""
    return df.apply(
        lambda row: (
            row[f"{metric}_{row[scheme_column].lower()}"]
            if pd.notna(row[scheme_column])
            else None
        ),
        axis=1,
    )


def make_table(input_csv, output_dir=None):
    """Generate summary statistics table."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_csv)

    summary_data = {}
    schemes = [
        col
        for col in ("Best_RAT_lstm", "Best_RAT_gru", "Best_RAT_rnn", "Best_RAT_opp")
        if col in df.columns
    ]

    total_messages = len(df)

    for scheme in schemes:
        scheme_name = scheme.replace("Best_RAT_", "").upper()

        pdr_values = get_pdr(df, scheme).copy()
        latency_values = get_latencies(df, scheme).copy()

        avg_pdr, ci_pdr = mean_ci(pdr_values)
        avg_latency, ci_latency = mean_ci(latency_values)
        max_latency = (
            np.max(latency_values.dropna())
            if not latency_values.dropna().empty
            else np.nan
        )

        rat_latencies = {
            "dsrc": get_latencies(df[df[scheme] == "dsrc"], scheme),
            "pc5": get_latencies(df[df[scheme] == "pc5"], scheme),
            "5g": get_latencies(df[df[scheme] == "5g"], scheme),
        }

        avg_dsrc_latency, ci_dsrc = mean_ci(rat_latencies["dsrc"])
        avg_pc5_latency, ci_pc5 = mean_ci(rat_latencies["pc5"])
        avg_5g_latency, ci_5g = mean_ci(rat_latencies["5g"])

        if total_messages > 0:
            pct_dsrc = (df[scheme] == "dsrc").sum() / total_messages * 100
            pct_pc5 = (df[scheme] == "pc5").sum() / total_messages * 100
            pct_5g = (df[scheme] == "5g").sum() / total_messages * 100
        else:
            pct_dsrc = pct_pc5 = pct_5g = 0.0

        summary_data[scheme_name] = [
            (avg_pdr, ci_pdr),
            (avg_latency, ci_latency),
            (avg_dsrc_latency, ci_dsrc),
            (avg_pc5_latency, ci_pc5),
            (avg_5g_latency, ci_5g),
            (max_latency, 0),
            (pct_dsrc, 0),
            (pct_pc5, 0),
            (pct_5g, 0),
        ]

    summary_df = pd.DataFrame(
        summary_data,
        index=[
            "Avg PDR",
            "Avg Latency",
            "Avg DSRC Latency",
            "Avg PC5 Latency",
            "Avg 5G Latency",
            "Max Latency",
            "DSRC Usage (%)",
            "PC5 Usage (%)",
            "5G Usage (%)",
        ],
    )

    summary_df = summary_df.map(
        lambda x: f"{x[0]:.3f} ± {x[1]:.3f}" if isinstance(x, tuple) else x
    )

    print(tabulate(summary_df, headers="keys", tablefmt="pretty"))
    summary_df.to_csv(os.path.join(out_dir, "best_perf_table.csv"), index=False)
    return summary_df


def _load_prediction_errors(super_df, fallback_dir, model_type, rat):
    """Compute per-row MAE series and scalar RMSE for *(model_type, rat)*.

    Prefers computing directly from *super_df* (e.g. ``bestRAT_super.csv``) so
    RMSE is exact ``sqrt(mean(err^2))``; falls back to legacy
    ``final_log_{model_type}_{rat}.csv`` in *fallback_dir* when unavailable.
    Returns ``None`` if neither source has data for *(model_type, rat)*.
    """
    if super_df is not None:
        pred_lat_col = f"pred_latency_ms_{rat}_{model_type}"
        act_lat_col = f"latency_ms_{rat}"
        pred_pdr_col = f"pred_pdr_{rat}_{model_type}"
        act_pdr_col = f"pdr_{rat}"
        required = (pred_lat_col, act_lat_col, pred_pdr_col, act_pdr_col)
        if all(col in super_df.columns for col in required):
            lat_diff = (
                pd.to_numeric(super_df[pred_lat_col], errors="coerce")
                - pd.to_numeric(super_df[act_lat_col], errors="coerce")
            ).dropna()
            pdr_diff = (
                pd.to_numeric(super_df[pred_pdr_col], errors="coerce")
                - pd.to_numeric(super_df[act_pdr_col], errors="coerce")
            ).dropna()
            return {
                "mae_latency": lat_diff.abs(),
                "rmse_latency": (
                    float(np.sqrt(np.mean(lat_diff.to_numpy() ** 2)))
                    if len(lat_diff) > 0
                    else np.nan
                ),
                "mae_pdr": pdr_diff.abs(),
                "rmse_pdr": (
                    float(np.sqrt(np.mean(pdr_diff.to_numpy() ** 2)))
                    if len(pdr_diff) > 0
                    else np.nan
                ),
            }

    log_path = os.path.join(fallback_dir, f"final_log_{model_type}_{rat}.csv")
    if os.path.isfile(log_path):
        df = pd.read_csv(log_path)
        return {
            "mae_latency": pd.to_numeric(df["mae_latency"], errors="coerce"),
            "rmse_latency": float(
                pd.to_numeric(df["rmse_latency"], errors="coerce").mean()
            ),
            "mae_pdr": pd.to_numeric(df["mae_pdr"], errors="coerce"),
            "rmse_pdr": float(pd.to_numeric(df["rmse_pdr"], errors="coerce").mean()),
        }

    return None


def make_rmse_table(input_csv=None, output_dir=None):
    """Generate MAE/RMSE summary table from bestRAT_super.csv or legacy final_log CSVs."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    super_df = None
    fallback_dir = config.OUTPUT_DIR
    if input_csv and os.path.isfile(input_csv):
        super_df = pd.read_csv(input_csv)
        fallback_dir = os.path.dirname(input_csv) or config.OUTPUT_DIR
    elif input_csv:
        fallback_dir = input_csv

    rmse_summary = {}
    for model_type in MODELS:
        scheme_data = []
        for rat in RATS:
            errs = _load_prediction_errors(super_df, fallback_dir, model_type, rat)
            if errs is None:
                scheme_data.append(("N/A", "N/A"))
                continue

            latency_mae, ci_latency_mae = mean_ci(errs["mae_latency"])
            pdr_mae, ci_pdr_mae = mean_ci(errs["mae_pdr"])
            latency_rmse = errs["rmse_latency"]
            pdr_rmse = errs["rmse_pdr"]

            scheme_data.append(
                (
                    f"MAE: {latency_mae:.3f}±{ci_latency_mae:.3f} | RMSE: {latency_rmse:.3f}",
                    f"MAE: {pdr_mae:.3f}±{ci_pdr_mae:.3f} | RMSE: {pdr_rmse:.3f}",
                )
            )

        rmse_summary[model_type] = scheme_data

    rmse_summary_df = pd.DataFrame(rmse_summary, index=["DSRC", "PC5", "5G"])
    rmse_summary_df.columns = ["LSTM", "GRU", "RNN"]
    rmse_summary_df.index.name = "RAT"
    rmse_summary_df.to_csv(os.path.join(out_dir, "best_rmse_table.csv"))
    return rmse_summary_df


def make_rmse_plot(input_csv=None, output_dir=None, show=False):
    """Generate Latency & PDR MAE moving-average plots from bestRAT_super.csv or legacy logs."""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    super_df = None
    fallback_dir = config.OUTPUT_DIR
    if input_csv and os.path.isfile(input_csv):
        super_df = pd.read_csv(input_csv)
        fallback_dir = os.path.dirname(input_csv) or config.OUTPUT_DIR
    elif input_csv:
        fallback_dir = input_csv

    window_size = 250
    titles = ["LSTM", "GRU", "SimpleRNN"]
    colors = {"dsrc": "blue", "pc5": "orange", "5g": "green"}

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

    for i, model_type in enumerate(MODELS):
        ax_lat = axes[0, i]
        ax_pdr = axes[1, i]
        has_data = False
        for rat in RATS:
            errs = _load_prediction_errors(super_df, fallback_dir, model_type, rat)
            if errs is None:
                continue
            has_data = True

            latency_mae_ma = (
                errs["mae_latency"]
                .reset_index(drop=True)
                .rolling(window=window_size, min_periods=1)
                .mean()
            )
            ax_lat.plot(
                latency_mae_ma,
                label=f"Latency MAE {rat.upper()}",
                linestyle="-",
                color=colors[rat],
            )

            pdr_mae_ma = (
                errs["mae_pdr"]
                .reset_index(drop=True)
                .rolling(window=window_size, min_periods=1)
                .mean()
            )
            ax_pdr.plot(
                pdr_mae_ma,
                label=f"PDR MAE {rat.upper()}",
                linestyle="-",
                color=colors[rat],
            )

        ax_lat.set_title(titles[i])
        ax_lat.set_xlabel("Message Index")
        ax_lat.set_ylabel("Latency MAE")
        ax_lat.set_ylim(0, 15)
        ax_lat.grid(True, linestyle="--", alpha=0.5)
        if has_data:
            ax_lat.legend()

        ax_pdr.set_title(titles[i])
        ax_pdr.set_xlabel("Message Index")
        ax_pdr.set_ylabel("PDR MAE")
        ax_pdr.set_ylim(0, 1)
        ax_pdr.grid(True, linestyle="--", alpha=0.5)
        if has_data:
            ax_pdr.legend()

    fig.tight_layout()
    fig.suptitle("Latency & PDR MAE Moving Averages per Scheme", fontsize=14, y=1.02)
    fig.savefig(os.path.join(out_dir, "rmse_pred_plot.png"), bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Select best RAT for given GPS coordinates"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to the input CSV folder"
    )
    parser.add_argument(
        "--mode",
        type=str,
        help="Mode: empty for calculate, 'test' for GPS data, 'view' for visualize, 'data' for statistics, 'api_batch' for queue simulator integration",
    )
    parser.add_argument(
        "--model_type", type=str, help="RNN model type (lstm, gru, rnn, or all)"
    )
    parser.add_argument("--output", type=str, help="Output path for api_batch mode")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device: auto (cuda->mps->cpu), cpu, cuda, mps (default: auto)",
    )
    args = parser.parse_args()

    INPUT = args.input
    MODEL_TYPE = args.model_type
    MODE = args.mode

    if not MODE and MODEL_TYPE:
        if os.path.isdir(INPUT):
            # Directory mode: process matched_*.csv files
            model_types = MODELS if MODEL_TYPE == "all" else [MODEL_TYPE]
            run_selection_directory(INPUT, model_types, device=args.device)
        else:
            # Single CSV file mode
            out_csv = args.output or os.path.join(
                os.path.dirname(INPUT) or ".", "selection_results.csv"
            )
            process_file(INPUT, MODEL_TYPE, out_csv, device=args.device)

    elif MODE == "view":
        out_dir = args.output or os.path.dirname(INPUT) or config.OUTPUT_DIR
        os.makedirs(out_dir, exist_ok=True)
        visualize_rat_map(INPUT, output_dir=out_dir)

    elif MODE == "data":
        out_dir = args.output or config.OUTPUT_DIR
        os.makedirs(out_dir, exist_ok=True)
        make_histogram_latency(INPUT, output_dir=out_dir)
        make_histogram_pdr(INPUT, output_dir=out_dir)
        make_rmse_plot(INPUT, output_dir=out_dir)
        make_rmse_table(INPUT, output_dir=out_dir)
        make_table(INPUT, output_dir=out_dir)

    elif MODE == "test":
        df_gps = grab_gps(pd.read_csv(INPUT))
        latitude = df_gps["tx_latitude"]
        longitude = df_gps["tx_longitude"]

        map_center = [latitude.mean(), longitude.mean()]
        print(map_center)

        m = folium.Map(
            location=map_center, zoom_start=14, tiles="Esri.WorldImagery", attr="Esri"
        )

        for lat, lon in zip(latitude, longitude):
            folium.CircleMarker(
                location=[lat, lon],
                radius=3,
                color="red",
                fill=True,
                fill_color="red",
                fill_opacity=0.7,
            ).add_to(m)

        out_path = args.output or os.path.join(config.OUTPUT_DIR, "gps_map.html")
        out_parent = os.path.dirname(out_path)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        m.save(out_path)
        print(f"GPS map saved to {out_path}")

    elif MODE == "api_batch":
        # Queue simulator integration mode
        # Outputs rat_decisions.csv with predictions for all RATs
        output_path = args.output or os.path.join(
            config.OUTPUT_DIR, "rat_decisions.csv"
        )
        model_type = MODEL_TYPE or "lstm"
        print(
            f"Processing {INPUT} with {model_type} model for queue simulator integration"
        )
        process_batch(INPUT, output_path, model_type)
        print(f"RAT decisions saved to {output_path}")

    elif MODE:
        raise ValueError(
            "Invalid mode specified. test, view, data, api_batch and <empty> are valid options."
        )

    else:
        raise ValueError(
            "No model type specified. all, lstm, gru, rnn are valid options."
        )
