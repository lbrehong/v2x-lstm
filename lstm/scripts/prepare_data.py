"""
Cross-RAT data matching by GPS coordinates.

This module aligns data from different RATs (5G, DSRC, PC5) based on
GPS location, enabling fair comparison of QoS metrics at the same
physical positions.

The matching process:
1. Uses 5G data as the primary reference (highest sampling rate)
2. For each 5G GPS point, finds corresponding DSRC/PC5 measurements
3. Uses progressive tolerance expansion if exact match not found
4. Creates unified dataset with all RATs at matching locations

Usage:
    python -m scripts.prepare_data --input /path/to/trimmed_data
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import argparse
from scipy.spatial import cKDTree

from config import get_tx_interval_ms, PDR_WINDOW
from learning.data_preprocessing import compute_pdr_rolling

# Default input file configuration
PRIMARY = "trim_5g.csv"  # Reference RAT for GPS coordinates
CSV = ["trim_dsrc.csv", "trim_pc5.csv"]  # Secondary RATs to match

# GPS matching tolerance (approximately 1 meter at mid-latitudes)
TOLERANCE = 0.00001


def _output_name(filename):
    """Strip trim_ prefix from filename for output naming."""
    if filename.startswith("trim_"):
        return filename[len("trim_") :]
    return filename


def _match_secondary_indices(
    primary_coords: np.ndarray,
    sec_coords: np.ndarray,
    tolerances: tuple[float, ...],
) -> np.ndarray:
    """Return index of the first matching row in *sec_coords* for each primary point.

    Uses ``cKDTree`` with Chebyshev distance (``p=np.inf``) across progressive
    *tolerances* and selects ``min(hits)`` so ties break identically to
    ``DataFrame.iloc[0]``. Returns ``-1`` for unmatched or non-finite queries.
    """
    n_primary = len(primary_coords)
    matched_idx = np.full(n_primary, -1, dtype=np.int64)
    if n_primary == 0 or len(sec_coords) == 0:
        return matched_idx

    tree = cKDTree(sec_coords)
    finite_mask = np.isfinite(primary_coords[:, 0]) & np.isfinite(primary_coords[:, 1])
    unmatched = np.flatnonzero(finite_mask)

    for tol in tolerances:
        if len(unmatched) == 0:
            break
        hits_list = tree.query_ball_point(primary_coords[unmatched], r=tol, p=np.inf)
        for k, hits in enumerate(hits_list):
            if hits:
                matched_idx[unmatched[k]] = min(hits)
        unmatched = unmatched[matched_idx[unmatched] < 0]

    return matched_idx


def match_data(
    input_dir,
    primary=None,
    secondary=None,
    min_primary_latency_ms=15.999,
    seed=42,
):
    """
    Match primary 5G data with secondary DSRC/PC5 data by GPS location.

    Creates aligned datasets where each row represents the same physical
    location across all RATs, enabling direct QoS comparison.

    Process:
        1. Load and filter 5G data (remove outliers, compute PDR)
        2. Deduplicate identical GPS points deterministically
        3. For each secondary RAT, find matching points within progressive
           Chebyshev tolerances via ``scipy.spatial.cKDTree``

    Args:
        input_dir: Directory containing trimmed CSV files
        primary: Primary CSV filename (default: "trim_5g.csv")
        secondary: List of secondary CSV filenames (default: ["trim_dsrc.csv", "trim_pc5.csv"])
        min_primary_latency_ms: Minimum 5G latency floor in ms (default: 15.999 to
            filter Toulouse extrapolated negative outliers; set 0.0 for clean datasets)
        seed: Random seed for deterministic GPS deduplication (default: 42)

    Outputs:
        - matched_5g.csv: Deduplicated 5G data
        - matched_dsrc.csv: DSRC data matched to 5G locations
        - matched_pc5.csv: PC5 data matched to 5G locations
        - super.csv: Combined reference with 5G latency/PDR
    """
    primary = primary or PRIMARY
    secondary = secondary or CSV
    tolerances = (TOLERANCE, *(TOLERANCE * 10 * i for i in range(1, 6)))

    # Load primary CSV
    primary_df = pd.read_csv(os.path.join(input_dir, primary))
    compute_pdr_rolling(
        primary_df, "tx_timestamp_ms", PDR_WINDOW, get_tx_interval_ms("5g")
    )

    # Filter latency floor and deduplicate identical GPS points deterministically
    primary_df = primary_df[primary_df["latency_ms"] > min_primary_latency_ms]
    if not primary_df.empty:
        primary_df = primary_df.loc[
            primary_df.groupby(["tx_latitude", "tx_longitude"])["latency_ms"].apply(
                lambda x: x.sample(n=1, random_state=seed).index[0]
            )
        ].sort_index()

    for col in ("tx_timestamp_ms", "tx_timestamp_sec", "tx_seq_num"):
        if col in primary_df.columns:
            primary_df.drop(col, axis=1, inplace=True)
    primary_out = _output_name(primary)
    primary_df.to_csv(os.path.join(input_dir, f"matched_{primary_out}"), index=False)

    super_csv = pd.DataFrame()
    super_csv["tx_latitude"] = primary_df["tx_latitude"]
    super_csv["tx_longitude"] = primary_df["tx_longitude"]
    super_csv["latency_ms_5g"] = primary_df["latency_ms"]
    super_csv["pdr_5g"] = primary_df["pdr"]
    super_csv.to_csv(os.path.join(input_dir, "super.csv"), index=False)

    primary_coords = primary_df[["tx_latitude", "tx_longitude"]].to_numpy(dtype=float)

    for csvs in secondary:
        print("___________________")
        print("Processing", csvs)
        secondary_df = pd.read_csv(os.path.join(input_dir, csvs))
        rat_key = _output_name(csvs).replace(".csv", "")  # e.g. "dsrc", "pc5"
        compute_pdr_rolling(
            secondary_df, "tx_timestamp_ms", PDR_WINDOW, get_tx_interval_ms(rat_key)
        )
        secondary_df = secondary_df[secondary_df["latency_ms"] < 300.001]

        # Filter RSRP sentinel values (16383 = physically impossible, modem error)
        for rsrp_col in ("rsrp_1", "rsrp_2"):
            if rsrp_col in secondary_df.columns:
                n_bad = (secondary_df[rsrp_col] > 0).sum()
                if n_bad > 0:
                    print(
                        f"  Filtering {n_bad} sentinel values in {rsrp_col} (> 0 dBm)"
                    )
                    secondary_df[rsrp_col] = secondary_df[rsrp_col].where(
                        secondary_df[rsrp_col] <= 0
                    )
                    secondary_df[rsrp_col] = (
                        secondary_df[rsrp_col].interpolate().bfill().ffill()
                    )

        finite_sec = np.isfinite(secondary_df["tx_latitude"]) & np.isfinite(
            secondary_df["tx_longitude"]
        )
        valid_sec = secondary_df.loc[finite_sec].reset_index(drop=True)
        sec_coords = valid_sec[["tx_latitude", "tx_longitude"]].to_numpy(dtype=float)

        sec_idx = _match_secondary_indices(primary_coords, sec_coords, tolerances)
        matched_mask = sec_idx >= 0
        matched = int(matched_mask.sum())
        unmatched = int(len(sec_idx) - matched)

        print(f"Total {matched} matched rows found ({unmatched} unmatched).")

        if matched == 0:
            print(f"WARNING: No matched rows for {csvs}, skipping output.")
            continue

        matched_df = valid_sec.iloc[sec_idx[matched_mask]].copy().reset_index(drop=True)
        matched_df["tx_latitude"] = primary_coords[matched_mask, 0]
        matched_df["tx_longitude"] = primary_coords[matched_mask, 1]

        matched_df = matched_df.loc[
            matched_df.groupby(["tx_latitude", "tx_longitude"])["latency_ms"].apply(
                lambda x: x.sample(n=1, random_state=seed).index[0]
            )
        ].sort_index()
        for col in ("tx_timestamp_ms", "tx_timestamp_sec", "tx_seq_num"):
            if col in matched_df.columns:
                matched_df.drop(col, axis=1, inplace=True)

        csvs_out = _output_name(csvs)
        matched_df.to_csv(os.path.join(input_dir, f"matched_{csvs_out}"), index=False)
        print(
            f"Processing complete. Total {matched} matched rows saved to matched_{csvs_out}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Match cross-RAT data by GPS coordinates"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to the input directory"
    )
    parser.add_argument(
        "--primary",
        type=str,
        default=None,
        help="Primary CSV filename (default: trim_5g.csv)",
    )
    parser.add_argument(
        "--secondary",
        type=str,
        nargs="+",
        default=None,
        help="Secondary CSV filenames (default: trim_dsrc.csv trim_pc5.csv)",
    )
    parser.add_argument(
        "--min_primary_latency",
        type=float,
        default=15.999,
        help="Minimum primary (5G) latency filter in ms (default: 15.999)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic GPS deduplication (default: 42)",
    )
    args = parser.parse_args()

    match_data(
        args.input,
        primary=args.primary,
        secondary=args.secondary,
        min_primary_latency_ms=args.min_primary_latency,
        seed=args.seed,
    )
