"""
Raw V2X and 5G log file trimming and preprocessing.

This module processes raw log files from vehicular network experiments,
extracting relevant fields and performing necessary corrections:

- 5G SA: Clock drift compensation via linear regression, SINR/RSRP extraction
- PC5/C-V2X: Latency and GPS extraction from sidelink logs
- DSRC: Power level extraction with GPS matching from PC5/5G data

The output files are standardized CSVs ready for the prediction pipeline.

Usage:
    python -m scripts.trimmers --folder /path/to/raw_logs
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import argparse

from sklearn.linear_model import LinearRegression
import numpy as np

from config import MIN_LAT, MIN_LON
from utils import find_files_with_string

# Drift compensation parameters (calibrated for Dataset 05, used as fallback)
# XMIN, XMAX: latency range for scaling; TH: threshold for drift calculation
XMIN, XMAX, TH = 1.862, 1.921, -1.685


def calculate_coefficient(latencies, tx_seq_nums):
    """
    Calculate clock drift coefficient using linear regression.

    Clock drift occurs when transmitter and receiver clocks are not
    synchronized, causing measured latency to increase/decrease linearly
    over time.

    Args:
        latencies: Array of measured latency values (filtered for outliers)
        tx_seq_nums: Corresponding sequence numbers

    Returns:
        Drift coefficient (slope) in ms per packet
    """
    X = np.array(tx_seq_nums).reshape(-1, 1)
    y = np.array(latencies)
    model = LinearRegression()
    model.fit(X, y)
    coefficient = model.coef_[0]
    print(f"Clock drift coefficient: {coefficient:.6f} ms/packet")
    return coefficient


def compensate_drift(data, seqnum, drift=0.0):
    """
    Apply drift compensation to raw latency measurement.

    Raw 5G latencies follow ``data(seq) ≈ c + drift * seq`` (with ``c < 0`` due
    to measurement convention). Subtracting ``seqnum * drift`` removes linear
    clock drift regardless of drift sign, and negating restores positive values.

    Args:
        data: Raw latency value (negative due to measurement convention)
        seqnum: Packet sequence number
        drift: Signed drift coefficient (slope) from calculate_coefficient()

    Returns:
        Drift-compensated positive latency value
    """
    return -(data - seqnum * drift)


def scale_values(data, xmin=XMIN, xmax=XMAX, a=16.0, b=45.0):
    """
    Scale latency values from measured range to expected range.

    Uses min-max normalization to transform values from [xmin, xmax]
    to [a, b] range based on expected latency bounds.

    Args:
        data: Input value to scale
        xmin: Minimum of source range (calibrated per dataset)
        xmax: Maximum of source range (calibrated per dataset)
        a: Minimum of target range (default: 16ms)
        b: Maximum of target range (default: 45ms)

    Returns:
        Scaled latency value in target range
    """
    return a + (data - xmin) * (b - a) / (xmax - xmin)


def auto_detect_calibration(file_path):
    """
    Auto-detect drift calibration constants from a raw 5G log file.

    Pipeline:
        1. Read all raw latencies
        2. Compute IQR-based outlier bounds to identify the normal band
        3. Discard outliers (clock jumps, NTP corrections)
        4. Compute drift coefficient from inliers only
        5. Return outlier threshold and P5/P95 scaling range

    Args:
        file_path: Path to raw 5G log file

    Returns:
        Tuple of (th, xmin, xmax) where th is the upper outlier bound
        (raw latencies > th are excluded) and xmin/xmax are the
        5th/95th percentiles of drift-compensated inlier latencies.
    """
    all_latencies = []
    all_seq_nums = []
    with open(file_path, "r") as f:
        header = f.readline().strip().split(",")
        col_idx = {name.strip(): i for i, name in enumerate(header)}
        ci_lat = col_idx["latency_ms"]
        ci_seq = col_idx["tx_seq_num"]
        for line in f:
            if not line[0].isdigit():
                continue
            parts = line.strip().split(",")
            try:
                latency = float(parts[ci_lat].strip())
            except (ValueError, IndexError):
                continue
            if np.isnan(latency):
                continue
            all_latencies.append(latency)
            all_seq_nums.append(int(parts[ci_seq].strip()))

    if not all_latencies:
        raise ValueError(f"No valid latencies found in {file_path}")

    arr = np.array(all_latencies)
    seqs = np.array(all_seq_nums)

    # Use negative latencies for drift regression (raw convention: always negative)
    neg_mask = arr < 0
    if neg_mask.sum() == 0:
        raise ValueError(f"No negative latencies found in {file_path}")

    # Within the negative set, apply IQR to exclude extreme clock-jump outliers
    neg_arr = arr[neg_mask]
    q1, q3 = np.percentile(neg_arr, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    inlier_mask = neg_mask & (arr >= lower_bound) & (arr <= upper_bound)
    n_outliers = neg_mask.sum() - inlier_mask.sum()
    n_pos_outliers = (~neg_mask).sum()

    latencies = arr[inlier_mask].tolist()
    tx_seq_nums = seqs[inlier_mask].tolist()

    if not latencies:
        raise ValueError(f"No inlier latencies found in {file_path}")

    print(
        f"  Outlier filter: kept {len(latencies)}/{len(arr)} for drift calc "
        f"(removed {n_outliers} IQR outliers + {n_pos_outliers} positive, "
        f"IQR bounds [{lower_bound:.4f}, {upper_bound:.4f}])"
    )

    coefficient = calculate_coefficient(latencies, tx_seq_nums)
    compensated = [
        compensate_drift(lat, seq, coefficient)
        for lat, seq in zip(latencies, tx_seq_nums)
    ]

    xmin = float(np.percentile(compensated, 1))
    xmax = float(np.percentile(compensated, 99))

    print(
        f"  Auto-detected calibration: th={upper_bound:.4f}, xmin={xmin:.4f}, xmax={xmax:.4f}, coeff={coefficient:.10f}"
    )
    return upper_bound, xmin, xmax, coefficient


def trim_sa(file_list, output_file, path, th=None, xmin=None, xmax=None):
    """
    Process 5G Standalone (SA) log files with drift compensation.

    Performs:
        1. Two-pass processing: first pass calculates drift coefficient
        2. Applies drift compensation and scaling to latency
        3. Extracts SINR and RSRP signal quality metrics
        4. Builds GPS lookup table for DSRC matching

    Args:
        file_list: List of 5G log filenames to process
        output_file: Path for output trimmed CSV
        path: Directory containing input files
        th: Threshold for drift calculation (auto-detected if None)
        xmin: Min of scaling source range (auto-detected if None)
        xmax: Max of scaling source range (auto-detected if None)

    Returns:
        Dictionary mapping timestamps to (latitude, longitude) tuples
    """
    if not file_list:
        raise ValueError(f"No 5G SA log files provided in {path}")

    out = 0
    skipped_outliers = 0
    sa_data = {}

    with open(output_file, "w") as outfile:
        outfile.write(
            "tx_seq_num,tx_timestamp_ms,tx_latitude,tx_longitude,latency_ms,sinr,rsrp\n"
        )

        for filename in file_list:
            input_file = os.path.join(path, filename)

            # Calibrate drift per file; honor explicit xmin/xmax overrides if provided
            _, auto_xmin, auto_xmax, coefficient = auto_detect_calibration(input_file)
            file_xmin = auto_xmin if xmin is None else xmin
            file_xmax = auto_xmax if xmax is None else xmax

            # Reset carried signal metrics per file; use NaN until first valid reading
            saved_sinr = "NaN"
            saved_rsrp = "NaN"

            # Parse header to get column indices (column order varies across datasets)
            with open(input_file, "r") as infile:
                header = infile.readline().strip().split(",")
                col_idx = {name.strip(): i for i, name in enumerate(header)}
                ci_lat = col_idx["latency_ms"]
                ci_seq = col_idx["tx_seq_num"]
                ci_ts = col_idx["tx_timestamp_ms"]
                ci_lon = col_idx["tx_longitude"]
                ci_lat_gps = col_idx["tx_latitude"]
                ci_sinr = col_idx["sinr"]
                ci_rsrp = col_idx["rsrp"]
                max_ci = max(
                    ci_lat, ci_seq, ci_ts, ci_lon, ci_lat_gps, ci_sinr, ci_rsrp
                )

                for line in infile:
                    if not line or not line[0].isdigit():
                        continue

                    parts = line.strip().split(",")
                    if len(parts) <= max_ci:
                        skipped_outliers += 1
                        continue
                    try:
                        latency_raw = float(parts[ci_lat].strip())
                    except (ValueError, IndexError):
                        skipped_outliers += 1
                        continue
                    if np.isnan(latency_raw):
                        skipped_outliers += 1
                        continue

                    tx_seq_num = int(parts[ci_seq].strip())
                    timestamp = str(float(parts[ci_ts].strip()) * 1000.0)
                    latitude = parts[ci_lat_gps].strip()
                    longitude = parts[ci_lon].strip()

                    compensated = compensate_drift(latency_raw, tx_seq_num, coefficient)

                    # Skip rows where compensated value is far outside calibration range
                    # (clock jumps, NTP corrections, extreme drift residuals)
                    margin = (file_xmax - file_xmin) * 2.0
                    if (
                        compensated < file_xmin - margin
                        or compensated > file_xmax + margin
                    ):
                        skipped_outliers += 1
                        continue

                    latency = scale_values(compensated, xmin=file_xmin, xmax=file_xmax)

                    sinr_raw = parts[ci_sinr].strip()
                    if not sinr_raw or sinr_raw.startswith("N"):
                        sinr = saved_sinr
                        rsrp = saved_rsrp
                    else:
                        try:
                            sinr = str(
                                int(sinr_raw) / 10.0
                            )  # Modem x10 int units -> signed dB
                        except ValueError:
                            sinr = str(float(sinr_raw))  # Already dB (signed float)
                        rsrp = parts[ci_rsrp].strip()
                        saved_sinr = sinr
                        saved_rsrp = rsrp

                    sa_data[int(float(timestamp)) // 1000] = (latitude, longitude)

                    outfile.write(
                        f"{tx_seq_num},{timestamp},{latitude},{longitude},{latency},{sinr},{rsrp}\n"
                    )
                    out += 1

    if skipped_outliers:
        print(f"  Skipped {skipped_outliers} outlier rows")

    return sa_data


def trim_pc5(input_file, output_file):
    """
    Process PC5/C-V2X sidelink log files.

    Extracts latency and GPS coordinates from PC5 mode 4 logs.
    Filters out invalid entries (zero latency, incomplete fields).

    Args:
        input_file: Path to raw PC5 log file
        output_file: Path for output trimmed CSV

    Returns:
        Tuple of (line_count, gps_dict) where gps_dict maps
        timestamps to (latitude, longitude) tuples
    """
    out = 0
    pc5_data = {}

    with open(input_file, "r") as infile, open(output_file, "w") as outfile:
        for line in infile:
            if not line[0].isdigit():
                continue

            parts = line.strip().split(",")

            if len(parts) < 22:
                continue

            latency = parts[10].strip()
            try:
                if not (float(latency) > 0):
                    continue
            except ValueError:
                continue

            tx_seq_num = str(int(parts[15].strip()))
            tx_timestamp = str(float(parts[17].strip()) / 1000.0)
            tx_latitude = parts[20].strip()
            tx_longitude = parts[21].strip()

            pc5_data[int(float(tx_timestamp)) // 1000] = (tx_latitude, tx_longitude)

            outfile.write(
                f"{tx_seq_num},{tx_timestamp},{tx_latitude},{tx_longitude},{latency}\n"
            )
            out += 1

    return out, pc5_data


def _sanitize_dsrc_power(power_str: str) -> str:
    """Replace physically impossible positive modem sentinels (e.g., 16383 dBm) with noise floor."""
    try:
        if float(power_str) > 0:
            return "-102.0"
    except ValueError:
        pass
    return power_str


def trim_dsrc(input_file, output_file, pc5_data, sa_data):
    """
    Process DSRC (802.11p) log files with GPS matching.

    DSRC logs do not contain GPS coordinates directly. This function
    matches timestamps with PC5 or 5G data to obtain location.

    Args:
        input_file: Path to raw DSRC log file
        output_file: Path for output trimmed CSV
        pc5_data: GPS lookup dictionary from PC5 processing
        sa_data: GPS lookup dictionary from 5G processing

    Returns:
        Number of lines written to output file
    """
    out = 0

    with open(input_file, "r") as infile, open(output_file, "w") as outfile:
        for line in infile:
            parts = re.split(r"\s+", line.strip())
            if len(parts) < 16 or len(parts) > 17:
                continue

            tx_seq_num = str(int(parts[0]))
            timestamp = str(float(parts[9]) * 1000.0)
            power_ant1 = _sanitize_dsrc_power(parts[5])
            power_ant2 = _sanitize_dsrc_power(parts[6])
            latency = str(float(parts[10]) / 1000.0)  # Convert μs → ms

            ts = int(float(timestamp)) // 1000
            if ts not in pc5_data:
                if ts + 1 in pc5_data:
                    latitude, longitude = pc5_data.get(ts + 1, ("", ""))
                elif ts - 1 in pc5_data:
                    latitude, longitude = pc5_data.get(ts - 1, ("", ""))
                else:
                    if ts in sa_data:
                        latitude, longitude = sa_data.get(ts, ("", ""))
                    elif ts + 1 in sa_data:
                        latitude, longitude = sa_data.get(ts + 1, ("", ""))
                    elif ts - 1 in sa_data:
                        latitude, longitude = sa_data.get(ts - 1, ("", ""))
                    else:
                        latitude, longitude = MIN_LAT, MIN_LON
            else:
                latitude, longitude = pc5_data.get(ts, ("", ""))

            outfile.write(
                f"{tx_seq_num},{timestamp},{latitude},{longitude},{power_ant1},{power_ant2},{latency}\n"
            )
            out += 1

    return out


def get_first_timestamp(file):
    """
    Extract the first timestamp from a trimmed file for chronological sorting.

    Args:
        file: Path to trimmed CSV file

    Returns:
        First timestamp as float, or infinity if not found
    """
    with open(file, "r") as f:
        for line in f:
            if line[0].isdigit():
                return float(line.split(",")[1])
    return float("inf")


def append_files(output_file, files):
    """
    Combine multiple trimmed files into a single CSV with header.

    Args:
        output_file: Path for combined output file
        files: List of trimmed file paths to concatenate
    """
    with open(output_file, "w") as outfile:
        if "dsrc" in output_file:
            outfile.write(
                "tx_seq_num,tx_timestamp_ms,tx_latitude,tx_longitude,rsrp_1,rsrp_2,latency_ms\n"
            )
        elif "pc5" in output_file:
            outfile.write(
                "tx_seq_num,tx_timestamp_ms,tx_latitude,tx_longitude,latency_ms\n"
            )
        for file in files:
            with open(file, "r") as infile:
                for line in infile:
                    outfile.write(line)


def trim_folder(raw_dir, out_dir=None, th=None, xmin=None, xmax=None):
    """Trim all raw 5G, PC5, and DSRC log files in *raw_dir* into standardized CSVs."""
    out_dir = out_dir or raw_dir
    if out_dir != raw_dir:
        os.makedirs(out_dir, exist_ok=True)
        print(f"Raw logs:       {raw_dir}")
        print(f"Trimmed output: {out_dir}")

    # Raw logs are not CSVs; exclude pipeline outputs that may be in the same dir
    files_dsrc = sorted(
        f for f in find_files_with_string(raw_dir, "dsrc") if not f.endswith(".csv")
    )
    files_pc5 = sorted(
        f for f in find_files_with_string(raw_dir, "pc5") if not f.endswith(".csv")
    )
    files_5g = sorted(
        f for f in find_files_with_string(raw_dir, "5g") if not f.endswith(".csv")
    )
    print("Matching DSRC files:", files_dsrc)
    print("Matching PC5 files:", files_pc5)
    print("Matching 5G files:", files_5g)

    sa_data = trim_sa(
        files_5g,
        os.path.join(out_dir, "trim_5g.csv"),
        raw_dir,
        th=th,
        xmin=xmin,
        xmax=xmax,
    )

    combined_out_pc5 = 0
    combined_out_dsrc = 0
    trimmed_files_pc5 = []
    trimmed_files_dsrc = []

    for i, file in enumerate(files_pc5):
        output_file_pc5 = os.path.join(out_dir, f"trim_pc5_{i}.csv")
        output_file_dsrc = os.path.join(out_dir, f"trim_dsrc_{i}.csv")
        print(f"Trimming PC5 file {file}")
        out_pc5, pc5_data = trim_pc5(os.path.join(raw_dir, file), output_file_pc5)
        print(f"  Generated {out_pc5} lines for PC5")
        combined_out_pc5 += out_pc5
        trimmed_files_pc5.append(output_file_pc5)

        rsu_id = file.split("_")[2]
        matching_dsrc = [f for f in files_dsrc if rsu_id in f]
        if not matching_dsrc:
            print(f"  No matching DSRC file found for {file}")
            continue

        log_dsrc = matching_dsrc[0]
        print(f"Trimming DSRC file {log_dsrc}")
        out_dsrc = trim_dsrc(
            os.path.join(raw_dir, log_dsrc), output_file_dsrc, pc5_data, sa_data
        )
        print(f"  Generated {out_dsrc} lines for DSRC")
        combined_out_dsrc += out_dsrc
        trimmed_files_dsrc.append(output_file_dsrc)

    trimmed_files_pc5.sort(key=get_first_timestamp)
    append_files(os.path.join(out_dir, "trim_pc5.csv"), trimmed_files_pc5)
    print(f"Combined trimmed PC5 files into trim_pc5.csv ({combined_out_pc5} lines)")

    trimmed_files_dsrc.sort(key=get_first_timestamp)
    append_files(os.path.join(out_dir, "trim_dsrc.csv"), trimmed_files_dsrc)
    print(f"Combined trimmed DSRC files into trim_dsrc.csv ({combined_out_dsrc} lines)")

    for f in trimmed_files_pc5 + trimmed_files_dsrc:
        os.remove(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trim and combine V2X data")
    parser.add_argument(
        "--folder",
        type=str,
        required=True,
        help="Path to the folder containing the log files",
    )
    parser.add_argument(
        "--th",
        type=float,
        default=None,
        help="Drift threshold (auto-detect if omitted)",
    )
    parser.add_argument(
        "--xmin",
        type=float,
        default=None,
        help="Min scaling range (auto-detect if omitted)",
    )
    parser.add_argument(
        "--xmax",
        type=float,
        default=None,
        help="Max scaling range (auto-detect if omitted)",
    )
    args = parser.parse_args()

    trim_folder(args.folder, th=args.th, xmin=args.xmin, xmax=args.xmax)
