"""
Tests for Phase 4 data ingestion modules:
- scripts/trimmers.py (drift compensation, multi-file 5G SA, PC5 bounds/sub-ms, DSRC sentinels)
- scripts/prepare_data.py (cKDTree golden equivalence, determinism, latency floor)
- scripts/convert_json_to_trim.py (pandas 3.x datetime resolutions/tz, null-safe merge, PC5 missing latency)
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.trimmers import (
    compensate_drift,
    trim_sa,
    trim_pc5,
    trim_dsrc,
)
from scripts.prepare_data import (
    TOLERANCE,
    _match_secondary_indices,
    match_data,
)
from scripts.convert_json_to_trim import (
    _ts_to_epoch_ms,
    _merge_asof_nearest,
    convert_pc5,
)


class TestTrimmers:
    """Tests for scripts/trimmers.py fixes."""

    @pytest.mark.parametrize("drift", [-0.0025, 0.0, 0.0025])
    def test_compensate_drift_negative_and_positive(self, drift):
        """compensate_drift must cancel linear clock drift of either sign."""
        base_latency = 1.9  # true positive compensated latency
        seqs = np.arange(0, 1000, 50)
        # Raw convention: negative latency with linear drift * seq
        raw = -base_latency + drift * seqs
        compensated = np.array(
            [compensate_drift(r, s, drift) for r, s in zip(raw, seqs)]
        )
        np.testing.assert_allclose(compensated, base_latency, atol=1e-12)

    def test_trim_sa_empty_file_list_raises(self, tmp_path):
        """trim_sa should raise ValueError when given an empty file list."""
        with pytest.raises(ValueError, match="No 5G SA log files"):
            trim_sa([], str(tmp_path / "out.csv"), str(tmp_path))

    def test_trim_sa_multi_file_signed_sinr_and_nan_init(self, tmp_path):
        """trim_sa processes all files, preserves negative SINR, and uses NaN before first valid reading."""
        header = (
            "tx_seq_num,tx_timestamp_ms,tx_latitude,tx_longitude,latency_ms,sinr,rsrp\n"
        )

        # File 1: negative drift, leading NaN SINR/RSRP, then negative x10 int SINR (-35 -> -3.5 dB)
        f1 = tmp_path / "5g_part1.txt"
        lines1 = [header]
        for seq in range(1, 21):
            lat_raw = -1.90 - 0.001 * seq - 0.0002 * (seq % 5)
            if seq == 1:
                sinr, rsrp = "NaN", "NaN"
            elif seq == 2:
                sinr, rsrp = "-35", "-95"
            else:
                sinr, rsrp = "-4.2", "-92"
            lines1.append(
                f"{seq},{1700000000 + seq * 0.05:.3f},43.5600,1.4650,{lat_raw:.6f},{sinr},{rsrp}\n"
            )
        f1.write_text("".join(lines1))

        # File 2: positive drift, positive SINR
        f2 = tmp_path / "5g_part2.txt"
        lines2 = [header]
        for seq in range(1, 21):
            lat_raw = -1.90 + 0.001 * seq - 0.0002 * (seq % 5)
            lines2.append(
                f"{seq},{1700000100 + seq * 0.05:.3f},43.5610,1.4660,{lat_raw:.6f},125,-85\n"
            )
        f2.write_text("".join(lines2))

        out_csv = tmp_path / "trim_5g.csv"
        sa_data = trim_sa(["5g_part1.txt", "5g_part2.txt"], str(out_csv), str(tmp_path))

        df = pd.read_csv(out_csv)
        assert len(df) == 40
        # Leading missing SINR/RSRP must be NaN, not 0
        assert pd.isna(df["sinr"].iloc[0])
        assert pd.isna(df["rsrp"].iloc[0])
        # Negative SINR values must retain their sign
        assert df["sinr"].iloc[1] == pytest.approx(-3.5)
        assert df["sinr"].iloc[2] == pytest.approx(-4.2)
        # Second file rows present with expected x10 conversion
        assert df["sinr"].iloc[25] == pytest.approx(12.5)
        assert len(sa_data) > 0

    def test_trim_pc5_bounds_and_sub_ms_latency(self, tmp_path):
        """trim_pc5 skips <22-column lines and <=0 latencies, but keeps sub-1 ms latencies."""
        raw = tmp_path / "pc5_raw.txt"

        def _make_pc5_row(n_cols, latency, seq, ts_us, lat, lon):
            cols = ["0"] * n_cols
            cols[0] = "1"
            cols[10] = str(latency)
            cols[15] = str(seq)
            cols[17] = str(ts_us)
            cols[20] = str(lat)
            if n_cols > 21:
                cols[21] = str(lon)
            return ",".join(cols) + "\n"

        raw.write_text(
            "".join(
                [
                    "header_line\n",
                    _make_pc5_row(
                        21, "5.0", 1, 1000000, 43.56, 1.46
                    ),  # truncated (<22)
                    _make_pc5_row(22, "0.0", 2, 1020000, 43.56, 1.46),  # zero latency
                    _make_pc5_row(22, "-1.5", 3, 1040000, 43.56, 1.46),  # negative
                    _make_pc5_row(
                        22, "0.85", 4, 1060000, 43.56, 1.46
                    ),  # sub-1 ms VALID
                    _make_pc5_row(
                        22, "12.5", 5, 1080000, 43.561, 1.461
                    ),  # normal VALID
                ]
            )
        )

        out = tmp_path / "trim_pc5.csv"
        count, gps = trim_pc5(str(raw), str(out))

        assert count == 2
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 2
        assert float(lines[0].split(",")[4]) == pytest.approx(0.85)
        assert float(lines[1].split(",")[4]) == pytest.approx(12.5)
        assert len(gps) >= 1

    def test_trim_dsrc_sanitizes_both_antennas(self, tmp_path):
        """trim_dsrc replaces positive modem sentinels on both power_ant1 and power_ant2."""
        raw = tmp_path / "dsrc_raw.txt"

        def _make_dsrc_line(seq, p1, p2, ts_s, lat_us):
            # 16 whitespace-separated columns
            cols = ["0"] * 16
            cols[0] = str(seq)
            cols[5] = str(p1)
            cols[6] = str(p2)
            cols[9] = str(ts_s)
            cols[10] = str(lat_us)
            return " ".join(cols) + "\n"

        raw.write_text(
            "".join(
                [
                    _make_dsrc_line(1, "16383", "16383.0", "1700000000.0", "2500"),
                    _make_dsrc_line(2, "-78.5", "200.0", "1700000000.02", "3000"),
                    _make_dsrc_line(3, "-82.0", "-85.5", "1700000000.04", "1500"),
                ]
            )
        )

        out = tmp_path / "trim_dsrc.csv"
        pc5_gps = {1700000000: ("43.56", "1.465")}
        count = trim_dsrc(str(raw), str(out), pc5_gps, {})

        assert count == 3
        rows = [line.split(",") for line in out.read_text().strip().splitlines()]
        # Row 1: both sentinels replaced
        assert rows[0][4] == "-102.0"
        assert rows[0][5] == "-102.0"
        # Row 2: ant1 kept, ant2 positive sentinel replaced
        assert rows[1][4] == "-78.5"
        assert rows[1][5] == "-102.0"
        # Row 3: both negative dBm values preserved
        assert rows[2][4] == "-82.0"
        assert rows[2][5] == "-85.5"


class TestPrepareData:
    """Tests for scripts/prepare_data.py cKDTree matching and determinism."""

    def test_ckdtree_matches_bruteforce_exactly(self):
        """cKDTree matching must produce 100% identical indices to brute-force box search."""
        rng = np.random.default_rng(123)
        tolerances = (TOLERANCE, *(TOLERANCE * 10 * i for i in range(1, 6)))

        # Construct secondary points including duplicates within same box to test iloc[0] tie-break
        sec_coords = np.column_stack(
            [
                rng.uniform(43.558, 43.562, size=250),
                rng.uniform(1.464, 1.468, size=250),
            ]
        )
        # Add primary queries spanning: exact hit, small offsets, large offsets, miss, NaN
        primary_coords = np.vstack(
            [
                sec_coords[:20] + rng.uniform(-5e-6, 5e-6, size=(20, 2)),
                sec_coords[20:40] + rng.uniform(-2.5e-4, 2.5e-4, size=(20, 2)),
                np.array([[43.9, 1.9], [np.nan, 1.465], [43.56, np.nan]]),
                rng.uniform(43.558, 43.562, size=(40, 2)),
            ]
        )

        # Reference brute-force implementation (original DataFrame logic)
        expected = np.full(len(primary_coords), -1, dtype=np.int64)
        for idx, (lat, lon) in enumerate(primary_coords):
            for tol in tolerances:
                hits = np.flatnonzero(
                    (np.abs(sec_coords[:, 0] - lat) <= tol)
                    & (np.abs(sec_coords[:, 1] - lon) <= tol)
                )
                if len(hits) > 0:
                    expected[idx] = hits[0]
                    break

        actual = _match_secondary_indices(primary_coords, sec_coords, tolerances)
        np.testing.assert_array_equal(actual, expected)

    def test_match_data_deterministic_and_latency_floor(self, tmp_path):
        """match_data produces deterministic outputs with fixed seed and honors min_primary_latency_ms."""
        # Create two duplicate GPS points with different latencies + one low-latency point (5 ms)
        df_5g = pd.DataFrame(
            {
                "tx_seq_num": [1, 2, 3, 4],
                "tx_timestamp_ms": [0.0, 50.0, 100.0, 150.0],
                "tx_latitude": [43.5600, 43.5600, 43.5605, 43.5610],
                "tx_longitude": [1.4650, 1.4650, 1.4655, 1.4660],
                "latency_ms": [20.0, 25.0, 5.0, 30.0],
                "sinr": [15.0, 16.0, 17.0, 18.0],
                "rsrp": [-85.0, -86.0, -87.0, -88.0],
            }
        )
        df_pc5 = pd.DataFrame(
            {
                "tx_seq_num": [1, 2, 3],
                "tx_timestamp_ms": [0.0, 20.0, 40.0],
                "tx_latitude": [43.560005, 43.560505, 43.561005],
                "tx_longitude": [1.465005, 1.465505, 1.466005],
                "latency_ms": [10.0, 11.0, 12.0],
            }
        )

        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        dir_low = tmp_path / "run_low"
        for d in (dir_a, dir_b, dir_low):
            d.mkdir()
            df_5g.to_csv(d / "trim_5g.csv", index=False)
            df_pc5.to_csv(d / "trim_pc5.csv", index=False)

        match_data(str(dir_a), secondary=["trim_pc5.csv"], seed=42)
        match_data(str(dir_b), secondary=["trim_pc5.csv"], seed=42)

        # Deterministic across runs
        assert (dir_a / "matched_5g.csv").read_text() == (
            dir_b / "matched_5g.csv"
        ).read_text()
        assert (dir_a / "matched_pc5.csv").read_text() == (
            dir_b / "matched_pc5.csv"
        ).read_text()
        # Default floor 15.999 filters out the 5.0 ms row -> 2 unique GPS rows
        assert len(pd.read_csv(dir_a / "matched_5g.csv")) == 2

        # Custom floor 0.0 retains the 5.0 ms row -> 3 unique GPS rows
        match_data(
            str(dir_low),
            secondary=["trim_pc5.csv"],
            min_primary_latency_ms=0.0,
            seed=42,
        )
        assert len(pd.read_csv(dir_low / "matched_5g.csv")) == 3


class TestConvertJsonToTrim:
    """Tests for scripts/convert_json_to_trim.py pandas 3.x & null safety."""

    @pytest.mark.parametrize(
        "dtype",
        [
            "datetime64[s]",
            "datetime64[ms]",
            "datetime64[us]",
            "datetime64[ns]",
            "datetime64[us, UTC]",
        ],
    )
    def test_ts_to_epoch_ms_all_resolutions_and_tz(self, dtype):
        """_ts_to_epoch_ms must return identical epoch-ms across all datetime resolutions and UTC tz."""
        ts = pd.Series(["2024-01-01 00:00:00", "2024-01-01 00:00:01"]).astype(dtype)
        expected = np.array([1704067200000.0, 1704067201000.0])
        actual = _ts_to_epoch_ms(ts).to_numpy(dtype=float)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_merge_asof_nearest_handles_nulls(self):
        """_merge_asof_nearest should tolerate null timestamps on either side without raising."""
        left = pd.DataFrame({"ts": [1000.0, np.nan, 2000.0], "val": [1, 2, 3]})
        right = pd.DataFrame(
            {"r_ts": [np.nan, 1005.0, 1995.0], "sinr": [99.0, 15.0, 22.0]}
        )

        merged = _merge_asof_nearest(
            left, right, "ts", "r_ts", ["sinr"], tolerance_ms=50
        )
        assert len(merged) == 3
        valid_rows = merged.dropna(subset=["ts"]).sort_values("ts")
        np.testing.assert_allclose(valid_rows["sinr"].to_numpy(), [15.0, 22.0])
        null_rows = merged[merged["ts"].isna()]
        assert len(null_rows) == 1
        assert pd.isna(null_rows["sinr"].iloc[0])

        # All-null right table still succeeds cleanly
        right_all_null = pd.DataFrame({"r_ts": [np.nan], "sinr": [10.0]})
        merged_empty = _merge_asof_nearest(
            left, right_all_null, "ts", "r_ts", ["sinr"], tolerance_ms=50
        )
        assert len(merged_empty) == 3
        assert merged_empty["sinr"].isna().all()

    def test_convert_pc5_missing_latency_column(self, tmp_path):
        """convert_pc5 should not raise KeyError when no latency column is present."""
        df = pd.DataFrame(
            {
                "tx_seq_num": [1, 2],
                "tx_timestamp (us)": [1_000_000, 1_020_000],
                "Latitude": [43.56, 43.561],
                "Longitude": [1.465, 1.466],
            }
        )
        df.to_json(tmp_path / "df_pc5.json", orient="split")

        out = convert_pc5(str(tmp_path))
        assert out is not None
        assert len(out) == 0
        assert list(out.columns) == [
            "tx_seq_num",
            "tx_timestamp_ms",
            "tx_latitude",
            "tx_longitude",
            "latency_ms",
        ]
