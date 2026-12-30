# End-to-End Pipeline Guide

This project has 6 stages forming a closed loop: raw logs, trimmed data, matched data, trained PyTorch models, RAT selection, queue simulation, and causal feedback/retraining.

```
Raw Logs --> Trim --> Match by GPS --> Train Models (PyTorch)
                                           |
                                           v
             +--- Network State (t-1) --> RAT Selection API
             |                                |
             |                          Predict latency/PDR
             |                          Select best RAT
             |                                |
             |                                v
             |                          Queue Simulator
             |                          DTMC sizes packet
             |                          PHY/MAC checks capacity
             |                                |
             |                                v
             |                           Transmit (t)
             |                                |
             |                                v
             |                        Actual Outcome (t)
             |                         /          \
             |                DTMC updates      Model retrains
             |                window PDR        every 500 samples
             |                     \              /
             +-------------- Next transmission <-+
```

---

## Running the Full Pipeline

`run_pipeline.py` (at `lstm/run_pipeline.py`) orchestrates all stages in a single process using direct Python imports and writes outputs to an isolated timestamped `output/run_YYYYMMDD_HHMMSS/` directory (or `--output_dir`). `scripts/run_pipeline.sh` is a thin shell wrapper that forwards all arguments to `python -m run_pipeline`.

```bash
# Full pipeline from raw logs (all 6 stages)
python -m run_pipeline --raw_data /path/to/raw_logs \
                       --data /path/to/trimmed_logs \
                       --model lstm --seed 42

# Start from trimmed CSVs (stages 2-6)
python -m run_pipeline --data /path/to/trimmed_logs \
                       --model lstm --seed 42

# Use preprocessed NPZ + existing models (stages 4-6)
python -m run_pipeline --npz output/5g_lstm_data.npz \
                       --model lstm --load existing --seed 42

# Incremental learning with new field data
python -m run_pipeline --data /path/to/trimmed_logs \
                       --new_data /path/to/new_logs \
                       --model lstm

# Multi-vehicle feedback loop (20 vehicles)
python -m run_pipeline --data /path/to/trimmed_logs \
                       --model lstm --num_vehicles 20 --seed 42
```

Individual stages can be skipped with `--skip_trimming`, `--skip_matching`, `--skip_training`, `--skip_selection`, or `--skip_feedback`. At least one data source (`--raw_data`, `--data`, `--npz`, or `--merged_csv`) must be provided.

Run `python -m run_pipeline --help` for the full argument reference, or `python -m run_batch --help` for multi-model/ablation batch runs.

---

## Stage 1: Trim Raw Logs (or Convert JSON Exports)

Raw vehicular network logs (5G, PC5, DSRC) contain noisy measurements with clock drift and inconsistent formats.

```bash
python -m scripts.trimmers --folder /path/to/raw_logs
```

**What it does:**

- Finds raw (non-CSV) files matching `5g`, `pc5`, `dsrc` in the folder
- **5G**: auto-detects IQR inliers and linear clock drift per file, applies signed drift compensation `-(data - seqnum * drift)`, scales latency to `16-45 ms`, preserves signed 3GPP SINR dB values, and initializes missing leading SINR/RSRP to `NaN`
- **PC5**: extracts latency, seq num, timestamp, GPS (validating `>= 22` fields and `float(latency) > 0`, preserving valid sub-1 ms latencies)
- **DSRC**: sanitizes positive modem sentinel values (`> 0 dBm`) on both antennas to `-102.0 dBm` and matches GPS from PC5/5G data (`exact`, `+1s`, `-1s`)

For Saturne/Cohda split-orient JSON exports (`df_ping.json`, `df_pc5.json`, `df_dsrc.json`, `df_gps.json`), use:

```bash
python -m scripts.convert_json_to_trim --input /path/to/json_dir --output /path/to/trimmed_data
```

**Outputs:** `trim_5g.csv`, `trim_pc5.csv`, `trim_dsrc.csv` with standardized columns:

```
tx_seq_num, tx_timestamp_ms, tx_latitude, tx_longitude, latency_ms, [sinr, rsrp, rsrp_1, rsrp_2]
```

---

## Stage 2: Match Data Across RATs by GPS

Since each RAT samples independently, measurements must be aligned spatially so models can be evaluated at the same physical positions.

```bash
python -m scripts.prepare_data --input /path/to/trimmed_data [--min_primary_latency 15.999] [--seed 42]
```

**What it does:**

- Uses 5G as the primary reference
- Computes 4-regime rolling PDR (`PDR_WINDOW = 10 s`, per-RAT `TX_INTERVAL_MS`: 5G `50 ms`, PC5/DSRC `20 ms`):
  - Normalizes the cold-start prefix of each capture segment by inclusive elapsed time (`normalize_warmup=True`) while keeping full steady-state `window_size / dt` after warm-up so mid-drive outage recovery ramps are preserved
  - Splits sessions only on backward jumps exceeding `window_size` (concatenated multi-RSU boundaries), keeping minor in-session UDP reordering intact
- Filters primary outliers (`latency_ms > min_primary_latency_ms`, default `15.999 ms` for Toulouse; set `0.0` for clean datasets) and secondary outliers (`latency_ms < 300.001 ms`)
- Deduplicates identical GPS points deterministically (`--seed`, default `42`), then matches PC5/DSRC to 5G locations via `scipy.spatial.cKDTree` Chebyshev (`p=np.inf`) box queries across progressive tolerances (`1x`, `10x`, ..., `50x` of `1e-5` deg)

**Outputs:**

- `matched_5g.csv`, `matched_pc5.csv`, `matched_dsrc.csv` -- aligned by GPS
- `super.csv` -- combined reference with `tx_latitude, tx_longitude, latency_ms_5g, pdr_5g`

---

## Stage 3: Train Models (PyTorch)

Train one dual-output PyTorch model per RAT.

```bash
# Train all 3 architectures for each RAT
python -m learning.main_torch --rat 5g --model lstm --data /path/to/trimmed_data --seed 42
python -m learning.main_torch --rat 5g --model gru  --data /path/to/trimmed_data --seed 42
python -m learning.main_torch --rat 5g --model rnn  --data /path/to/trimmed_data --seed 42

# Repeat for pc5 and dsrc
python -m learning.main_torch --rat pc5  --model lstm --data /path/to/trimmed_data --seed 42
python -m learning.main_torch --rat dsrc --model lstm --data /path/to/trimmed_data --seed 42
```

**What happens internally:**

1. Finds `trim_{rat}*.csv` files, interpolates GPS gaps, and computes 4-regime rolling PDR
2. Normalizes features using fixed-bound `MinMaxScaler(clip=True)` instances (`config.py`):
   - GPS: `[43.5570, 43.5650]` lat, `[1.4610, 1.4725]` lon
   - Latency (per-RAT `LATENCY_BOUNDS`): `5g: [0, 200]` ms, `pc5: [0, 100]` ms, `dsrc: [0, 25]` ms
   - PDR: `[0, 1]`
   - SINR (5G): `[-10, 45]` dB, RSRP (5G): `[-127, -67]` dBm, RSRP (DSRC): `[-150, -45]` dBm
3. Generates sliding-window sequences of length `TIMESTEPS = 10`, splitting into contiguous segments wherever `|dt| > SEQUENCE_MAX_GAP_MS` (`10_000 ms`, matching `PDR_WINDOW`) so training windows never bridge multi-second coverage blackouts or concatenated capture jumps
4. Trains the PyTorch architecture:
   ```
   Input(10 timesteps, n_features)
       -> RNN(64 units: LSTM / GRU / SimpleRNN)
       -> Linear(32, ReLU)
       -> latency_ms output (1, Sigmoid)
       -> pdr output (1, Sigmoid)
   ```
   Loss: weighted MSE `{latency: 1.0, pdr: 1.5}`. EarlyStopping monitors `val_loss` (`patience=5`, `restore_best_weights=True`, with fallback to `loss` when `validation_split=0`).
5. Saves preprocessed sequences to `{rat}_lstm_data.npz` and checkpoints to `.pt` (with CPU-portable `optimizer_state_dict`, safe under `torch.load(..., weights_only=True)`).

### RAT-specific feature sets

| RAT  | Features (n) |
|------|-------------|
| 5G   | lat, lon, latency, SINR, RSRP, PDR (6) |
| PC5  | lat, lon, latency, PDR (4) |
| DSRC | lat, lon, RSRP1, RSRP2, latency, PDR (6) |

### Outputs

- `models/{lstm|gru|rnn}_{5g|pc5|dsrc}_{timestamp}.pt`
- `output/{model}_{rat}_training_log_pt.csv` (per-epoch losses)
- `output/{model}_{rat}_training_history_pt.json`
- `output/{rat}_lstm_data.npz`

Plot loss curves with `python -m scripts.plot_history --rat 5g --output_dir output/run_...`.

---

## Stage 4: RAT Selection & Reporting

### Option A: Directory selection + analysis via CLI

```bash
# Produce super_merged.csv and bestRAT_super.csv
python -m selection.rat_selection --input /path/to/matched_data --model_type all

# Interactive Folium maps
python -m selection.rat_selection --input /path/to/bestRAT_super.csv --mode view

# Latency/PDR histograms (95% binomial CIs), MAE/RMSE table & plot, summary table
python -m selection.rat_selection --input /path/to/bestRAT_super.csv --mode data --output /path/to/output_dir
```

### Option B: Batch mode for queue simulator integration

```bash
python -m selection.file_integration --mode batch \
  --input /path/to/super_merged.csv \
  --output rat_decisions.csv \
  --model_type lstm
```

### Option C: Programmatic API

```python
from selection.api import RATSelectionAPI
from api_types import NetworkState

api = RATSelectionAPI(model_type="lstm")

state = NetworkState(
    timestamp_ms=1000,
    latitude=43.56, longitude=1.466,
    fiveg_latency_ms=25.0, fiveg_sinr=22.0, fiveg_rsrp=-80.0, fiveg_pdr=0.98,
    pc5_latency_ms=18.0, pc5_pdr=0.95,
    dsrc_latency_ms=12.0, dsrc_rsrp_1=-60.0, dsrc_rsrp_2=-55.0, dsrc_pdr=0.99,
)

decision = api.select_rat(state)
print(decision.selected_rat)          # e.g., RATType.DSRC
print(decision.predicted_latency_ms)  # e.g., 11.3
print(decision.predicted_pdr)         # e.g., 0.993
print(decision.all_predictions)       # predictions for all 3 RATs
```

### Selection algorithm

1. Predict latency + PDR for each RAT using causal sequences (edge-padded during warm-up)
2. Adjust predictions for packet size (`correct_pdr_for_packet_size`) and multi-vehicle MAC/PHY contention (`compute_contention_qos`)
3. Filter RATs where predicted PDR >= `0.99` (`PDR_RELIABILITY_THRESHOLD`)
4. Among reliable RATs, pick the one with lowest predicted latency; ties within `1.0 ms` (`LATENCY_TIE_MARGIN_MS`) prefer `5G > PC5 > DSRC`
5. If no RAT meets threshold: fall back to highest predicted PDR among available RATs (`>= 0.1`), then 5G, then `UNAVAILABLE`

---

## Stage 5: Queue Simulation + DTMC Packet Sizing

### Option A: CLI (standalone simulation)

```bash
python -m queuesim.queue_simulator --input rat_decisions.csv --output sim_results.csv

# Add --no-phy-limits to disable PHY constraints for comparison
```

### Option B: Programmatic (coupled with RAT selector)

```python
from selection.api import RATSelectionAPI, JointController
from queuesim.queue_simulator import QueueSimulator

api = RATSelectionAPI(model_type="lstm")
qsim = QueueSimulator(base_packet_size=1024, enforce_phy_limits=True)
controller = JointController(rat_selector=api, queue_sim=qsim)

rat_decision, packet_decision = controller.process_transmission(state)
```

### DTMC packet sizer

Maintains 4 packet size levels: `[1024, 2048, 3072, 4096]` bytes, transitioning based on a 1.0 s moving-window PDR:

| PDR observed | Action |
|---|---|
| `> 0.99` | Increase packet size (move up one level) |
| `< 0.95` | Decrease packet size (move down one level) |
| `0.95 - 0.99` | Stay at current size |

**PDR correction for packet size:** Short-circuits at `target_size == base_size` (preserving baseline `1.0`); for larger packets applies:

```
PDR(target_size) = min(PDR_base, 0.999) ^ ((target_size / 1024) ^ PDR_CORRECTION_EXPONENT)
```

with default `PDR_CORRECTION_EXPONENT = 1.0` (configurable via `--correction_exp`).

### PHY-layer & MAC contention constraints

| RAT | Channel / Model | Base latency |
|-----|-----------------|-------------|
| 5G NR | 20 MHz (106 RBs, 64QAM), OFDMA multi-UE scheduling | 15 ms |
| PC5 Mode 4 | 10 MHz (5 subchannels, QPSK), 3GPP TS 36.213 SB-SPS | 8 ms |
| DSRC 802.11p | 10 MHz (48 data subcarriers, QPSK 1/2), Bianchi CSMA/CA | 5 ms |

---

## Stage 6: Causal Feedback Loop & Online Retraining

Both `run_feedback_loop()` (single vehicle) and `run_multi_vehicle_loop()` (multi-vehicle with per-vehicle perturbations and contention) enforce strict causal alignment (`obs = t-1, tx = t`):

- Step `0` seeds the initial observation (`prev_state`)
- On every transmission step `k >= 1`, both the pQoS selector and the `--no-pqos` opportunistic baseline select from `state(k-1)` with zero lookahead, transmit/log against actual `state(k)` (counting `UNAVAILABLE` outages toward `total_packets` and `achieved_pdr`), and buffer the exact causal `[k-TIMESTEPS..k-1] -> y(k)` pair for incremental retraining every `retrain_interval` samples (default `500`, with post-epoch full-buffer validation and rollback on loss regression).

```bash
python -m scripts.feedback_loop \
  --input /path/to/super_merged.csv \
  --model_type lstm \
  --num_vehicles 10 \
  --retrain_interval 500 \
  --base_packet_size 1024 \
  --correction_exp 1.0 \
  --seed 42
```

### Batch incremental learning (offline, with new data)

```bash
python -m learning.main_torch --rat 5g --model lstm \
  --data /path/to/original_data \
  --new_data /path/to/new_field_data
```

Saves prediction logs to `output/prediction_log_{model}_{rat}_pt.csv` and retrained checkpoints to `models/retrained_{model}_{rat}_{timestamp}.pt`.

---

## Interleaved File Exchange (Phase 2)

If the RAT selector and queue simulator run as separate processes:

```bash
python -m selection.file_integration --mode exchange \
  --input data.csv \
  --exchange_dir /tmp/exchange \
  --output log.csv
```

Uses nanosecond `st_mtime_ns`-tracked file polling (`network_state.csv` -> `queue_context.csv` -> `rat_decision.csv`, synchronized via `sync.txt`) with NaN-safe CSV deserialization in `api_types.py`.
