# RAT Performance Prediction for Vehicular Networks

A PyTorch machine learning framework for predicting network Quality of Service (QoS) metrics and enabling intelligent Radio Access Technology (RAT) selection in vehicular communication systems.

## Overview

This project implements LSTM, GRU, and SimpleRNN models in PyTorch to predict latency and Packet Delivery Rate (PDR) for three Radio Access Technologies:

- **5G SA** (5G Standalone)
- **PC5/C-V2X** (Cellular Vehicle-to-Everything sidelink)
- **DSRC** (Dedicated Short-Range Communications / 802.11p)

The predictions enable proactive RAT selection, allowing vehicles to switch to the optimal network technology before QoS degrades, rather than reacting after failures occur.

## Features

- **Dual-output neural networks**: Simultaneous prediction of latency and PDR with sigmoid output heads
- **Multiple architectures**: LSTM, GRU, and SimpleRNN with identical interfaces (`cuda` / `mps` / `cpu`)
- **Incremental learning**: Causal online model updates (`obs = t-1, tx = t`) with rollback protection
- **Clock drift compensation**: Automatic signed linear-drift correction for unsynchronized 5G clocks
- **Fast deterministic GPS alignment**: Cross-RAT matching via `scipy.spatial.cKDTree`
- **Interactive visualization**: Folium maps showing RAT selection along vehicle routes
- **Comprehensive statistics**: Latency/PDR histograms with 95% binomial CIs, MAE/RMSE tables, and confidence intervals

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Dependencies

Install required packages:

```bash
pip install torch pandas numpy scikit-learn matplotlib tqdm folium scipy tabulate python-dotenv simpy pytest
```

### Clone and Setup

```bash
git clone <repository-url>
cd lstm
```

## Project Structure

```
lstm/
|-- config.py                      # Centralized configuration: bounds, hyperparameters, PHY params, scalers
|-- api_types.py                   # Data structures for queue simulator integration
|-- utils.py                       # Utility functions: file discovery, model loading, row conversion
|-- run_pipeline.py                # End-to-end pipeline runner (direct Python imports, isolated run dirs)
|-- run_batch.py                   # Multi-model/ablation batch experiment runner
|
|-- learning/                      # PyTorch ML training pipeline
|   |-- main_torch.py              # Training entry point, TorchMetricsLogger, incremental learning
|   |-- model_torch.py             # LSTM/GRU/RNN architectures, dual-output heads, checkpointing (.pt)
|   |-- data_preprocessing.py      # 4-regime rolling PDR, MinMaxScaler, gap-aware sequence generation
|   `-- seed.py                    # Deterministic RNG seeding (Python, NumPy, PyTorch)
|
|-- queuesim/                      # Queue simulator + PHY/MAC layer
|   |-- queue_simulator.py         # SimPy-based queue simulator with DTMC packet sizing
|   |-- phy_layer.py               # PHY capacity + 802.11p CSMA / 3GPP SB-SPS / 5G OFDMA contention
|   |-- dtmc_sizer.py              # DTMC adaptive packet sizer
|   `-- sim_types.py               # TransmissionRecord, SimulationMetrics
|
|-- selection/                     # RAT selection API + integration
|   |-- api.py                     # RATSelectionAPI and JointController classes
|   |-- rat_selection.py           # RAT selection algorithms, Folium visualization, statistics
|   `-- file_integration.py        # File-based integration for batch/interleaved processing
|
|-- scripts/                       # Data prep, feedback loop & visualization CLI tools
|   |-- feedback_loop.py           # Causal single-/multi-vehicle feedback loop with online retraining
|   |-- trimmers.py                # Raw V2X/5G log processing, signed clock drift compensation
|   |-- convert_json_to_trim.py    # Saturne/Cohda df_*.json -> trim_*.csv converter
|   |-- prepare_data.py            # Deterministic cKDTree cross-RAT GPS matching
|   |-- plot_history.py            # Training vs validation loss curve plotter
|   `-- run_pipeline.sh            # Thin shell wrapper around `python -m run_pipeline`
|
|-- legacy/                        # Deprecated files (archived)
|-- tests/                         # Pytest unit and integration test suite
|-- models/                        # Saved PyTorch checkpoints (.pt files)
|-- output/                        # Per-run output directories (output/run_YYYYMMDD_HHMMSS/)
`-- doc/                           # Pipeline guide and migration documentation
```

## Usage

### Full Pipeline (Recommended)

`run_pipeline.py` orchestrates all stages (trim, match, train, select, feedback) in a single process, writing outputs into a timestamped `output/run_YYYYMMDD_HHMMSS/` directory (or `--output_dir`).

```bash
# Full pipeline from raw logs
python -m run_pipeline --raw_data /path/to/raw_logs \
                       --data /path/to/trimmed_logs \
                       --model lstm --seed 42

# Skip trimming, start from existing trimmed CSVs
python -m run_pipeline --data /path/to/trimmed_logs \
                       --model lstm --seed 42

# Use preprocessed NPZ files with existing models
python -m run_pipeline --npz output/5g_lstm_data.npz \
                       --model lstm --load existing --seed 42

# Incremental learning with new field data
python -m run_pipeline --data /path/to/trimmed_logs \
                       --new_data /path/to/new_logs \
                       --model lstm

# Multi-vehicle feedback loop (20 vehicles)
python -m run_pipeline --data /path/to/trimmed_logs \
                       --model lstm --num_vehicles 20 --seed 42

# RAT selection only (skip training, use existing models)
python -m run_pipeline --data /path/to/trimmed_logs \
                       --model lstm --skip_training
```

**Key options:**

| Argument | Description |
|----------|-------------|
| `--raw_data` | Raw log folder (triggers trimming step) |
| `--data` | Trimmed CSV folder (training + matching) |
| `--npz` | Preprocessed NPZ archive (skips CSV processing) |
| `--new_data` | New data folder for incremental learning |
| `--merged_csv` | Pre-built `super_merged.csv` (skips selection) |
| `--model` | Architecture: `lstm`, `gru`, or `rnn` (default: `lstm`) |
| `--rats` | RATs to train (default: `5g pc5 dsrc`) |
| `--device` | PyTorch device: `auto`, `cpu`, `cuda`, `mps` (default: `auto`) |
| `--num_vehicles` | Number of vehicles for feedback loop (default: `1`) |
| `--base_packet_size` | Base packet size in bytes (default: `1024`) |
| `--correction_exp` | PDR packet-size correction exponent (default: `1.0`) |
| `--no-dtmc` / `--no-pqos` | Ablation switches for fixed packet size / opportunistic baseline |
| `--output_dir` | Explicit output directory (default: timestamped `output/run_...`) |
| `--seed` | Random seed for reproducibility |
| `--skip_*` | Skip stages: `--skip_trimming`, `--skip_matching`, `--skip_training`, `--skip_selection`, `--skip_feedback` |

For multi-model and multi-vehicle ablation sweeps, use `python -m run_batch --help`.

### Individual Pipeline Stages

See [doc/PIPELINE.md](doc/PIPELINE.md) for detailed stage-by-stage documentation.

#### Step 1: Trim Raw Logs (or Convert JSON Exports)

```bash
python -m scripts.trimmers --folder /path/to/raw_logs
# Or convert Saturne/Cohda split-orient JSON exports:
python -m scripts.convert_json_to_trim --input /path/to/json_dir --output /path/to/trimmed_data
```

Generates `trim_5g.csv`, `trim_pc5.csv`, and `trim_dsrc.csv`.

#### Step 2: Match Cross-RAT Data

```bash
python -m scripts.prepare_data --input /path/to/trimmed_data [--min_primary_latency 15.999] [--seed 42]
```

Outputs `matched_5g.csv`, `matched_pc5.csv`, `matched_dsrc.csv`, and `super.csv`.

#### Step 3: Model Training

```bash
# Train from trimmed CSVs
python -m learning.main_torch --rat 5g --model lstm --data /path/to/trimmed_logs --new_data /path/to/new_logs

# Load preprocessed NPZ archive
python -m learning.main_torch --rat pc5 --model gru --npz /path/to/pc5_lstm_data.npz
```

| Argument | Description |
|----------|-------------|
| `--rat` | RAT type: `5g`, `pc5`, or `dsrc` (required) |
| `--model` | Architecture: `lstm`, `gru`, or `rnn` (required) |
| `--data` | Path to training CSV folder |
| `--new_data` | Path to new data for incremental learning |
| `--npz` | Path to preprocessed NPZ archive |
| `--load` | Model `.pt` path to load, omitted for latest, or `none` to train fresh |
| `--epochs` | Number of training epochs (default: `100`) |
| `--seed` | Random seed for reproducible training |
| `--device` | PyTorch device: `auto`, `cpu`, `cuda`, `mps` |

#### Step 4: RAT Selection and Analysis

```bash
# Generate predictions and bestRAT_super.csv for all models
python -m selection.rat_selection --input /path/to/matched_data --model_type all

# Visualize RAT selection on interactive Folium maps
python -m selection.rat_selection --input /path/to/bestRAT_super.csv --mode view

# Generate histograms (95% binomial CIs), MAE/RMSE tables, and summary statistics
python -m selection.rat_selection --input /path/to/bestRAT_super.csv --mode data --output /path/to/output_dir
```

#### Visualize Training History

```bash
python -m scripts.plot_history --rat 5g --output_dir output/run_...
```

## Configuration

Key parameters in `config.py`:

### Training Hyperparameters

```python
TIMESTEPS = 10              # Input sequence length
EPOCHS = 100                # Maximum training epochs
BATCH_SIZE = 32             # Training batch size
VALIDATION_SPLIT = 0.15     # Fraction for validation (monitored by EarlyStopping)
EARLY_STOPPING_PATIENCE = 5 # Epochs before early stop on val_loss
```

### Data Collection & Sequence Parameters

```python
TX_INTERVAL_MS = {
    "5g": 50,               # 5G SA OBU test traffic (~20 Hz)
    "pc5": 20,              # C-V2X PC5 sidelink (50 Hz)
    "dsrc": 20,             # DSRC broadcast (50 Hz)
}
DEFAULT_TX_INTERVAL_MS = 100
PDR_WINDOW = 10             # Rolling PDR window (seconds)
SEQUENCE_MAX_GAP_MS = 10000 # Max timestamp jump within a single LSTM sequence
```

### Signal Quality & GPS Bounds (Toulouse, France Test Area)

```python
MIN_LAT, MAX_LAT = 43.5570, 43.5650
MIN_LON, MAX_LON = 1.4610, 1.4725

LATENCY_BOUNDS = {
    "5g": (0, 200),
    "pc5": (0, 100),
    "dsrc": (0, 25),
}
MIN_SINR_5G, MAX_SINR_5G = -10, 45   # 3GPP SINR (dB)
MIN_RSRP_5G, MAX_RSRP_5G = -127, -67
MIN_RSRP_DSRC, MAX_RSRP_DSRC = -150, -45
```

### RAT Selection & DTMC Defaults

```python
PDR_RELIABILITY_THRESHOLD = 0.99
PDR_AVAILABILITY_THRESHOLD = 0.1
OPPORTUNISTIC_PDR_THRESHOLD = 0.05
LATENCY_TIE_MARGIN_MS = 1.0

DTMC_PACKET_SIZES = [1024, 2048, 3072, 4096]
PDR_CORRECTION_EXPONENT = 1.0
```

## Model Architecture (`learning/model_torch.py`)

The dual-output PyTorch architecture predicts normalized latency and PDR simultaneously:

```
Input (batch, 10 timesteps, n_features)
    |
    v
RNN Layer (64 units) - LSTM / GRU / SimpleRNN
    |
    v
Linear (32 units, ReLU activation)
    |
    +---> Linear (1) + Sigmoid --> latency_ms output [0, 1]
    |
    +---> Linear (1) + Sigmoid --> pdr output [0, 1]
```

**Loss function**: Weighted MSE with `latency=1.0`, `pdr=1.5` (PDR weighted higher for reliability). Checkpoints are saved as `.pt` files with CPU-portable weights and optimizer state (`weights_only=True` safe).

### RAT-Specific Features

| RAT  | Features | Count |
|------|----------|-------|
| 5G   | lat, lon, latency, SINR, RSRP, PDR | 6 |
| PC5  | lat, lon, latency, PDR | 4 |
| DSRC | lat, lon, RSRP1, RSRP2, latency, PDR | 6 |

## Output Files

- **Models**: `models/{lstm|gru|rnn}_{5g|pc5|dsrc}_{timestamp}.pt` and `models/retrained_{model}_{rat}_{timestamp}.pt`
- **Training Logs**: `output/{model}_{rat}_training_log_pt.csv`, `output/{model}_{rat}_training_history_pt.json`
- **Predictions**: `output/prediction_log_{model}_{rat}_pt.csv`, `bestRAT_super.csv`
- **Preprocessed Data**: `output/{rat}_lstm_data.npz`
- **Visualizations & Tables**: `rat_map_{model}.html`, `latency_histogram.png`, `pdr_histogram.png`, `rmse_pred_plot.png`, `best_perf_table.csv`, `best_rmse_table.csv`

## Testing

```bash
pytest lstm/tests -q
```
