"""
Full RAT-selection pipeline: data prep -> training -> RAT selection ->
feedback loop (single or multi-vehicle).

Usage examples:

    # Full pipeline from raw logs (trim + match + train + select + feedback)
    python -m run_pipeline --raw_data /path/to/raw_logs --model lstm --seed 42

    # Same, but write trimmed output to a separate folder
    python -m run_pipeline --raw_data /path/to/raw_logs \
                           --data /path/to/trimmed_output \
                           --model lstm --seed 42

    # Skip trimming, use existing trimmed CSVs (train + select + feedback)
    python -m run_pipeline --data /path/to/trimmed_logs \
                           --model lstm --seed 42

    # Use preprocessed NPZ (skip CSV processing) + existing models
    python -m run_pipeline --npz output/5g_lstm_data.npz \
                           --model lstm --load existing --seed 42

    # Incremental learning with new data
    python -m run_pipeline --data /path/to/trimmed_logs \
                           --new_data /path/to/new_logs \
                           --model lstm

    # Multi-vehicle feedback loop (20 vehicles)
    python -m run_pipeline --data /path/to/trimmed_logs \
                           --model lstm --num_vehicles 20 --seed 42

    # RAT selection only (skip training, use existing models)
    python -m run_pipeline --data /path/to/trimmed_logs \
                           --model lstm --skip_training
"""

import sys
import os
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path for direct imports
_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

import config


def banner(msg: str) -> None:
    print()
    print("=" * 64)
    print(f"  {msg}")
    print("=" * 64)
    print()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end RAT-selection pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    data = p.add_argument_group("Data sources (at least one required)")
    data.add_argument(
        "--raw_data", default="", help="Raw log folder (triggers trimming step)"
    )
    data.add_argument(
        "--data",
        default="",
        help="Trimmed CSV folder (training + matching). "
        "When used with --raw_data, trimmed output is "
        "written here instead of into the raw folder",
    )
    data.add_argument(
        "--new_data", default="", help="New data folder (incremental learning)"
    )
    data.add_argument(
        "--npz", default="", help="Preprocessed NPZ archive (skips CSV processing)"
    )
    data.add_argument(
        "--merged_csv",
        default="",
        help="Pre-built super_merged CSV (skips selection, goes to feedback)",
    )

    model = p.add_argument_group("Model options")
    model.add_argument(
        "--model",
        default="lstm",
        choices=["lstm", "gru", "rnn"],
        help="Model architecture (default: lstm)",
    )
    model.add_argument(
        "--rats",
        nargs="+",
        default=["5g", "pc5", "dsrc"],
        choices=["5g", "pc5", "dsrc"],
        help="RATs to train (default: 5g pc5 dsrc)",
    )
    model.add_argument(
        "--load",
        default="none",
        help='Model loading: "none"=train fresh (default), '
        '"existing"=load latest, or path to .pt',
    )
    model.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Training epochs (default: 100 from config)",
    )
    model.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device for training & selection: auto (cuda->mps->cpu), cpu, cuda, mps (default: auto)",
    )
    model.add_argument(
        "--feedback_device",
        type=str,
        default="cpu",
        help="PyTorch device for feedback loop inference/retraining (default: cpu)",
    )

    fb = p.add_argument_group("Feedback loop options")
    fb.add_argument(
        "--num_vehicles",
        type=int,
        default=1,
        help="Number of vehicles (default: 1 = single-vehicle)",
    )
    fb.add_argument(
        "--retrain_interval",
        type=int,
        default=500,
        help="Samples before retraining (default: 500)",
    )
    fb.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility"
    )
    fb.add_argument(
        "--base_packet_size",
        type=int,
        default=1024,
        help="Base packet size in bytes (default: 1024)",
    )
    fb.add_argument(
        "--correction_exp",
        "--correction-exp",
        "--correction_exponent",
        dest="correction_exp",
        type=float,
        default=config.PDR_CORRECTION_EXPONENT,
        help="PDR correction exponent (default: 1.0)",
    )
    fb.add_argument(
        "--tx-interval",
        "--tx_interval",
        dest="tx_interval",
        type=int,
        default=None,
        help="Override TX interval in ms for all RATs (default: per-RAT from config)",
    )
    fb.add_argument(
        "--no-dtmc",
        action="store_true",
        help="Disable DTMC adaptive packet sizing (use fixed base_packet_size)",
    )
    fb.add_argument(
        "--no-pqos",
        action="store_true",
        help="Disable pQoS model inference (opportunistic baseline)",
    )
    fb.add_argument(
        "--output_dir",
        default="",
        help="Explicit output directory (skips auto-naming run_...)",
    )
    fb.add_argument(
        "--output_root",
        default="",
        help="Base directory for auto-named run_* folders (default: config.OUTPUT_DIR)",
    )

    skip = p.add_argument_group("Skip stages")
    skip.add_argument("--skip_trimming", action="store_true")
    skip.add_argument("--skip_matching", action="store_true")
    skip.add_argument("--skip_training", action="store_true")
    skip.add_argument("--skip_selection", action="store_true")
    skip.add_argument("--skip_feedback", action="store_true")

    args = p.parse_args(argv)

    if not any([args.raw_data, args.data, args.npz, args.merged_csv]):
        p.error("provide at least one of --raw_data, --data, --npz, or --merged_csv")
    if args.tx_interval is not None and args.tx_interval <= 0:
        p.error("--tx-interval must be > 0")

    return args


def stage_trim(args) -> None:
    """Stage 1: Trim raw logs using direct function calls."""
    if not args.raw_data or args.skip_trimming:
        print("-- Skipping trimming (no --raw_data or --skip_trimming)")
        return

    banner("Stage 1: Trimming raw logs")

    from scripts.trimmers import trim_folder

    raw_dir = args.raw_data
    out_dir = args.data if args.data else raw_dir
    trim_folder(raw_dir, out_dir=out_dir)

    if not args.data:
        args.data = raw_dir


def stage_match(args) -> None:
    """Stage 2: GPS-match cross-RAT data."""
    if not args.data or args.skip_matching:
        print("-- Skipping matching (no --data or --skip_matching)")
        return

    required = ["matched_5g.csv", "matched_dsrc.csv", "matched_pc5.csv", "super.csv"]
    all_present = all(Path(args.data, f).is_file() for f in required)

    if not all_present:
        banner("Stage 2: Matching cross-RAT data by GPS")
        from scripts.prepare_data import match_data

        match_data(args.data)
    else:
        print(f"-- All matched CSVs present in {args.data}, skipping matching")


def stage_train(args, output_dir: Optional[str] = None) -> None:
    """Stage 3: Train models using direct function calls."""
    if args.skip_training:
        print("-- Skipping training (--skip_training)")
        return

    banner(f"Stage 3: Training models ({args.model} for: {' '.join(args.rats)})")

    from learning.main_torch import (
        load_csv_data,
        prepare_data,
        resolve_load_model_path,
        train_single_model_torch,
    )
    from learning.model_torch import (
        automatic_train_torch,
        load_torch_model,
        resolve_torch_device,
    )
    from config import (
        TIMESTEPS,
        EPOCHS,
        PDR_WINDOW,
        FEATURES_COUNT,
        get_tx_interval_ms,
        MODEL_DIR,
    )
    from utils import find_files_with_string, ensure_dir_exists

    out_dir = output_dir or config.OUTPUT_DIR
    target_device = resolve_torch_device(args.device)
    print(f"PyTorch training device: {target_device} (requested: {args.device})")

    if args.seed is not None:
        from learning.seed import set_torch_seed

        set_torch_seed(args.seed)

    ensure_dir_exists(MODEL_DIR)
    ensure_dir_exists(out_dir)

    MODEL_TYPE = args.model
    epochs = args.epochs if args.epochs else EPOCHS

    for rat in args.rats:
        print(f"---- Training {MODEL_TYPE} for {rat} ----")

        # Resolve data source
        data_npz = None
        data_path = None
        if args.npz:
            npz_dir = str(Path(args.npz).parent)
            rat_npz = os.path.join(npz_dir, f"{rat}_lstm_data.npz")
            if Path(rat_npz).is_file():
                data_npz = rat_npz
            else:
                print(f"  Warning: {rat_npz} not found, falling back to CSV")
                if args.data:
                    data_path = args.data
                else:
                    print(f"  Error: no data for {rat}")
                    continue
        elif args.data:
            data_path = args.data
        else:
            print(f"Warning: no training data source for {rat}, skipping")
            continue

        tx_interval = get_tx_interval_ms(rat)
        FEATURES = FEATURES_COUNT[rat]

        # Find trimmed CSV files
        files = []
        if data_path:
            files = find_files_with_string(data_path, f"trim_{rat}")
        new_file = None
        if args.new_data:
            if not os.path.exists(args.new_data):
                raise ValueError(f"New data path not found: {args.new_data}")
            new_files = find_files_with_string(args.new_data, f"trim_{rat}")
            if not new_files:
                print(f"  Warning: no matching files for trim_{rat} in {args.new_data}")
                new_file = None
            else:
                new_file = new_files[0]

        # Determine model loading strategy
        load_arg = None if args.load == "existing" else args.load
        model_path = resolve_load_model_path(load_arg, MODEL_TYPE, rat, MODEL_DIR)
        do_load = args.load != "none" and model_path is not None

        # Load and preprocess raw CSV data (skip if NPZ provided)
        df, df_new = None, None
        if data_path and not data_npz:
            df = load_csv_data(data_path, files, PDR_WINDOW, tx_interval)
            if args.new_data and new_file:
                df_new = load_csv_data(
                    args.new_data, [new_file], PDR_WINDOW, tx_interval
                )

        # Prepare training data
        X_train, y_train, X_new_data, y_new_data = prepare_data(
            df, df_new, rat, data_npz, out_dir
        )

        # Convert targets to dictionary format for multi-output model
        y_train_dict = {"latency_ms": y_train[:, 0], "pdr": y_train[:, 1]}

        # Load existing model or train new one
        if do_load and model_path and os.path.exists(model_path):
            if MODEL_TYPE not in os.path.basename(model_path):
                raise ValueError(
                    f"Model file '{model_path}' does not match type '{MODEL_TYPE}'"
                )

            print(f"Loading existing {MODEL_TYPE} model for {rat}...")
            model = load_torch_model(model_path, device=target_device)
            print(f"{MODEL_TYPE.upper()} model loaded: {model_path} ({target_device})")
        else:
            if not do_load:
                print(f"No model specified, building new {MODEL_TYPE} model...")
            elif not model_path or not os.path.exists(model_path):
                print(f"No existing model found, building new {MODEL_TYPE} model...")

            model, history = train_single_model_torch(
                MODEL_TYPE,
                TIMESTEPS,
                FEATURES,
                X_train,
                y_train_dict,
                rat,
                epochs,
                device=target_device,
                output_dir=out_dir,
            )

            with open(
                os.path.join(out_dir, f"{MODEL_TYPE}_{rat}_training_history_pt.json"),
                "w",
            ) as f:
                json.dump(history, f)

        # Incremental learning
        if X_new_data is not None:
            print("=" * 60)
            print(f"Starting automatic incremental retraining for {MODEL_TYPE}...")
            print("=" * 60)
            automatic_train_torch(
                model,
                X_new_data,
                y_new_data,
                32,
                500,
                0.15,
                os.path.join(out_dir, f"prediction_log_{MODEL_TYPE}_{rat}_pt.csv"),
                rat,
                MODEL_TYPE,
            )
        else:
            print("No new data provided. Skipping incremental retraining.")

        print()


def stage_selection(args) -> None:
    """Stage 4: RAT selection using direct function calls."""
    if args.skip_selection or not args.data:
        print("-- Skipping selection (--skip_selection or no --data)")
        return

    banner("Stage 4: RAT selection on matched data")

    from selection.rat_selection import run_selection_directory
    from config import MODELS

    model_types = MODELS if args.model == "all" else [args.model]
    run_selection_directory(args.data, model_types, device=args.device)


def stage_feedback(args, merged_csv: str, output_dir: Optional[str] = None) -> None:
    """Stage 5: Feedback loop."""
    if args.skip_feedback:
        print("-- Skipping feedback loop (--skip_feedback)")
        return

    if not merged_csv:
        print("-- Skipping feedback loop: no super_merged CSV found")
        print("   Provide --merged_csv or ensure RAT selection produced one")
        return

    out_dir = output_dir or config.OUTPUT_DIR

    if args.num_vehicles > 1:
        banner(f"Stage 5: Multi-vehicle feedback loop ({args.num_vehicles} vehicles)")
        from scripts.feedback_loop import run_multi_vehicle_loop

        run_multi_vehicle_loop(
            input_csv=merged_csv,
            model_type=args.model,
            seed=args.seed,
            retrain_interval=args.retrain_interval,
            base_packet_size=args.base_packet_size,
            correction_exponent=args.correction_exp,
            num_vehicles=args.num_vehicles,
            sim_tx_interval_ms=args.tx_interval,
            enable_dtmc=not args.no_dtmc,
            enable_pqos=not args.no_pqos,
            device=args.feedback_device,
            output_dir=out_dir,
        )
    else:
        banner("Stage 5: Feedback loop (single vehicle)")
        from scripts.feedback_loop import run_feedback_loop

        run_feedback_loop(
            input_csv=merged_csv,
            model_type=args.model,
            seed=args.seed,
            retrain_interval=args.retrain_interval,
            base_packet_size=args.base_packet_size,
            correction_exponent=args.correction_exp,
            sim_tx_interval_ms=args.tx_interval,
            enable_dtmc=not args.no_dtmc,
            enable_pqos=not args.no_pqos,
            device=args.feedback_device,
            output_dir=out_dir,
        )


def _resolve_cli_paths(args: argparse.Namespace) -> None:
    """Resolve relative CLI paths to absolute paths before changing CWD."""
    for attr in (
        "raw_data",
        "data",
        "new_data",
        "npz",
        "merged_csv",
        "output_dir",
        "output_root",
    ):
        val = getattr(args, attr, "")
        if val:
            setattr(args, attr, str(Path(val).resolve()))
    if args.load not in ("", "none", "existing") and Path(args.load).exists():
        args.load = str(Path(args.load).resolve())


def _create_run_dir(
    args: argparse.Namespace,
    base_output_dir: Optional[str] = None,
    stamp: Optional[str] = None,
) -> str:
    """Create a unique output directory for this pipeline run.

    Directory names match ``results.ipynb`` Cell 19:
    - Training (``--skip_feedback``): ``run_YYYYMMDD_HHMMSS_{model}``
    - Feedback: ``run_YYYYMMDD_HHMMSS_{model}_{N}v_{TX}ms[_nodtmc|_opp]``
    """
    if getattr(args, "output_dir", ""):
        os.makedirs(args.output_dir, exist_ok=True)
        return args.output_dir

    base = base_output_dir or getattr(args, "output_root", "") or config.OUTPUT_DIR
    run_stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{run_stamp}_{args.model}"
    if not args.skip_feedback:
        tx_ms = (
            args.tx_interval
            if args.tx_interval is not None
            else min(config.TX_INTERVAL_MS.values())
        )
        run_name += f"_{args.num_vehicles}v_{tx_ms}ms"
        if getattr(args, "no_pqos", False):
            run_name += "_opp"
        elif getattr(args, "no_dtmc", False):
            run_name += "_nodtmc"

    candidate = os.path.join(base, run_name)
    suffix = 0
    while True:
        target = candidate if suffix == 0 else f"{candidate}_{suffix}"
        try:
            os.makedirs(target, exist_ok=False)
            return target
        except FileExistsError:
            suffix += 1


def main(argv=None) -> None:
    args = parse_args(argv)
    _resolve_cli_paths(args)

    orig_cwd = os.getcwd()
    os.chdir(_PROJECT_DIR)
    try:
        run_dir = _create_run_dir(args)
        run_dir_abs = str(Path(run_dir).resolve())
        print(f"Run output directory: {run_dir_abs}")

        # ── Stage 1: Trim raw logs ────────────────────────────────────────
        stage_trim(args)

        # ── Stage 2: GPS-match cross-RAT data ─────────────────────────────
        stage_match(args)

        # ── Stage 3: Train models ─────────────────────────────────────────
        stage_train(args, output_dir=run_dir)

        # ── Stage 4: RAT selection + super CSV ────────────────────────────
        stage_selection(args)

        # Auto-detect merged CSV for feedback loop
        merged_csv = args.merged_csv
        if not merged_csv and args.data:
            candidate = Path(args.data, "super_merged.csv")
            if candidate.is_file():
                merged_csv = str(candidate)

        # ── Stage 5: Feedback loop ────────────────────────────────────────
        stage_feedback(args, merged_csv, output_dir=run_dir)

        # ── Done ──────────────────────────────────────────────────────────
        banner("Pipeline complete")
        print(f"Output files are in: {run_dir_abs}/")
        print(f"Models are in:       {_PROJECT_DIR / 'models'}/")
        if merged_csv:
            print(f"Merged CSV used:     {merged_csv}")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
