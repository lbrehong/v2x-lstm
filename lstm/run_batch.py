"""
Batch pipeline runner: train once per model, then run feedback loops
for multiple vehicle counts.

Uses separate datasets for training vs inference:
  --train_data  : dataset for training (e.g. logs_cohda/full)
  --infer_data  : dataset for feedback/inference (e.g. logs_cohda/full_new)

If only --train_data is given, it is reused for inference.
If only --infer_data is given, training is skipped (--load existing).

Usage:
    # Train on full, infer on full_new
    python -m run_batch --train_data /path/to/full --infer_data /path/to/full_new

    # Same dataset for both
    python -m run_batch --train_data /path/to/logs

    # Infer only (skip training, load existing models)
    python -m run_batch --infer_data /path/to/full_new

    # Single model, custom vehicle counts and TX intervals into a batch folder
    python -m run_batch --train_data /path/to/full --infer_data /path/to/full_new \
        --batch_dir output/lstm_multi_vehicle_4 \
        --models lstm --vehicles 10 --tx-intervals 10 20 50 100
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from config import PDR_CORRECTION_EXPONENT

# Default vehicle counts for the sweep
DEFAULT_VEHICLES = [1, 2, 5, 10, 20, 50, 100]
DEFAULT_MODELS = ["lstm", "gru", "rnn"]
DEFAULT_RATS = ["5g", "pc5", "dsrc"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch runner: train models then sweep vehicle counts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    data = p.add_argument_group("Data sources")
    data.add_argument(
        "--raw_data",
        default="",
        help="Raw log folder (triggers trimming before training)",
    )
    data.add_argument(
        "--train_data", default="", help="Trimmed CSV folder for training"
    )
    data.add_argument(
        "--infer_data",
        default="",
        help="Trimmed CSV folder for inference/feedback "
        "(defaults to --train_data if omitted)",
    )
    data.add_argument("--npz", default="", help="Preprocessed NPZ archive (training)")
    data.add_argument(
        "--merged_csv", default="", help="Pre-built super_merged CSV (skip selection)"
    )

    sweep = p.add_argument_group("Sweep parameters")
    sweep.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=["lstm", "gru", "rnn"],
        help=f"Model architectures (default: {DEFAULT_MODELS})",
    )
    sweep.add_argument(
        "--rats",
        nargs="+",
        default=DEFAULT_RATS,
        choices=["5g", "pc5", "dsrc"],
        help=f"RATs to train (default: {DEFAULT_RATS})",
    )
    sweep.add_argument(
        "--vehicles",
        nargs="+",
        type=int,
        default=DEFAULT_VEHICLES,
        help=f"Vehicle counts to sweep (default: {DEFAULT_VEHICLES})",
    )
    sweep.add_argument(
        "--tx_intervals",
        "--tx-intervals",
        "--tx_interval",
        "--tx-interval",
        dest="tx_intervals",
        nargs="+",
        type=int,
        default=None,
        help="One or more TX intervals in ms to sweep in feedback loops "
        "(e.g. --tx-intervals 10 20 50 100; default: per-RAT config)",
    )
    sweep.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    opts = p.add_argument_group("Pipeline options")
    opts.add_argument(
        "--batch_dir",
        "--output_dir",
        dest="batch_dir",
        default="",
        help="Directory to group all run_* folders from this batch "
        "(default: config.OUTPUT_DIR)",
    )
    opts.add_argument(
        "--load",
        default="none",
        help="Model loading for Phase 1 training: 'none' = train fresh (default), "
        "'existing' = latest checkpoint, or path to a .pt file",
    )
    opts.add_argument(
        "--epochs", type=int, default=0, help="Training epochs (0 = use config default)"
    )
    opts.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device for training & selection: auto (cuda->mps->cpu), cpu, cuda, mps (default: auto)",
    )
    opts.add_argument(
        "--feedback_device",
        type=str,
        default="cpu",
        help="PyTorch device for feedback loops (default: cpu)",
    )
    opts.add_argument(
        "--retrain_interval",
        type=int,
        default=500,
        help="Feedback retraining interval (default: 500)",
    )
    opts.add_argument(
        "--base_packet_size",
        type=int,
        default=1024,
        help="Base packet size in bytes (default: 1024)",
    )
    opts.add_argument(
        "--correction_exp",
        "--correction-exp",
        "--correction_exponent",
        dest="correction_exp",
        type=float,
        default=PDR_CORRECTION_EXPONENT,
        help=f"PDR correction exponent (default: {PDR_CORRECTION_EXPONENT})",
    )
    opts.add_argument(
        "--no-dtmc",
        action="store_true",
        help="Disable DTMC adaptive packet sizing (use fixed base_packet_size)",
    )
    opts.add_argument(
        "--no-pqos",
        action="store_true",
        help="Disable pQoS model inference (opportunistic baseline)",
    )

    skip = p.add_argument_group("Skip stages (applied to training run)")
    skip.add_argument("--skip_trimming", action="store_true")
    skip.add_argument("--skip_matching", action="store_true")

    args = p.parse_args(argv)

    if not args.train_data and not args.infer_data:
        p.error("provide at least one of --train_data or --infer_data")
    if args.tx_intervals is not None and any(t <= 0 for t in args.tx_intervals):
        p.error("--tx-intervals values must be > 0")

    # Default: infer_data falls back to train_data
    if not args.infer_data:
        args.infer_data = args.train_data

    return args


def fmt_duration(seconds: float) -> str:
    """Format seconds into human-readable duration."""
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def set_terminal_title(title: str) -> None:
    """Set the terminal window/tab title via ANSI escape (works over SSH/tmux)."""
    sys.stdout.write(f"\033]2;{title}\007")
    sys.stdout.flush()


def progress_banner(
    step: int,
    total: int,
    label: str,
    argv: list[str],
    batch_start: float,
) -> None:
    """Print a progress header and update terminal title before each run."""
    elapsed = time.time() - batch_start
    pct = step / total * 100

    # ETA from average duration of completed steps
    if step > 0:
        avg = elapsed / step
        remaining = avg * (total - step)
        eta_str = f"ETA {fmt_duration(remaining)}"
    else:
        eta_str = "ETA --"

    bar_width = 30
    filled = int(bar_width * step / total)
    bar = "=" * filled + ">" + "." * (bar_width - filled - 1)

    # Persistent: terminal title stays visible regardless of output scrolling
    set_terminal_title(
        f"[{step}/{total} {pct:.0f}%] {label} | "
        f"elapsed {fmt_duration(elapsed)} | {eta_str}"
    )

    print()
    print("#" * 68)
    print(
        f"#  [{bar}] {step}/{total} ({pct:.0f}%)  "
        f"elapsed {fmt_duration(elapsed)}  {eta_str}"
    )
    print(f"#  {label}")
    print(f"#  argv: python -m run_pipeline {' '.join(argv)}")
    print("#" * 68)
    print()


def run_pipeline(
    argv: list[str],
    label: str,
    step: int = 0,
    total: int = 0,
    batch_start: float = 0.0,
) -> bool:
    """Run a single pipeline invocation. Returns True on success."""
    from run_pipeline import main as pipeline_main

    progress_banner(step, total, label, argv, batch_start)

    t0 = time.time()
    try:
        pipeline_main(argv)
        elapsed = time.time() - t0
        print(f"\n>> [{step + 1}/{total}] {label} completed in {fmt_duration(elapsed)}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(
            f"\n>> [{step + 1}/{total}] {label} FAILED after {fmt_duration(elapsed)}: {e}"
        )
        return False


def _run_infer_selection(
    infer_data: str,
    models: list[str],
    device: str,
    skip_matching: bool,
    step: int,
    total: int,
    batch_start: float,
) -> bool:
    """Run GPS matching (if needed) + single-pass RAT selection on *infer_data* for all *models*."""
    label = f"SELECT {'+'.join(m.upper() for m in models)} (infer)"
    progress_banner(
        step,
        total,
        label,
        ["--data", infer_data, "--models", *models, "--device", device],
        batch_start,
    )

    t0 = time.time()
    orig_cwd = os.getcwd()
    os.chdir(_PROJECT_DIR)
    try:
        required = [
            "matched_5g.csv",
            "matched_dsrc.csv",
            "matched_pc5.csv",
            "super.csv",
        ]
        if not skip_matching and not all(
            Path(infer_data, f).is_file() for f in required
        ):
            from scripts.prepare_data import match_data

            match_data(infer_data)

        from selection.rat_selection import run_selection_directory

        run_selection_directory(infer_data, models, device=device)
        elapsed = time.time() - t0
        print(f"\n>> [{step + 1}/{total}] {label} completed in {fmt_duration(elapsed)}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(
            f"\n>> [{step + 1}/{total}] {label} FAILED after {fmt_duration(elapsed)}: {e}"
        )
        return False
    finally:
        os.chdir(orig_cwd)


def main(argv=None) -> None:
    args = parse_args(argv)
    for attr in (
        "raw_data",
        "train_data",
        "infer_data",
        "npz",
        "merged_csv",
        "batch_dir",
    ):
        val = getattr(args, attr, "")
        if val:
            setattr(args, attr, str(Path(val).resolve()))
    if args.load not in ("", "none", "existing") and Path(args.load).exists():
        args.load = str(Path(args.load).resolve())

    if args.batch_dir:
        os.makedirs(args.batch_dir, exist_ok=True)

    batch_start = time.time()
    batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    skip_training = not args.train_data

    # Training data args (Phase 1)
    train_data_args = []
    if args.raw_data:
        train_data_args += ["--raw_data", args.raw_data]
    if args.train_data:
        train_data_args += ["--data", args.train_data]
    if args.npz:
        train_data_args += ["--npz", args.npz]

    # Inference data args (Phase 2)
    infer_data_args = ["--data", args.infer_data]

    output_root_args = ["--output_root", args.batch_dir] if args.batch_dir else []
    load_args = ["--load", args.load] if args.load else []

    # Common feedback args (per-run --tx-interval is appended inside the sweep loop)
    fb_args = [
        "--seed",
        str(args.seed),
        "--feedback_device",
        args.feedback_device,
        "--retrain_interval",
        str(args.retrain_interval),
        "--base_packet_size",
        str(args.base_packet_size),
        "--correction_exp",
        str(args.correction_exp),
    ]
    if args.no_dtmc:
        fb_args.append("--no-dtmc")
    if args.no_pqos:
        fb_args.append("--no-pqos")

    skip_args = []
    if args.skip_trimming:
        skip_args.append("--skip_trimming")
    if args.skip_matching:
        skip_args.append("--skip_matching")

    epoch_args = ["--epochs", str(args.epochs)] if args.epochs else []
    tx_list = args.tx_intervals if args.tx_intervals is not None else [None]

    # Build the full run matrix
    n_train = 0 if skip_training else len(args.models)
    needs_infer_selection = (
        args.infer_data
        and args.infer_data != args.train_data
        and not args.merged_csv
        and not (Path(args.infer_data) / "super_merged.csv").is_file()
    )
    n_select = 1 if needs_infer_selection else 0
    n_feedback = len(args.models) * len(args.vehicles) * len(tx_list)
    total_runs = n_train + n_select + n_feedback
    results: list[tuple[str, bool, float]] = []

    from learning.model_torch import resolve_torch_device

    resolved_train_device = resolve_torch_device(args.device)
    resolved_fb_device = resolve_torch_device(args.feedback_device)

    print("=" * 68)
    print(f"  Batch run started at {batch_stamp}")
    print(f"  Models:       {args.models}")
    print(f"  RATs:         {args.rats}")
    print(f"  Vehicles:     {args.vehicles}")
    if args.tx_intervals is not None:
        print(f"  TX intervals: {args.tx_intervals} ms")
    else:
        print("  TX intervals: per-RAT config default")
    print(f"  Seed:         {args.seed}")
    print(f"  Device:       {resolved_train_device} (requested: {args.device})")
    print(f"  FB Device:    {resolved_fb_device} (requested: {args.feedback_device})")
    if args.train_data:
        print(f"  Train data:   {args.train_data} (load={args.load or 'auto'})")
    print(f"  Infer data:   {args.infer_data}")
    if args.batch_dir:
        print(f"  Batch dir:    {args.batch_dir}")
    print(f"  Total pipeline invocations: {total_runs}")
    if n_train:
        print(f"    - {n_train} training runs")
    if n_select:
        print(f"    - {n_select} selection runs (infer data)")
    print(f"    - {n_feedback} feedback runs")
    print("=" * 68)

    step = 0  # overall progress counter

    # ── Phase 1: Train each model (trim + match + train + select) ─────────
    if not skip_training:
        for model in args.models:
            label = f"TRAIN {model.upper()}"
            t0 = time.time()
            argv = [
                *train_data_args,
                *output_root_args,
                "--model",
                model,
                "--rats",
                *args.rats,
                *load_args,
                "--seed",
                str(args.seed),
                "--device",
                args.device,
                *skip_args,
                *epoch_args,
                "--skip_feedback",
            ]
            ok = run_pipeline(argv, label, step, total_runs, batch_start)
            results.append((label, ok, time.time() - t0))
            step += 1

            # After first model trains, skip trimming+matching for subsequent
            if "--skip_trimming" not in skip_args:
                skip_args.append("--skip_trimming")
            if "--skip_matching" not in skip_args:
                skip_args.append("--skip_matching")

    # ── Phase 1.5: Run selection on infer_data (if different from train) ──
    # Models were trained in Phase 1 on train_data. Run matching (if needed)
    # and selection once for all requested models so super_merged.csv and
    # bestRAT_super.csv are generated cleanly without per-model overwrites.
    if needs_infer_selection:
        label = f"SELECT {'+'.join(m.upper() for m in args.models)} (infer)"
        t0 = time.time()
        ok = _run_infer_selection(
            infer_data=args.infer_data,
            models=args.models,
            device=args.device,
            skip_matching=args.skip_matching,
            step=step,
            total=total_runs,
            batch_start=batch_start,
        )
        results.append((label, ok, time.time() - t0))
        step += 1

    # ── Phase 2: Feedback loops for each model × vehicle count × TX interval ──
    # Each run loads the latest non-retrained model (get_latest_model
    # excludes retrained_* files by default), so retrained models saved
    # during one feedback run cannot leak into subsequent runs.

    # Resolve merged CSV: check infer_data first, then train_data
    merged_csv_args = []
    if args.merged_csv:
        merged_csv_args = ["--merged_csv", args.merged_csv]
    else:
        for data_dir in [args.infer_data, args.train_data]:
            if not data_dir:
                continue
            candidate = Path(data_dir) / "super_merged.csv"
            if candidate.is_file():
                merged_csv_args = ["--merged_csv", str(candidate)]
                break

    var_suffix = " [opp]" if args.no_pqos else (" [nodtmc]" if args.no_dtmc else "")
    for model in args.models:
        for nv in args.vehicles:
            for tx_ms in tx_list:
                tx_suffix = f" {tx_ms}ms" if tx_ms is not None else ""
                label = f"FEEDBACK {model.upper()} {nv}v{tx_suffix}{var_suffix}"
                tx_args = ["--tx-interval", str(tx_ms)] if tx_ms is not None else []
                t0 = time.time()
                argv = [
                    *infer_data_args,
                    *merged_csv_args,
                    *output_root_args,
                    "--model",
                    model,
                    "--load",
                    "existing",
                    "--skip_trimming",
                    "--skip_matching",
                    "--skip_training",
                    "--skip_selection",
                    "--num_vehicles",
                    str(nv),
                    *tx_args,
                    *fb_args,
                ]
                ok = run_pipeline(argv, label, step, total_runs, batch_start)
                results.append((label, ok, time.time() - t0))
                step += 1

    # ── Summary ───────────────────────────────────────────────────────────
    total_elapsed = time.time() - batch_start
    print()
    print("=" * 68)
    print("  BATCH SUMMARY")
    print("=" * 68)
    for label, ok, elapsed in results:
        status = "OK" if ok else "FAIL"
        print(f"  [{status:>4}] {label:<30} {fmt_duration(elapsed):>10}")
    print("-" * 68)

    n_ok = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_ok
    print(f"  {n_ok}/{len(results)} succeeded, {n_fail} failed")
    print(f"  Total elapsed: {fmt_duration(total_elapsed)}")
    print("=" * 68)

    status = "DONE" if n_fail == 0 else f"DONE ({n_fail} failed)"
    set_terminal_title(f"Batch {status} in {fmt_duration(total_elapsed)}")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
