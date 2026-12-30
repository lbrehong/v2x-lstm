"""
Training history visualization utility.

Loads saved PyTorch (or legacy) training history JSON files and plots
training vs validation loss curves for visual analysis of model convergence.

Usage:
    python -m scripts.plot_history --rat 5g
    python -m scripts.plot_history --rat pc5 --output_dir output/run_... --save_dir output/plots
"""

import argparse
import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt

import config


def load_training_history(output_dir: str, model_type: str, rat: str) -> Optional[dict]:
    """Load training history JSON for *(model_type, rat)*, preferring PyTorch *_pt.json.

    Falls back to legacy ``{model_type}_{rat}_training_history.json`` if present.
    Returns ``None`` if neither file exists.
    """
    candidates = (
        os.path.join(output_dir, f"{model_type}_{rat}_training_history_pt.json"),
        os.path.join(output_dir, f"{model_type}_{rat}_training_history.json"),
    )
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r") as f:
                return json.load(f)
    return None


def plot_losses(
    history: dict,
    title: str = "Model",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """
    Plot training (and optional validation) loss curves.

    Args:
        history: Dictionary with 'loss' (and optionally 'val_loss') lists per epoch
        title: Model name for plot title (default: "Model")
        save_path: Optional PNG output path
        show: Whether to call plt.show() interactively (default: False)
    """
    fig, ax = plt.subplots()
    loss = history.get("loss", [])
    val_loss = history.get("val_loss")

    if loss:
        ax.plot(loss, label="Training Loss")
    if val_loss:
        ax.plot(val_loss, label="Validation Loss")

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    if loss or val_loss:
        ax.legend()
    ax.set_title(f"{title} Training vs Validation Loss")
    ax.grid(True, linestyle="--", alpha=0.5)

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot training vs validation loss curves from history JSON files"
    )
    parser.add_argument(
        "--rat",
        type=str,
        choices=["5g", "pc5", "dsrc"],
        default=None,
        help="RAT type (5g, pc5, or dsrc); prompted interactively if omitted",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory containing *_training_history_pt.json files (default: config.OUTPUT_DIR)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Optional directory to save loss curve PNGs",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively via plt.show()",
    )
    args = parser.parse_args(argv)

    rat = args.rat
    if not rat:
        rat = input("Enter the RAT (5g/pc5/dsrc): ").strip().lower()
        if rat not in ("5g", "pc5", "dsrc"):
            raise ValueError(f"Invalid RAT '{rat}'. Expected one of: 5g, pc5, dsrc.")

    out_dir = args.output_dir or config.OUTPUT_DIR
    save_dir = args.save_dir or (None if args.show else out_dir)

    architectures = (("lstm", "LSTM"), ("gru", "GRU"), ("rnn", "SimpleRNN"))
    loaded_any = False
    for model_type, display_name in architectures:
        history = load_training_history(out_dir, model_type, rat)
        if history is None:
            print(
                f"Warning: no training history found for {model_type}/{rat} in {out_dir}"
            )
            continue
        loaded_any = True
        save_path = (
            os.path.join(save_dir, f"{model_type}_{rat}_loss_curve.png")
            if save_dir
            else None
        )
        plot_losses(history, title=display_name, save_path=save_path, show=args.show)

    if not loaded_any:
        print(f"No training history files found for RAT '{rat}' in {out_dir}.")


if __name__ == "__main__":
    main()
