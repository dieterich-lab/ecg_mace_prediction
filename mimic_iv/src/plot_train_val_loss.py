#!/usr/bin/env python3
"""Plot train/val loss curves from fairseq-style JSON logs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_log(log_path: Path):
    train_x, train_y = [], []
    val_x, val_y = [], []

    with log_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Use num_updates when available for a consistent x-axis.
            x = _safe_float(entry.get("num_updates"))
            if x is None:
                x = _safe_float(entry.get("update"))
            if x is None:
                x = _safe_float(entry.get("epoch"))
            if x is None:
                continue

            subset = str(entry.get("subset", "")).lower()
            split = str(entry.get("split", "")).lower()
            phase = str(entry.get("train_or_valid", "")).lower()

            train_loss = _safe_float(entry.get("train_loss"))
            valid_loss = _safe_float(entry.get("valid_loss"))
            generic_loss = _safe_float(entry.get("loss"))

            is_val_entry = (
                subset in {"valid", "val"}
                or split in {"valid", "val"}
                or phase in {"valid", "val"}
                or valid_loss is not None
            )

            if is_val_entry:
                y = valid_loss if valid_loss is not None else generic_loss
                if y is not None:
                    val_x.append(x)
                    val_y.append(y)
                continue

            y = train_loss if train_loss is not None else generic_loss
            if y is not None:
                train_x.append(x)
                train_y.append(y)

    return train_x, train_y, val_x, val_y


def downsample(x, y, every_n):
    if every_n <= 1 or len(x) <= every_n:
        return x, y
    return x[::every_n], y[::every_n]


def main():
    parser = argparse.ArgumentParser(description="Plot train/val loss from JSON training log")
    parser.add_argument("--log_file", type=Path, required=True, help="Path to JSON log file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/train_val_loss.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--downsample_train",
        type=int,
        default=10,
        help="Plot every Nth train point for readability (default: 10)",
    )
    args = parser.parse_args()

    train_x, train_y, val_x, val_y = parse_log(args.log_file)

    if not train_x and not val_x:
        raise SystemExit(f"No train/val loss points found in log: {args.log_file}")

    train_x, train_y = downsample(train_x, train_y, args.downsample_train)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    if train_x:
        plt.plot(train_x, train_y, label="train_loss", linewidth=1.2, alpha=0.8)
    if val_x:
        plt.plot(val_x, val_y, label="val_loss", linewidth=2.0)

    plt.xlabel("num_updates")
    plt.ylabel("loss")
    plt.title("Train vs Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)

    print(f"Saved plot to: {args.output}")
    print(f"Points used -> train: {len(train_x)}, val: {len(val_x)}")


if __name__ == "__main__":
    main()
