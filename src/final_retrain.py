"""Retrain best configuration on full data for final submission."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain best BERT and TF-IDF models on full 45k")
    parser.add_argument("--sweep-summary", type=Path, default=PROJECT_ROOT / "outputs" / "sweep" / "summary.csv")
    parser.add_argument("--ensemble-summary", type=Path, default=PROJECT_ROOT / "outputs" / "ensemble_summary.json")
    parser.add_argument("--final-dir", type=Path, default=PROJECT_ROOT / "outputs" / "final")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--head-tokens", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    return [int(token.strip()) for token in raw.split(",") if token.strip()]


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    args.final_dir.mkdir(parents=True, exist_ok=True)
    sweep_df = pd.read_csv(args.sweep_summary).sort_values("best_metric", ascending=False)
    if sweep_df.empty:
        raise ValueError("Sweep summary has no runs.")

    best_row = sweep_df.iloc[0]
    best_lr = float(best_row["lr"])
    best_mode = str(best_row["mode"])
    seed_values = parse_int_list(args.seeds)

    for seed in seed_values:
        seed_dir = args.final_dir / f"seed{seed}"
        marker = seed_dir / "done.marker"
        if marker.exists() and not args.force:
            print(f"Skipping existing final run for seed {seed}")
            continue
        seed_dir.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                args.python_bin,
                "-m",
                "src.train",
                "--train-on-all",
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--eval-batch-size",
                str(args.eval_batch_size),
                "--lr",
                str(best_lr),
                "--weight-decay",
                str(args.weight_decay),
                "--warmup-ratio",
                str(args.warmup_ratio),
                "--max-len",
                str(args.max_len),
                "--head-tokens",
                str(args.head_tokens),
                "--truncation-mode",
                best_mode,
                "--seed",
                str(seed),
                "--split-seed",
                str(args.split_seed),
                "--checkpoint-dir",
                str(seed_dir / "checkpoint"),
                "--log-path",
                str(seed_dir / "train_log.json"),
                "--probs-out",
                str(seed_dir),
            ]
        )
        marker.write_text("done\n", encoding="utf-8")

    tfidf_dir = args.final_dir / "tfidf_full"
    run_command(
        [
            args.python_bin,
            "-m",
            "src.baseline_tfidf",
            "--train-on-all",
            "--output-dir",
            str(tfidf_dir),
            "--seed",
            str(args.split_seed),
        ]
    )

    ensemble_summary = {}
    if args.ensemble_summary.exists():
        ensemble_summary = json.loads(args.ensemble_summary.read_text(encoding="utf-8"))

    config = {
        "best_lr": best_lr,
        "best_mode": best_mode,
        "seeds": seed_values,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "max_len": args.max_len,
        "head_tokens": args.head_tokens,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "split_seed": args.split_seed,
        "best_alpha": ensemble_summary.get("best_alpha"),
        "best_threshold": ensemble_summary.get("best_threshold"),
    }
    (args.final_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved final retrain artifacts to: {args.final_dir}")


if __name__ == "__main__":
    main()
