"""Run hyperparameter sweep and export run probabilities."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import IMDBDataset, load_test_dataframe, load_train_dataframe, split_train_validation
from src.model import load_checkpoint
from src.utils import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sweep"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BERT sweep")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lrs", type=str, default="2e-5,5e-5")
    parser.add_argument("--modes", type=str, default="head,head_tail")
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--head-tokens", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    return [float(token.strip()) for token in raw.split(",") if token.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(token.strip()) for token in raw.split(",") if token.strip()]


def parse_str_list(raw: str) -> list[str]:
    return [token.strip() for token in raw.split(",") if token.strip()]


def format_lr(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


@torch.no_grad()
def collect_probabilities(model, loader: DataLoader, device: torch.device) -> list[float]:
    model.eval()
    probs: list[float] = []
    for batch in tqdm(loader, desc="Infer", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        prob_pos = torch.softmax(logits, dim=-1)[:, 1]
        probs.extend(prob_pos.cpu().tolist())
    return probs


def write_mode_probs(
    run_dir: Path,
    mode: str,
    model,
    tokenizer,
    val_split: pd.DataFrame,
    test_df: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    val_dataset = IMDBDataset(
        val_split,
        tokenizer=tokenizer,
        max_length=args.max_len,
        truncation_mode=mode,
        head_tokens=args.head_tokens,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False)
    val_probs = collect_probabilities(model, val_loader, device)
    val_pred = [1 if value > 0.5 else 0 for value in val_probs]
    val_acc = float((pd.Series(val_pred) == val_split["label_id"]).mean())
    pd.DataFrame(
        {
            "Id": val_split["Id"].tolist(),
            "label_id": val_split["label_id"].tolist(),
            "prob_pos": val_probs,
        }
    ).to_csv(run_dir / f"val_probs_{mode}.csv", index=False)

    test_dataset = IMDBDataset(
        test_df,
        tokenizer=tokenizer,
        max_length=args.max_len,
        truncation_mode=mode,
        head_tokens=args.head_tokens,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False)
    test_probs = collect_probabilities(model, test_loader, device)
    pd.DataFrame({"Id": test_df["Id"].tolist(), "prob_pos": test_probs}).to_csv(
        run_dir / f"test_probs_{mode}.csv",
        index=False,
    )
    return val_acc


def average_probability_files(paths: list[Path], out_path: Path) -> None:
    frames = [pd.read_csv(path).rename(columns={"prob_pos": f"prob_{idx}"}) for idx, path in enumerate(paths)]
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="Id", how="inner")
    prob_cols = [column for column in merged.columns if column.startswith("prob_")]
    merged["prob_pos"] = merged[prob_cols].mean(axis=1)
    merged[["Id", "prob_pos"]].to_csv(out_path, index=False)


def run_train_command(args: argparse.Namespace, run_dir: Path, lr: float, mode: str, seed: int) -> None:
    checkpoint_dir = run_dir / "checkpoint"
    log_path = run_dir / "train_log.json"
    cmd = [
        args.python_bin,
        "-m",
        "src.train",
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--lr",
        str(lr),
        "--weight-decay",
        str(args.weight_decay),
        "--warmup-ratio",
        str(args.warmup_ratio),
        "--max-len",
        str(args.max_len),
        "--val-size",
        str(args.val_size),
        "--seed",
        str(seed),
        "--split-seed",
        str(args.split_seed),
        "--truncation-mode",
        mode,
        "--head-tokens",
        str(args.head_tokens),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--log-path",
        str(log_path),
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lrs = parse_float_list(args.lrs)
    modes = parse_str_list(args.modes)
    seeds = parse_int_list(args.seeds)

    full_train_df = load_train_dataframe()
    _, val_split = split_train_validation(full_train_df, val_size=args.val_size, seed=args.split_seed)
    test_df = load_test_dataframe()
    device = get_device()
    summary_rows: list[dict[str, float | int | str]] = []

    for lr in lrs:
        for mode in modes:
            for seed in seeds:
                run_name = f"run_lr{format_lr(lr)}_{mode}_seed{seed}"
                run_dir = args.output_dir / run_name
                run_dir.mkdir(parents=True, exist_ok=True)
                marker = run_dir / "done.marker"

                if args.skip_existing and marker.exists():
                    print(f"Skipping existing run: {run_name}")
                    train_log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
                    summary_rows.append(
                        {
                            "run": run_name,
                            "lr": lr,
                            "mode": mode,
                            "seed": seed,
                            "best_metric": train_log.get("best_metric"),
                            "best_epoch": train_log.get("best_epoch"),
                        }
                    )
                    continue

                print(f"\n=== Running {run_name} ===")
                run_train_command(args, run_dir, lr, mode, seed)
                model, tokenizer = load_checkpoint(run_dir / "checkpoint")
                model.to(device)

                val_acc_head = write_mode_probs(run_dir, "head", model, tokenizer, val_split, test_df, args, device)
                val_acc_headtail = write_mode_probs(
                    run_dir, "head_tail", model, tokenizer, val_split, test_df, args, device
                )
                val_acc_tail = write_mode_probs(run_dir, "tail", model, tokenizer, val_split, test_df, args, device)

                average_probability_files(
                    [run_dir / "val_probs_head.csv", run_dir / "val_probs_head_tail.csv", run_dir / "val_probs_tail.csv"],
                    run_dir / "val_probs.csv",
                )
                average_probability_files(
                    [
                        run_dir / "test_probs_head.csv",
                        run_dir / "test_probs_head_tail.csv",
                        run_dir / "test_probs_tail.csv",
                    ],
                    run_dir / "test_probs.csv",
                )

                train_log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
                summary_rows.append(
                    {
                        "run": run_name,
                        "lr": lr,
                        "mode": mode,
                        "seed": seed,
                        "best_metric": train_log.get("best_metric"),
                        "best_epoch": train_log.get("best_epoch"),
                        "val_acc_head": val_acc_head,
                        "val_acc_head_tail": val_acc_headtail,
                        "val_acc_tail": val_acc_tail,
                    }
                )
                marker.write_text("done\n", encoding="utf-8")

    summary_df = pd.DataFrame(summary_rows).sort_values(by="best_metric", ascending=False)
    summary_df.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2),
        encoding="utf-8",
    )
    print(f"Sweep summary saved to: {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
