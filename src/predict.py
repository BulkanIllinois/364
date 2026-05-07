"""Inference script to create Kaggle submission CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import IMDBDataset, SUBMISSION_ID_TO_LABEL, load_test_dataframe
from src.model import load_checkpoint
from src.utils import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints" / "best"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "prediction.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict IMDB sentiment labels")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--truncation-mode", choices=["head", "head_tail", "tail"], default="head")
    parser.add_argument("--head-tokens", type=int, default=128)
    parser.add_argument("--probs-out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


@torch.no_grad()
def predict_probabilities(model, loader: DataLoader, device: torch.device) -> list[float]:
    model.eval()
    probabilities: list[float] = []
    for batch in tqdm(loader, desc="Predict", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        prob_pos = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        probabilities.extend(prob_pos)
    return probabilities


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist: {args.checkpoint}. "
            "Run training first."
        )

    test_df = load_test_dataframe()
    model, tokenizer = load_checkpoint(args.checkpoint)

    device = get_device()
    model.to(device)
    print(f"Using device: {device}")

    dataset = IMDBDataset(
        test_df,
        tokenizer=tokenizer,
        max_length=args.max_len,
        truncation_mode=args.truncation_mode,
        head_tokens=args.head_tokens,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    probabilities = predict_probabilities(model, loader, device)

    if args.probs_out is not None:
        args.probs_out.parent.mkdir(parents=True, exist_ok=True)
        probs_df = pd.DataFrame({"Id": test_df["Id"], "prob_pos": probabilities})
        probs_df.to_csv(args.probs_out, index=False)
        print(f"Saved probability file to: {args.probs_out}")
        print(f"Rows: {len(probs_df)} | Header: {','.join(probs_df.columns)}")
        return

    numeric_predictions = [1 if probability > args.threshold else 0 for probability in probabilities]
    submission_labels = [SUBMISSION_ID_TO_LABEL[index] for index in numeric_predictions]
    submission_df = pd.DataFrame({"Id": test_df["Id"], "Label": submission_labels})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(args.out, index=False)

    print(f"Saved prediction file to: {args.out}")
    print(f"Rows: {len(submission_df)} | Header: {','.join(submission_df.columns)}")


if __name__ == "__main__":
    main()
