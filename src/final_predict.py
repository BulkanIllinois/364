"""Build final prediction.csv from full-data ensemble artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final prediction.csv")
    parser.add_argument("--final-dir", type=Path, default=PROJECT_ROOT / "outputs" / "final")
    parser.add_argument("--final-tfidf-dir", type=Path, default=PROJECT_ROOT / "outputs" / "final" / "tfidf_full")
    parser.add_argument("--summary-path", type=Path, default=PROJECT_ROOT / "outputs" / "ensemble_summary.json")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "prediction.csv")
    return parser.parse_args()


def average_probabilities(paths: list[Path]) -> pd.DataFrame:
    if not paths:
        raise ValueError("No probability CSV files were provided.")
    frames = []
    for index, path in enumerate(paths):
        frame = pd.read_csv(path).rename(columns={"prob_pos": f"prob_{index}"})
        frames.append(frame[["Id", f"prob_{index}"]])
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="Id", how="inner")
    prob_cols = [column for column in merged.columns if column.startswith("prob_")]
    merged["prob_pos"] = merged[prob_cols].mean(axis=1)
    return merged[["Id", "prob_pos"]]


def main() -> None:
    args = parse_args()
    seed_prob_paths = sorted(path for path in args.final_dir.glob("seed*/test_probs.csv"))
    bert_probs = average_probabilities(seed_prob_paths)
    tfidf_probs = pd.read_csv(args.final_tfidf_dir / "test_probs.csv")

    alpha = args.alpha
    threshold = args.threshold
    if alpha is None or threshold is None:
        summary = json.loads(args.summary_path.read_text(encoding="utf-8"))
        alpha = float(summary["best_alpha"])
        threshold = float(summary["best_threshold"])

    merged = bert_probs.merge(tfidf_probs, on="Id", how="inner", suffixes=("_bert", "_tfidf"))
    merged["prob_pos"] = alpha * merged["prob_pos_bert"] + (1.0 - alpha) * merged["prob_pos_tfidf"]
    labels = ["Positive" if value > threshold else "Negative" for value in merged["prob_pos"]]
    submission = pd.DataFrame({"Id": merged["Id"], "Label": labels})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)
    print(f"Saved final prediction to: {args.out}")


if __name__ == "__main__":
    main()
