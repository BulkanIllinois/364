"""Ensemble utilities for sweep and final predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SWEEP_DIR = PROJECT_ROOT / "outputs" / "sweep"
DEFAULT_TFIDF_DIR = PROJECT_ROOT / "outputs" / "tfidf"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "ensemble_summary.json"
DEFAULT_SWEEP_PRED_PATH = PROJECT_ROOT / "outputs" / "prediction_sweep.csv"
DEFAULT_FINAL_PRED_PATH = PROJECT_ROOT / "outputs" / "prediction.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune and apply model ensembling")
    parser.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP_DIR)
    parser.add_argument("--tfidf-dir", type=Path, default=DEFAULT_TFIDF_DIR)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--alpha-values", type=str, default="0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--threshold-values", type=str, default="0.45,0.46,0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54,0.55")
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--prediction-out", type=Path, default=DEFAULT_SWEEP_PRED_PATH)
    parser.add_argument("--use-final-models", action="store_true")
    parser.add_argument("--final-dir", type=Path, default=PROJECT_ROOT / "outputs" / "final")
    parser.add_argument("--final-tfidf-dir", type=Path, default=PROJECT_ROOT / "outputs" / "final" / "tfidf_full")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--final-output", type=Path, default=DEFAULT_FINAL_PRED_PATH)
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    return [float(token.strip()) for token in raw.split(",") if token.strip()]


def average_probabilities(paths: list[Path], include_label: bool = False) -> pd.DataFrame:
    if not paths:
        raise ValueError("No probability files were provided.")

    frames: list[pd.DataFrame] = []
    for index, path in enumerate(paths):
        frame = pd.read_csv(path)
        keep_cols = ["Id", "prob_pos"]
        if include_label and "label_id" in frame.columns:
            keep_cols.append("label_id")
        frame = frame[keep_cols].copy()
        if include_label and "label_id" in frame.columns:
            frame = frame.rename(columns={"label_id": f"label_{index}"})
        frame = frame.rename(columns={"prob_pos": f"prob_{index}"})
        frames.append(frame)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="Id", how="inner")

    prob_cols = [column for column in merged.columns if column.startswith("prob_")]
    merged["prob_pos"] = merged[prob_cols].mean(axis=1)
    if include_label:
        label_cols = [column for column in merged.columns if column.startswith("label_")]
        if not label_cols:
            raise ValueError("Validation probability files must include label_id column.")
        merged["label_id"] = merged[label_cols[0]].astype(int)
        return merged[["Id", "label_id", "prob_pos"]]

    return merged[["Id", "prob_pos"]]


def tune_alpha_threshold(
    bert_val: pd.DataFrame,
    tfidf_val: pd.DataFrame,
    alpha_values: list[float],
    threshold_values: list[float],
) -> tuple[float, float, float]:
    merged = bert_val.merge(tfidf_val[["Id", "prob_pos"]], on="Id", how="inner", suffixes=("_bert", "_tfidf"))

    best_alpha = 1.0
    best_threshold = 0.5
    best_acc = -1.0
    labels = merged["label_id"].astype(int)
    bert_probs = merged["prob_pos_bert"]
    tfidf_probs = merged["prob_pos_tfidf"]

    for alpha in alpha_values:
        combined = alpha * bert_probs + (1.0 - alpha) * tfidf_probs
        for threshold in threshold_values:
            pred = (combined > threshold).astype(int)
            acc = float((pred == labels).mean())
            if acc > best_acc:
                best_acc = acc
                best_alpha = alpha
                best_threshold = threshold

    return best_alpha, best_threshold, best_acc


def to_submission(prob_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    labels = ["Positive" if probability > threshold else "Negative" for probability in prob_df["prob_pos"]]
    return pd.DataFrame({"Id": prob_df["Id"], "Label": labels})


def run_tuning_mode(args: argparse.Namespace) -> None:
    summary_csv = args.sweep_dir / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Sweep summary not found: {summary_csv}")

    summary_df = pd.read_csv(summary_csv).sort_values(by="best_metric", ascending=False)
    selected_runs = summary_df.head(args.top_k)["run"].tolist()
    if not selected_runs:
        raise ValueError("No sweep runs were found in summary.csv.")

    bert_val_paths = [args.sweep_dir / run_name / "val_probs.csv" for run_name in selected_runs]
    bert_test_paths = [args.sweep_dir / run_name / "test_probs.csv" for run_name in selected_runs]
    bert_val = average_probabilities(bert_val_paths, include_label=True)
    bert_test = average_probabilities(bert_test_paths, include_label=False)

    tfidf_val = pd.read_csv(args.tfidf_dir / "val_probs.csv")
    tfidf_test = pd.read_csv(args.tfidf_dir / "test_probs.csv")

    alpha_values = parse_float_list(args.alpha_values)
    threshold_values = parse_float_list(args.threshold_values)
    best_alpha, best_threshold, best_acc = tune_alpha_threshold(
        bert_val=bert_val,
        tfidf_val=tfidf_val,
        alpha_values=alpha_values,
        threshold_values=threshold_values,
    )

    test_merged = bert_test.merge(tfidf_test, on="Id", how="inner", suffixes=("_bert", "_tfidf"))
    test_merged["prob_pos"] = (
        best_alpha * test_merged["prob_pos_bert"] + (1.0 - best_alpha) * test_merged["prob_pos_tfidf"]
    )
    submission = to_submission(test_merged[["Id", "prob_pos"]], threshold=best_threshold)
    args.prediction_out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.prediction_out, index=False)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps(
            {
                "mode": "tune",
                "selected_runs": selected_runs,
                "top_k": args.top_k,
                "best_alpha": best_alpha,
                "best_threshold": best_threshold,
                "best_val_acc": best_acc,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved tuned summary: {args.summary_out}")
    print(f"Saved sweep prediction file: {args.prediction_out}")


def run_final_mode(args: argparse.Namespace) -> None:
    final_seed_dirs = sorted(path for path in args.final_dir.glob("seed*") if path.is_dir())
    bert_test_paths = [seed_dir / "test_probs.csv" for seed_dir in final_seed_dirs]
    bert_test = average_probabilities(bert_test_paths, include_label=False)
    tfidf_test = pd.read_csv(args.final_tfidf_dir / "test_probs.csv")

    alpha = args.alpha
    threshold = args.threshold
    if alpha is None or threshold is None:
        if not args.summary_out.exists():
            raise ValueError("alpha/threshold not provided and summary_out not found.")
        summary = json.loads(args.summary_out.read_text(encoding="utf-8"))
        alpha = summary["best_alpha"]
        threshold = summary["best_threshold"]

    test_merged = bert_test.merge(tfidf_test, on="Id", how="inner", suffixes=("_bert", "_tfidf"))
    test_merged["prob_pos"] = alpha * test_merged["prob_pos_bert"] + (1.0 - alpha) * test_merged["prob_pos_tfidf"]
    submission = to_submission(test_merged[["Id", "prob_pos"]], threshold=threshold)
    args.final_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.final_output, index=False)
    print(f"Saved final prediction file: {args.final_output}")


def main() -> None:
    args = parse_args()
    if args.use_final_models:
        run_final_mode(args)
    else:
        run_tuning_mode(args)


if __name__ == "__main__":
    main()
