"""TF-IDF + Logistic Regression baseline for ensembling."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from src.data import load_test_dataframe, load_train_dataframe, split_train_validation
from src.utils import write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tfidf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--max-features", type=int, default=100_000)
    parser.add_argument("--c", type=float, default=4.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--train-on-all", action="store_true")
    return parser.parse_args()


def build_pipeline(max_features: int, c_value: float, max_iter: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=max_iter,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_train_dataframe()
    test_df = load_test_dataframe()

    if args.train_on_all:
        train_split = train_df.reset_index(drop=True)
        val_split = None
    else:
        train_split, val_split = split_train_validation(train_df, val_size=args.val_size, seed=args.seed)

    pipeline = build_pipeline(
        max_features=args.max_features,
        c_value=args.c,
        max_iter=args.max_iter,
    )
    pipeline.fit(train_split["review"], train_split["label_id"])

    model_path = args.output_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    if val_split is not None:
        val_probs = pipeline.predict_proba(val_split["review"])[:, 1]
        val_pred = (val_probs > 0.5).astype(int)
        val_acc = accuracy_score(val_split["label_id"], val_pred)
        val_df = pd.DataFrame(
            {
                "Id": val_split["Id"],
                "label_id": val_split["label_id"],
                "prob_pos": val_probs,
            }
        )
        val_df.to_csv(args.output_dir / "val_probs.csv", index=False)
    else:
        val_acc = None

    test_probs = pipeline.predict_proba(test_df["review"])[:, 1]
    test_out = pd.DataFrame({"Id": test_df["Id"], "prob_pos": test_probs})
    test_out.to_csv(args.output_dir / "test_probs.csv", index=False)

    write_json(
        args.output_dir / "summary.json",
        {
            "train_on_all": args.train_on_all,
            "seed": args.seed,
            "val_size": args.val_size,
            "max_features": args.max_features,
            "C": args.c,
            "max_iter": args.max_iter,
            "val_acc": val_acc,
            "model_path": str(model_path),
        },
    )
    print(f"Saved TF-IDF artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
