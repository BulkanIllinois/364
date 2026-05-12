"""Data utilities for IMDB sentiment classification."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

LABEL_TO_ID = {"negative": 0, "positive": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
SUBMISSION_ID_TO_LABEL = {0: "Negative", 1: "Positive"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "imdb-review-classification"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"

_HTML_BREAK_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)


def clean_review(text: object) -> str:
    """Normalize review text for modeling."""
    if pd.isna(text):
        return ""
    normalized = _HTML_BREAK_RE.sub(" ", str(text))
    return " ".join(normalized.split())


def load_train_dataframe(path: Path | str = TRAIN_CSV) -> pd.DataFrame:
    """Load and validate the training split."""
    df = pd.read_csv(path)
    required = {"Id", "review", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in train CSV: {sorted(missing)}")

    train_df = df.loc[:, ["Id", "review", "label"]].copy()
    train_df["review"] = train_df["review"].map(clean_review)
    train_df["label"] = train_df["label"].astype(str).str.strip().str.lower()
    train_df["label_id"] = train_df["label"].map(LABEL_TO_ID)
    if train_df["label_id"].isna().any():
        bad = sorted(train_df.loc[train_df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Unexpected labels found: {bad}")
    train_df["label_id"] = train_df["label_id"].astype(int)
    return train_df


def load_test_dataframe(path: Path | str = TEST_CSV) -> pd.DataFrame:
    """Load and validate the test split."""
    df = pd.read_csv(path)
    required = {"Id", "review"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in test CSV: {sorted(missing)}")

    test_df = df.loc[:, ["Id", "review"]].copy()
    test_df["review"] = test_df["review"].map(clean_review)
    return test_df


def split_train_validation(
    train_df: pd.DataFrame,
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified train/validation split."""
    train_part, val_part = train_test_split(
        train_df,
        test_size=val_size,
        stratify=train_df["label_id"],
        random_state=seed,
    )
    return train_part.reset_index(drop=True), val_part.reset_index(drop=True)


class IMDBDataset(Dataset):
    """PyTorch dataset for tokenized IMDB reviews."""

    def __init__(self, dataframe: pd.DataFrame, tokenizer, max_length: int = 256) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_labels = "label_id" in self.dataframe.columns

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.dataframe.iloc[index]
        encoded = self.tokenizer(
            row["review"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.has_labels:
            item["labels"] = torch.tensor(int(row["label_id"]), dtype=torch.long)
        return item
