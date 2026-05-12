# ECE 364 IMDB Sentiment Classification

This project trains a binary sentiment classifier on IMDB movie reviews and produces a Kaggle-compatible `prediction.csv`.

## Simple pipeline

- Train: `src/train.py`
- Predict: `src/predict.py`
- Data helpers: `src/data.py`

## Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python -m src.train --epochs 3 --batch-size 32 --lr 5e-5 --max-len 256 --seed 42
```

## Prediction

```bash
python -m src.predict --checkpoint outputs/checkpoints/best --out outputs/prediction.csv --max-len 256
```

## Submission format

The generated CSV contains:

- Header: `Id,Label`
- Label values: `Positive` or `Negative`

## Run on Google Colab

Use `notebooks/colab_simple.ipynb` for a minimal Colab workflow.

If you run from a Colab terminal cell, these are the equivalent commands:

```bash
%cd /content/364-project
!pip install -r requirements.txt

!HF_HOME=/content/.hf-cache \
HUGGINGFACE_HUB_CACHE=/content/.hf-cache/hub \
TRANSFORMERS_CACHE=/content/.hf-cache/transformers \
python -m src.train --epochs 1 --batch-size 32 --lr 5e-5 --max-len 128 --seed 42

!python -m src.predict --checkpoint outputs/checkpoints/best --out outputs/prediction.csv --max-len 128
```

Notes for Colab:

- Keep `imdb-review-classification/train.csv` and `imdb-review-classification/test.csv` under the project root.
- GPU runtime is recommended (`Runtime` -> `Change runtime type` -> `T4 GPU`).
