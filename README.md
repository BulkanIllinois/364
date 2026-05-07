# ECE 364 IMDB Sentiment Classification

This project trains a binary sentiment classifier on IMDB movie reviews and produces a Kaggle-compatible `prediction.csv`.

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
