# ECE 364 Project Report: IMDB Movie Review Sentiment Classification

## Group Members

- Name 1
- Name 2
- Name 3

## 1. Approach and Model

This project addresses binary sentiment classification on IMDB reviews, where each review is labeled as positive or negative. We fine-tune a small pre-trained BERT model:

- Base model: `google/bert_uncased_L-2_H-256_A-4`
- Task head: sequence classification (`num_labels=2`)
- Parameter count: `<fill after run>` (must be below 10 million)

### Data preprocessing

- Dataset files: `imdb-review-classification/train.csv` and `imdb-review-classification/test.csv`
- Text cleaning: replace HTML line breaks (`<br />`) with spaces
- Label normalization: map `negative -> 0`, `positive -> 1`
- Data split: 90% train / 10% validation with stratification
- Tokenization: max sequence length of 256 tokens

### Design rationale

We selected a compact BERT architecture to balance accuracy and runtime while satisfying the parameter cap. Using a pre-trained language model improves robustness over training from scratch under limited project time.

## 2. Hyperparameters

| Hyperparameter | Value |
|---|---|
| Model | `google/bert_uncased_L-2_H-256_A-4` |
| Max parameters allowed | 10,000,000 |
| Epochs | 3 |
| Early stopping patience | 1 |
| Train batch size | 32 |
| Validation batch size | 64 |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Max sequence length | 256 |
| Validation split | 0.1 |
| Random seed | 42 |
| Optimizer | AdamW |
| Scheduler | Linear warmup + linear decay |
| Device | MPS (Apple Silicon) or CPU fallback |

## 3. Training and Test Results

### Validation results during training

Fill this table from `outputs/train_log.json` after training:

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---:|---:|---:|---:|
| 1 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| 2 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| 3 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |

Best validation accuracy: `<fill>` at epoch `<fill>`.

### Kaggle submission result

- Submission file: `outputs/prediction.csv`
- Format check: header is `Id,Label`; labels are `Positive`/`Negative`
- Kaggle public score (accuracy): `<fill>`
- Best leaderboard rank (if available): `<fill>`

## 4. Interesting Details and Discussion

### Parameter-limit guardrail

The training code computes total model parameters and throws an error if the count is not below 10 million. This guarantees compliance with the project rule.

### Label-casing pitfall

The model trains on lowercase labels (`positive`, `negative`), but Kaggle expects Title-case labels in submission (`Positive`, `Negative`). The prediction script explicitly converts output labels to avoid format-related score issues.

### Ablation idea (optional)

Potential follow-up experiment:

- Run with `max_len=128` to reduce runtime and compare validation/Kaggle accuracy against `max_len=256`.

### Limitations and future work

- The model uses only text input and no ensembling.
- Further improvements may come from:
  - Larger but still <10M model variants
  - Better text normalization
  - Longer training with tuned learning rates
