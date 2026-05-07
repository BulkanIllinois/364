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
| Sweep epochs | 4 |
| Early stopping patience | 1 |
| Train batch size | 32 |
| Validation batch size | 64 |
| Learning rate grid | {2e-5, 5e-5} |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Max sequence length | 256 |
| Truncation modes | {head, head_tail} |
| Head tokens (head_tail mode) | 128 |
| Sweep seeds | {1, 2, 3} |
| Validation split | 0.1 |
| Validation split seed | 42 |
| Optimizer | AdamW |
| Scheduler | Linear warmup + linear decay |
| Device | Colab T4 GPU |
| Ensemble alpha grid | {0.6, 0.7, 0.8, 0.9, 1.0} |
| Threshold grid | 0.45 to 0.55 step 0.01 |

## 3. Training and Test Results

### Sweep results summary

Fill this table from `outputs/sweep/summary.csv`:

| Run | LR | Truncation | Seed | Best Val Metric | Best Epoch |
|---|---:|---|---:|---:|---:|
| run_1 | `<fill>` | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| run_2 | `<fill>` | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| run_3 | `<fill>` | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| ... | ... | ... | ... | ... | ... |

Best sweep configuration: LR=`<fill>`, truncation=`<fill>`, median best epoch=`<fill>`.

### Ensemble tuning results

Fill from `outputs/ensemble_summary.json`:

| Metric | Value |
|---|---:|
| Best alpha | `<fill>` |
| Best threshold | `<fill>` |
| Best validation accuracy (ensemble) | `<fill>` |
| Number of BERT runs ensembled | `<fill>` |

### Final retrain setup (full 45k)

- Retrained BERT on all training data with best LR/truncation for seeds `{1,2,3}`.
- Retrained TF-IDF + Logistic Regression baseline on all training data.
- Final test probability: `alpha * bert_prob + (1 - alpha) * tfidf_prob`.
- Final label mapping: `Positive if prob_pos > threshold else Negative`.

### Kaggle submission result

- Submission file: `outputs/prediction.csv`
- Format check: header is `Id,Label`; labels are `Positive`/`Negative`
- Tuned alpha/threshold used: alpha=`<fill>`, threshold=`<fill>`
- Kaggle public score (accuracy): `<fill>`
- Best leaderboard rank (if available): `<fill>`

## 4. Interesting Details and Discussion

### Parameter-limit guardrail

The training code computes total model parameters and throws an error if the count is not below 10 million. This guarantees compliance with the project rule.

### Label-casing pitfall

The model trains on lowercase labels (`positive`, `negative`), but Kaggle expects Title-case labels in submission (`Positive`, `Negative`). The prediction script explicitly converts output labels to avoid format-related score issues.

### Truncation strategy

We compare standard head-only truncation and first-plus-last truncation (head_tail). The latter captures summary sentiment phrases that often appear at the end of long reviews.

### Ensemble strategy

The final system combines:

- Multi-run BERT probability averaging (across seeds and truncation settings)
- TF-IDF + Logistic Regression baseline
- Weighted blending with tuned alpha
- Threshold tuning on validation predictions

### Limitations and future work

- The model still uses one transformer family (Tiny-BERT scale) and one sparse baseline.
- Further improvements may come from:
  - Broader model diversity under the 10M cap
  - Calibration-aware ensembling
  - Additional validation folds to reduce threshold overfitting
