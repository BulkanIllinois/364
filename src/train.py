"""Training script for IMDB sentiment classification."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data import IMDBDataset, load_train_dataframe, split_train_validation
from src.model import MAX_PARAMS, MODEL_NAME, build_model_and_tokenizer
from src.utils import batch_accuracy, get_device, set_seed, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints" / "best"
DEFAULT_LOG_PATH = PROJECT_ROOT / "outputs" / "train_log.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IMDB sentiment classifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--max-params", type=int, default=MAX_PARAMS)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    return parser.parse_args()


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    progress = tqdm(loader, desc="Train", leave=False)
    for batch in progress:
        batch = move_batch_to_device(batch, device)
        outputs = model(**batch)
        loss = outputs.loss
        logits = outputs.logits
        labels = batch["labels"]

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_examples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_accuracy(logits, labels):.4f}")

    average_loss = total_loss / total_examples
    average_accuracy = total_correct / total_examples
    return average_loss, average_accuracy


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    progress = tqdm(loader, desc="Eval", leave=False)
    for batch in progress:
        batch = move_batch_to_device(batch, device)
        outputs = model(**batch)
        loss = outputs.loss
        logits = outputs.logits
        labels = batch["labels"]

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_examples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_accuracy(logits, labels):.4f}")

    average_loss = total_loss / total_examples
    average_accuracy = total_correct / total_examples
    return average_loss, average_accuracy


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_df = load_train_dataframe()
    train_split, val_split = split_train_validation(train_df, val_size=args.val_size, seed=args.seed)
    print(f"Train size: {len(train_split)} | Validation size: {len(val_split)}")

    model, tokenizer, parameter_count = build_model_and_tokenizer(
        model_name=args.model_name,
        max_params=args.max_params,
    )
    print(f"Model: {args.model_name}")
    print(f"Parameter count: {parameter_count:,}")

    train_dataset = IMDBDataset(train_split, tokenizer=tokenizer, max_length=args.max_len)
    val_dataset = IMDBDataset(val_split, tokenizer=tokenizer, max_length=args.max_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model.to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_val_accuracy = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
        }
        history.append(epoch_metrics)
        print(
            "train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            "val_loss={val_loss:.4f} val_acc={val_acc:.4f}".format(
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
            )
        )

        stop_early = False
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.checkpoint_dir)
            tokenizer.save_pretrained(args.checkpoint_dir)
            print(f"Saved new best checkpoint to: {args.checkpoint_dir}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping triggered after {epochs_without_improvement} "
                    f"epoch(s) without validation improvement."
                )
                stop_early = True

        write_json(
            args.log_path,
            {
                "model_name": args.model_name,
                "parameter_count": parameter_count,
                "max_params": args.max_params,
                "best_val_acc": round(best_val_accuracy, 6),
                "best_epoch": best_epoch,
                "history": history,
            },
        )
        if stop_early:
            break

    print(f"\nBest validation accuracy: {best_val_accuracy:.4f} (epoch {best_epoch})")
    print(f"Training log saved to: {args.log_path}")


if __name__ == "__main__":
    main()
