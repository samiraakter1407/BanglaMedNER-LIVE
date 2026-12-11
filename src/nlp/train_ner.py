from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.nlp.dataset import (
    BanglaMedNERDataset,
    DEFAULT_MODEL_NAME,
    load_jsonl_records,
    load_label_schema,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_token_metrics(true_ids: List[int], pred_ids: List[int], o_id: int) -> Dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    correct = 0
    total = 0

    for g, p in zip(true_ids, pred_ids):
        if g == -100:
            continue
        total += 1
        if g == p:
            correct += 1
        if p != o_id and g == p:
            tp += 1
        elif p != o_id and g != p:
            fp += 1
        elif p == o_id and g != o_id:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = correct / total if total > 0 else 0.0

    return {
        "token_accuracy": round(acc, 4),
        "entity_tag_precision": round(precision, 4),
        "entity_tag_recall": round(recall, 4),
        "entity_tag_f1": round(f1, 4),
    }


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    o_id: int,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_true: List[int] = []
    all_pred: List[int] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += float(outputs.loss.item())
            num_batches += 1

            preds = torch.argmax(outputs.logits, dim=-1)
            all_true.extend(labels.cpu().view(-1).tolist())
            all_pred.extend(preds.cpu().view(-1).tolist())

    metrics = compute_token_metrics(all_true, all_pred, o_id=o_id)
    metrics["val_loss"] = round(total_loss / max(num_batches, 1), 4)
    return metrics


def train_banglabert(
    model_name: str = DEFAULT_MODEL_NAME,
    data_dir: Path = Path("data/processed"),
    output_dir: Path = Path("artifacts/banglabert-ner"),
    lr: float = 3e-5,
    batch_size: int = 16,
    epochs: int = 3,
    max_length: int = 128,
    weight_decay: float = 0.01,
    seed: int = 42,
    max_train_samples: int | None = None,
) -> Dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device} | model: {model_name}")

    labels, label2id, id2label = load_label_schema(data_dir / "label_schema.json")
    o_id = label2id["O"]

    train_records = load_jsonl_records(data_dir / "train.jsonl")
    val_records = load_jsonl_records(data_dir / "validation.jsonl")
    if max_train_samples is not None:
        train_records = train_records[:max_train_samples]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_dataset = BanglaMedNERDataset(train_records, tokenizer, label2id, max_length=max_length)
    val_dataset = BanglaMedNERDataset(val_records, tokenizer, label2id, max_length=max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_dir = output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    history: List[Dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_tensor = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels_tensor)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} "
                    f"| Train Loss: {running_loss / step:.4f}"
                )

        val_metrics = evaluate_model(model, val_loader, device=device, o_id=o_id)
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(len(train_loader), 1), 4),
            **val_metrics,
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch} Val -> Loss: {val_metrics['val_loss']} | "
            f"P: {val_metrics['entity_tag_precision']} | R: {val_metrics['entity_tag_recall']} | "
            f"F1: {val_metrics['entity_tag_f1']}"
        )

        if val_metrics["entity_tag_f1"] > best_val_f1:
            best_val_f1 = val_metrics["entity_tag_f1"]
            if best_dir.exists():
                shutil.rmtree(best_dir)
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            shutil.copy2(data_dir / "label_schema.json", best_dir / "label_schema.json")
            print(f"Saved new best checkpoint to {best_dir} (val F1={best_val_f1})")

    summary = {
        "model_name": model_name,
        "device": str(device),
        "hyperparameters": {
            "lr": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "max_length": max_length,
            "weight_decay": weight_decay,
            "seed": seed,
        },
        "best_val_entity_tag_f1": best_val_f1,
        "best_checkpoint_dir": str(best_dir),
        "history": history,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BanglaBERT for BanglaMedNER.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()

    train_banglabert(
        model_name=args.model_name,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
        weight_decay=args.weight_decay,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
    )


if __name__ == "__main__":
    main()
