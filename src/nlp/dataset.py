from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

DEFAULT_MODEL_NAME = "csebuetnlp/banglabert"


def load_label_schema(schema_path: Path = Path("data/processed/label_schema.json")) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    labels: List[str] = data["labels"]
    label2id: Dict[str, int] = {k: int(v) for k, v in data["label2id"].items()}
    id2label: Dict[int, str] = {int(k): v for k, v in data["id2label"].items()}
    return labels, label2id, id2label


def load_jsonl_records(jsonl_path: Path) -> List[Dict]:
    records: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def align_labels_with_subwords(
    word_ids: List[int | None],
    word_label_ids: List[int],
    label_all_tokens: bool = False,
) -> List[int]:
    aligned_ids: List[int] = []
    prev_word_idx: int | None = None

    for word_idx in word_ids:
        if word_idx is None:
            # Special tokens ([CLS], [SEP], [PAD]) -> ignore in loss
            aligned_ids.append(-100)
        elif word_idx != prev_word_idx:
            # First subword of a word -> assign true BIO tag ID
            aligned_ids.append(word_label_ids[word_idx])
        else:
            # Subsequent subword of the same word -> mask with -100 by default
            aligned_ids.append(word_label_ids[word_idx] if label_all_tokens else -100)
        prev_word_idx = word_idx

    return aligned_ids


class BanglaMedNERDataset(Dataset):
    def __init__(
        self,
        records: List[Dict],
        tokenizer: PreTrainedTokenizerBase,
        label2id: Dict[str, int],
        max_length: int = 128,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        tokens: List[str] = rec["tokens"]
        word_label_ids: List[int] = [self.label2id[tag] for tag in rec["ner_tags"]]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = align_labels_with_subwords(word_ids, word_label_ids, label_all_tokens=False)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


def verify_subword_alignment(
    split_path: Path = Path("data/processed/train.jsonl"),
    schema_path: Path = Path("data/processed/label_schema.json"),
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = 128,
) -> None:
    labels, label2id, id2label = load_label_schema(schema_path)
    assert len(labels) == len(label2id) == len(id2label), "Label schema mismatch"
    for idx, lbl in enumerate(labels):
        assert label2id[lbl] == idx and id2label[idx] == lbl, f"Broken mapping for {lbl}"

    records = load_jsonl_records(split_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = BanglaMedNERDataset(records[:5], tokenizer=tokenizer, label2id=label2id, max_length=max_length)

    sample = dataset[0]
    subwords = tokenizer.convert_ids_to_tokens(sample["input_ids"].tolist())
    label_seq = sample["labels"].tolist()

    print(f"Verified schema ({len(labels)} labels): {label2id}")
    print("Sample subword -> aligned BIO label (non-pad):")
    for sw, lid in zip(subwords, label_seq):
        if sw == tokenizer.pad_token:
            continue
        lbl_name = "IGNORE(-100)" if lid == -100 else id2label[lid]
        print(f"  {sw:<18} -> {lbl_name}")


if __name__ == "__main__":
    verify_subword_alignment()
