from __future__ import annotations

import json
from pathlib import Path

from src.baseline.dictionary_ner import DictionaryNERBaseline
from src.nlp.preprocess import LABELS, LABEL2ID


def test_label_schema_exists_and_valid():
    schema_path = Path("data/processed/label_schema.json")
    assert schema_path.exists(), "label_schema.json missing"
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    assert data["labels"] == LABELS
    assert data["label2id"] == LABEL2ID
    assert "O" in LABELS
    assert "B-PROCEDURE" in LABELS and "I-PROCEDURE" in LABELS


def test_splits_exist_and_are_leak_free():
    splits = {}
    for split_name in ["train", "validation", "test"]:
        p = Path(f"data/processed/{split_name}.jsonl")
        assert p.exists(), f"{split_name}.jsonl missing"
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 0, f"{split_name}.jsonl is empty"
        for r in rows:
            assert len(r["tokens"]) == len(r["ner_tags"])
            assert len(r["tokens"]) == len(r["ner_tag_ids"])
            assert set(r["ner_tags"]).issubset(set(LABELS))
        splits[split_name] = rows

    g_train = {r["group_id"] for r in splits["train"]}
    g_val = {r["group_id"] for r in splits["validation"]}
    g_test = {r["group_id"] for r in splits["test"]}

    assert len(g_train & g_val) == 0, "Leakage between train and validation"
    assert len(g_train & g_test) == 0, "Leakage between train and test"
    assert len(g_val & g_test) == 0, "Leakage between validation and test"


def test_dictionary_baseline_prediction():
    baseline = DictionaryNERBaseline()
    res = baseline.predict_text("রোগীর জ্বর আছে এবং এক্স-রে করতে হবে।")
    categories = {ent["category"] for ent in res["entities"]}
    assert "SYMPTOM" in categories
    assert "PROCEDURE" in categories
    assert len(res["ner_tags"]) == len(res["tokens"])
