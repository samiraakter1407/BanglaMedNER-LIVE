from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.baseline.dictionary_ner import DictionaryNERBaseline
from src.nlp.dataset import align_labels_with_subwords, load_jsonl_records, load_label_schema

CATEGORIES = ["DISEASE", "SYMPTOM", "MEDICATION", "PROCEDURE", "ANATOMY"]
SpanTuple = Tuple[int, int, str]  # (start_token_idx, end_token_idx_exclusive, category)


def bio_tags_to_spans(tags: List[str]) -> Set[SpanTuple]:
    spans: Set[SpanTuple] = set()
    active_cat: str | None = None
    start_idx: int | None = None

    for idx, raw_tag in enumerate(tags):
        tag = raw_tag.strip()
        if tag.startswith("B-"):
            if active_cat is not None and start_idx is not None:
                spans.add((start_idx, idx, active_cat))
            active_cat = tag[2:]
            start_idx = idx
        elif tag.startswith("I-"):
            cat = tag[2:]
            if active_cat is None:
                # Malformed I- without B-: treat as start of span
                active_cat = cat
                start_idx = idx
            elif cat != active_cat:
                spans.add((start_idx, idx, active_cat))
                active_cat = cat
                start_idx = idx
        else:
            if active_cat is not None and start_idx is not None:
                spans.add((start_idx, idx, active_cat))
                active_cat = None
                start_idx = None

    if active_cat is not None and start_idx is not None:
        spans.add((start_idx, len(tags), active_cat))

    return spans


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_strict_span_metrics(
    gold_spans_list: List[Set[SpanTuple]],
    pred_spans_list: List[Set[SpanTuple]],
) -> Dict:
    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    per_cat: Dict[str, Dict[str, float]] = {}

    for cat in CATEGORIES:
        c_tp = 0
        c_fp = 0
        c_fn = 0
        for g_set, p_set in zip(gold_spans_list, pred_spans_list):
            g_cat = {s for s in g_set if s[2] == cat}
            p_cat = {s for s in p_set if s[2] == cat}
            c_tp += len(g_cat & p_cat)
            c_fp += len(p_cat - g_cat)
            c_fn += len(g_cat - p_cat)

        per_cat[cat] = _prf(c_tp, c_fp, c_fn)
        micro_tp += c_tp
        micro_fp += c_fp
        micro_fn += c_fn

    micro_metrics = _prf(micro_tp, micro_fp, micro_fn)
    macro_precision = round(sum(per_cat[c]["precision"] for c in CATEGORIES) / len(CATEGORIES), 4)
    macro_recall = round(sum(per_cat[c]["recall"] for c in CATEGORIES) / len(CATEGORIES), 4)
    macro_f1 = round(sum(per_cat[c]["f1"] for c in CATEGORIES) / len(CATEGORIES), 4)

    return {
        "strict_precision": micro_metrics["precision"],
        "strict_recall": micro_metrics["recall"],
        "micro_f1": micro_metrics["f1"],
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "counts": {
            "tp": micro_tp,
            "fp": micro_fp,
            "fn": micro_fn,
        },
        "per_category": per_cat,
    }


def predict_banglabert_tags_for_record(
    tokens: List[str],
    model: torch.nn.Module,
    tokenizer,
    id2label: Dict[int, str],
    device: torch.device,
    max_length: int = 128,
) -> List[str]:
    if not tokens:
        return []

    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )
    word_ids = encoding.word_ids(batch_index=0)
    # Use dummy label IDs just to map word_ids cleanly
    dummy_word_labels = [0] * len(tokens)
    aligned = align_labels_with_subwords(word_ids, dummy_word_labels, label_all_tokens=False)

    with torch.no_grad():
        outputs = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device),
        )
        pred_ids = torch.argmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()

    word_pred_tags: List[str] = ["O"] * len(tokens)
    seen_words: Set[int] = set()
    for sub_idx, (w_idx, mask_val) in enumerate(zip(word_ids, aligned)):
        if w_idx is not None and mask_val != -100 and w_idx not in seen_words and w_idx < len(tokens):
            seen_words.add(w_idx)
            word_pred_tags[w_idx] = id2label[int(pred_ids[sub_idx])]

    return word_pred_tags


def collect_error_samples(
    records: List[Dict],
    gold_spans_list: List[Set[SpanTuple]],
    pred_spans_list: List[Set[SpanTuple]],
    limit: int = 15,
) -> List[Dict]:
    samples: List[Dict] = []
    for rec, g_set, p_set in zip(records, gold_spans_list, pred_spans_list):
        if g_set == p_set:
            continue
        tokens = rec["tokens"]
        gold_fmt = [
            {"text": " ".join(tokens[s:e]), "category": c, "span": [s, e]}
            for (s, e, c) in sorted(g_set)
        ]
        pred_fmt = [
            {"text": " ".join(tokens[s:e]), "category": c, "span": [s, e]}
            for (s, e, c) in sorted(p_set)
        ]
        samples.append(
            {
                "id": rec.get("id", ""),
                "source": rec.get("source", ""),
                "text_preview": " ".join(tokens[:25]),
                "gold_entities": gold_fmt,
                "pred_entities": pred_fmt,
            }
        )
        if len(samples) >= limit:
            break
    return samples


def run_evaluation(
    model_dir: Path = Path("artifacts/banglabert-ner/best_model"),
    test_path: Path = Path("data/processed/test.jsonl"),
    schema_path: Path = Path("data/processed/label_schema.json"),
    output_json: Path = Path("artifacts/banglabert-ner/evaluation_report.json"),
    output_md: Path = Path("docs/step3_evaluation.md"),
    max_length: int = 128,
) -> Dict:
    _, _, id2label = load_label_schema(schema_path)
    records = load_jsonl_records(test_path)

    gold_spans_list: List[Set[SpanTuple]] = [bio_tags_to_spans(r["ner_tags"]) for r in records]

    # 1. Dictionary baseline
    baseline = DictionaryNERBaseline()
    base_pred_spans_list: List[Set[SpanTuple]] = []
    for r in records:
        p_tags, _ = baseline.predict_tokens(r["tokens"])
        base_pred_spans_list.append(bio_tags_to_spans(p_tags))
    base_metrics = compute_strict_span_metrics(gold_spans_list, base_pred_spans_list)

    # 2. Fine-tuned BanglaBERT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    model.eval()

    bert_pred_spans_list: List[Set[SpanTuple]] = []
    for r in records:
        p_tags = predict_banglabert_tags_for_record(
            tokens=r["tokens"],
            model=model,
            tokenizer=tokenizer,
            id2label=id2label,
            device=device,
            max_length=max_length,
        )
        bert_pred_spans_list.append(bio_tags_to_spans(p_tags))
    bert_metrics = compute_strict_span_metrics(gold_spans_list, bert_pred_spans_list)

    error_samples = collect_error_samples(records, gold_spans_list, bert_pred_spans_list, limit=15)

    report = {
        "test_file": str(test_path),
        "num_test_samples": len(records),
        "baseline_dictionary": base_metrics,
        "banglabert_finetuned": bert_metrics,
        "delta_banglabert_vs_baseline": {
            "strict_precision": round(bert_metrics["strict_precision"] - base_metrics["strict_precision"], 4),
            "strict_recall": round(bert_metrics["strict_recall"] - base_metrics["strict_recall"], 4),
            "micro_f1": round(bert_metrics["micro_f1"] - base_metrics["micro_f1"], 4),
            "macro_f1": round(bert_metrics["macro_f1"] - base_metrics["macro_f1"], 4),
        },
        "error_samples": error_samples,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Step 3: Strict Entity-Level Evaluation & Baseline Comparison",
        "",
        f"- **Test split:** `{test_path}` ({len(records)} examples)",
        "- **Matching rule:** Strict span match (exact token span `(start, end)` and exact entity category)",
        "",
        "## Overall Comparison",
        "",
        "| Model | Strict Precision | Strict Recall | Micro F1 | Macro F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Dictionary Baseline | {base_metrics['strict_precision']:.4f} | {base_metrics['strict_recall']:.4f} | {base_metrics['micro_f1']:.4f} | {base_metrics['macro_f1']:.4f} |",
        f"| BanglaBERT (Fine-Tuned) | {bert_metrics['strict_precision']:.4f} | {bert_metrics['strict_recall']:.4f} | {bert_metrics['micro_f1']:.4f} | {bert_metrics['macro_f1']:.4f} |",
        "",
        "## BanglaBERT Per-Category Strict F1",
        "",
        "| Category | Precision | Recall | F1 | TP | FP | FN |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in CATEGORIES:
        m = bert_metrics["per_category"][cat]
        md_lines.append(
            f"| {cat} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['tp']} | {m['fp']} | {m['fn']} |"
        )

    md_lines.extend(
        [
            "",
            "## Early Error Observations",
            "",
            "- **Boundary & subword edge cases:** Multi-word clinical phrases or punctuation-adjacent tokens can cause span boundary mismatches (`B-`/`I-` shifts).",
            "- **Banglish / transliteration & code-mixed terms:** Latin/transliterated medical terms or abbreviations may behave differently from standard Bangla script tokens.",
            "- **Ambiguous clinical terms:** Terms that can represent either a symptom/condition or a broader clinical concept require careful context disambiguation.",
            "",
            "## Sample Error Examples (BanglaBERT vs. Gold)",
            "",
        ]
    )
    for idx, ex in enumerate(error_samples[:10], start=1):
        md_lines.append(f"{idx}. **[{ex['source']}]** `{ex['text_preview']}`")
        md_lines.append(f"   - Gold: `{ex['gold_entities']}`")
        md_lines.append(f"   - Pred: `{ex['pred_entities']}`")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict span evaluation comparing baseline and BanglaBERT.")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/banglabert-ner/best_model"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--schema-path", type=Path, default=Path("data/processed/label_schema.json"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/banglabert-ner/evaluation_report.json"))
    parser.add_argument("--output-md", type=Path, default=Path("docs/step3_evaluation.md"))
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    report = run_evaluation(
        model_dir=args.model_dir,
        test_path=args.test_path,
        schema_path=args.schema_path,
        output_json=args.output_json,
        output_md=args.output_md,
        max_length=args.max_length,
    )
    print("Dictionary Baseline:", json.dumps(report["baseline_dictionary"], ensure_ascii=False, indent=2))
    print("BanglaBERT Fine-Tuned:", json.dumps(report["banglabert_finetuned"], ensure_ascii=False, indent=2))
    print("Delta (BanglaBERT - Baseline):", report["delta_banglabert_vs_baseline"])


if __name__ == "__main__":
    main()
