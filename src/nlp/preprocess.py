from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

LABELS = [
    "O",
    "B-DISEASE",
    "I-DISEASE",
    "B-SYMPTOM",
    "I-SYMPTOM",
    "B-MEDICATION",
    "I-MEDICATION",
    "B-PROCEDURE",
    "I-PROCEDURE",
    "B-ANATOMY",
    "I-ANATOMY",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

SYMPTOM_TERMS = {
    "চুলকানি",
    "হাঁচি",
    "জ্বালা",
    "ব্যথা",
    "ব্যাথা",
    "জ্বর",
    "মাথাব্যথা",
    "সর্দি",
    "কাশি",
    "বমি",
    "বমি বমি ভাব",
    "দুর্বলতা",
    "অবসাদ",
    "শ্বাসকষ্ট",
    "ফোলা",
    "অসাড়তা",
    "ঝিমুনি",
    "ঘাম",
    "খাবারে অরুচি",
    "ডায়রিয়া",
    "কোষ্ঠকাঠিন্য",
    "fever",
    "pain",
    "cough",
    "itching",
    "nausea",
    "vomiting",
}

PROCEDURE_EXAMPLES: List[Tuple[List[str], List[str]]] = [
    (
        ["রোগীর", "জ্বরের", "জন্য", "রক্ত", "পরীক্ষা", "এবং", "এক্স-রে", "করানো", "হয়েছে", "।"],
        ["O", "B-SYMPTOM", "O", "B-PROCEDURE", "I-PROCEDURE", "O", "B-PROCEDURE", "O", "O", "O"],
    ),
    (
        ["ডাক্তার", "আল্ট্রাসনোগ্রাফি", "ও", "ইসিজি", "করার", "পরামর্শ", "দিয়েছেন", "।"],
        ["O", "B-PROCEDURE", "O", "B-PROCEDURE", "O", "O", "O", "O"],
    ),
    (
        ["নিশ্চিত", "হতে", "এমআরআই", "এবং", "সিটি", "স্ক্যান", "রিপোর্ট", "দেখা", "জরুরি", "।"],
        ["O", "O", "B-PROCEDURE", "O", "B-PROCEDURE", "I-PROCEDURE", "O", "O", "O", "O"],
    ),
    (
        ["বায়োপসি", "ও", "এন্ডোস্কোপি", "পরীক্ষার", "মাধ্যমে", "সমস্যা", "শনাক্ত", "করা", "যায়", "।"],
        ["B-PROCEDURE", "O", "B-PROCEDURE", "O", "O", "O", "O", "O", "O", "O"],
    ),
    (
        ["CBC", "এবং", "HbA1c", "টেস্ট", "করার", "পর", "ওষুধ", "শুরু", "করা", "হবে", "।"],
        ["B-PROCEDURE", "O", "B-PROCEDURE", "I-PROCEDURE", "O", "O", "B-MEDICATION", "O", "O", "O", "O"],
    ),
]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_simple(text: str) -> List[str]:
    text = normalize_text(text)
    text = re.sub(r"([।,;:!?()\[\]\"“”'])", r" \1 ", text)
    return [tok for tok in text.split() if tok]


def classify_condition_or_symptom(term: str) -> str:
    cleaned = normalize_text(term).lower()
    for sym in SYMPTOM_TERMS:
        if sym.lower() in cleaned:
            return "SYMPTOM"
    return "DISEASE"


def map_biomed_tag(raw_tag: str, token: str) -> str:
    tag = raw_tag.strip().upper()
    if tag == "O":
        return "O"
    if tag.endswith("_B") or tag.endswith("_I"):
        prefix_bio = "B-" if tag.endswith("_B") else "I-"
        base = tag[:-2]
        if base == "AN":
            return f"{prefix_bio}ANATOMY"
        if base == "CD":
            return f"{prefix_bio}MEDICATION"
        if base == "P":
            return f"{prefix_bio}PROCEDURE"
        if base == "DS":
            cat = classify_condition_or_symptom(token)
            return f"{prefix_bio}{cat}"
    return "O"


def load_banglabiomed(biomed_path: Path, max_tokens_per_sent: int = 45) -> List[Dict]:
    records: List[Dict] = []
    tokens: List[str] = []
    tags: List[str] = []

    def flush_sentence(idx: int) -> None:
        nonlocal tokens, tags
        if not tokens:
            return
        text_norm = normalize_text(" ".join(tokens))
        group_id = f"biomed_{hashlib.md5(text_norm.encode('utf-8')).hexdigest()[:12]}"
        records.append(
            {
                "id": f"biomed_{idx}",
                "source": "banglabiomed",
                "group_id": group_id,
                "tokens": tokens,
                "ner_tags": tags,
            }
        )
        tokens = []
        tags = []

    sent_idx = 0
    with open(biomed_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                if len(tokens) >= 3:
                    flush_sentence(sent_idx)
                    sent_idx += 1
                continue

            parts = stripped.split()
            if len(parts) >= 2:
                tok = normalize_text(" ".join(parts[:-1]))
                raw_tag = parts[-1]
            else:
                tok = normalize_text(parts[0])
                raw_tag = "O"

            if not tok:
                continue

            mapped = map_biomed_tag(raw_tag, tok)
            tokens.append(tok)
            tags.append(mapped)

            if tok in {"।", ".", "!", "?"} or len(tokens) >= max_tokens_per_sent:
                flush_sentence(sent_idx)
                sent_idx += 1

    if tokens:
        flush_sentence(sent_idx)

    return records


def split_csv_entities(cell_val) -> List[str]:
    if pd.isna(cell_val):
        return []
    raw_str = str(cell_val)
    items = []
    seen = set()
    for part in re.split(r"[,;]+", raw_str):
        cleaned = normalize_text(part)
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            items.append(cleaned)
    return items


def align_entities_to_tokens(tokens: List[str], entity_map: List[Tuple[str, str]]) -> List[str]:
    tags = ["O"] * len(tokens)
    lower_tokens = [t.lower() for t in tokens]
    sorted_entities = sorted(entity_map, key=lambda item: len(item[0]), reverse=True)

    for phrase, category in sorted_entities:
        ent_tokens = [t.lower() for t in tokenize_simple(phrase)]
        if not ent_tokens or len(ent_tokens) > len(tokens):
            continue

        n = len(ent_tokens)
        for i in range(len(tokens) - n + 1):
            if lower_tokens[i : i + n] == ent_tokens:
                if all(tags[j] == "O" for j in range(i, i + n)):
                    tags[i] = f"B-{category}"
                    for j in range(i + 1, i + n):
                        tags[j] = f"I-{category}"

    return tags


def load_bangla_meder(csv_path: Path) -> List[Dict]:
    df = pd.read_csv(csv_path, encoding="utf-8")
    records: List[Dict] = []

    for idx, row in df.iterrows():
        raw_text = row.get("Medical Text", "")
        if pd.isna(raw_text) or not str(raw_text).strip():
            continue

        norm_text = normalize_text(raw_text)
        group_id = f"meder_{hashlib.md5(norm_text.encode('utf-8')).hexdigest()[:12]}"

        entity_pairs: List[Tuple[str, str]] = []
        for term in split_csv_entities(row.get("Organ")):
            entity_pairs.append((term, "ANATOMY"))

        for col_name in ["Medicine\\ Chemical Name", "Pharmacological Class", "Hormone"]:
            for term in split_csv_entities(row.get(col_name)):
                entity_pairs.append((term, "MEDICATION"))

        for term in split_csv_entities(row.get("Disease")):
            cat = classify_condition_or_symptom(term)
            entity_pairs.append((term, cat))

        sentences = [s.strip() for s in re.split(r"(?<=[।.!?])\s+", norm_text) if s.strip()]
        if not sentences:
            sentences = [norm_text]

        for s_idx, sent in enumerate(sentences):
            tokens = tokenize_simple(sent)
            if not tokens:
                continue
            tags = align_entities_to_tokens(tokens, entity_pairs)
            records.append(
                {
                    "id": f"meder_{idx}_{s_idx}",
                    "source": "bangla_meder",
                    "group_id": group_id,
                    "tokens": tokens,
                    "ner_tags": tags,
                }
            )

    return records


def build_procedure_supplement_records() -> List[Dict]:
    records: List[Dict] = []
    for idx, (tokens, tags) in enumerate(PROCEDURE_EXAMPLES):
        text_key = normalize_text(" ".join(tokens))
        group_id = f"proc_supp_{hashlib.md5(text_key.encode('utf-8')).hexdigest()[:12]}"
        records.append(
            {
                "id": f"proc_supp_{idx}",
                "source": "procedure_supplement",
                "group_id": group_id,
                "tokens": tokens,
                "ner_tags": tags,
            }
        )
    return records


def group_split(
    records: List[Dict],
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Dict[str, List[Dict]]:
    unique_records: List[Dict] = []
    seen_sigs = set()
    for rec in records:
        sig = (rec["source"], " ".join(rec["tokens"]))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_records.append(rec)

    groups: Dict[str, List[Dict]] = {}
    for rec in unique_records:
        groups.setdefault(rec["group_id"], []).append(rec)

    group_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_total = len(group_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_groups = set(group_ids[:n_train])
    val_groups = set(group_ids[n_train : n_train + n_val])

    splits: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    for gid in group_ids:
        if gid in train_groups:
            split_name = "train"
        elif gid in val_groups:
            split_name = "validation"
        else:
            split_name = "test"

        for rec in groups[gid]:
            item = dict(rec)
            item["split"] = split_name
            item["ner_tag_ids"] = [LABEL2ID[t] for t in item["ner_tags"]]
            splits[split_name].append(item)

    return splits


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_preprocessing(
    data_dir: Path = Path(r"H:\Ostad\Capstone Project\Data"),
    output_dir: Path = Path("data/processed"),
    seed: int = 42,
) -> Dict[str, int]:
    biomed_file = data_dir / "annotated_entity_11000_V0.txt"
    meder_file = data_dir / "Bangla-MedER Bangla Medical Entity Recognition Dat" / "MedER_Dataset_Bengali_Entity_V2.csv"
    if not meder_file.exists():
        meder_file = data_dir / "Bangla-MedER Bangla Medical Entity Recognition Dat" / "MedER_Dataset_Bengali.csv"

    all_records: List[Dict] = []
    if biomed_file.exists():
        all_records.extend(load_banglabiomed(biomed_file))
    if meder_file.exists():
        all_records.extend(load_bangla_meder(meder_file))
    all_records.extend(build_procedure_supplement_records())

    splits = group_split(all_records, seed=seed)

    for split_name, rows in splits.items():
        write_jsonl(output_dir / f"{split_name}.jsonl", rows)

    label_meta = {
        "labels": LABELS,
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
    }
    with open(output_dir / "label_schema.json", "w", encoding="utf-8") as f:
        json.dump(label_meta, f, ensure_ascii=False, indent=2)

    return {k: len(v) for k, v in splits.items()}


if __name__ == "__main__":
    counts = run_preprocessing()
    print("Saved processed splits:", counts)
