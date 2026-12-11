from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class EntitySpan:
    start: int
    end: int
    text: str
    category: str


CLINICAL_DICTIONARY: Dict[str, List[str]] = {
    "DISEASE": [
        "ডায়াবেটিস",
        "উচ্চ রক্তচাপ",
        "হাইপারটেনশন",
        "অ্যাজমা",
        "হাঁপানি",
        "নিউমোনিয়া",
        "ডেঙ্গু",
        "ম্যালেরিয়া",
        "টাইফয়েড",
        "গ্যাস্ট্রাইটিস",
        "আলসার",
        "মাইগ্রেন",
        "অ্যালার্জি",
        "সংক্রমণ",
        "ব্যাকটেরিয়া সংক্রমণ",
        "ভাইরাস সংক্রমণ",
        "হৃদরোগ",
        "কিডনি রোগ",
        "লিভার রোগ",
        "অ্যানিমিয়া",
        "রক্তশূন্যতা",
        "diabetes",
        "hypertension",
        "asthma",
        "pneumonia",
        "dengue",
        "migraine",
        "allergy",
        "infection",
        "anemia",
    ],
    "SYMPTOM": [
        "জ্বর",
        "মাথাব্যথা",
        "ব্যথা",
        "ব্যাথা",
        "বুক ব্যথা",
        "পেট ব্যথা",
        "চুলকানি",
        "হাঁচি",
        "জ্বালা",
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
        "headache",
        "pain",
        "cough",
        "itching",
        "nausea",
        "vomiting",
        "fatigue",
        "dizziness",
    ],
    "MEDICATION": [
        "প্যারাসিটামল",
        "নাপা",
        "অ্যামোক্সিসিলিন",
        "এজিথ্রোমাইসিন",
        "সিপ্রোফ্লক্সাসিন",
        "ওমিপ্রাজল",
        "প্যান্টোপ্রাজল",
        "মেটফরমিন",
        "ইনসুলিন",
        "আইবুপ্রোফেন",
        "ফেক্সোফেনাডিন",
        "অ্যান্টিবায়োটিক",
        "অ্যান্টিহিস্টামিন",
        "ওষুধ",
        "ট্যাবলেট",
        "ক্যাপসুল",
        "সিরাপ",
        "ইনজেকশন",
        "paracetamol",
        "napa",
        "amoxicillin",
        "azithromycin",
        "omeprazole",
        "metformin",
        "insulin",
        "ibuprofen",
        "fexofenadine",
        "antibiotic",
        "tablet",
        "capsule",
        "syrup",
    ],
    "PROCEDURE": [
        "রক্ত পরীক্ষা",
        "এক্স-রে",
        "এক্সরে",
        "আল্ট্রাসনোগ্রাফি",
        "আল্ট্রাসাউন্ড",
        "ইসিজি",
        "ইসিজি টেস্ট",
        "সিটি স্ক্যান",
        "এমআরআই",
        "বায়োপসি",
        "এন্ডোস্কোপি",
        "কোলনোস্কোপি",
        "টেস্ট",
        "পরীক্ষা",
        "x-ray",
        "xray",
        "ultrasound",
        "ultrasonography",
        "ecg",
        "ekg",
        "ct scan",
        "mri",
        "biopsy",
        "endoscopy",
        "cbc",
        "hba1c",
    ],
    "ANATOMY": [
        "মাথা",
        "চোখ",
        "কান",
        "নাক",
        "গলা",
        "মুখ",
        "হাত",
        "পা",
        "বুক",
        "পেট",
        "হৃদপিণ্ড",
        "হার্ট",
        "ফুসফুস",
        "লিভার",
        "যকৃত",
        "কিডনি",
        "বৃক্ক",
        "ত্বক",
        "চামড়া",
        "শ্বাসযন্ত্র",
        "মস্তিষ্ক",
        "রক্ত",
        "head",
        "eye",
        "ear",
        "nose",
        "throat",
        "chest",
        "stomach",
        "heart",
        "lung",
        "lungs",
        "liver",
        "kidney",
        "skin",
        "blood",
    ],
}


def normalize_token(tok: str) -> str:
    cleaned = unicodedata.normalize("NFKC", str(tok)).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def tokenize_text(text: str) -> List[str]:
    norm = unicodedata.normalize("NFKC", str(text))
    norm = re.sub(r"\s+", " ", norm).strip()
    norm = re.sub(r"([।,;:!?()\[\]\"“”'])", r" \1 ", norm)
    return [t for t in norm.split() if t]


class DictionaryNERBaseline:
    def __init__(self, dictionary: Optional[Dict[str, List[str]]] = None) -> None:
        raw_dict = dictionary if dictionary is not None else CLINICAL_DICTIONARY
        # Build phrase token lists sorted by length descending so longer terms win
        phrases: List[Tuple[List[str], str, str]] = []
        for category, terms in raw_dict.items():
            for term in terms:
                norm_phrase = normalize_token(term)
                phrase_tokens = [t for t in re.sub(r"([।,;:!?()\[\]\"“”'])", r" \1 ", norm_phrase).split() if t]
                if phrase_tokens:
                    phrases.append((phrase_tokens, category.upper(), term))

        self.phrases: List[Tuple[List[str], str, str]] = sorted(
            phrases, key=lambda item: len(item[0]), reverse=True
        )

    def predict_tokens(self, tokens: List[str]) -> Tuple[List[str], List[EntitySpan]]:
        n = len(tokens)
        tags = ["O"] * n
        norm_tokens = [normalize_token(t) for t in tokens]
        spans: List[EntitySpan] = []

        i = 0
        while i < n:
            matched = False
            for p_tokens, category, _raw_term in self.phrases:
                m = len(p_tokens)
                if i + m <= n and norm_tokens[i : i + m] == p_tokens:
                    if all(tags[j] == "O" for j in range(i, i + m)):
                        tags[i] = f"B-{category}"
                        for j in range(i + 1, i + m):
                            tags[j] = f"I-{category}"
                        spans.append(
                            EntitySpan(
                                start=i,
                                end=i + m,
                                text=" ".join(tokens[i : i + m]),
                                category=category,
                            )
                        )
                        i += m
                        matched = True
                        break
            if not matched:
                i += 1

        return tags, spans

    def predict_text(self, text: str) -> Dict:
        tokens = tokenize_text(text)
        tags, spans = self.predict_tokens(tokens)
        return {
            "tokens": tokens,
            "ner_tags": tags,
            "entities": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "category": s.category,
                }
                for s in spans
            ],
        }


def evaluate_on_jsonl(jsonl_path: Path, baseline: DictionaryNERBaseline) -> Dict:
    total_tokens = 0
    correct_tokens = 0
    tp = 0
    fp = 0
    fn = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tokens = row["tokens"]
            gold_tags = row["ner_tags"]
            pred_tags, _ = baseline.predict_tokens(tokens)

            for g, p in zip(gold_tags, pred_tags):
                total_tokens += 1
                if g == p:
                    correct_tokens += 1
                if p != "O" and g == p:
                    tp += 1
                elif p != "O" and g != p:
                    fp += 1
                elif p == "O" and g != "O":
                    fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0

    return {
        "file": str(jsonl_path),
        "total_tokens": total_tokens,
        "token_accuracy": round(accuracy, 4),
        "tag_precision": round(precision, 4),
        "tag_recall": round(recall, 4),
        "tag_f1": round(f1, 4),
    }


if __name__ == "__main__":
    baseline = DictionaryNERBaseline()
    sample = baseline.predict_text(
        "রোগীর জ্বর ও মাথাব্যথা থাকায় রক্ত পরীক্ষা এবং প্যারাসিটামল খাওয়ার পরামর্শ দেওয়া হয়েছে।"
    )
    print("Sample prediction:", json.dumps(sample, ensure_ascii=False, indent=2))

    test_path = Path("data/processed/test.jsonl")
    if test_path.exists():
        metrics = evaluate_on_jsonl(test_path, baseline)
        print("Test split baseline metrics:", metrics)
