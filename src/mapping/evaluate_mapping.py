from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from src.mapping.concept_mapper import ConceptMapper


def evaluate_concept_mapping(
    eval_path: Path = Path("data/concepts/mapping_eval_queries.json"),
    index_dir: Path = Path("artifacts/concept_index"),
    output_md: Path = Path("docs/step4_concept_mapping.md"),
    top_k: int = 5,
) -> Dict:
    queries: List[Dict] = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    mapper = ConceptMapper(index_dir=index_dir)

    top1_hits = 0
    top5_hits = 0
    misses_or_tricky: List[Dict] = []

    for item in queries:
        q_text = item["query"]
        q_cat = item.get("category")
        expected_id = item["expected_concept_id"]

        candidates = mapper.map_entity(q_text, category=q_cat, top_k=top_k, filter_by_category=False)
        returned_ids = [c["concept_id"] for c in candidates]

        is_top1 = len(returned_ids) > 0 and returned_ids[0] == expected_id
        is_top5 = expected_id in returned_ids

        if is_top1:
            top1_hits += 1
        if is_top5:
            top5_hits += 1

        if not is_top1 or "Banglish" in item.get("note", "") or "Polysemous" in item.get("note", ""):
            misses_or_tricky.append(
                {
                    "query": q_text,
                    "category": q_cat,
                    "expected": f"{expected_id} ({item['expected_term']})",
                    "top1_pred": (
                        f"{candidates[0]['concept_id']} ({candidates[0]['preferred_term']}, sim={candidates[0]['cosine_similarity']})"
                        if candidates
                        else "NONE"
                    ),
                    "in_top5": is_top5,
                    "note": item.get("note", ""),
                }
            )

    total = len(queries)
    top1_acc = round(top1_hits / total, 4) if total else 0.0
    top5_acc = round(top5_hits / total, 4) if total else 0.0

    summary = {
        "total_queries": total,
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "tricky_and_error_cases": misses_or_tricky,
    }

    md_lines = [
        "# Step 4: Cross-Lingual Concept Mapping Evaluation",
        "",
        f"- **Embedding model:** `{mapper.config.get('model_name')}`",
        f"- **FAISS index:** `{mapper.config.get('faiss_index_type')}` (`dim={mapper.config.get('dimension')}`, `ntotal={mapper.index.ntotal}`)",
        f"- **Evaluation queries:** `{eval_path}` ({total} Bangla, Banglish, and clinical synonym pairs)",
        "",
        "## Retrieval Metrics",
        "",
        "| Metric | Hits | Total | Accuracy |",
        "| :--- | ---: | ---: | ---: |",
        f"| Top-1 Accuracy | {top1_hits} | {total} | {top1_acc:.4f} ({top1_acc*100:.1f}%) |",
        f"| Top-5 Accuracy | {top5_hits} | {total} | {top5_acc:.4f} ({top5_acc*100:.1f}%) |",
        "",
        "## Tricky Matches & Error Analysis",
        "",
        "- **Banglish / Romanized spellings (`jor`, `matha betha`):** Pure phonetic romanizations without standard English or Bangla orthography can drift toward phonetically similar non-medical tokens unless mapped via transliteration variants or synonyms.",
        "- **Polysemous clinical terms (`রক্ত` -> `Blood` vs. `Blood test`, `গলা` -> `Throat` vs. `Sore throat`):** Short single-word anatomical spans overlap heavily in embedding space with related symptoms or diagnostic procedures; category-aware filtering (`filter_by_category=True`) resolves cross-category ambiguity.",
        "- **Clinically distinct but semantically close pairs (`বমি` / `Vomiting` vs. `বমি বমি ভাব` / `Nausea`, `রক্ত পরীক্ষা` / `Blood test` vs. `Complete blood count`):** Embeddings cluster closely related clinical concepts together, making Top-5 candidate presentation valuable for clinician/user disambiguation.",
        "",
        "## Logged Tricky & Miss Cases",
        "",
        "| Query | Category | Expected | Top-1 Predicted | In Top-5 | Note |",
        "| :--- | :--- | :--- | :--- | :---: | :--- |",
    ]
    for row in misses_or_tricky:
        md_lines.append(
            f"| `{row['query']}` | {row['category']} | {row['expected']} | {row['top1_pred']} | {'Yes' if row['in_top5'] else 'No'} | {row['note']} |"
        )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cross-lingual concept mapping retrieval.")
    parser.add_argument("--eval-path", type=Path, default=Path("data/concepts/mapping_eval_queries.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/concept_index"))
    parser.add_argument("--output-md", type=Path, default=Path("docs/step4_concept_mapping.md"))
    args = parser.parse_args()

    res = evaluate_concept_mapping(
        eval_path=args.eval_path,
        index_dir=args.index_dir,
        output_md=args.output_md,
    )
    print(f"Top-1 Accuracy: {res['top1_accuracy']} ({res['top1_hits']}/{res['total_queries']})")
    print(f"Top-5 Accuracy: {res['top5_accuracy']} ({res['top5_hits']}/{res['total_queries']})")
    print("Sample tricky/miss cases:", json.dumps(res["tricky_and_error_cases"][:5], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
