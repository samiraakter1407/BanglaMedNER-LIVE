from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.mapping.build_index import DEFAULT_EMBEDDING_MODEL, load_faiss_index_and_metadata


def normalize_entity_query(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    cleaned = re.sub(r"^[\s\.,;:!?()\[\]\"'“”‘’।-]+|[\s\.,;:!?()\[\]\"'“”‘’।-]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


class ConceptMapper:
    def __init__(
        self,
        index_dir: Path = Path("artifacts/concept_index"),
        model_name: str | None = None,
    ) -> None:
        self.index, self.metadata, self.config = load_faiss_index_and_metadata(index_dir)
        resolved_model = model_name or self.config.get("model_name") or DEFAULT_EMBEDDING_MODEL
        self.model = SentenceTransformer(resolved_model)

    def map_entity(
        self,
        entity_text: str,
        category: str | None = None,
        top_k: int = 5,
        filter_by_category: bool = False,
    ) -> List[Dict]:
        normalized = normalize_entity_query(entity_text)
        if not normalized:
            return []

        query_str = f"{normalized} ({category.strip().upper()})" if category else normalized
        vec = self.model.encode(
            [query_str],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.asarray(vec, dtype=np.float32)

        search_k = min(len(self.metadata), max(top_k * 3, top_k))
        scores, indices = self.index.search(query_vec, search_k)

        results: List[Dict] = []
        target_cat = category.strip().upper() if category else None

        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = self.metadata[idx]
            if filter_by_category and target_cat and item["category"] != target_cat:
                continue
            results.append(
                {
                    "rank": len(results) + 1,
                    "concept_id": item["concept_id"],
                    "preferred_term": item["preferred_term"],
                    "category": item["category"],
                    "cosine_similarity": round(float(score), 4),
                    "matched_synonyms": item.get("synonyms", []),
                }
            )
            if len(results) >= top_k:
                break

        return results
