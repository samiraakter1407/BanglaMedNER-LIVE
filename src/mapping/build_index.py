from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_concepts(concepts_path: Path = Path("data/concepts/medical_concepts.json")) -> List[Dict]:
    raw = json.loads(concepts_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"Concept corpus at {concepts_path} is empty or invalid.")
    return raw


def format_concept_text(concept: Dict) -> str:
    preferred = concept.get("preferred_term", "").strip()
    category = concept.get("category", "").strip()
    synonyms = [s.strip() for s in concept.get("synonyms", []) if s and s.strip()]
    syn_part = f" | Synonyms: {', '.join(synonyms)}" if synonyms else ""
    cat_part = f" ({category})" if category else ""
    return f"{preferred}{cat_part}{syn_part}"


def build_and_save_index(
    concepts_path: Path = Path("data/concepts/medical_concepts.json"),
    index_dir: Path = Path("artifacts/concept_index"),
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> Dict:
    concepts = load_concepts(concepts_path)
    texts = [format_concept_text(c) for c in concepts]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(concepts):
        raise RuntimeError(f"Unexpected embedding shape {vectors.shape} for {len(concepts)} concepts.")

    dimension = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "concepts.index"
    metadata_path = index_dir / "metadata.json"
    config_path = index_dir / "index_config.json"

    faiss.write_index(index, str(index_path))

    metadata: List[Dict] = []
    for row_idx, (concept, doc_text) in enumerate(zip(concepts, texts)):
        metadata.append(
            {
                "row_index": row_idx,
                "concept_id": concept["concept_id"],
                "preferred_term": concept["preferred_term"],
                "category": concept["category"],
                "synonyms": concept.get("synonyms", []),
                "source": concept.get("source", ""),
                "indexed_text": doc_text,
            }
        )

    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    config = {
        "model_name": model_name,
        "metric": "cosine_similarity_via_normalized_ip",
        "faiss_index_type": "IndexFlatIP",
        "dimension": dimension,
        "num_concepts": len(metadata),
        "index_file": str(index_path),
        "metadata_file": str(metadata_path),
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def load_faiss_index_and_metadata(
    index_dir: Path = Path("artifacts/concept_index"),
) -> Tuple[faiss.Index, List[Dict], Dict]:
    index_path = index_dir / "concepts.index"
    metadata_path = index_dir / "metadata.json"
    config_path = index_dir / "index_config.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"FAISS index or metadata missing in {index_dir}. Run build_index first.")

    index = faiss.read_index(str(index_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}

    if int(index.ntotal) != len(metadata):
        raise ValueError(
            f"Row-count mismatch between FAISS index ({index.ntotal}) and metadata ({len(metadata)})."
        )

    return index, metadata, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normalized embeddings and FAISS IndexFlatIP.")
    parser.add_argument("--concepts-path", type=Path, default=Path("data/concepts/medical_concepts.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/concept_index"))
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = build_and_save_index(
        concepts_path=args.concepts_path,
        index_dir=args.index_dir,
        model_name=args.model_name,
        batch_size=args.batch_size,
    )
    idx, meta, _ = load_faiss_index_and_metadata(args.index_dir)
    print(
        f"Built FAISS index successfully: ntotal={idx.ntotal}, metadata_rows={len(meta)}, "
        f"dim={cfg['dimension']}, model={cfg['model_name']}"
    )


if __name__ == "__main__":
    main()
