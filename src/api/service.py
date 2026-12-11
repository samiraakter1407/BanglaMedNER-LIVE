from __future__ import annotations

import re
import time
import unicodedata
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.api.config import AppSettings, get_settings
from src.api.schemas import (
    ConceptCandidate,
    ExtractRequest,
    ExtractResponse,
    ExtractedEntity,
    HealthResponse,
)
from src.baseline.dictionary_ner import DictionaryNERBaseline
from src.mapping.concept_mapper import ConceptMapper
from src.nlp.dataset import align_labels_with_subwords, load_label_schema


class ModelArtifactUnavailableError(RuntimeError):
    """Raised when required NER or concept-mapping artifacts are not loaded."""


def normalize_clinical_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def tokenize_with_char_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def bio_spans_with_confidence(
    token_spans: List[Tuple[str, int, int]],
    tags: List[str],
    confidences: List[float],
) -> List[Dict]:
    entities: List[Dict] = []
    active_cat: Optional[str] = None
    start_tok: Optional[int] = None

    def _flush(end_tok: int) -> None:
        if active_cat is None or start_tok is None or end_tok <= start_tok:
            return
        start_char = token_spans[start_tok][1]
        end_char = token_spans[end_tok - 1][2]
        span_text = " ".join(t[0] for t in token_spans[start_tok:end_tok])
        span_confs = confidences[start_tok:end_tok]
        avg_conf = round(sum(span_confs) / len(span_confs), 4) if span_confs else 0.0
        entities.append(
            {
                "text": span_text,
                "label": active_cat,
                "start_char": start_char,
                "end_char": end_char,
                "confidence": min(max(avg_conf, 0.0), 1.0),
            }
        )

    for idx, raw_tag in enumerate(tags):
        tag = raw_tag.strip()
        if tag.startswith("B-"):
            _flush(idx)
            active_cat = tag[2:]
            start_tok = idx
        elif tag.startswith("I-"):
            cat = tag[2:]
            if active_cat is None:
                active_cat = cat
                start_tok = idx
            elif cat != active_cat:
                _flush(idx)
                active_cat = cat
                start_tok = idx
        else:
            _flush(idx)
            active_cat = None
            start_tok = None

    _flush(len(tags))
    return entities


class BanglaMedNERService:
    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self.settings = settings or get_settings()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.baseline = DictionaryNERBaseline()
        self.tokenizer = None
        self.ner_model = None
        self.id2label: Dict[int, str] = {}
        self.concept_mapper: Optional[ConceptMapper] = None

        self.load_errors: Dict[str, str] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        # 1. Load fine-tuned BanglaBERT checkpoint if present
        try:
            model_dir = self.settings.ner_model_dir
            schema_file = model_dir / "label_schema.json"
            if not schema_file.exists():
                schema_file = self.settings.schema_path
            if not model_dir.exists() or not schema_file.exists():
                raise FileNotFoundError(f"NER model or schema missing at {model_dir}")

            _, _, self.id2label = load_label_schema(schema_file)
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.ner_model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
            self.ner_model.eval()
        except Exception as exc:
            self.tokenizer = None
            self.ner_model = None
            self.load_errors["ner_model"] = str(exc)

        # 2. Load FAISS ConceptMapper if present
        try:
            index_dir = self.settings.concept_index_dir
            if not index_dir.exists():
                raise FileNotFoundError(f"Concept index directory missing at {index_dir}")
            self.concept_mapper = ConceptMapper(index_dir=index_dir)
        except Exception as exc:
            self.concept_mapper = None
            self.load_errors["concept_mapper"] = str(exc)

    def health(self) -> HealthResponse:
        ner_ok = self.ner_model is not None and self.tokenizer is not None
        faiss_ok = self.concept_mapper is not None
        concept_count = int(self.concept_mapper.index.ntotal) if faiss_ok else 0
        status = "ok" if (ner_ok and faiss_ok) else "degraded"
        return HealthResponse(
            status=status,
            ner_model_loaded=ner_ok,
            baseline_ready=True,
            faiss_index_loaded=faiss_ok,
            concept_count=concept_count,
            ner_model_dir=str(self.settings.ner_model_dir),
        )

    def _predict_banglabert(self, tokens: List[str]) -> Tuple[List[str], List[float]]:
        if self.ner_model is None or self.tokenizer is None:
            detail = self.load_errors.get("ner_model", "BanglaBERT model checkpoint not loaded.")
            raise ModelArtifactUnavailableError(f"BanglaBERT artifact unavailable: {detail}")

        if not tokens:
            return [], []

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.settings.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)
        aligned = align_labels_with_subwords(word_ids, [0] * len(tokens), label_all_tokens=False)

        with torch.no_grad():
            outputs = self.ner_model(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
            )
            probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu()
            pred_scores, pred_ids = torch.max(probs, dim=-1)

        tags: List[str] = ["O"] * len(tokens)
        confs: List[float] = [1.0] * len(tokens)
        seen_words = set()

        for sub_idx, (w_idx, mask_val) in enumerate(zip(word_ids, aligned)):
            if w_idx is not None and mask_val != -100 and w_idx not in seen_words and w_idx < len(tokens):
                seen_words.add(w_idx)
                tags[w_idx] = self.id2label[int(pred_ids[sub_idx].item())]
                confs[w_idx] = round(float(pred_scores[sub_idx].item()), 4)

        return tags, confs

    def _predict_baseline(self, tokens: List[str]) -> Tuple[List[str], List[float]]:
        tags, _ = self.baseline.predict_tokens(tokens)
        confs = [1.0 if t != "O" else 1.0 for t in tags]
        return tags, confs

    def analyze(self, request: ExtractRequest) -> ExtractResponse:
        t0 = time.perf_counter()
        normalized_text = normalize_clinical_text(request.text)
        token_spans = tokenize_with_char_spans(normalized_text)
        tokens = [t[0] for t in token_spans]

        if request.model == "banglabert":
            tags, confs = self._predict_banglabert(tokens)
        else:
            tags, confs = self._predict_baseline(tokens)

        raw_entities = bio_spans_with_confidence(token_spans, tags, confs)

        if request.map_concepts and self.concept_mapper is None:
            detail = self.load_errors.get("concept_mapper", "FAISS concept index not loaded.")
            raise ModelArtifactUnavailableError(f"Concept mapping index unavailable: {detail}")

        enriched_entities: List[ExtractedEntity] = []
        for ent in raw_entities:
            candidates: List[ConceptCandidate] = []
            if request.map_concepts and self.concept_mapper is not None:
                raw_hits = self.concept_mapper.map_entity(
                    entity_text=ent["text"],
                    category=ent["label"],
                    top_k=request.top_k,
                    filter_by_category=False,
                )
                candidates = [
                    ConceptCandidate(
                        rank=h["rank"],
                        concept_id=h["concept_id"],
                        preferred_term=h["preferred_term"],
                        category=h["category"],
                        cosine_similarity=h["cosine_similarity"],
                    )
                    for h in raw_hits
                ]

            enriched_entities.append(
                ExtractedEntity(
                    text=ent["text"],
                    label=ent["label"],
                    start_char=ent["start_char"],
                    end_char=ent["end_char"],
                    confidence=ent["confidence"],
                    mapped_concept=candidates[0] if candidates else None,
                    concept_candidates=candidates,
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExtractResponse(
            normalized_text=normalized_text,
            model_used=request.model,
            concept_mapping_enabled=request.map_concepts,
            entity_count=len(enriched_entities),
            entities=enriched_entities,
            latency_ms=latency_ms,
        )
