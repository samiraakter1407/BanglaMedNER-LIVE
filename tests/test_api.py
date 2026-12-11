from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in {"ok", "degraded"}
        assert data["baseline_ready"] is True
        assert "ner_model_loaded" in data
        assert "faiss_index_loaded" in data


def test_extract_banglabert_with_concept_mapping():
    with TestClient(app) as client:
        resp = client.post(
            "/extract",
            json={
                "text": "রোগীর জ্বর ও মাথাব্যথা আছে, প্যারাসিটামল দেওয়া হয়েছে।",
                "model": "banglabert",
                "map_concepts": True,
                "top_k": 3,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_used"] == "banglabert"
        assert data["concept_mapping_enabled"] is True
        assert data["entity_count"] >= 1
        assert data["latency_ms"] >= 0
        for ent in data["entities"]:
            assert ent["label"] in {"DISEASE", "SYMPTOM", "MEDICATION", "PROCEDURE", "ANATOMY"}
            assert ent["end_char"] > ent["start_char"]
            assert len(ent["concept_candidates"]) <= 3


def test_extract_baseline_without_concept_mapping():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={
                "text": "patient has jor and matha betha",
                "model": "baseline",
                "map_concepts": False,
                "top_k": 2,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_used"] == "baseline"
        assert data["concept_mapping_enabled"] is False
        for ent in data["entities"]:
            assert ent["mapped_concept"] is None
            assert ent["concept_candidates"] == []


def test_reject_empty_and_oversized_text():
    with TestClient(app) as client:
        empty_resp = client.post("/extract", json={"text": "   \n  "})
        assert empty_resp.status_code == 422

        oversized_resp = client.post("/extract", json={"text": "ক" * 2001})
        assert oversized_resp.status_code == 422
