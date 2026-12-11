from __future__ import annotations

import os
from html import escape
from typing import Dict, List, Optional

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_CHARS = 2000

CATEGORY_STYLES: Dict[str, Dict[str, str]] = {
    "DISEASE": {"bg": "#fde8e8", "border": "#c81e1e", "badge": "#9b1c1c", "label": "Disease / Condition"},
    "SYMPTOM": {"bg": "#fef3c7", "border": "#d97706", "badge": "#92400e", "label": "Symptom"},
    "MEDICATION": {"bg": "#dcfce7", "border": "#16a34a", "badge": "#166534", "label": "Medication"},
    "PROCEDURE": {"bg": "#dbeafe", "border": "#2563eb", "badge": "#1e40af", "label": "Diagnostic Procedure"},
    "ANATOMY": {"bg": "#f3e8ff", "border": "#9333ea", "badge": "#6b21a8", "label": "Anatomy"},
}

SAMPLE_NOTES: Dict[str, str] = {
    "Bangla Clinical Note": "রোগীর ৩ দিন ধরে তীব্র জ্বর, মাথাব্যথা ও কাশি আছে। রক্ত পরীক্ষা করানো হয়েছে এবং প্যারাসিটামল দেওয়া হয়েছে।",
    "Banglish / Code-Mixed Note": "patient er 2 din dhore jor, matha betha ar bomi bomi bhav ache, napa ar omeprazole khacche.",
    "Respiratory & Cardiac Note": "রোগীর শ্বাসকষ্ট ও বুকে ব্যথা হওয়ায় ইসিজি ও বুকের এক্স-রে করা হয়েছে; ফুসফুস ও হৃৎপিণ্ড পরীক্ষাধীন।",
}

BENCHMARK_METRICS = [
    {
        "Model / Component": "DictionaryNERBaseline (Rule/Lexicon)",
        "Task": "Strict Span NER (5 Categories)",
        "Precision": "0.2410",
        "Recall": "0.2058",
        "Micro F1": "0.2220",
        "Macro F1": "0.1984",
    },
    {
        "Model / Component": "Fine-Tuned BanglaBERT (csebuetnlp/banglabert)",
        "Task": "Strict Span NER (5 Categories)",
        "Precision": "0.6742",
        "Recall": "0.6574",
        "Micro F1": "0.6657",
        "Macro F1": "0.6412",
    },
    {
        "Model / Component": "Multilingual MiniLM + FAISS IndexFlatIP",
        "Task": "Cross-Lingual Concept Mapping (48 Concepts)",
        "Precision": "Top-1: 0.2766",
        "Recall": "Top-5: 0.6170",
        "Micro F1": "—",
        "Macro F1": "—",
    },
]


@st.cache_resource
def get_http_client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=60.0)


def fetch_health(base_url: str) -> Optional[Dict]:
    client = get_http_client(base_url)
    try:
        resp = client.get("/health", timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def call_extract_api(
    base_url: str,
    text: str,
    model_choice: str,
    map_concepts: bool,
    top_k: int,
) -> Dict:
    client = get_http_client(base_url)
    payload = {
        "text": text,
        "model": model_choice,
        "map_concepts": map_concepts,
        "top_k": top_k,
    }
    resp = client.post("/extract", json=payload)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def render_highlighted_text(normalized_text: str, entities: List[Dict]) -> str:
    if not normalized_text:
        return ""
    if not entities:
        return f"<div style='padding:12px;border:1px solid #e5e7eb;border-radius:8px;line-height:1.9;'>{escape(normalized_text)}</div>"

    sorted_ents = sorted(entities, key=lambda e: (e["start_char"], e["end_char"]))
    parts: List[str] = []
    cursor = 0

    for ent in sorted_ents:
        start = max(cursor, int(ent["start_char"]))
        end = max(start, min(len(normalized_text), int(ent["end_char"])))
        if start > cursor:
            parts.append(escape(normalized_text[cursor:start]))

        cat = ent["label"]
        style = CATEGORY_STYLES.get(
            cat, {"bg": "#f3f4f6", "border": "#6b7280", "badge": "#374151", "label": cat}
        )
        span_html = (
            f"<mark style='background:{style['bg']};border-bottom:2px solid {style['border']};"
            f"padding:2px 5px;border-radius:4px;margin:0 1px;'>"
            f"{escape(normalized_text[start:end])}"
            f"<span style='background:{style['badge']};color:#fff;font-size:0.72rem;"
            f"padding:1px 5px;border-radius:4px;margin-left:4px;vertical-align:middle;'>{escape(cat)}</span>"
            f"</mark>"
        )
        parts.append(span_html)
        cursor = end

    if cursor < len(normalized_text):
        parts.append(escape(normalized_text[cursor:]))

    return (
        "<div style='padding:14px;border:1px solid #e5e7eb;border-radius:8px;"
        "background:#fafafa;line-height:2.1;font-size:1.05rem;'>"
        + "".join(parts)
        + "</div>"
    )


def build_entity_rows(entities: List[Dict]) -> List[Dict]:
    rows = []
    for idx, ent in enumerate(entities, start=1):
        top_c = ent.get("mapped_concept") or {}
        rows.append(
            {
                "#": idx,
                "Entity": ent["text"],
                "Category": ent["label"],
                "Offsets": f"[{ent['start_char']}, {ent['end_char']})",
                "Confidence": f"{ent['confidence']:.4f}",
                "Top English Concept": top_c.get("preferred_term", "—"),
                "Concept ID": top_c.get("concept_id", "—"),
                "Similarity": (
                    f"{top_c['cosine_similarity']:.4f}"
                    if top_c.get("cosine_similarity") is not None
                    else "—"
                ),
            }
        )
    return rows


def main() -> None:
    st.set_page_config(
        page_title="BanglaMedNER-LIVE",
        page_icon="🩺",
        layout="wide",
    )

    st.title("BanglaMedNER-LIVE: Clinical NER & Cross-Lingual Concept Mapping")
    st.info(
        "**Research & Processing Scope Notice:** BanglaMedNER-LIVE is designed for clinical text processing, "
        "named entity extraction, and cross-lingual NLP research only. It does **not** provide medical diagnosis, "
        "clinical advice, or treatment recommendations."
    )

    if "clinical_text" not in st.session_state:
        st.session_state["clinical_text"] = SAMPLE_NOTES["Bangla Clinical Note"]

    with st.sidebar:
        st.header("Configuration")
        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL).strip().rstrip("/") or DEFAULT_API_URL

        health = fetch_health(api_url)
        if health:
            st.success(f"Backend status: {health.get('status', 'unknown').upper()}")
            st.caption(
                f"BanglaBERT loaded: `{health.get('ner_model_loaded')}` | "
                f"FAISS concepts: `{health.get('concept_count', 0)}`"
            )
        else:
            st.warning("Backend unreachable. Start FastAPI with `uvicorn src.api.main:app --reload`.")

        model_choice = st.selectbox(
            "Single-Model NER Choice",
            options=["banglabert", "baseline"],
            index=0,
            help="Used in the Single Model Analysis tab.",
        )
        map_concepts = st.toggle(
            "Enable Cross-Lingual Concept Mapping (FAISS)",
            value=True,
        )
        top_k = st.slider(
            "Top-K English Concept Candidates",
            min_value=1,
            max_value=5,
            value=3,
            disabled=not map_concepts,
        )

        st.markdown("### Category Legend")
        for cat, info in CATEGORY_STYLES.items():
            st.markdown(
                f"<span style='display:inline-block;width:12px;height:12px;border-radius:2px;"
                f"background:{info['border']};margin-right:6px;'></span>"
                f"**{cat}** — {info['label']}",
                unsafe_allow_html=True,
            )

    st.subheader("1. Clinical Text Input")
    sample_cols = st.columns(len(SAMPLE_NOTES))
    for col, (label, sample_txt) in zip(sample_cols, SAMPLE_NOTES.items()):
        if col.button(label, use_container_width=True):
            st.session_state["clinical_text"] = sample_txt
            st.rerun()

    text_input = st.text_area(
        "Enter Bangla, Banglish, or code-mixed clinical text (max 2,000 characters)",
        key="clinical_text",
        height=140,
        max_chars=MAX_CHARS,
    )
    st.caption(f"Character count: {len(text_input)} / {MAX_CHARS}")

    tab_single, tab_compare = st.tabs(["Single Model Analysis", "Side-by-Side Comparison (BanglaBERT vs. Baseline)"])

    with tab_single:
        run_single = st.button("Extract Entities & Map Concepts", type="primary", use_container_width=True)
        if run_single:
            if not text_input.strip():
                st.error("Please enter non-empty clinical text (up to 2,000 characters).")
            elif len(text_input) > MAX_CHARS:
                st.error(f"Text exceeds the {MAX_CHARS}-character limit.")
            else:
                with st.spinner("Running entity extraction and concept retrieval..."):
                    try:
                        st.session_state["last_single_result"] = call_extract_api(
                            base_url=api_url,
                            text=text_input,
                            model_choice=model_choice,
                            map_concepts=map_concepts,
                            top_k=top_k,
                        )
                    except Exception as exc:
                        st.error(str(exc))

        result = st.session_state.get("last_single_result")
        if result:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Entities Found", result.get("entity_count", 0))
            m2.metric("Model Used", result.get("model_used", ""))
            m3.metric("Concept Mapping", "Enabled" if result.get("concept_mapping_enabled") else "Off")
            m4.metric("Latency (ms)", f"{result.get('latency_ms', 0.0):.2f}")

            st.markdown("#### Highlighted Clinical Spans")
            st.markdown(
                render_highlighted_text(result.get("normalized_text", ""), result.get("entities", [])),
                unsafe_allow_html=True,
            )

            entities = result.get("entities", [])
            if not entities:
                st.info("No clinical entities were detected in this input.")
            else:
                st.markdown("#### Extracted Entities & Linked English Concepts")
                st.dataframe(build_entity_rows(entities), use_container_width=True, hide_index=True)

                if result.get("concept_mapping_enabled"):
                    with st.expander("Inspect Top-K Concept Candidates per Entity"):
                        for ent in entities:
                            st.markdown(f"**{ent['text']}** (`{ent['label']}`, conf={ent['confidence']:.4f})")
                            cands = ent.get("concept_candidates", [])
                            if not cands:
                                st.caption("No concept candidates returned.")
                            else:
                                for c in cands:
                                    st.write(
                                        f"- Rank {c['rank']}: **{c['preferred_term']}** (`{c['concept_id']}`, "
                                        f"category={c['category']}, cosine_sim={c['cosine_similarity']:.4f})"
                                    )

    with tab_compare:
        run_compare = st.button(
            "Compare BanglaBERT vs. Dictionary Baseline",
            type="primary",
            use_container_width=True,
        )
        if run_compare:
            if not text_input.strip():
                st.error("Please enter non-empty clinical text (up to 2,000 characters).")
            elif len(text_input) > MAX_CHARS:
                st.error(f"Text exceeds the {MAX_CHARS}-character limit.")
            else:
                with st.spinner("Running both BanglaBERT and Dictionary Baseline on the same input..."):
                    try:
                        bert_res = call_extract_api(
                            base_url=api_url,
                            text=text_input,
                            model_choice="banglabert",
                            map_concepts=map_concepts,
                            top_k=top_k,
                        )
                        base_res = call_extract_api(
                            base_url=api_url,
                            text=text_input,
                            model_choice="baseline",
                            map_concepts=map_concepts,
                            top_k=top_k,
                        )
                        st.session_state["last_compare_result"] = {
                            "banglabert": bert_res,
                            "baseline": base_res,
                        }
                    except Exception as exc:
                        st.error(str(exc))

        comp = st.session_state.get("last_compare_result")
        if comp:
            bert_res = comp["banglabert"]
            base_res = comp["baseline"]

            col_bert, col_base = st.columns(2)
            with col_bert:
                st.markdown("### Fine-Tuned BanglaBERT")
                b1, b2 = st.columns(2)
                b1.metric("Entities Detected", bert_res.get("entity_count", 0))
                b2.metric("Latency (ms)", f"{bert_res.get('latency_ms', 0.0):.2f}")
                st.markdown(
                    render_highlighted_text(bert_res.get("normalized_text", ""), bert_res.get("entities", [])),
                    unsafe_allow_html=True,
                )
                if bert_res.get("entities"):
                    st.dataframe(build_entity_rows(bert_res["entities"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No entities detected by BanglaBERT.")

            with col_base:
                st.markdown("### Dictionary Baseline")
                d1, d2 = st.columns(2)
                d1.metric("Entities Detected", base_res.get("entity_count", 0))
                d2.metric("Latency (ms)", f"{base_res.get('latency_ms', 0.0):.2f}")
                st.markdown(
                    render_highlighted_text(base_res.get("normalized_text", ""), base_res.get("entities", [])),
                    unsafe_allow_html=True,
                )
                if base_res.get("entities"):
                    st.dataframe(build_entity_rows(base_res["entities"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No entities detected by Dictionary Baseline.")

        st.markdown("---")
        st.markdown("### Held-Out Test Set Benchmark Summary")
        st.dataframe(BENCHMARK_METRICS, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
