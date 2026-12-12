---
title: BanglaMedNER-LIVE
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---
# BanglaMedNER-LIVE

**Cross-Lingual Bangla Medical Entity Recognition and Concept Alignment System**

BanglaMedNER-LIVE is an end-to-end clinical NLP web application that extracts medical entities (`SYMPTOM`, `DISEASE`, `MEDICATION`, `DOSAGE`, `TEST`, `BODY_PART`) from Bangla clinical text, compares fine-tuned **BanglaBERT** predictions against a dictionary/rule-based baseline, and aligns extracted entities to standardized medical concepts using **Sentence-Transformers** and **FAISS**.

* **Live Demo (Hugging Face Spaces):** https://huggingface.co/spaces/samiraakter1407/BanglaMedNER-live
* **Fine-Tuned Model Weights:** https://huggingface.co/samiraakter1407/banglabert-medner
* **Source Repository:** https://github.com/samiraakter1407/BanglaMedNER-LIVE
- **Demo Video:** https://youtu.be/iT9xdWcojok

---

## Problem Statement & Objectives

Clinical notes and patient symptom descriptions in Bangla lack accessible automated tools for structured entity extraction and medical concept normalization. **BanglaMedNER-LIVE** addresses this by:
1. Extracting 6 standardized clinical entity types (`SYMPTOM`, `DISEASE`, `MEDICATION`, `DOSAGE`, `TEST`, `BODY_PART`) from unstructured Bangla text.
2. Comparing a fine-tuned **BanglaBERT** token-classification model directly against a dictionary/rule-based baseline.
3. Mapping extracted entities to standardized clinical concepts via dense semantic retrieval (**Sentence-Transformers** + **FAISS**).
4. Serving both a REST API (**FastAPI**) and an interactive dashboard (**Streamlit**) in a containerized deployment.

---

## System Architecture

```text
Bangla Clinical Text
        │
        ▼
┌───────────────────┐      ┌────────────────────────────────────┐
│   Streamlit UI    │─────▶│           FastAPI Backend          │
│  (src/ui/app.py)  │      │         (src/api/main.py)          │
└───────────────────┘      └───────┬──────────────────┬─────────┘
                                   │                  │
                    ┌──────────────▼──┐            ┌──▼──────────────────┐
                    │ Fine-Tuned NER  │            │  Rule/Dictionary    │
                    │  (BanglaBERT)   │            │      Baseline       │
                    └──────────────┬──┘            └─────────────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │   Concept Alignment Engine  │
                    │ (Sentence-Transformers +    │
                    │         FAISS Index)        │
                    └─────────────────────────────┘
