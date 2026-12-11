# Standardized English Medical Concept Corpus

## Overview
This corpus (`data/concepts/medical_concepts.json`) provides a curated set of standardized English clinical concepts mapped across the five **BanglaMedNER-LIVE** entity categories:
- `DISEASE` (Disease/Condition)
- `SYMPTOM` (Symptom)
- `MEDICATION` (Medication)
- `PROCEDURE` (Diagnostic Procedure)
- `ANATOMY` (Anatomy)

Each entry includes a unique `concept_id`, a `preferred_term`, a `category`, `synonyms` (including common abbreviations and clinical aliases), and `source` provenance.

## Terminology Source & Licensing / Access Notes
- **Provenance & Curation:** Entries are curated from public clinical terminology conventions (aligned conceptually with SNOMED CT, ICD-10, LOINC, WHO Essential Medicines, and Foundational Model of Anatomy naming conventions) for academic research and prototyping in **BanglaMedNER-LIVE**.
- **Licensing & Access Considerations:** Direct redistribution of proprietary full-release SNOMED CT or UMLS metathesaurus tables requires appropriate affiliate/UMLS licensing. This project uses a compact, self-authored research concept list structured for semantic concept-linking demonstrations; if deployed with official SNOMED CT, UMLS, or RxNorm/LOINC datasets in production, verify institutional/affiliate license terms prior to distribution.
- **Extensibility:** Additional concepts and synonyms can be appended to `data/concepts/medical_concepts.json` without changing the FAISS index builder interface.
