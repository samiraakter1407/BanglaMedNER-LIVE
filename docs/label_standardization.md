# Label Standardization, Mismatches & Coverage Notes

## 1. Target Entity Categories & BIO Tags
- **Disease/Condition** -> `B-DISEASE`, `I-DISEASE`
- **Symptom** -> `B-SYMPTOM`, `I-SYMPTOM`
- **Medication** -> `B-MEDICATION`, `I-MEDICATION`
- **Diagnostic Procedure** -> `B-PROCEDURE`, `I-PROCEDURE`
- **Anatomy** -> `B-ANATOMY`, `I-ANATOMY`
- **Non-entity** -> `O`

## 2. Source-to-Target Mapping Rules
- **BanglaBioMed (`annotated_entity_11000_V0.txt`):**
  - `AN_B` / `AN_I` -> `B-ANATOMY` / `I-ANATOMY`
  - `CD_B` / `CD_I` -> `B-MEDICATION` / `I-MEDICATION`
  - `P_B` / `P_I` -> `B-PROCEDURE` / `I-PROCEDURE` (verify procedure vs. general treatment spans)
  - `DS_B` / `DS_I` -> Split into `B-DISEASE`/`I-DISEASE` vs. `B-SYMPTOM`/`I-SYMPTOM` using symptom/disease rules and review
  - `O` -> `O`
  - `<NO_TAG>` (3 lines) -> Inspect and repair or drop malformed lines
- **Bangla-MedER (`MedER_Dataset_Bengali.csv` / `MedER_Dataset_Bengali_Entity_V2.csv`):**
  - `Organ` -> `B-ANATOMY` / `I-ANATOMY`
  - `Medicine\ Chemical Name`, `Pharmacological Class`, `Hormone` -> `B-MEDICATION` / `I-MEDICATION` (review non-therapeutic/general items as needed)
  - `Disease` -> Split into `B-DISEASE`/`I-DISEASE` vs. `B-SYMPTOM`/`I-SYMPTOM`
  - `Common Medical Terms` -> Filter selectively (do not blindly dump generic non-entity words into a single class)

## 3. Mismatches, Missing Coverage & Banglish / Colloquial Notes
- **Symptom vs. Disease overlap:** Both `DS` in BanglaBioMed and `Disease` in Bangla-MedER contain symptoms alongside conditions; requires explicit rules/lexicon and extra examples.
- **Diagnostic Procedure under-coverage:** Limited raw examples; requires curated diagnostic test terms and supplemental BIO-tagged sentences.
- **Banglish, transliteration & colloquial text:** Includes Latin/English medical words inside Bangla text, phonetic/colloquial expressions, punctuation/spacing noise, and duplicate items in comma-separated lists.
