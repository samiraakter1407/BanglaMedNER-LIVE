# Dataset Access, Format, and Label Coverage Audit

**Project:** BanglaMedNER-LIVE  
**Date:** December 11, 2026  

---

## 1. Datasets Inspected & Access Notes

| Dataset | Source & Version | Local Raw Path | Records / Size | Access & Citation Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Bangla-MedER** | Mendeley Data (`doi:10.17632/jt4gywvwtj.2`, V2, Oct 2025) | `H:\Ostad\Capstone Project\Data\Bangla-MedER Bangla Medical Entity Recognition Dat\` | 2,980 texts × 7 columns (`MedER_Dataset_Bengali.csv`, `MedER_Dataset_Bengali_Entity_V2.csv`, plus English translations) | Openly downloadable; requires standard dataset citation (Sheikh et al., 2025). |
| **BanglaBioMed** | GitHub (`sazzadcsedu/BanglaBioMed`, BioNLP 2022) | `H:\Ostad\Capstone Project\Data\annotated_entity_11000_V0.txt` | 11,120 non-empty token lines (208 KB) | Public partial/subset release (`11000_V0`); full corpus requires emailing `ssazz001@odu.edu` and citing Sazzed (2022). |

---

## 2. Annotation Formats & Structural Findings

* **BanglaBioMed (`annotated_entity_11000_V0.txt`):**
  * Token-per-line format with whitespace separation (`token` + `tag`), using suffix BIO notation (`_B`, `_I`) rather than prefix (`B-`, `I-`).
  * Tag distribution across 11,120 non-empty lines: `O` (8,982), `DS_B` (767), `DS_I` (464), `AN_B` (361), `CD_B` (271), `P_B` (107), `CD_I` (75), `P_I` (52), `AN_I` (38), and `<NO_TAG>` (3 malformed lines to clean during preprocessing).
* **Bangla-MedER (`MedER_Dataset_Bengali.csv` & `MedER_Dataset_Bengali_Entity_V2.csv`):**
  * Document/paragraph-level CSVs containing `Medical Text` (2,980/2,980 non-null) alongside comma-separated entity strings in `Medicine\ Chemical Name` (2,659 / 2,657 in V2), `Organ` (1,560 / 1,562), `Disease` (1,502 / 1,503), `Hormone` (1,293 / 1,137), `Pharmacological Class` (1,370), and `Common Medical Terms` (1,666).
  * Requires tokenization and span/string alignment to convert entity strings into token-level `B-`, `I-`, `O` sequences, plus whitespace/duplicate cleanup.

---

## 3. Mapping to Five Target Entity Categories

| Target Category | Bangla-MedER Source Columns | BanglaBioMed Source Tags | Alignment & Disambiguation Notes |
| :--- | :--- | :--- | :--- |
| **Disease/Condition** | `Disease` (disease subset) | `DS_B`, `DS_I` (disease subset) | Separate true conditions/diseases (e.g., অ্যালার্জি, ব্যাকটেরিয়া সংক্রমণ) from symptom terms currently grouped in `Disease` and `DS`. |
| **Symptom** | `Disease` (symptom terms), `Medical Text` | `DS_B`, `DS_I` (symptom subset) | Both corpora merge symptoms (e.g., চুলকানি, হাঁচি, জ্বালা, ব্যথা, জ্বর) with diseases; requires symptom lexicon/rule split and span verification. |
| **Medication** | `Medicine\ Chemical Name`, `Pharmacological Class`, `Hormone` | `CD_B`, `CD_I` | Strongest combined coverage across generic/brand drugs, chemical names, drug classes, and hormones. |
| **Diagnostic Procedure** | None (unlabeled in raw columns) | `P_B` (107), `P_I` (52) | **Primary coverage gap.** `P` in BanglaBioMed is small and broad; requires curated Bangla/Banglish diagnostic test dictionary and synthetic/manual BIO examples. |
| **Anatomy** | `Organ` | `AN_B` (361), `AN_I` (38) | Clean 1-to-1 alignment for organs and anatomical structures (e.g., চোখ, নাক, ত্বক, শ্বাসযন্ত্র). |

---

## 4. Identified Coverage Gaps & Preprocessing Action Items

1. **Disease vs. Symptom Separation:** Build a curated Bangla/Banglish symptom list and boundary guidelines to split combined `Disease` / `DS` annotations cleanly into `B-DISEASE`/`I-DISEASE` vs. `B-SYMPTOM`/`I-SYMPTOM`.
2. **Diagnostic Procedure Augmentation:** Add curated dictionary entries and annotated BIO sentences covering common lab and imaging procedures (e.g., রক্ত পরীক্ষা, এক্স-রে, আল্ট্রাসনোগ্রাফি, ইসিজি, বায়োপসি, এমআরআই, সিটি স্ক্যান, CBC, ECG, MRI).
3. **BIO Standardization & Span Alignment:** Convert BanglaBioMed `_B`/`_I` tags to standard `B-`/`I-` prefixes, fix the 3 `<NO_TAG>` lines, reconcile `MedER` V1 vs. V2 differences, and align multi-token entity spans in Bangla-MedER into `I-` continuations.
