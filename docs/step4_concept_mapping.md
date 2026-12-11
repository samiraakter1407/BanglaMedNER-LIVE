# Step 4: Cross-Lingual Concept Mapping Evaluation

- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **FAISS index:** `IndexFlatIP` (`dim=384`, `ntotal=48`)
- **Evaluation queries:** `data\concepts\mapping_eval_queries.json` (47 Bangla, Banglish, and clinical synonym pairs)

## Retrieval Metrics

| Metric | Hits | Total | Accuracy |
| :--- | ---: | ---: | ---: |
| Top-1 Accuracy | 13 | 47 | 0.2766 (27.7%) |
| Top-5 Accuracy | 29 | 47 | 0.6170 (61.7%) |

## Tricky Matches & Error Analysis

- **Banglish / Romanized spellings (`jor`, `matha betha`):** Pure phonetic romanizations without standard English or Bangla orthography can drift toward phonetically similar non-medical tokens unless mapped via transliteration variants or synonyms.
- **Polysemous clinical terms (`রক্ত` -> `Blood` vs. `Blood test`, `গলা` -> `Throat` vs. `Sore throat`):** Short single-word anatomical spans overlap heavily in embedding space with related symptoms or diagnostic procedures; category-aware filtering (`filter_by_category=True`) resolves cross-category ambiguity.
- **Clinically distinct but semantically close pairs (`বমি` / `Vomiting` vs. `বমি বমি ভাব` / `Nausea`, `রক্ত পরীক্ষা` / `Blood test` vs. `Complete blood count`):** Embeddings cluster closely related clinical concepts together, making Top-5 candidate presentation valuable for clinician/user disambiguation.

## Logged Tricky & Miss Cases

| Query | Category | Expected | Top-1 Predicted | In Top-5 | Note |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `জ্বর` | SYMPTOM | MEDCON_001 (Fever) | MEDCON_012 (Sore throat, sim=0.574) | No | Standard Bangla symptom |
| `jor` | SYMPTOM | MEDCON_001 (Fever) | MEDCON_007 (Vomiting, sim=0.3337) | Yes | Banglish transliteration |
| `মাথাব্যথা` | SYMPTOM | MEDCON_002 (Headache) | MEDCON_010 (Dizziness, sim=0.6257) | Yes | Standard Bangla symptom |
| `matha betha` | SYMPTOM | MEDCON_002 (Headache) | MEDCON_035 (Chest X-ray, sim=0.28) | No | Banglish spelling variant |
| `কাশি` | SYMPTOM | MEDCON_003 (Cough) | MEDCON_007 (Vomiting, sim=0.3879) | No | Standard Bangla symptom |
| `শ্বাসকষ্ট` | SYMPTOM | MEDCON_004 (Shortness of breath) | MEDCON_006 (Nausea, sim=0.6403) | Yes | Standard Bangla symptom |
| `বুকে ব্যথা` | SYMPTOM | MEDCON_005 (Chest pain) | MEDCON_006 (Nausea, sim=0.6484) | No | Standard Bangla symptom |
| `বমি বমি ভাব` | SYMPTOM | MEDCON_006 (Nausea) | MEDCON_010 (Dizziness, sim=0.6106) | Yes | Multi-word Bangla symptom |
| `ডায়রিয়া` | SYMPTOM | MEDCON_008 (Diarrhea) | MEDCON_006 (Nausea, sim=0.5262) | No | Transliterated Bangla |
| `দুর্বলতা` | SYMPTOM | MEDCON_009 (Fatigue) | MEDCON_010 (Dizziness, sim=0.6081) | No | Standard Bangla symptom |
| `মাথা ঘোরা` | SYMPTOM | MEDCON_010 (Dizziness) | MEDCON_005 (Chest pain, sim=0.6281) | Yes | Standard Bangla symptom |
| `পেটে ব্যথা` | SYMPTOM | MEDCON_011 (Abdominal pain) | MEDCON_006 (Nausea, sim=0.6692) | No | Standard Bangla symptom |
| `উচ্চ রক্তচাপ` | DISEASE | MEDCON_013 (Hypertension) | MEDCON_015 (Dengue fever, sim=0.562) | No | Standard Bangla disease |
| `high pressure` | DISEASE | MEDCON_013 (Hypertension) | MEDCON_013 (Hypertension, sim=0.7072) | Yes | Colloquial English/Banglish |
| `ডেঙ্গু` | DISEASE | MEDCON_015 (Dengue fever) | MEDCON_021 (Malaria, sim=0.6804) | Yes | Transliterated Bangla |
| `নিউমোনিয়া` | DISEASE | MEDCON_016 (Pneumonia) | MEDCON_015 (Dengue fever, sim=0.5569) | Yes | Transliterated Bangla |
| `হাঁপানি` | DISEASE | MEDCON_017 (Asthma) | MEDCON_020 (Gastritis, sim=0.5677) | No | Standard Bangla disease |
| `যক্ষ্মা` | DISEASE | MEDCON_019 (Tuberculosis) | MEDCON_015 (Dengue fever, sim=0.5371) | No | Standard Bangla disease |
| `গ্যাস্ট্রাইটিস` | DISEASE | MEDCON_020 (Gastritis) | MEDCON_014 (Diabetes mellitus, sim=0.5992) | Yes | Transliterated Bangla |
| `প্যারাসিটামল` | MEDICATION | MEDCON_023 (Paracetamol) | MEDCON_026 (Metformin, sim=0.5094) | Yes | Transliterated medication |
| `অ্যামোক্সিসিলিন` | MEDICATION | MEDCON_024 (Amoxicillin) | MEDCON_023 (Paracetamol, sim=0.6004) | No | Transliterated medication |
| `অ্যাজিথ্রোমাইসিন` | MEDICATION | MEDCON_025 (Azithromycin) | MEDCON_023 (Paracetamol, sim=0.6014) | Yes | Transliterated medication |
| `ওমিপ্রাজল` | MEDICATION | MEDCON_027 (Omeprazole) | MEDCON_023 (Paracetamol, sim=0.5649) | Yes | Transliterated medication |
| `ইনসুলিন` | MEDICATION | MEDCON_029 (Insulin) | MEDCON_023 (Paracetamol, sim=0.5973) | No | Transliterated medication |
| `খাবার স্যালাইন` | MEDICATION | MEDCON_031 (Oral rehydration salts) | MEDCON_026 (Metformin, sim=0.5978) | Yes | Colloquial Bangla clinical phrase |
| `সালবুটামল` | MEDICATION | MEDCON_032 (Salbutamol) | MEDCON_023 (Paracetamol, sim=0.5253) | Yes | Transliterated medication |
| `সিবিসি` | PROCEDURE | MEDCON_033 (Complete blood count) | MEDCON_027 (Omeprazole, sim=0.4762) | No | Transliterated acronym |
| `ইসিজি` | PROCEDURE | MEDCON_036 (Electrocardiogram) | MEDCON_032 (Salbutamol, sim=0.5091) | No | Transliterated acronym |
| `রক্তের সুগার পরীক্ষা` | PROCEDURE | MEDCON_038 (Blood glucose test) | MEDCON_034 (Blood test, sim=0.7499) | Yes | Mixed Bangla-English procedure |
| `প্রস্রাব পরীক্ষা` | PROCEDURE | MEDCON_039 (Urine test) | MEDCON_037 (Ultrasonography, sim=0.4764) | No | Standard Bangla procedure |
| `হৃৎপিণ্ড` | ANATOMY | MEDCON_041 (Heart) | MEDCON_042 (Lung, sim=0.6104) | No | Standard Bangla anatomy |
| `ফুসফুস` | ANATOMY | MEDCON_042 (Lung) | MEDCON_045 (Stomach, sim=0.643) | Yes | Standard Bangla anatomy |
| `যকৃত` | ANATOMY | MEDCON_043 (Liver) | MEDCON_045 (Stomach, sim=0.6107) | No | Standard Bangla anatomy |
| `কিডনি` | ANATOMY | MEDCON_044 (Kidney) | MEDCON_045 (Stomach, sim=0.5614) | No | Transliterated Bangla anatomy |
| `রক্ত` | ANATOMY | MEDCON_047 (Blood) | MEDCON_047 (Blood, sim=0.8111) | Yes | Polysemous: anatomy vs blood test |
| `গলা` | ANATOMY | MEDCON_048 (Throat) | MEDCON_042 (Lung, sim=0.7103) | Yes | Polysemous: Throat vs Sore throat |
