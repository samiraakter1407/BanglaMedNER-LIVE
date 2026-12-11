# Step 3: Strict Entity-Level Evaluation & Baseline Comparison

- **Test split:** `data\processed\test.jsonl` (547 examples)
- **Matching rule:** Strict span match (exact token span `(start, end)` and exact entity category)

## Overall Comparison

| Model | Strict Precision | Strict Recall | Micro F1 | Macro F1 |
| :--- | ---: | ---: | ---: | ---: |
| Dictionary Baseline | 0.3383 | 0.1652 | 0.2220 | 0.2581 |
| BanglaBERT (Fine-Tuned) | 0.6286 | 0.7076 | 0.6657 | 0.4929 |

## BanglaBERT Per-Category Strict F1

| Category | Precision | Recall | F1 | TP | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DISEASE | 0.4621 | 0.6009 | 0.5224 | 134 | 156 | 89 |
| SYMPTOM | 0.5610 | 0.5610 | 0.5610 | 23 | 18 | 18 |
| MEDICATION | 0.7861 | 0.8735 | 0.8275 | 283 | 77 | 41 |
| PROCEDURE | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 16 |
| ANATOMY | 0.5570 | 0.5500 | 0.5535 | 44 | 35 | 36 |

## Early Error Observations

- **Boundary & subword edge cases:** Multi-word clinical phrases or punctuation-adjacent tokens can cause span boundary mismatches (`B-`/`I-` shifts).
- **Banglish / transliteration & code-mixed terms:** Latin/transliterated medical terms or abbreviations may behave differently from standard Bangla script tokens.
- **Ambiguous clinical terms:** Terms that can represent either a symptom/condition or a broader clinical concept require careful context disambiguation.

## Sample Error Examples (BanglaBERT vs. Gold)

1. **[bangla_meder]** `ডোপামিন হরমোন ঠিকভাবে উৎপাদিত না হওয়াকে পারকিনসন রোগ বলে ।`
   - Gold: `[{'text': 'ডোপামিন', 'category': 'MEDICATION', 'span': [0, 1]}, {'text': 'পারকিনসন রোগ', 'category': 'DISEASE', 'span': [6, 8]}]`
   - Pred: `[{'text': 'ডোপামিন হরমোন', 'category': 'MEDICATION', 'span': [0, 2]}, {'text': 'পারকিনসন রোগ', 'category': 'DISEASE', 'span': [6, 8]}]`
2. **[bangla_meder]** `ডোপামিন তৈরি হয় স্নায়ু কোষে যা মানুষের চলাফেরায় সহায়তা করে ।`
   - Gold: `[{'text': 'ডোপামিন', 'category': 'MEDICATION', 'span': [0, 1]}]`
   - Pred: `[{'text': 'ডোপামিন', 'category': 'MEDICATION', 'span': [0, 1]}, {'text': 'স্নায়ু', 'category': 'ANATOMY', 'span': [3, 4]}]`
3. **[bangla_meder]** `এল ডোপা হরমোন প্রয়োগের মাধ্যমে এ রোগের প্রতিকার করা যায় ।`
   - Gold: `[{'text': 'এল ডোপা', 'category': 'MEDICATION', 'span': [0, 2]}]`
   - Pred: `[{'text': 'এল ডোপা হরমোন', 'category': 'MEDICATION', 'span': [0, 3]}]`
4. **[bangla_meder]** `কৃত্রিম অক্সিটোসিন প্রসূতি অনুশীলনে ব্যাপকভাবে ব্যবহৃত হয় প্রসবের জন্য প্রসব বা অব্যাহত রাখার জন্য , প্রসবের পরে রক্তপাত নিয়ন্ত্রণে এবং বুকের দুধ খাওয়ানোর জন্য লেটডাউন`
   - Gold: `[{'text': 'অক্সিটোসিন', 'category': 'MEDICATION', 'span': [1, 2]}]`
   - Pred: `[{'text': 'কৃত্রিম', 'category': 'MEDICATION', 'span': [0, 1]}, {'text': 'অক্সিটোসিন', 'category': 'MEDICATION', 'span': [1, 2]}]`
5. **[bangla_meder]** `চিকিত্সার মধ্যে বমি করা বা গ্যাস্ট্রিক ল্যাভেজ দ্বারা পেট খালি করা অন্তর্ভুক্ত থাকতে পারে ।`
   - Gold: `[]`
   - Pred: `[{'text': 'গ্যাস্ট্রিক', 'category': 'DISEASE', 'span': [5, 6]}]`
6. **[bangla_meder]** `প্রতিবন্ধী কিডনি কার্যকারিতা বা হাইপারক্যালেমিয়ায় আক্রান্ত ব্যক্তিদের মধ্যে স্পিরোনোল্যাক্টোন বন্ধ করা উচিত ।`
   - Gold: `[{'text': 'কিডনি', 'category': 'ANATOMY', 'span': [1, 2]}, {'text': 'স্পিরোনোল্যাক্টোন', 'category': 'MEDICATION', 'span': [8, 9]}]`
   - Pred: `[{'text': 'কিডনি', 'category': 'ANATOMY', 'span': [1, 2]}, {'text': 'হাইপারক্যালেমিয়ায়', 'category': 'DISEASE', 'span': [4, 5]}, {'text': 'স্পিরোনোল্যাক্টোন', 'category': 'MEDICATION', 'span': [8, 9]}]`
7. **[bangla_meder]** `গর্ভাবস্থার প্রথম তিন মাসে ওয়ারফারিন গ্রহণ নিষেধ , কারণ টেরাটোজেনিসিটির সম্ভাবনা রয়েছে ।`
   - Gold: `[{'text': 'ওয়ারফারিন', 'category': 'MEDICATION', 'span': [4, 5]}, {'text': 'টেরাটোজেনিসিটির', 'category': 'DISEASE', 'span': [9, 10]}]`
   - Pred: `[{'text': 'ওয়ারফারিন', 'category': 'MEDICATION', 'span': [4, 5]}]`
8. **[bangla_meder]** `অস্টিওপোরোটিক মহিলাদের মধ্যে , ইস্ট্রোজেন থেরাপির উপর চাপানো একটি এক্সোজেনাস প্যারাথাইরয়েড হরমোন অ্যানালগ ( টেরিপ্যারাটাইড , প্রতিদিনের ইনজেকশন দ্বারা ) প্রয়োগের ফলে হাড়ের ভর বৃদ্ধি`
   - Gold: `[{'text': 'প্যারাথাইরয়েড হরমোন', 'category': 'MEDICATION', 'span': [10, 12]}]`
   - Pred: `[{'text': 'ইস্ট্রোজেন', 'category': 'MEDICATION', 'span': [4, 5]}, {'text': 'প্যারাথাইরয়েড হরমোন', 'category': 'MEDICATION', 'span': [10, 12]}, {'text': 'কশেরুকা', 'category': 'ANATOMY', 'span': [27, 28]}, {'text': 'ফ্র্যাকচার', 'category': 'DISEASE', 'span': [30, 31]}]`
9. **[bangla_meder]** `বেড়ে যাওয়া একটি পরিস্হিতির নাম—সেরোটোনিন সিনড্রোম ।`
   - Gold: `[]`
   - Pred: `[{'text': 'সিনড্রোম', 'category': 'DISEASE', 'span': [5, 6]}]`
10. **[bangla_meder]** `এমন হলে হাত-পা কাঁপবে , নার্ভাস এবং অস্হির লাগতে পারে , কারণ ছাড়া ডায়রিয়া হবে , মাথাব্যথা , মৃদু জ্বর , নির্ঘুমটা দেখা দিতে পারে`
   - Gold: `[]`
   - Pred: `[{'text': 'হাত-পা', 'category': 'ANATOMY', 'span': [2, 3]}, {'text': 'নার্ভাস', 'category': 'DISEASE', 'span': [5, 6]}, {'text': 'ডায়রিয়া', 'category': 'SYMPTOM', 'span': [13, 14]}, {'text': 'মাথাব্যথা', 'category': 'SYMPTOM', 'span': [16, 17]}, {'text': 'জ্বর', 'category': 'SYMPTOM', 'span': [19, 20]}]`
