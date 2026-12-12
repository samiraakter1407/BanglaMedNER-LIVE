import os
import subprocess
import time
import urllib.request
import gradio as gr
import spaces
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

os.environ.setdefault("NER_MODEL_DIR", "samiraakter1407/banglabert-medner")
os.environ.setdefault("CONCEPT_INDEX_DIR", "artifacts/concept_index")

api_proc = subprocess.Popen(
    ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
)

for _ in range(25):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
            if resp.status == 200:
                break
    except Exception:
        time.sleep(1.5)

MODEL_ID = os.environ["NER_MODEL_DIR"]
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
device_id = 0 if torch.cuda.is_available() else -1
ner_pipe = pipeline(
    "token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple",
    device=device_id,
)

@spaces.GPU
def analyze_clinical_text(text: str):
    if not text or not text.strip():
        return "দয়া করে বাংলা ক্লিনিক্যাল টেক্সট লিখুন।", []
    entities = ner_pipe(text.strip())
    rows = []
    for ent in entities:
        word = ent.get("word", "").replace("##", "").strip()
        label = ent.get("entity_group", "")
        score = round(float(ent.get("score", 0.0)), 4)
        rows.append([word, label, score])
    summary = f"মোট {len(rows)}টি মেডিকেল এন্ট্রি শনাক্ত হয়েছে।"
    return summary, rows

SAMPLE = "রোগীর ৩ দিন ধরে তীব্র জ্বর, শুকনো কাশি এবং মাথাব্যথা হচ্ছে। রক্তের সিবিসি পরীক্ষায় ডব্লিউবিসি কিছুটা বেশি পাওয়া গেছে। তাকে প্যারাসিটামল ৫০০ মিগ্রা দিনে তিনবার খাওয়ার পরামর্শ দেওয়া হয়েছে।"

with gr.Blocks(title="BanglaMedNER-LIVE") as demo:
    gr.Markdown("# BanglaMedNER-LIVE\n**Cross-Lingual Bangla Medical Entity Recognition & Concept Alignment**")
    inp = gr.Textbox(lines=4, label="বাংলা ক্লিনিক্যাল নোট / লক্ষণ", value=SAMPLE)
    btn = gr.Button("Extract Entities", variant="primary")
    status_out = gr.Textbox(label="Status")
    table_out = gr.Dataframe(headers=["Entity", "Label", "Confidence"], label="Extracted Entities")
    btn.click(fn=analyze_clinical_text, inputs=inp, outputs=[status_out, table_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
