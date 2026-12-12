import os
import subprocess
import time
import urllib.request

os.environ.setdefault("NER_MODEL_DIR", "samiraakter1407/banglabert-medner")
os.environ.setdefault("LABEL_SCHEMA_PATH", "data/processed/label_schema.json")
os.environ.setdefault("CONCEPT_INDEX_DIR", "artifacts/concept_index")
os.environ.setdefault("API_HOST", "0.0.0.0")
os.environ.setdefault("API_PORT", "8000")
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:8000")

api_proc = subprocess.Popen(
    ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
)

for _ in range(30):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
            if resp.status == 200:
                break
    except Exception:
        time.sleep(2)

subprocess.run(
    [
        "streamlit",
        "run",
        "src/ui/app.py",
        "--server.port",
        "7860",
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
    ],
    check=True,
)
api_proc.terminate()
