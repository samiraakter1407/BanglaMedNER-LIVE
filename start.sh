#!/usr/bin/env bash
set -e

uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &

for i in $(seq 1 30); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null; then
    break
  fi
  sleep 2
done

exec streamlit run src/ui/app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true