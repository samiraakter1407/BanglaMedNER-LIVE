# AI Usage & Attribution Log — BanglaMedNER-LIVE

This document records how AI assistants were used during the development of **BanglaMedNER-LIVE**, in accordance with the capstone engineering standards.

## 1. Tools Used
* **Gemini:** Used for technical brainstorming, software architecture refinement, code scaffolding, debugging assistance, deployment troubleshooting, and documentation support throughout the development of BanglaMedNER-LIVE.

## 2. Scope of AI Assistance
| Area | AI Contribution | Human Verification & Ownership |
| :--- | :--- | :--- |
| **System Architecture** | Suggested modular separation between FastAPI (`src/api`), Streamlit (`src/ui`), NER inference (`src/nlp`), rule baseline (`src/baseline`), and FAISS concept mapper (`src/mapping`). | Reviewed, adapted, and validated against Bangla clinical NER requirements and local hardware constraints. |
| **Model & Pipeline Code** | Generated boilerplate for token-classification preprocessing, evaluation scripts, and Pydantic schemas. | Curated and standardized the Bangla clinical label schema, fine-tuned `BanglaBERT`, and verified evaluation metrics. |
| **Containerization & Deployment** | Assisted with CPU-only PyTorch `Dockerfile`, `docker-compose.yml`, and `start.sh` multi-process startup for Hugging Face Spaces. | Built and tested containers locally on Windows Docker Desktop and deployed the live Space. |
| **Documentation** | Drafted structural templates for `README.md` and `ai_usage.md`. | Verified all commands, file paths, model repository links, and live deployment URLs. |

## 3. Integrity Statement
All experimental results, dataset splits, fine-tuned model weights (`samiraakter1407/banglabert-medner`), and evaluation benchmarks were executed and verified directly by the author.
