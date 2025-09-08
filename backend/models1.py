# # README.md

# ## SEBI Circulars RAG (Demo-Scale)

# **Stack**: Streamlit (UI) • FastAPI (API) • Qdrant (vectors) • Docling (parsing) • MiniLM (embeddings) • Cross-Encoder (reranker) • Azure OpenAI gpt-4o (LLM)

# ### Quickstart

# 1) **Clone & create env**
# ```bash
# python -m venv .venv && source .venv/bin/activate  # (or .venv\Scripts\activate on Windows)
# python -m pip install --upgrade pip
# pip install -r requirements.txt
# cp .env.example .env  # fill Azure + other vars
# ```

# 2) **Start Qdrant**
# ```bash
# docker compose up -d qdrant
# ```

# 3) **Run backend**
# ```bash
# uvicorn backend.main:app --reload --port 8000
# ```

# 4) **Run frontend**
# ```bash
# streamlit run frontend/app.py
# ```

# 5) **Upload PDFs** in Streamlit → watch stats → ask questions.

# ---

# ## Project layout
# ```
# .
# ├── .env.example
# ├── docker-compose.yml
# ├── requirements.txt
# ├── README.md
# ├── backend/
# │   ├── main.py
# │   ├── models.py
# │   ├── storage.py
# │   ├── embeddings.py
# │   ├── reranker.py
# │   ├── parsing.py
# │   ├── llm.py
# │   └── utils.py
# ├── frontend/
# │   └── app.py
# └── scripts/
#     └── ingest_local.py
# ```

# ---

# ## Notes
# - **Docling** is used for parsing; if unavailable at runtime, we fallback to `pypdf`.
# - **Bilingual**: chunks store original text; optional language tag detected via `langdetect`.
# - **Metadata**: circular_no, date, subject, dept, section, filename, page_ref.
# - **Chunking**: heading-aware blocks with sliding window (overlap=80 chars).
# - **Security**: CORS open for localhost dev only.
# - **Costs**: Azure OpenAI usage billed to your subscription.

# ---

# .env.example

# Azure OpenAI
AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE_NAME.openai.azure.com"
AZURE_DEPLOYMENT_NAME="gpt-4o"
AZURE_OPENAI_KEY="YOUR_AZURE_API_KEY"
AZURE_API_VERSION="2024-06-01"

# Backend
API_HOST="0.0.0.0"
API_PORT="8000"

# Qdrant
QDRANT_URL="http://localhost:6333"
QDRANT_COLLECTION="sebi_circulars"

# Embeddings & Reranker
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"

# Other
ENV="dev"

---

# docker-compose.yml

services:
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"
    volumes:
      - qdrant_storage:/qdrant/storage
volumes:
  qdrant_storage:

---

# requirements.txt

# API & UI
fastapi==0.112.0
uvicorn[standard]==0.30.6
streamlit==1.37.1
pydantic==2.8.2
python-multipart==0.0.9

# Vector DB
qdrant-client==1.9.1

# NLP
sentence-transformers==3.0.1
transformers==4.43.3
torch>=2.2.0
langdetect==1.0.9

# Parsing
pypdf==4.3.1
# Docling may require system libs; try install, else fallback handled in code
Docling==2.8.0 ; python_version >= "3.10"  # if fails, code falls back

# Utils
requests==2.32.3
numpy==1.26.4
scikit-learn==1.5.1
python-dotenv==1.0.1
rich==13.7.1

---



---


---



---



---



---



---



---



---



---

# scripts/ingest_local.py

"""Optional helper to ingest a local folder of PDFs via API."""

