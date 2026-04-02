# University Handbook Search 101 + Retrieval Evaluation

A production-ready Streamlit app for university handbook retrieval using:
- document upload and indexing
- keyword IR (inverted index + TF-IDF style ranking)
- LangChain custom retriever
- agentic query coaching
- retrieval evaluation (precision/recall/F1)
- searchable logs

## Folder Structure

```text
college_rag_assistant/
├── ui/
│   └── app.py
├── src/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── ingest.py
│   ├── keyword_search.py
│   ├── langchain_retriever.py
│   ├── metadata_filter.py
│   ├── query_logs.py
│   ├── rag_pipeline.py
│   ├── retriever.py
│   └── vector_store.py
├── utils/
│   ├── config.py
│   └── loaders.py
├── data/
├── requirements.txt
└── README.md
```

## Features Included

- Upload multiple files (`PDF`, `DOCX`, `TXT`, `HTML`)
- Metadata extraction (`filename`, inferred `category`, inferred `year`)
- Preprocessing controls:
  - stop-word removal toggle
  - lemmatization toggle
- Inverted index with term frequencies
- Ranked retrieval + explainability:
  - matched terms
  - TF, IDF, contribution breakdown
  - ranking reason
- Agentic Search Coach:
  - weak/no-result detection
  - query rewrite suggestions
  - clarification prompts
- Category filtering
- Evaluation tab:
  - 5 default test queries
  - precision, recall, F1
  - missed documents
- Logs tab:
  - query, results, scores, suggestions
  - JSON download
- Workflow visualization:
  - Upload -> Preprocess -> Index -> Search -> Evaluate

## Installation

```bash
# 1) Create virtual environment
python -m venv venv

# 2) Activate environment
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3) Install dependencies
pip install -r requirements.txt
```

## Run the App

```bash
# Optional: re-index all existing files in data/
python ingest.py --reset

# Launch Streamlit app
streamlit run ui/app.py
```

Then open `http://localhost:8501`.

## How to Use

1. Go to **Upload & Index** and add 5-10 university documents.
2. Run indexing (or use sidebar quick index buttons).
3. Open **Search**, type a query, and run retrieval.
4. Review:
   - ranked results
   - explainability breakdown
   - coach suggestions
5. Open **Evaluation** to compute precision/recall/F1.
6. Open **Logs** to review and download query history.

## Optional OpenAI Usage

1. Set `USE_OPENAI = True` in `utils/config.py`
2. Install OpenAI package (if not present): `pip install openai`
3. Set API key:
   - Windows (PowerShell): `$env:OPENAI_API_KEY="sk-..."`
   - Windows (cmd): `set OPENAI_API_KEY=sk-...`
