# College Student Knowledge Assistant (RAG)

## Setup

```bash
# 1. Create virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Run

```bash
# Step 1 — Index documents (run once, or after adding new docs)
pip install -r requirements.txt


# Step 2 — Launch the web app
streamlit run ui/app.py
```

Open http://localhost:8501 in your browser.

## Re-index after adding new documents

```bash
python ingest.py --reset
```

## Sample Questions

- What is the minimum attendance required for semester exams?
- What scholarships are available for second year students?
- What are the prerequisites for Data Structures?
- When does the next semester start?
- Is a student with 1 backlog eligible for placements?
- What is the library fine for late book return?

## Use OpenAI instead of flan-t5

1. Set `USE_OPENAI = True` in `utils/config.py`
2. Uncomment `openai` in `requirements.txt` and run `pip install openai`
3. Set env variable: `set OPENAI_API_KEY=sk-...`  (Windows)
