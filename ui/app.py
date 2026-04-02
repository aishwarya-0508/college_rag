import sys, os
import json
import html
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import time
from src.rag_pipeline import run_rag
from src.vector_store import collection_count
from src.ingest import ingest
from utils.config import DATA_DIR, TOP_K
from src.keyword_search import (
    keyword_search,
    get_index_stats,
    get_sample_inverted_index,
    tokenize,
)
from src.search_coach import get_coach
from src.query_logs import add_log, get_logs, clear_logs, export_logs_json

# ── Page Config ─────────────────────────────
st.set_page_config(
    page_title="EduQuery",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"   # ← THIS was missing
)

st.markdown("""
<style>

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

html, body, .stApp {
    background-color: #000000 !important;
    color: #ffffff !important;
    font-family: Arial, sans-serif;
}

label, .stTextInput label, .stSelectbox label {
    color: #ffffff !important;
    font-weight: 500 !important;
}

h1 {
    color: #FFD700 !important;
    font-size: 48px !important;
    font-weight: bold;
}
h2, h3 {
    color: #FFD700 !important;
}

.stTextInput input, .stTextArea textarea {
    background-color: #111 !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    border: 1px solid #FFD700 !important;
}

div[data-baseweb="select"] > div {
    background-color: #111 !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    border: 1px solid #FFD700 !important;
}

ul[role="listbox"] {
    background-color: #111 !important;
}

li[role="option"] {
    background-color: #111 !important;
    color: #ffffff !important;
}

            
li[role="option"]:hover {
    color: #FFD700 !important;
}

[data-testid="stFileDropzone"] {
    background-color: #111 !important;
}

[data-testid="stFileDropzone"] * {
    color: #ffffff !important;
}

div.stButton > button {
    background-color: #FFD700 !important;
    color: black !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    border: none !important;
}

/* 🔥 FIX REMAINING TEXT COLORS */

p, span, div {
    color: #ffffff !important;
}

button p, button span {
    color: black !important;
}

/* Custom section-specific overrides */
.black-content, .black-content * {
    color: #000000 !important;
    background-color: #ffffff !important;
}

.black-content {
    padding: 10px !important;
    border-radius: 8px !important;
    margin-bottom: 12px !important;
}

.black-heading, .black-heading * {
    color: #000000 !important;
}

.source-text, .source-text * {
    color: #000000 !important;
    background-color: #FFD700 !important;
    font-size: 14px !important;
    line-height: 1.4 !important;
    padding: 4px !important;
    border-radius: 4px !important;
}


.stMarkdown {
    color: #ffffff !important;
}

[data-testid="stFileUploader"] div {
    color: #ffffff !important;
}

/* ❗ small syntax fix (your broken line) */
div.stButton > button:hover {
    background-color: #e6c200 !important;
}

div.stButton > button:focus,
div.stButton > button:active {
    background-color: #FFD700 !important;
    color: black !important;
    outline: none !important;
    box-shadow: none !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111 !important;
    display: block !important;
    visibility: visible !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] .stMarkdown {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FFD700 !important;
}

/* Make alert text visible on dark theme */
div.stAlert, div.stAlert * {
    color: #000000 !important;
    background-color: #ffffff !important;
}

/* Sidebar toggle */
[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    background-color: #FFD700 !important;
    border-radius: 50% !important;
}

/* Tab icon color fix */
[data-testid="stTabs"] button,
[data-testid="stTabs"] button *,
.stTabs [role="tab"],
.stTabs [role="tab"] * {
    color: #FFD700 !important;
}

/* Ensure button/label emojis are visible */
button, button *,
label, label *,
span, span *,
i, i * {
    color: #FFD700 !important;
}

/* Force visible button text for sample buttons and other actions */
.stButton button,
.stButton button * {
    color: #000000 !important;
    background-color: #FFD700 !important;
    font-weight: bold !important;
}
[data-testid="collapsedControl"] svg {
    fill: #000000 !important;
}

::placeholder {
    color: #aaaaaa !important;
}

/* File uploader text */
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] label {
    color: #ffffff !important;
}

/* 🔥🔥 IMPORTANT FIX (BROWSE BUTTON + BOX) */
[data-testid="stFileUploader"] {
    background-color: #111 !important;
    border: 1px solid #FFD700 !important;
    border-radius: 8px !important;
    padding: 10px;
}

[data-testid="stFileUploader"] button {
    background-color: #FFD700 !important;
    color: black !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}

/* layout */
.block-container {
    padding-top: 1rem !important;
}

section[data-testid="stSidebar"] {
    transform: none !important;
    min-width: 280px !important;
    width: 280px !important;
}

section[data-testid="stSidebar"][aria-expanded="false"] {
    transform: none !important;
    margin-left: 0 !important;
    min-width: 280px !important;
}

</style>
""", unsafe_allow_html=True)
# ── Sidebar ────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 EduQuery")
    st.markdown("---")

    st.markdown("### 🔍 Filters")
    department = st.text_input("Department", placeholder="e.g. Computer Science")
    doc_type   = st.selectbox("Document Type", ["", "PDF", "DOCX", "TXT", "HTML"])
    year       = st.text_input("Year", placeholder="e.g. 2025")
    top_k      = st.slider("Chunks", 1, 10, TOP_K)

    st.markdown("---")

    db_count = collection_count()
    st.markdown(f"📊 Indexed Chunks: **{db_count}**")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔄 Re-index", use_container_width=True):
        with st.spinner("Re-indexing..."):
            ingest(DATA_DIR, reset=True)
        st.success("Re-indexed!")
        st.rerun()

    if st.button("➕ Add Docs", use_container_width=True):
        with st.spinner("Adding..."):
            ingest(DATA_DIR, reset=False)
        st.success("Added!")
        st.rerun()

    st.markdown("---")
    st.markdown("### 📤 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "html"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("💾 Save & Index", use_container_width=True):
            saved  = []
            failed = []

            for uploaded_file in uploaded_files:
                try:
                    fname = uploaded_file.name.lower()
                    if any(k in fname for k in ["syllabus", "course", "curriculum"]):
                        subfolder = "syllabus"
                    elif any(k in fname for k in ["circular", "notice", "placement", "policy"]):
                        subfolder = "circulars"
                    elif any(k in fname for k in ["calendar", "schedule", "timetable"]):
                        subfolder = "calendar"
                    else:
                        subfolder = "handbooks"

                    save_dir  = os.path.join(DATA_DIR, subfolder)
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, uploaded_file.name)

                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    saved.append(f"✅ {uploaded_file.name} → data/{subfolder}/")

                except Exception as e:
                    failed.append(f"❌ {uploaded_file.name}: {e}")

            for msg in saved:
                st.success(msg)
            for msg in failed:
                st.error(msg)

            if saved:
                with st.spinner("Indexing..."):
                    ingest(DATA_DIR, reset=False)
                st.success(f"Done! {len(saved)} file(s) indexed.")
                st.rerun()


# ── Ensure keyword index exists when Chroma store has data ─────────
if collection_count() > 0 and get_index_stats()["total_documents"] == 0:
    st.info("Building keyword index from existing documents for Search Coach and Evaluation...")
    with st.spinner("Indexing ..."):
        ingest(DATA_DIR, reset=False)
    st.rerun()

# ── Tabs ───────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Search",
    "📂 Upload & Index",
    "📊 Evaluation",
    "🧾 Logs",
])

with tab1:
    st.markdown("<h1>🎓 College Knowledge Assistant</h1>",
                unsafe_allow_html=True)
    st.write("Ask anything about attendance, fees, syllabus, placements, rules...")
    st.markdown("---")

    st.markdown("### 💡 Sample Questions")
    samples = [
        "Minimum attendance for exams?",
        "Scholarships for 2nd year?",
        "Prerequisites for Data Structures?",
        "When does next semester start?",
        "Placement eligibility with 1 backlog?",
        "Library fine rules?"
    ]
    cols = st.columns(3)
    for i, q in enumerate(samples):
        with cols[i % 3]:
            if st.button(q, key=f"sample_{i}"):
                st.session_state["question"] = q

    st.markdown("<br>", unsafe_allow_html=True)
    question = st.text_area("Ask your question", value=st.session_state.pop("question", ""),
                            height=120, placeholder="Type your question here...", key="main_question")

    st.markdown("### 🤖 Agentic Search Coach (IR)")
    c1, c2, c3 = st.columns(3)
    remove_sw = c1.checkbox("Remove Stop Words", value=True)
    use_lemma = c2.checkbox("Apply Lemmatization", value=True)
    category_filter = c3.selectbox(
        "Category Filter", ["All", "exam", "hostel", "fees", "scholarship", "placement", "general"], index=0
    )
    st.caption("Workflow: Upload -> Preprocess -> Index -> Search -> Evaluate")

    if st.button("🔍 Search", use_container_width=True, key="main_search"):
        if not question.strip():
            st.warning("Please enter a question.")
        elif collection_count() == 0:
            st.warning("No documents indexed. Click Re-index in the sidebar.")
        else:
            t0 = time.perf_counter()
            with st.spinner("Searching..."):
                results = keyword_search(
                    question,
                    top_k=top_k,
                    use_lemmatization=use_lemma,
                    remove_stop_words=remove_sw,
                )
                if category_filter != "All":
                    results = [
                        r for r in results
                        if r.get("metadata", {}).get("category", "").lower() == category_filter.lower()
                    ]
                coach = get_coach()
                advice = coach.observe_and_advise(question, results)
                add_log(question, results, advice)
                result = run_rag(question, top_k=top_k, department=department, doc_type=doc_type, year=year)
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            st.markdown("---")
            st.markdown("## ✅ Answer")
            st.write(result["answer"])
            st.info(f"Search completed in {elapsed} ms")

            # Ensure coach advice is always shown in a visible block
            if (advice["status"] == "strong" and not advice["message"]):
                advice["message"] = "Good match found — try refining query if needed."

            if advice["status"] == "strong":
                st.success(f"✅ {advice['message']}")
            elif advice["status"] == "weak":
                st.warning(f"⚠️ {advice['message']}")
            else:
                st.error(f"❌ {advice['message']}")

            st.markdown("<div class='black-content'>", unsafe_allow_html=True)
            if advice["clarification"]:
                st.markdown("<p><strong>💬 Coach asks:</strong> " + html.escape(advice['clarification']) + "</p>", unsafe_allow_html=True)

            rewrites = advice.get("rewrites", [])
            if rewrites:
                st.markdown("<h4>💡 Suggested Better Queries</h4>", unsafe_allow_html=True)
                st.write(rewrites)
            else:
                st.markdown("<p>💡 No rewrite suggestions currently; your query appears reasonably specific.</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("### 📄 Ranked Retrieval Results")
            if results:
                for i, r in enumerate(results, 1):
                    preview = r["text"][:300]
                    for term in r.get("matched_terms", []):
                        preview = preview.replace(term, f"**{term}**")
                    with st.expander(
                        f"{i}. {r['metadata'].get('document_name', 'Document')} | Score: {r['score']:.4f}"
                    ):
                        st.markdown(f"**Matched Terms:** `{', '.join(r['matched_terms'])}`")
                        st.markdown(f"**Reason:** {r.get('ranking_reason', 'Ranked by TF-IDF score')}")
                        st.markdown("**Score Breakdown (TF * IDF):**")
                        for row in r.get("score_breakdown", []):
                            st.write(
                                f"- {row['term']}: tf={row['tf']}, idf={row['idf']}, "
                                f"freq={row['frequency']}, contribution={row['contribution']}"
                            )
                        st.markdown("**Preview (matched terms highlighted):**")
                        st.write(preview + "...")
            else:
                st.warning("No keyword retrieval results.")

            original_tokens = tokenize(question, use_lemmatization=False, remove_stop_words=False)
            processed_tokens = tokenize(question, use_lemmatization=use_lemma, remove_stop_words=remove_sw)
            st.markdown(
                "<div class='black-content'><h3 class='black-heading'>🔧 Query Preprocessing</h3>"
                + "<p><strong>Original Query:</strong> " + html.escape(question[:200]) + "</p>"
                + "<p><strong>Original Tokens:</strong> " + html.escape(str(original_tokens[:30])) + "</p>"
                + "<p><strong>Processed Tokens:</strong> " + html.escape(str(processed_tokens[:30])) + "</p>"
                + "</div>",
                unsafe_allow_html=True,
            )

            citations = result.get("citations", [])
            if citations:
                st.markdown("## 📄 Sources")
                for i, c in enumerate(citations, 1):
                    st.markdown(
                        "<div class='source-text'>"
                        + f"<strong>{i}. {c['document_name']} (Page {c['page_number']})</strong><br>"
                        + f"<em>{c['snippet']}</em><hr>"
                        + "</div>",
                        unsafe_allow_html=True,
                    )

with tab2:
    st.markdown("<h2>📂 Upload + Index + Workflow</h2>", unsafe_allow_html=True)
    st.write("Manage documents and inspect index internals.")
    st.markdown("---")

    stats = get_index_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Terms in Index", stats["total_terms"])
    c2.metric("Total Documents",      stats["total_documents"])
    c3.metric("Avg Document Length",  stats["avg_doc_length"])

    st.markdown("---")
    st.markdown("### 🔄 Workflow Visualization")
    st.markdown("`Upload` -> `Preprocess` -> `Inverted Index` -> `Search + Ranking` -> `Evaluation`")
    st.markdown("---")
    sample_index = get_sample_inverted_index(limit=20)
    st.markdown("<div class='black-content'><h3 class='black-heading'>🧾 Sample Inverted Index (Top 20 terms)</h3></div>", unsafe_allow_html=True)
    if isinstance(sample_index, list) and sample_index and isinstance(sample_index[0], dict):
        st.dataframe(pd.json_normalize(sample_index), use_container_width=True)
    else:
        st.json(sample_index)


with tab3:
    from src.evaluation import run_evaluation, average_metrics, DEFAULT_EVAL_QUERIES

    st.markdown("<h2>📊 Retrieval Evaluation</h2>", unsafe_allow_html=True)
    st.write("Compute Precision, Recall and F1 for labeled queries.")
    st.markdown("---")

    st.markdown("<div class='black-content'><h4 class='black-heading'>Default 5 Test Queries</h4></div>", unsafe_allow_html=True)
    if isinstance(DEFAULT_EVAL_QUERIES, list):
        if DEFAULT_EVAL_QUERIES and isinstance(DEFAULT_EVAL_QUERIES[0], dict):
            st.dataframe(pd.json_normalize(DEFAULT_EVAL_QUERIES), use_container_width=True)
        else:
            st.table(DEFAULT_EVAL_QUERIES)
    else:
        st.write(DEFAULT_EVAL_QUERIES)
    if st.button("▶ Run Evaluation", use_container_width=True):
        with st.spinner("Running evaluation..."):
            results = run_evaluation(top_k=top_k)
            avg     = average_metrics(results)

        # Average metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Precision", avg["avg_precision"])
        c2.metric("Avg Recall",    avg["avg_recall"])
        c3.metric("Avg F1",        avg["avg_f1"])

        st.markdown("---")
        table_rows = []
        for r in results:
            table_rows.append({
                "query": r["query"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "missed_docs": ", ".join(r["false_negatives"]) if r["false_negatives"] else "-",
            })
        st.markdown("#### Metrics Table")
        st.table(table_rows)
        st.markdown("---")
        st.markdown("#### Per-Query Results")

        for r in results:
            color = "✅" if r["f1"] >= 0.5 else "⚠️" if r["f1"] > 0 else "❌"
            with st.expander(f"{color} {r['description']} — F1: {r['f1']}"):
                st.markdown(f"**Query:** `{r['query']}`")

                cc1, cc2, cc3 = st.columns(3)
                cc1.metric("Precision", r["precision"])
                cc2.metric("Recall",    r["recall"])
                cc3.metric("F1",        r["f1"])

                st.markdown(f"**Expected docs:** {r['relevant_docs']}")
                st.markdown(f"**Retrieved docs:** {r['retrieved_docs']}")

                if r["false_positives"]:
                    st.warning(f"False Positives: {r['false_positives']}")
                if r["false_negatives"]:
                    st.error(f"False Negatives (missed): {r['false_negatives']}")

with tab4:
    st.markdown("<h2>🧾 Retrieval Logs</h2>", unsafe_allow_html=True)
    st.write("Track queries, scores, and coach suggestions.")
    st.markdown("---")
    logs = get_logs()
    st.markdown("<div class='black-content'><h3 class='black-heading'>Total Logged Queries</h3></div>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:#000;background:#fff;padding:8px;border-radius:8px;display:inline-block;'>{len(logs)}</p>",
        unsafe_allow_html=True,
    )
    if logs:
        if isinstance(logs, list) and logs and isinstance(logs[0], dict):
            st.dataframe(pd.json_normalize(logs), use_container_width=True)
        else:
            st.json(logs)

        st.download_button(
            "⬇️ Download Logs (JSON)",
            data=export_logs_json(),
            file_name="retrieval_logs.json",
            mime="application/json",
        )
    else:
        st.info("No logs yet. Run search to generate logs.")
    if st.button("🧹 Clear Logs", use_container_width=True):
        clear_logs()
        st.success("Logs cleared.")