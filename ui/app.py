import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.rag_pipeline import run_rag
from src.vector_store import collection_count
from src.ingest import ingest
from utils.config import DATA_DIR, TOP_K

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
    background-color: #222 !important;
    color: #FFD700 !important;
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

/* Sidebar toggle */
[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    background-color: #FFD700 !important;
    border-radius: 50% !important;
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


# ── Main Title ─────────────────────────────
st.markdown("<h1>🎓 College Knowledge Assistant</h1>", unsafe_allow_html=True)
st.write("Ask anything about attendance, fees, syllabus, placements, rules...")

st.markdown("---")

# ── Sample Questions ───────────────────────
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

# ── Question Input ─────────────────────────
question = st.text_area(
    "Ask your question",
    value       = st.session_state.pop("question", ""),
    height      = 120,
    placeholder = "Type your question here..."
)

# ── Search ─────────────────────────────────
if st.button("🔍 Search", use_container_width=True):
    if not question.strip():
        st.warning("Please enter a question.")
    elif collection_count() == 0:
        st.warning("No documents indexed. Click Re-index in the sidebar.")
    else:
        with st.spinner("Searching..."):
            result = run_rag(
                question,
                top_k      = top_k,
                department = department,
                doc_type   = doc_type,
                year       = year,
            )

        st.markdown("---")
        st.markdown("## ✅ Answer")
        st.write(result["answer"])

        citations = result.get("citations", [])
        if citations:
            st.markdown("## 📄 Sources")
            for i, c in enumerate(citations, 1):
                st.markdown(f"""
**{i}. {c['document_name']} (Page {c['page_number']})**

_{c['snippet']}_

---
""")