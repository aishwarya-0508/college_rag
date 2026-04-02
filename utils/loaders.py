import os, logging
from pathlib import Path
logger = logging.getLogger(__name__)

def _infer_category(filename):
    name = filename.lower()
    mapping = {
        "exam": ["exam", "attendance", "syllabus", "academic", "calendar"],
        "hostel": ["hostel", "mess", "warden", "accommodation"],
        "fees": ["fee", "fees", "tuition", "payment", "penalty", "fine"],
        "scholarship": ["scholarship", "stipend", "aid", "merit"],
        "placement": ["placement", "campus", "company", "internship", "job"],
    }
    for category, keywords in mapping.items():
        if any(k in name for k in keywords):
            return category
    return "general"

def _infer_year(filename):
    for token in filename.replace("-", "_").split("_"):
        if token.isdigit() and len(token) == 4:
            return token
    return ""

def _base_meta(filepath):
    p = Path(filepath)
    return {"document_name": p.name, "document_type": p.suffix.lstrip(".").upper(),
            "department": "General", "year": _infer_year(p.stem), "version": "1.0",
            "category": _infer_category(p.name),
            "last_updated": "", "page_number": 1}

def load_pdf(filepath):
    from pypdf import PdfReader
    reader = PdfReader(filepath)
    pages = []
    base = _base_meta(filepath)
    for n, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "metadata": {**base, "page_number": n}})
    return pages

def load_docx(filepath):
    from docx import Document
    doc = Document(filepath)
    base = _base_meta(filepath)
    chunks, buf, page = [], [], 1
    for para in doc.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        buf.append(t)
        if len(buf) >= 10:
            chunks.append({"text": " ".join(buf), "metadata": {**base, "page_number": page}})
            buf, page = [], page + 1
    if buf:
        chunks.append({"text": " ".join(buf), "metadata": {**base, "page_number": page}})
    return chunks

def load_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    if not text:
        return []
    return [{"text": text, "metadata": _base_meta(filepath)}]

def load_html(filepath):
    from bs4 import BeautifulSoup
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n").strip()
    if not text:
        return []
    return [{"text": text, "metadata": _base_meta(filepath)}]

LOADER_MAP = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt,
              ".html": load_html, ".htm": load_html}

def load_document(filepath):
    ext = Path(filepath).suffix.lower()
    loader = LOADER_MAP.get(ext)
    if not loader:
        return []
    return loader(filepath)

def load_directory(directory):
    all_docs = []
    for root, _, files in os.walk(directory):
        for fname in files:
            ext = Path(fname).suffix.lower()
            if ext in LOADER_MAP:
                fpath = os.path.join(root, fname)
                try:
                    all_docs.extend(load_document(fpath))
                except Exception as e:
                    logger.error("Error loading %s: %s", fpath, e)
    logger.info("Total blocks loaded: %d", len(all_docs))
    return all_docs
