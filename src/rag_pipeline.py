import sys, os, logging, functools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (USE_OPENAI, OPENAI_API_KEY, OPENAI_MODEL, CACHE_SIZE, TOP_K)
from src.retriever import retrieve
from src.metadata_filter import prefer_latest, flag_conflicts
logger = logging.getLogger(__name__)

NOT_FOUND_MSG = "Information not found in the available documents."

def generate_answer(question, chunks):
    """
    If OpenAI key is set, use GPT. Otherwise extract the answer
    directly from the top retrieved chunk — fast and accurate.
    """
    if USE_OPENAI and OPENAI_API_KEY:
        import openai
        openai.api_key = OPENAI_API_KEY
        context = "\n\n".join(c["text"] for c in chunks)
        r = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "Answer ONLY from the context provided. Be concise."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            temperature=0.0)
        return r.choices[0].message.content.strip()

    # ── No LLM: extract answer directly from retrieved chunks ──
    # Find the chunk most relevant to the question keywords
    question_words = set(question.lower().split())
    best_chunk = None
    best_score = -1

    for chunk in chunks:
        text = chunk["text"]
        words = set(text.lower().split())
        overlap = len(question_words & words)
        if overlap > best_score:
            best_score = overlap
            best_chunk = chunk

    if not best_chunk:
        return NOT_FOUND_MSG

    # Return a clean excerpt from the best matching chunk
    text = best_chunk["text"].strip()
    # Try to find the most relevant sentence
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20]
    if not sentences:
        return text[:400]

    # Score sentences by keyword overlap
    best_sentences = sorted(
        sentences,
        key=lambda s: len(set(s.lower().split()) & question_words),
        reverse=True
    )
    # Return top 2-3 most relevant sentences
    answer = ". ".join(best_sentences[:3]).strip()
    if not answer.endswith("."):
        answer += "."
    return answer

def format_citations(chunks):
    citations, seen = [], set()
    for c in chunks:
        meta = c["metadata"]
        key  = (meta.get("document_name", ""), str(meta.get("page_number", "")))
        if key in seen:
            continue
        seen.add(key)
        snippet = c["text"][:200].replace("\n", " ").strip()
        if len(c["text"]) > 200:
            snippet += "..."
        citations.append({
            "document_name": meta.get("document_name", "Unknown"),
            "page_number":   meta.get("page_number", "?"),
            "snippet":       snippet,
            "conflict":      meta.get("conflict", False),
        })
    return citations

@functools.lru_cache(maxsize=CACHE_SIZE)
def _cached_rag(question, top_k, department, doc_type, year):
    raw = retrieve(question, top_k=top_k, department=department,
                   doc_type=doc_type, year=year)
    if not raw:
        return NOT_FOUND_MSG, []
    chunks = flag_conflicts(prefer_latest(raw))
    answer = generate_answer(question, chunks)
    return answer, format_citations(chunks)

def run_rag(question, top_k=TOP_K, department="", doc_type="", year=""):
    logger.info("RAG query: '%s'", question)
    answer, citations = _cached_rag(question, top_k, department, doc_type, year)
    return {"question": question, "answer": answer, "citations": citations}