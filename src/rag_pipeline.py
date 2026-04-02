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
    
    Also validates relevance: if answer has too little keyword overlap with question,
    returns NOT_FOUND_MSG instead of an irrelevant answer.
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

    # If query asks about subjects, prefer chunks mentioning 'subject(s)'.
    if "subject" in question.lower():
        subject_chunks = [c for c in chunks if "subject" in c["text"].lower()]
        if subject_chunks:
            # pick best subject chunk by keyword overlap
            best_subject = None
            best_subject_score = -1
            for chunk in subject_chunks:
                words = set(chunk["text"].lower().split())
                overlap = len(question_words & words)
                if overlap > best_subject_score:
                    best_subject_score = overlap
                    best_subject = chunk
            if best_subject:
                best_chunk = best_subject

    # Return a clean excerpt from the best matching chunk
    text = best_chunk["text"].strip()
    # Try to find the most relevant sentence
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20]
    if not sentences:
        answer_text = text[:400]
    else:
        # Score sentences by keyword overlap
        best_sentences = sorted(
            sentences,
            key=lambda s: len(set(s.lower().split()) & question_words),
            reverse=True
        )
        # Return top 2-3 most relevant sentences
        answer_text = ". ".join(best_sentences[:3]).strip()
        if not answer_text.endswith("."):
            answer_text += "."
    
    # ── Relevance validation: if answer has very little overlap with question, reject it ──
    answer_words = set(answer_text.lower().split())
    relevance_overlap = len(question_words & answer_words)
    
    # For queries with key intent words (subject, exam, fee, etc.), enforce minimum relevance
    intent_keywords = {"subject", "exam", "fee", "placement", "attendance", "library", "hostel", "scholarship"}
    query_has_intent = any(kw in question.lower() for kw in intent_keywords)
    
    if query_has_intent and relevance_overlap < 2:
        # Not enough keyword match; answer is likely irrelevant
        return NOT_FOUND_MSG
    
    return answer_text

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