import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import CHUNK_SIZE, CHUNK_OVERLAP
logger = logging.getLogger(__name__)

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

def chunk_documents(documents):
    all_chunks = []
    for doc in documents:
        text = doc.get("text", "").strip()
        meta = doc.get("metadata", {})
        if not text:
            continue
        for idx, chunk in enumerate(chunk_text(text)):
            all_chunks.append({"chunk_text": chunk, "metadata": {**meta, "chunk_index": idx}})
    logger.info("Total chunks: %d", len(all_chunks))
    return all_chunks
