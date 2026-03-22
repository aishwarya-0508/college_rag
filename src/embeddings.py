import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from functools import lru_cache
from utils.config import EMBEDDING_MODEL
logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    return SentenceTransformer(EMBEDDING_MODEL)

def embed_texts(texts):
    if not texts:
        return []
    return get_embedding_model().encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()

def embed_query(query):
    return embed_texts([query])[0]

def embed_chunks(chunks):
    texts = [c["chunk_text"] for c in chunks]
    logger.info("Embedding %d chunks...", len(texts))
    vectors = embed_texts(texts)
    for chunk, vec in zip(chunks, vectors):
        chunk["embedding"] = vec
    return chunks
