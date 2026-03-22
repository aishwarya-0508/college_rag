import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.embeddings import embed_query
from src.vector_store import query_store
from utils.config import TOP_K
logger = logging.getLogger(__name__)

def build_filter(department="", doc_type="", year=""):
    conditions = []
    if department:
        conditions.append({"department": {"$eq": department}})
    if doc_type:
        conditions.append({"document_type": {"$eq": doc_type.upper()}})
    if year:
        conditions.append({"year": {"$eq": str(year)}})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}

def retrieve(query, top_k=TOP_K, department="", doc_type="", year=""):
    logger.info("Retrieving for: '%s'", query)
    q_embedding = embed_query(query)
    filters = build_filter(department, doc_type, year)
    results = query_store(q_embedding, top_k=top_k, filters=filters)
    logger.info("Retrieved %d chunks", len(results))
    return results
