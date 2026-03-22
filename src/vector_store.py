import sys, os, logging, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chromadb
from chromadb.config import Settings
from utils.config import CHROMA_DB_DIR, COLLECTION_NAME
logger = logging.getLogger(__name__)

def get_client():
    return chromadb.PersistentClient(path=CHROMA_DB_DIR,
                                     settings=Settings(anonymized_telemetry=False))

def get_or_create_collection(client=None):
    if client is None:
        client = get_client()
    return client.get_or_create_collection(name=COLLECTION_NAME,
                                           metadata={"hnsw:space": "cosine"})

def add_chunks_to_store(chunks):
    col = get_or_create_collection()
    ids, embeddings, documents, metadatas = [], [], [], []
    for chunk in chunks:
        ids.append(str(uuid.uuid4()))
        embeddings.append(chunk["embedding"])
        documents.append(chunk["chunk_text"])
        metadatas.append({k: str(v) for k, v in chunk["metadata"].items()})
    for i in range(0, len(ids), 500):
        col.add(ids=ids[i:i+500], embeddings=embeddings[i:i+500],
                documents=documents[i:i+500], metadatas=metadatas[i:i+500])
    logger.info("Added %d chunks to ChromaDB.", len(ids))

def query_store(query_embedding, top_k=5, filters=None):
    col = get_or_create_collection()
    kwargs = dict(query_embeddings=[query_embedding], n_results=top_k,
                  include=["documents", "metadatas", "distances"])
    if filters:
        kwargs["where"] = filters
    results = col.query(**kwargs)
    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({"text": doc, "metadata": meta, "score": round(1 - dist, 4)})
    return hits

def reset_collection():
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    get_or_create_collection(client)
    logger.info("Collection reset.")

def collection_count():
    return get_or_create_collection().count()
