import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.loaders import load_directory
from utils.config import DATA_DIR, LOG_FILE, LOG_LEVEL
from src.chunking import chunk_documents
from src.embeddings import embed_chunks
from src.vector_store import add_chunks_to_store, reset_collection, collection_count
from src.keyword_search import build_index

os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOG_FILE, encoding="utf-8")])
logger = logging.getLogger(__name__)

def ingest(data_dir=DATA_DIR, reset=False):
    logger.info("Starting ingestion from: %s", data_dir)
    if reset:
        reset_collection()
    documents = load_directory(data_dir)
    if not documents:
        logger.warning("No documents found in '%s'", data_dir)
        return
    chunks = chunk_documents(documents)
    chunks = embed_chunks(chunks)
    add_chunks_to_store(chunks)
    build_index(chunks)
    logger.info("Keyword index built.")
    logger.info("Done. Total chunks in store: %d", collection_count())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, reset=args.reset)
