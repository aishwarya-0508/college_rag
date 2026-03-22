import os

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "data")
CHROMA_DB_DIR   = os.path.join(BASE_DIR, "chroma_db")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 100

_LOCAL_MODEL_PATH = os.path.join(BASE_DIR, "models", "all-MiniLM-L6-v2")
EMBEDDING_MODEL   = _LOCAL_MODEL_PATH if os.path.isdir(_LOCAL_MODEL_PATH) \
                    else "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "college_docs"
TOP_K           = 5

USE_OPENAI      = False
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL    = "gpt-3.5-turbo"

# GPT-2 works with text-generation and is small (~500MB)
LOCAL_LLM_MODEL = "gpt2"
MAX_NEW_TOKENS  = 256

CACHE_SIZE      = 128
LOG_LEVEL       = "INFO"
LOG_FILE        = os.path.join(LOG_DIR, "rag_assistant.log")

for _dir in [CHROMA_DB_DIR, LOG_DIR]:
    os.makedirs(_dir, exist_ok=True)