
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
OUTPUT_DIR = BASE_DIR / "outputs"

for directory in (
    UPLOAD_DIR,
    PROCESSED_DIR,
    VECTOR_STORE_DIR,
    OUTPUT_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://localhost:11434"
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Embeddings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
)

# Retrieval and chunking
TOP_K = int(os.getenv("TOP_K", "8"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Application limits
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "100"))
MAX_CONVERSATION_TURNS = int(
    os.getenv("MAX_CONVERSATION_TURNS", "10")
)

# Optional asynchronous processing
REDIS_URL = os.getenv(
    "REDIS_URL", "redis://localhost:6379/0"
)

# Validation
if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be positive.")

if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

if TOP_K <= 0:
    raise ValueError("TOP_K must be positive.")

if MAX_FILE_SIZE_MB <= 0:
    raise ValueError("MAX_FILE_SIZE_MB must be positive.")
if MAX_CONVERSATION_TURNS <= 0:
    raise ValueError("MAX_CONVERSATION_TURNS must be positive.")

if LLM_PROVIDER not in {"gemini", "ollama"}:
    raise ValueError(
        "LLM_PROVIDER must be either 'gemini' or 'ollama'."
    )
