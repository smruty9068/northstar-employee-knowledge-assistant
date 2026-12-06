"""Central settings. Extend with typed validation; never hard-code secrets."""
from dataclasses import dataclass
from dotenv import load_dotenv
load_dotenv()
import os
@dataclass
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "google")
    chat_model: str = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    vector_store: str = os.getenv("VECTOR_STORE", "chroma")
    chroma_directory: str = os.getenv("CHROMA_DIRECTORY", "./.chroma")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "northstar_knowledge")
    database_url: str = os.getenv("DATABASE_URL", "")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))
    history_window: int = int(os.getenv("HISTORY_WINDOW", "6"))
    knowledge_base_dir: str = os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")
settings = Settings()
