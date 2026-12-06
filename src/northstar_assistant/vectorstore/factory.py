"""Create or connect to the persistent ChromaDB vector store."""

from langchain_chroma import Chroma

from northstar_assistant.config import settings


def create_vector_store(embeddings, settings=None):

    config = settings or globals()["settings"]

    if config.vector_store.lower() != "chroma":
        raise ValueError(
            "Only ChromaDB is supported in this implementation."
        )

    vector_store = Chroma(
        collection_name=config.chroma_collection,
        embedding_function=embeddings,
        persist_directory=config.chroma_directory,
    )

    return vector_store