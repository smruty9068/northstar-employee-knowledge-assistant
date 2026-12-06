"""Orchestrate load, split, embed and upsert safely."""

from northstar_assistant.config import settings
from northstar_assistant.ingestion.loader import load_knowledge_base
from northstar_assistant.ingestion.chunker import split_documents
from northstar_assistant.vectorstore.embeddings import create_embeddings
from northstar_assistant.vectorstore.factory import create_vector_store


def ingest():

    # Step 1: Load Markdown documents
    print("Loading documents...")

    documents = load_knowledge_base(settings.knowledge_base_dir)

    print(f"Documents loaded: {len(documents)}")

    if not documents:
        raise ValueError("No Markdown documents found.")

    # Step 2: Split documents into chunks
    print("Splitting documents...")

    chunks = split_documents(documents)

    print(f"Chunks generated: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks generated.")

    # Step 3: Initialize Gemini embeddings
    print("Initializing Gemini embeddings...")

    embeddings = create_embeddings()

    # Step 4: Connect to persistent ChromaDB
    print("Connecting to ChromaDB...")

    vector_store = create_vector_store(embeddings)

    # Step 5: Retrieve existing chunk IDs
    existing_data = vector_store.get(include=[])

    existing_ids = set(existing_data["ids"])

    # Step 6: Identify new chunks
    new_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata["chunk_id"] not in existing_ids
    ]

    # Step 7: Insert new chunks
    if new_chunks:

        print(f"Inserting {len(new_chunks)} new chunks...")

        vector_store.add_documents(
            documents=new_chunks,
            ids=[
                chunk.metadata["chunk_id"]
                for chunk in new_chunks
            ],
        )

    else:
        print("No new chunks to insert.")

    # Step 8: Verify stored chunks
    total = vector_store._collection.count()

    print(f"Total stored chunks: {total}")

    print("Ingestion completed successfully!")


if __name__ == "__main__":
    ingest()