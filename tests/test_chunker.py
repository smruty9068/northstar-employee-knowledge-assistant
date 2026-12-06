def test_chunk_ids_are_stable():

    from langchain_core.documents import Document
    from northstar_assistant.ingestion.chunker import split_documents

    document = Document(
        page_content="Northstar travel policy. " * 50,
        metadata={
            "source": "travel_policy.md",
            "title": "Travel Policy",
            "version": "1.0",
            "effective_date": "2026-01-01"
        }
    )

    first_run = split_documents([document])
    second_run = split_documents([document])

    first_ids = [
        chunk.metadata["chunk_id"]
        for chunk in first_run
    ]

    second_ids = [
        chunk.metadata["chunk_id"]
        for chunk in second_run
    ]

    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))
def test_chunking_preserves_source_metadata():

    from langchain_core.documents import Document
    from northstar_assistant.ingestion.chunker import split_documents

    document = Document(
        page_content="Northstar annual leave policy. " * 50,
        metadata={
            "source": "leave_policy.md",
            "title": "Annual Leave Policy",
            "version": "1.0",
            "effective_date": "2026-01-01"
        }
    )

    chunks = split_documents([document])

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk.metadata["source"] == "leave_policy.md"
        assert chunk.metadata["title"] == "Annual Leave Policy"
        assert chunk.metadata["version"] == "1.0"
        assert chunk.metadata["effective_date"] == "2026-01-01"
        assert "chunk_id" in chunk.metadata