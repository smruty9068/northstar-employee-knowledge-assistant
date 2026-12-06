"""Split documents into chunks while preserving metadata."""

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from northstar_assistant.config import settings


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []

    for document in documents:

        split_docs = splitter.split_documents([document])

        current_section = "General"

        for index, chunk in enumerate(split_docs):

            headings = re.findall(
                r"^#{1,6}\s+(.+)$",
                chunk.page_content,
                re.MULTILINE,
            )

            if headings:
                current_section = headings[-1].strip()

            chunk_id = hashlib.sha256(
                (
                    f"{document.metadata['source']}:"
                    f"{index}:"
                    f"{chunk.page_content}"
                ).encode("utf-8")
            ).hexdigest()

            chunk.metadata.update({
                "section": current_section,
                "chunk_id": chunk_id,
                "chunk_index": index,
            })

            chunks.append(chunk)

    return chunks