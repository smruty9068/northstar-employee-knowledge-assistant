"""Discover and load Markdown files, preserving source metadata."""

from pathlib import Path
import re

from langchain_core.documents import Document


def load_knowledge_base(directory):

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {directory}"
        )

    documents = []

    for file_path in sorted(directory.rglob("*.md")):

        content = file_path.read_text(encoding="utf-8-sig")

        if not content.strip():
            continue

        title_match = re.search(
            r"^#\s+(.+)$",
            content,
            re.MULTILINE
        )

        title = (
            title_match.group(1).strip()
            if title_match
            else file_path.stem
        )

        version_match = re.search(
            r"(?im)^\s*(?:\*\*)?version(?:\*\*)?\s*:\s*(.+)$",
            content
        )

        date_match = re.search(
            r"(?im)^\s*(?:\*\*)?effective\s+date(?:\*\*)?\s*:\s*(.+)$",
            content
        )

        metadata = {
            "source": file_path.as_posix(),
            "title": title,
            "version": (
                version_match.group(1).strip()
                if version_match
                else "unknown"
            ),
            "effective_date": (
                date_match.group(1).strip()
                if date_match
                else "unknown"
            ),
        }

        document = Document(
            page_content=content,
            metadata=metadata
        )

        documents.append(document)

    return documents