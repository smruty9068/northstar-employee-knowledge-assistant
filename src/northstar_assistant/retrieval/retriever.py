"""Similarity retrieval with keyword fallback for embedding API failures."""

import re

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from northstar_assistant.config import settings
from northstar_assistant.vectorstore.embeddings import create_embeddings
from northstar_assistant.vectorstore.factory import create_vector_store


def create_retriever():

    embeddings = create_embeddings()
    vector_store = create_vector_store(embeddings)

    similarity_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retrieval_k}
    )

    def retrieve(question):

        try:
            return similarity_retriever.invoke(question)

        except Exception as error:

            message = str(error)

            if not (
                "Error embedding content" in message
                and any(
                    code in message
                    for code in ["500", "503", "429"]
                )
            ):
                raise

            print("Embedding API failed. Using keyword fallback.")

            stored = vector_store.get(
                include=["documents", "metadatas"]
            )

            query_words = set(
                re.findall(r"\b\w+\b", question.lower())
            )

            stopwords = {
                "what", "which", "where", "when", "why",
                "how", "the", "is", "are", "a", "an",
                "of", "for", "to", "in", "and", "about",
                "that", "does", "do", "me", "it"
            }

            query_words -= stopwords

            results = []

            for text, metadata in zip(
                stored["documents"],
                stored["metadatas"]
            ):

                document_words = set(
                    re.findall(r"\b\w+\b", text.lower())
                )

                score = len(query_words & document_words)

                if score > 0:
                    results.append(
                        (
                            score,
                            Document(
                                page_content=text,
                                metadata=metadata or {}
                            )
                        )
                    )

            results.sort(
                key=lambda item: item[0],
                reverse=True
            )

            return [
                document
                for score, document in results[:settings.retrieval_k]
            ]

    return RunnableLambda(retrieve)