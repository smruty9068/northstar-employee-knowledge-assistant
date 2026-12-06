"""Create Gemini embeddings with retry handling."""

import time

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError

from northstar_assistant.config import settings


class RetryEmbeddings(GoogleGenerativeAIEmbeddings):

    def embed_query(self, text, **kwargs):

        max_retries = 3

        for attempt in range(max_retries):

            try:
                return super().embed_query(text, **kwargs)

            except GoogleGenerativeAIError as error:

                message = str(error)

                if not any(
                    code in message
                    for code in ["500", "503", "429"]
                ):
                    raise

                if attempt == max_retries - 1:
                    raise

                wait_time = 2 ** attempt

                print(
                    f"Embedding API temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)


def create_embeddings():

    return RetryEmbeddings(
        model=settings.embedding_model
    )