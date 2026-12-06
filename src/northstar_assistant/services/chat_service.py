"""Chat service connecting retrieval, Gemini and conversation memory."""

from langchain_google_genai import ChatGoogleGenerativeAI

from northstar_assistant.config import settings
from northstar_assistant.retrieval.retriever import create_retriever
from northstar_assistant.chains.rag_chain import build_rag_chain


class ChatService:

    def __init__(self):

        self.retriever = create_retriever()

        self.chat_model = ChatGoogleGenerativeAI(
            model=settings.chat_model
        )

        self.chain = build_rag_chain(
            self.retriever,
            self.chat_model
        )

    def ask(self, question: str, conversation_id: str):

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not conversation_id.strip():
            raise ValueError("Conversation ID cannot be empty")

        response = self.chain.invoke(
            {"question": question},
            config={
                "configurable": {
                    "session_id": conversation_id
                }
            }
        )

        return response