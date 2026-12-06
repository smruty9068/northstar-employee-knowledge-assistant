"""FastAPI backend for Northstar Employee Knowledge Assistant."""

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from northstar_assistant.services.chat_service import ChatService


chat_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global chat_service
    chat_service = ChatService()
    yield
    chat_service = None


app = FastAPI(
    title="Northstar Employee Knowledge Assistant",
    description="Conversational RAG assistant for synthetic employee policies",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str


@app.get("/")
def home():
    return {
        "message": "Northstar Employee Knowledge Assistant API"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    conversation_id = request.conversation_id or str(uuid4())

    try:
        answer = chat_service.ask(
            question=request.question,
            conversation_id=conversation_id,
        )

        return ChatResponse(
            answer=answer,
            conversation_id=conversation_id,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        print(f"Chat API error: {type(error).__name__}: {error}")

        raise HTTPException(
            status_code=503,
            detail="The assistant is temporarily unavailable.",
        ) from error