"""Manage conversation-scoped short-term memory."""

from langchain_core.chat_history import InMemoryChatMessageHistory
from northstar_assistant.config import settings


# Store separate histories for each conversation
_sessions = {}


def get_session_history(session_id: str):

    if not session_id:
        raise ValueError("Session ID cannot be empty")

    if session_id not in _sessions:

        _sessions[session_id] = InMemoryChatMessageHistory()

    return _sessions[session_id]


def clear_session_history(session_id: str):

    if session_id in _sessions:
        _sessions[session_id].clear()
        del _sessions[session_id]


def get_recent_history(session_id: str):

    history = get_session_history(session_id)

    return history.messages[-2 * settings.history_window:]