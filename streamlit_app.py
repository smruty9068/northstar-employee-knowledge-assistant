"""Streamlit frontend for Northstar Employee Knowledge Assistant."""

import uuid

import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/chat"


# Page configuration
st.set_page_config(
    page_title="Northstar Knowledge Assistant",
    page_icon="📚",
    layout="centered",
)


# Title
st.title("📚 Northstar Employee Knowledge Assistant")

st.caption(
    "Ask questions about Northstar's synthetic employee policies."
)


# Initialize conversation ID
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())


# Initialize chat messages
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.header("Conversation")

    st.write(
        f"Session ID: {st.session_state.conversation_id}"
    )

    if st.button("New Conversation"):

        st.session_state.conversation_id = str(uuid.uuid4())

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.info(
        "This assistant answers questions using "
        "Northstar's synthetic policy documents."
    )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input(
    "Ask a question about Northstar policies..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Searching policy documents..."):

            try:

                response = requests.post(
                    API_URL,
                    json={
                        "question": question,
                        "conversation_id": (
                            st.session_state.conversation_id
                        ),
                    },
                    timeout=120,
                )

                response.raise_for_status()

                data = response.json()

                answer = data["answer"]

            except requests.exceptions.RequestException:

                answer = (
                    "Unable to connect to the Northstar API. "
                    "Please check that FastAPI is running."
                )

            st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })