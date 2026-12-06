"""Command-line interface for Northstar Employee Knowledge Assistant."""

import argparse
import uuid

from northstar_assistant.services.chat_service import ChatService


def main():

    parser = argparse.ArgumentParser(
        description="Northstar Employee Knowledge Assistant"
    )

    parser.add_argument(
        "--conversation-id",
        type=str,
        default=None,
        help="Conversation session ID"
    )

    args = parser.parse_args()

    conversation_id = args.conversation_id or str(uuid.uuid4())

    print("\n====================================")
    print(" NORTHSTAR EMPLOYEE KNOWLEDGE ASSISTANT")
    print("====================================")

    print(f"\nConversation ID: {conversation_id}")
    print("Type 'exit' to quit.\n")

    assistant = ChatService()

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break

        if not question:
            continue

        try:

            response = assistant.ask(
                question=question,
                conversation_id=conversation_id
            )

            print(f"\nAssistant: {response}\n")

        except Exception as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()