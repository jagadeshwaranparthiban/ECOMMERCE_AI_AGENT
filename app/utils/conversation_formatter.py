def format_conversation_history(
    history: list[dict[str, str]],
) -> str:

    if not history:
        return "No previous conversation."

    formatted_messages = []

    for message in history:
        role = message["role"].upper()
        content = message["content"]

        formatted_messages.append(
            f"{role}: {content}"
        )

    return "\n\n".join(formatted_messages)