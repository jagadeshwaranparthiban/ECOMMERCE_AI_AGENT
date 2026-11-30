import uuid
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.conversation import Conversation
from app.models.message import Message
from datetime import datetime, timezone
from sqlalchemy import update


def create_conversation(
    db: Session,
    user_id: str | None = None,
    anonymous_session_id: uuid.UUID | None = None,
) -> Conversation:
    
    if user_id is not None:
        conversation = Conversation(
            user_id=user_id,
        )

    else:
        conversation = Conversation(
            anonymous_session_id=anonymous_session_id,
        )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation


def get_conversation(
    db: Session,
    conversation_id: uuid.UUID,
    anonymous_session_id: uuid.UUID = None,
    user_id: str = None
) -> Conversation | None:
    
    query = db.query(Conversation).filter(Conversation.id == conversation_id)

    if user_id is not None:
        query = query.filter(Conversation.user_id == user_id)

    elif anonymous_session_id is not None:
        query = query.filter(
            Conversation.user_id.is_(None),
            Conversation.anonymous_session_id == anonymous_session_id
        )

    else:
        return None
    
    return query.first()


def save_message(
    db: Session,
    conversation_id: uuid.UUID,
    role: str,
    content: str,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
    )

    db.add(message)

    db.execute(
        update(Conversation)
        .where(Conversation.id == conversation_id)
        .values(updated_at=datetime.now(timezone.utc))
    )
    db.commit()
    db.refresh(message)

    return message


def get_recent_messages(
    db: Session,
    conversation_id: uuid.UUID,
    limit: int = 20,
) -> list[Message]:
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )

    messages = list(db.scalars(statement).all())

    # Query retrieves newest first. Reverse to chronological order.
    messages.reverse()

    return messages

def get_conversation_history(
    db: Session,
    conversation_id: uuid.UUID,
    limit: int = 20,
) -> list[dict[str, str]]:
    statement = (
        select(Message.role, Message.content)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )

    messages = db.execute(statement).all()

    # Convert to chronological order
    messages.reverse()

    return [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in messages
    ]

def claim_anonymous_conversations(
    db: Session,
    anonymous_session_id,
    user_id
) -> int:

    result = db.execute(
        update(Conversation)
        .where(
            Conversation.anonymous_session_id == anonymous_session_id,
            Conversation.user_id.is_(None)
        )
        .values(
            user_id=user_id,
            anonymous_session_id=None
        )
    )

    db.commit()

    return result.rowcount or 0

