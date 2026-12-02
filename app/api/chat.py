import uuid

from fastapi import APIRouter, Depends, HTTPException, Cookie, Response
from uuid import UUID, uuid4
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.database.dependencies import get_db
from app.auth.dependencies import get_current_user

from app.repositories.conversation_repository import (
    create_conversation,
    get_conversation,
    save_message,
    get_recent_messages,
    get_conversation_history,
    claim_anonymous_conversations
)
from app.services.agent_service import AgentService
from app.schemas.chat import ChatRequest, ChatResponse
import logging
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer(auto_error=False)

router = APIRouter(
    prefix="/api/ai",
    tags=["AI Agent"]
)

agent_service = AgentService()
logger = logging.getLogger(__name__)


@router.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest, 
    response: Response,
    db: Session = Depends(get_db),
    session_cookie: str | None = Cookie(
        default=None,
        alias="ai_session_id",
    ),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    current_user: dict | None = Depends(get_current_user)
):

    try:
        anonymous_session_id = (
            UUID(session_cookie)
            if session_cookie
            else uuid4()
        )

    except ValueError:
        # Invalid cookie: establish a new identity.
        anonymous_session_id = uuid4()

    # Issue/refresh session cookie
    response.set_cookie(
        key="ai_session_id",
        value=str(anonymous_session_id),
        httponly=True,
        secure=False,  # True in HTTPS production
        samesite="lax",
        max_age=60 * 60 * 24 * 30,  # 30 days
        path="/",
    )

    user_id = current_user["sub"] if current_user else None
    user_role = current_user.get("role") if current_user else None
    access_token = credentials.credentials if credentials else None

    if request.conversation_id is None:
        if user_id:
            conversation = create_conversation(
                db=db,
                user_id=user_id,
            )
        else:
            conversation = create_conversation(
                db=db,
                anonymous_session_id=anonymous_session_id,
            )

        conversation_history = []

    else:
        conversation = get_conversation(
            db=db,
            conversation_id=request.conversation_id,
            user_id=user_id,
            anonymous_session_id=anonymous_session_id,
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        conversation_history = get_conversation_history(
            db=db,
            conversation_id=conversation.id,
            limit=20
        )

    save_message(
        db=db,
        conversation_id=conversation.id,
        role="user",
        content=request.message,
    )

    try:
        ai_response = agent_service.process_message(
            message=request.message,
            conversation_history=conversation_history,
            access_token=access_token,
            user_context={
                "user_id": user_id,
                "role": user_role,
                "is_authenticated": current_user is not None,
            },
        )

    except Exception:
        logger.exception(
            "AI response generation failed. "
            "Conversation ID: %s",
            conversation.id,
        )

        raise HTTPException(
            status_code=502,
            detail="The AI assistant is temporarily unable to respond. Please try again.",
        )

    save_message(
        db=db,
        conversation_id=conversation.id,
        role="assistant",
        content=ai_response,
    )

    return ChatResponse(
        conversation_id=conversation.id,
        response=ai_response
    )



@router.post("/conversations/claim")
def claim_conversations(
    response: Response,
    db: Session = Depends(get_db),
    current_user: dict | None = Depends(get_current_user),
    anonymous_session_id: UUID | None = Cookie(
        default=None,
        alias="ai_session_id"
    )
):

    if current_user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required to claim conversations.",
        )
    
    if anonymous_session_id is None:
        return {
            "message": "No anonymous session found",
            "claimed_conversations": 0
        }

    user_id = current_user["sub"]

    claimed_count = claim_anonymous_conversations(
        db=db,
        anonymous_session_id=anonymous_session_id,
        user_id=user_id
    )

    # Remove the anonymous session cookie after successful claim
    response.delete_cookie(
        key="ai_session_id",
        path="/"
    )

    return {
        "message": "Anonymous conversations successfully claimed",
        "claimed_conversations": claimed_count
    }