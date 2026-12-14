import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.database.dependencies import get_db
from app.repositories.conversation_repository import (
    claim_anonymous_conversations,
    create_conversation,
    get_conversation,
    get_conversation_history,
    save_message,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.agent_service import AgentService
from app.services.bulk_upload_service import (
    BulkCsvValidationError,
    format_staged_upload_context,
    parse_and_validate_products_csv,
    save_staged_bulk_upload,
)

security = HTTPBearer(auto_error=False)

router = APIRouter(
    prefix="/api/ai",
    tags=["AI Agent"]
)

agent_service = AgentService()
logger = logging.getLogger(__name__)


async def _parse_chat_submission(
    request: Request,
) -> tuple[ChatRequest, tuple[str, bytes] | None]:
    content_type = (request.headers.get("content-type") or "").lower()

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        try:
            raw_message = form.get("message")
            raw_conversation_id = form.get("conversation_id")

            if not isinstance(raw_message, str):
                raise HTTPException(
                    status_code=422,
                    detail="Form field 'message' is required and must be a string.",
                )

            conv_id_value = (
                raw_conversation_id.strip()
                if isinstance(raw_conversation_id, str) and raw_conversation_id.strip()
                else None
            )

            try:
                chat_request = ChatRequest(
                    conversation_id=conv_id_value,
                    message=raw_message,
                )
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc

            uploaded = form.get("file")
            uploaded_file: tuple[str, bytes] | None = None
            if uploaded is not None and getattr(uploaded, "filename", None):
                filename = str(uploaded.filename).strip()
                if filename:
                    if not filename.lower().endswith(".csv"):
                        raise HTTPException(
                            status_code=400,
                            detail="Only .csv files are supported for bulk product upload.",
                        )
                    file_bytes = await uploaded.read()
                    uploaded_file = (filename, file_bytes)

            return chat_request, uploaded_file
        finally:
            await form.close()

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc

    try:
        chat_request = ChatRequest.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    return chat_request, None


def _run_chat_turn(
    *,
    db: Session,
    chat_request: ChatRequest,
    uploaded_file: tuple[str, bytes] | None,
    anonymous_session_id: UUID,
    user_id: str | None,
    user_role: str | None,
    access_token: str | None,
    is_authenticated: bool,
) -> tuple[UUID, str]:
    if chat_request.conversation_id is None:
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
            conversation_id=chat_request.conversation_id,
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
            limit=20,
        )

    effective_message = chat_request.message
    if uploaded_file is not None:
        filename, raw_bytes = uploaded_file
        try:
            parse_result = parse_and_validate_products_csv(raw_bytes)
            staged = save_staged_bulk_upload(
                filename=filename,
                user_id=str(user_id),
                conversation_id=str(conversation.id),
                parse_result=parse_result,
            )
            upload_note = format_staged_upload_context(staged)
        except BulkCsvValidationError as exc:
            upload_note = f"[BULK_UPLOAD_ERROR filename={filename!r}: {exc}]"

        effective_message = f"{chat_request.message}\n\n{upload_note}"

    save_message(
        db=db,
        conversation_id=conversation.id,
        role="user",
        content=effective_message,
    )

    try:
        ai_response = agent_service.process_message(
            message=effective_message,
            conversation_history=conversation_history,
            access_token=access_token,
            user_context={
                "user_id": user_id,
                "role": user_role,
                "is_authenticated": is_authenticated,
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

    return conversation.id, ai_response


@router.post(
    "/chat",
    response_model=ChatResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": ChatRequest.model_json_schema(),
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["message"],
                        "properties": {
                            "conversation_id": {"type": "string", "format": "uuid"},
                            "message": {"type": "string", "minLength": 1, "maxLength": 4000},
                            "file": {"type": "string", "format": "binary"},
                        },
                    }
                },
            },
        }
    },
)
async def chat(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    session_cookie: str | None = Cookie(
        default=None,
        alias="ai_session_id",
    ),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    current_user: dict | None = Depends(get_current_user),
):
    chat_request, uploaded_file = await _parse_chat_submission(request)

    user_id = current_user["sub"] if current_user else None
    user_role = current_user.get("role") if current_user else None
    access_token = credentials.credentials if credentials else None
    is_authenticated = current_user is not None
    is_admin = is_authenticated and user_role == "ADMIN" and bool(access_token)

    if uploaded_file is not None and not is_admin:
        raise HTTPException(
            status_code=403,
            detail="Administrator privileges are required to upload product CSV files.",
        )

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

    conversation_id, ai_response = await run_in_threadpool(
        _run_chat_turn,
        db=db,
        chat_request=chat_request,
        uploaded_file=uploaded_file,
        anonymous_session_id=anonymous_session_id,
        user_id=user_id,
        user_role=user_role,
        access_token=access_token,
        is_authenticated=is_authenticated,
    )

    return ChatResponse(
        conversation_id=conversation_id,
        response=ai_response,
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