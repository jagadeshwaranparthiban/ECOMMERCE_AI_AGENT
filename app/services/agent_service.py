from app.flows.admin_chat_flow import AdminChatFlow
from app.flows.customer_chat_flow import CustomerChatFlow


def _is_admin_request(
    user_context: dict | None,
    access_token: str | None,
) -> bool:
    context = user_context or {}
    return (
        context.get("is_authenticated") is True
        and context.get("role") == "ADMIN"
        and bool(access_token)
    )


class AgentService:

    def process_message(
        self,
        message: str,
        conversation_history: list[dict[str, str]],
        access_token: str | None = None,
        user_context: dict | None = None,
    ) -> str:

        flow = (
            AdminChatFlow()
            if _is_admin_request(user_context, access_token)
            else CustomerChatFlow()
        )

        result = flow.kickoff(
            inputs={
                "message": message,
                "conversation_history": conversation_history,
                "access_token": access_token,
                "user_context": user_context or {},
            }
        )

        return str(result)


agent_service = AgentService()

def process_message(
    message: str,
    conversation_history: list[dict[str, str]],
) -> str:

    return agent_service.process_message(
        message=message,
        conversation_history=conversation_history,
    )