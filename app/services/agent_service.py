from app.agents.customer_agent import create_customer_agent
from app.utils.conversation_formatter import format_conversation_history
from app.flows.customer_chat_flow import CustomerChatFlow


class AgentService:

    def process_message(
        self,
        message: str,
        conversation_history: list[dict[str,str]],
        access_token: str | None = None,
        user_context: dict | None = None
    ) -> str:

        flow = CustomerChatFlow()

        result = flow.kickoff(
            inputs={
                "message": message,
                "conversation_history": conversation_history,
                "access_token": access_token,
                "user_context": user_context or {}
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