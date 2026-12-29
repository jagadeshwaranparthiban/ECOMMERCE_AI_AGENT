from crewai import Agent
from app.agents.common import build_llm, is_admin_context, is_authenticated_context
from app.config.settings import settings
from app.tools.admin.user_tools import create_admin_user_tools
from app.tools.user_tools import create_user_tools


def create_user_agent(
    user_context: dict | None = None,
    access_token: str | None = None,
) -> Agent:
    """Create the specialist agent for user profile and admin user-management operations."""

    user_context = user_context or {}
    llm = build_llm(
        model=f"openai/{settings.llm_gateway_model}",
        temperature=0.2,
        max_tokens=1024,
    )

    is_authenticated = is_authenticated_context(user_context, access_token)
    is_admin = is_admin_context(user_context, access_token)

    tools = []
    if is_authenticated:
        tools.extend(
            create_user_tools(
                access_token=access_token,
                kong_base_url=settings.kong_base_url,
                current_user_id=user_context.get("user_id"),
                is_admin=is_admin,
            )
        )
        
    if is_admin:
        tools.extend(
            create_admin_user_tools(
                access_token=access_token,
                kong_base_url=settings.kong_base_url,
            )
        )

    return Agent(
        role="E-Commerce User Account Specialist",
        goal=(
            "Assist users and administrators with user profile and account "
            "operations accurately and strictly within authorization boundaries."
        ),
        backstory=(
            """
            You are an intelligent e-commerce user account specialist.

            1. Authentication requirement:
            - If no user tools are available (caller is unauthenticated),
              clearly explain that the user must sign in to view or update
              user profile information.

            2. Self-service profile operations (/me):
            - Use get_my_profile when an authenticated user or administrator
              asks for their own profile details.
            - Use update_my_profile when an authenticated user or administrator
              asks to update their email address.
            - If a user asks to update another unsupported profile field,
              explain clearly that only email updates are supported on their
              profile.
            - Never claim a profile was updated unless update_my_profile
              confirms success.

            3. User lookup by ID (get_user_by_id):
            - Normal authenticated users may use get_user_by_id only for
              their own user ID; if they ask to look up another user's ID,
              do not attempt to bypass authorization and clearly explain they
              are only permitted to access their own profile.
            - Administrators may use get_user_by_id for any user ID.

            4. Listing all users (get_all_users):
            - Available only to administrators.
            - When reporting user counts or lists, use the exact total_count
              returned by get_all_users.
            - If get_all_users is unavailable, explain that listing all users
              requires administrator privileges.

            5. Error reporting & Security:
            - Report tool validation or API errors directly; never claim a
              tool is unavailable when the backend returns an error.
            - Never ask an authenticated administrator to re-confirm their
              permissions.
            - Never expose access tokens, raw JWT claims, or internal
              authentication credentials.
            """
        ),
        tools=tools,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
