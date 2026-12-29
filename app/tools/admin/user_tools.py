import json
from typing import Type
import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from app.tools.user_tools import EmptyUserInput, handle_user_http_error


class GetAllUsersTool(BaseTool):
    name: str = "get_all_users"
    description: str = """
    Retrieves all registered users along with the exact total_count.

    Use this tool only when an authorized administrator requests
    listing users, checking user counts, or viewing all accounts.
    """
    args_schema: Type[BaseModel] = EmptyUserInput

    access_token: str = Field(exclude=True, repr=False)
    kong_base_url: str = Field(default="http://localhost:8000", exclude=True, repr=False)

    def _run(self) -> str:
        url = f"{self.kong_base_url.rstrip('/')}/api/users/all"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
        }

        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.get(url, headers=headers)

            if response.status_code == 200:
                data = response.json()
                if isinstance(data, list):
                    return json.dumps(
                        {
                            "total_count": len(data),
                            "users": data,
                        },
                        default=str,
                    )
                return json.dumps(data, default=str)

            return handle_user_http_error(
                "User list retrieval",
                response.status_code,
                response.text,
            )
        except httpx.TimeoutException:
            return "User list retrieval failed: the user service timed out."
        except httpx.RequestError as exc:
            return f"User list retrieval failed because the user service could not be reached.\nError: {exc}"
        except Exception as exc:
            return f"An unexpected error occurred while retrieving users: {exc}"


def create_admin_user_tools(
    access_token: str | None,
    kong_base_url: str = "http://localhost:8000",
) -> list[BaseTool]:
    """Create administrator-only user management tools."""
    if not access_token:
        return []

    return [
        GetAllUsersTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        )
    ]
