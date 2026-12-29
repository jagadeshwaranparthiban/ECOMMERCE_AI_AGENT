import re
from typing import Any, Type
from urllib.parse import quote
import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def format_user_response(user: dict[str, Any]) -> str:
    """Format a UserResponseDto dictionary into a readable tool output."""
    return (
        f"User ID: {user.get('userId')}\n"
        f"Username: {user.get('userName')}\n"
        f"Email: {user.get('email')}\n"
        f"Status: {user.get('status')}\n"
        f"Verified: {user.get('verified')}\n"
        f"Created At: {user.get('createdAt')}\n"
        f"Updated At: {user.get('updatedAt')}"
    )


def handle_user_http_error(
    action: str,
    status_code: int,
    details: str,
    not_found_message: str | None = None,
) -> str:
    """Return a consistent error message for user service HTTP error status codes."""
    if status_code == 401:
        return f"{action} failed: authentication is invalid or expired."
    if status_code == 403:
        return f"{action} failed: you are not authorized to perform this operation."
    if status_code == 404:
        return not_found_message or f"{action} failed: user was not found."
    if status_code in (400, 409):
        return f"{action} failed.\nDetails: {details}"
    return f"{action} failed. HTTP status: {status_code}. Details: {details}"


class EmptyUserInput(BaseModel):
    pass


class GetMyProfileTool(BaseTool):
    name: str = "get_my_profile"
    description: str = """
    Retrieves the currently authenticated user's own profile.

    Use this tool whenever an authenticated user or administrator asks
    to view their own profile or account details.
    """
    args_schema: Type[BaseModel] = EmptyUserInput

    access_token: str = Field(exclude=True, repr=False)
    kong_base_url: str = Field(default="http://localhost:8000", exclude=True, repr=False)

    def _run(self) -> str:
        url = f"{self.kong_base_url.rstrip('/')}/api/users/me"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
        }
        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.get(url, headers=headers)

            if response.status_code == 200:
                return format_user_response(response.json())

            return handle_user_http_error(
                "Profile retrieval",
                response.status_code,
                response.text,
            )
        except httpx.TimeoutException:
            return "Profile retrieval failed: the user service timed out."
        except httpx.RequestError as exc:
            return f"Profile retrieval failed because the user service could not be reached.\nError: {exc}"
        except Exception as exc:
            return f"An unexpected error occurred while retrieving profile: {exc}"


class GetUserByIdInput(BaseModel):
    user_id: str = Field(description="Unique ID of the user to retrieve.")


class GetUserByIdTool(BaseTool):
    name: str = "get_user_by_id"
    description: str = """
    Retrieves a user profile by user ID.

    Administrators can retrieve any user's profile by ID.
    Normal authenticated users may only retrieve their own user ID;
    attempts to fetch another user's profile are denied.
    """
    args_schema: Type[BaseModel] = GetUserByIdInput

    access_token: str = Field(exclude=True, repr=False)
    kong_base_url: str = Field(default="http://localhost:8000", exclude=True, repr=False)
    current_user_id: str | None = Field(default=None, exclude=True, repr=False)
    is_admin: bool = Field(default=False, exclude=True, repr=False)

    def _run(self, user_id: str) -> str:
        user_id = user_id.strip()
        if not user_id:
            return "User lookup failed: user ID cannot be empty."

        if not self.is_admin and (not self.current_user_id or user_id != self.current_user_id):
            return (
                "User lookup failed: normal users are not authorized "
                "to retrieve another user's profile."
            )

        encoded_id = quote(user_id, safe="")
        url = f"{self.kong_base_url.rstrip('/')}/api/users/{encoded_id}"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
        }

        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.get(url, headers=headers)

            if response.status_code == 200:
                return format_user_response(response.json())

            return handle_user_http_error(
                "User lookup",
                response.status_code,
                response.text,
                not_found_message=f"User lookup failed: user '{user_id}' was not found.",
            )
        except httpx.TimeoutException:
            return "User lookup failed: the user service timed out."
        except httpx.RequestError as exc:
            return f"User lookup failed because the user service could not be reached.\nError: {exc}"
        except Exception as exc:
            return f"An unexpected error occurred while retrieving the user: {exc}"


class UpdateMyProfileInput(BaseModel):
    email: str = Field(
        description="Updated email address for the authenticated user (max 255 characters)."
    )


class UpdateMyProfileTool(BaseTool):
    name: str = "update_my_profile"
    description: str = """
    Updates the currently authenticated user's profile email address.

    Required inputs:
    - email: Valid, non-empty email address (at most 255 characters)
    """
    args_schema: Type[BaseModel] = UpdateMyProfileInput

    access_token: str = Field(exclude=True, repr=False)
    kong_base_url: str = Field(default="http://localhost:8000", exclude=True, repr=False)

    def _run(self, email: str) -> str:
        email = email.strip()
        if not email:
            return "Profile update failed: email cannot be empty."
        if len(email) > 255:
            return "Profile update failed: email cannot exceed 255 characters."
        if not _EMAIL_PATTERN.fullmatch(email):
            return "Profile update failed: invalid email format."

        url = f"{self.kong_base_url.rstrip('/')}/api/users/me"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.patch(
                    url,
                    json={"email": email},
                    headers=headers,
                )

            if response.status_code == 200:
                return "Profile updated successfully.\n" + format_user_response(response.json())

            return handle_user_http_error(
                "Profile update",
                response.status_code,
                response.text,
            )
        except httpx.TimeoutException:
            return "Profile update failed: the user service timed out."
        except httpx.RequestError as exc:
            return f"Profile update failed because the user service could not be reached.\nError: {exc}"
        except Exception as exc:
            return f"An unexpected error occurred while updating profile: {exc}"


def create_user_tools(
    access_token: str | None,
    kong_base_url: str = "http://localhost:8000",
    current_user_id: str | None = None,
    is_admin: bool = False,
) -> list[BaseTool]:
    """Create user self-service and ID-lookup tools for authenticated callers."""
    if not access_token:
        return []

    return [
        GetMyProfileTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        ),
        GetUserByIdTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
            current_user_id=current_user_id,
            is_admin=is_admin,
        ),
        UpdateMyProfileTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        ),
    ]
