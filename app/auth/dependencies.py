import os
from functools import lru_cache
from pathlib import Path
import jwt
from fastapi import Depends, HTTPException, status
from jwt.exceptions import InvalidTokenError
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def get_public_key():
    """
    Load RSA public key once and reuse it.
    """

    public_key_path = os.getenv(
        "JWT_PUBLIC_KEY_PATH",
        "jwt-keys/public_key.pem"
    )

    return Path(public_key_path).read_text()


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict | None:
    """
    Validate JWT and return authenticated user's claims.
    """

    try:
        public_key = get_public_key()
        token = (credentials.credentials if credentials is not None else None)

        if token is None:
            return None
        
        payload = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            options={
                "require": ["sub", "exp", "role"]
            }
        )

        user_id = payload.get("sub")
        role = payload.get("role")

        if not user_id or not role:
            raise InvalidTokenError("Missing required claims")

        return {
            **payload,
            "user_id": user_id,
            "role": role,
            "access_token": token
        }

    except InvalidTokenError:

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        )