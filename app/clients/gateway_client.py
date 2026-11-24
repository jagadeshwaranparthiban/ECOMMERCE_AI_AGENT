import httpx


class GatewayClient:

    def __init__(self, jwt_token: str | None = None):
        self.jwt_token = jwt_token
        self.base_url = "http://localhost:8000"
        self.timeout = 10.0

    def get_headers(self):
        headers = {
            "Accept": "application/json"
        }

        if self.jwt_token:
            headers["Authorization"] = f"Bearer {self.jwt_token}"

        return headers

    def get(self, path: str):

        url = f"{self.base_url}{path}"
        try:
            response = httpx.get(
                url,
                headers=self.get_headers(),
                timeout=self.timeout
            )

            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as exc:
            return {
                "error": "Upstream service returned an error",
                "status_code": exc.response.status_code,
                "details": exc.response.text
            }

        except httpx.RequestError as exc:
            return {
                "error": "Failed to communicate with API Gateway",
                "details": str(exc)
            }