from decimal import Decimal
from typing import Type
import httpx
from pydantic import BaseModel, Field
from crewai.tools import BaseTool


class CreateProductInput(BaseModel):
    name: str = Field(
        description="Name of the product to create."
    )

    description: str = Field(
        description="Detailed description of the product."
    )

    category: str = Field(
        description=(
            "Product category. Must be a valid category "
            "supported by the product catalog."
        )
    )

    price: Decimal = Field(
        gt=0,
        description="Product price. Must be greater than zero."
    )



class CreateProductTool(BaseTool):

    name: str = "create_product"

    description: str = (
        "Creates a new product in the e-commerce catalog. "
        "This operation is restricted to administrators. "
        "Use this tool only when an authorized administrator "
        "explicitly requests product creation."
    )

    args_schema: Type[BaseModel] = CreateProductInput

    # Internal credential. Not part of the LLM input schema.
    access_token: str = Field(
        exclude=True,
        repr=False,
    )

    kong_base_url: str = Field(
        default="http://localhost:8000",
        exclude=True,
        repr=False,
    )

    def _run(
        self,
        name: str,
        description: str,
        category: str,
        price: Decimal,
    ) -> str:

        name = name.strip()
        description = description.strip()
        category = category.strip()

        if not name:
            return "Product creation failed: product name cannot be empty."

        if not description:
            return "Product creation failed: description cannot be empty."

        if not category:
            return "Product creation failed: category cannot be empty."

        if price <= 0:
            return "Product creation failed: price must be positive."


        url = f"{self.kong_base_url.rstrip('/')}/api/products/command/add"

        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

        payload = {
            "name": name,
            "description": description,
            "category": category,
            "price": str(price),
        }


        try:
            print("JWT present:", bool(self.access_token))
            print("JWT length:", len(self.access_token))
            print("JWT prefix:", self.access_token[:15])

            print("Request URL:", url)
            print("Authorization header present:", "Authorization" in headers)
            
            with httpx.Client(timeout=10.0) as client:
                response = client.post(
                    url,
                    json=payload,
                    headers=headers,
                )

            if response.status_code in (200, 201):
                product = response.json()

                return (
                    "Product created successfully.\n"
                    f"Product ID: {product.get('productId')}\n"
                    f"Name: {product.get('name')}\n"
                    f"Category: {product.get('category')}\n"
                    f"Price: {product.get('price')}"
                )

            if response.status_code == 401:
                return (
                    "Product creation failed: "
                    "authentication is invalid or expired."
                )

            if response.status_code == 403:
                return (
                    "Product creation failed: "
                    "administrator privileges are required."
                )

            if response.status_code == 400:
                return (
                    "Product creation failed because the "
                    "provided product data is invalid.\n"
                    f"Details: {response.text}"
                )

            return (
                f"Product creation failed. "
                f"HTTP status: {response.status_code}. "
                f"Details: {response.text}"
            )

        except httpx.TimeoutException:
            return (
                "Product creation failed: "
                "the product service timed out."
            )

        except httpx.RequestError as exc:
            return (
                "Product creation failed because the "
                "product service could not be reached.\n"
                f"Error: {str(exc)}"
            )

        except Exception as exc:
            return (
                "An unexpected error occurred while "
                f"creating the product: {str(exc)}"
            )


def create_admin_product_tools(
    access_token: str | None,
    kong_base_url: str = "http://localhost:8000",
) -> list[BaseTool]:

    if not access_token:
        return []

    return [
        CreateProductTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        )
    ]
