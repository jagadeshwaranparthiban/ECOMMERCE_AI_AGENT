from decimal import Decimal
from typing import Type
from urllib.parse import quote
import httpx
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from app.services.bulk_upload_service import (
    delete_staged_bulk_upload,
    load_staged_bulk_upload,
    normalize_product_name,
)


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

    description: str = """
    Creates a new product in the e-commerce catalog.

    Use this tool whenever an authorized administrator requests
    adding or creating a product.

    Required inputs:
    - name: Product name
    - description: Short product description
    - category: Product category (uppercase enum value)
    - price: Product price

    The operation is performed through the product-command
    microservice. Returns the result of the creation operation.
    """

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

        name = normalize_product_name(name)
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
            
            with httpx.Client(timeout=20.0) as client:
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


class UpdateProductInput(BaseModel):
    product_id: int = Field(
        gt=0,
        description="Unique ID of the product to update. Must be greater than zero.",
    )

    name: str | None = Field(
        default=None,
        description="Updated name of the product.",
    )

    description: str | None = Field(
        default=None,
        description="Updated description of the product.",
    )

    category: str | None = Field(
        default=None,
        description=(
            "Updated product category (uppercase enum value supported "
            "by the product catalog)."
        ),
    )

    price: Decimal | None = Field(
        default=None,
        gt=0,
        description="Updated product price. Must be greater than zero.",
    )


class UpdateProductTool(BaseTool):

    name: str = "update_product"

    description: str = """
    Updates an existing product in the e-commerce catalog.

    Use this tool whenever an authorized administrator requests
    updating or modifying an existing product's details.

    Required inputs:
    - product_id: Unique ID of the product to update

    Optional inputs (provide only the fields to change):
    - name: Updated product name
    - description: Updated product description
    - category: Updated product category (uppercase enum value)
    - price: Updated product price (must be greater than zero)

    The operation is performed through the product-command
    microservice. Returns the updated product details.
    """

    args_schema: Type[BaseModel] = UpdateProductInput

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
        product_id: int,
        name: str | None = None,
        description: str | None = None,
        category: str | None = None,
        price: Decimal | None = None,
    ) -> str:

        if product_id <= 0:
            return "Product update failed: product ID must be positive."

        payload: dict[str, str] = {}
        for field_key, label, value in (
            ("name", "product name", name),
            ("description", "description", description),
            ("category", "category", category),
        ):
            if value is not None:
                stripped = value.strip()
                if not stripped:
                    return f"Product update failed: {label} cannot be empty."
                payload[field_key] = (
                    normalize_product_name(stripped)
                    if field_key == "name"
                    else stripped
                )

        if price is not None:
            if price <= 0:
                return "Product update failed: price must be positive."
            payload["price"] = str(price)

        if not payload:
            return (
                "Product update failed: "
                "at least one field (name, description, category, or price) "
                "must be provided."
            )

        base_url = self.kong_base_url.rstrip("/")
        url = f"{base_url}/api/products/command/update/{product_id}"

        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

        try:

            with httpx.Client(timeout=20.0) as client:
                if len(payload) < 4:
                    existing_response = client.get(
                        f"{base_url}/api/products/query/get/{product_id}",
                        headers={"Accept": "application/json"},
                    )

                    if existing_response.status_code == 404:
                        return (
                            "Product update failed: "
                            f"product with ID {product_id} was not found."
                        )

                    if existing_response.status_code != 200:
                        return (
                            "Product update failed: could not retrieve existing "
                            f"product details for ID {product_id}. "
                            f"HTTP status: {existing_response.status_code}. "
                            f"Details: {existing_response.text}"
                        )

                    existing = existing_response.json()
                    full_payload = {
                        "name": payload["name"] if "name" in payload else existing.get("name"),
                        "description": (
                            payload["description"]
                            if "description" in payload
                            else existing.get("description")
                        ),
                        "price": (
                            payload["price"]
                            if "price" in payload
                            else (str(existing["price"]) if existing.get("price") is not None else None)
                        ),
                        "category": (
                            payload["category"]
                            if "category" in payload
                            else existing.get("category")
                        ),
                    }

                    if any(
                        value is None or (isinstance(value, str) and not value.strip())
                        for value in full_payload.values()
                    ):
                        return (
                            "Product update failed: existing product details are "
                            "incomplete and cannot form a full update request."
                        )
                else:
                    full_payload = {
                        "name": payload["name"],
                        "description": payload["description"],
                        "price": payload["price"],
                        "category": payload["category"],
                    }

                response = client.patch(
                    url,
                    json=full_payload,
                    headers=headers,
                )

            if response.status_code == 200:
                product = response.json()

                return (
                    "Product updated successfully.\n"
                    f"Product ID: {product.get('id')}\n"
                    f"Name: {product.get('name')}\n"
                    f"Description: {product.get('description')}\n"
                    f"Category: {product.get('category')}\n"
                    f"Price: {product.get('price')}"
                )

            if response.status_code == 401:
                return (
                    "Product update failed: "
                    "authentication is invalid or expired."
                )

            if response.status_code == 403:
                return (
                    "Product update failed: "
                    "administrator privileges are required."
                )

            if response.status_code == 404:
                return (
                    "Product update failed: "
                    f"product with ID {product_id} was not found."
                )

            if response.status_code == 400:
                return (
                    "Product update failed because the "
                    "provided product data is invalid.\n"
                    f"Details: {response.text}"
                )

            return (
                f"Product update failed. "
                f"HTTP status: {response.status_code}. "
                f"Details: {response.text}"
            )

        except httpx.TimeoutException:
            return (
                "Product update failed: "
                "the product service timed out."
            )

        except httpx.RequestError as exc:
            return (
                "Product update failed because the "
                "product service could not be reached.\n"
                f"Error: {str(exc)}"
            )

        except Exception as exc:
            return (
                "An unexpected error occurred while "
                f"updating the product: {str(exc)}"
            )


class DeleteProductInput(BaseModel):
    name: str = Field(
        description="Name of the product to delete."
    )


class DeleteProductTool(BaseTool):

    name: str = "delete_product"

    description: str = """
    Deletes an existing product from the e-commerce catalog.

    Use this tool ONLY AFTER you have retrieved the product details
    (via get_product_by_id or get_product_by_name), shown them to
    the authorized administrator, and received their explicit
    confirmation to permanently delete the product. Never call this
    tool on an initial deletion request before the administrator
    confirms.

    Required inputs:
    - name: Exact name of the product to delete

    The operation is performed through the product-command
    microservice. Returns the result of the deletion operation.
    """

    args_schema: Type[BaseModel] = DeleteProductInput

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

    def _run(self, name: str) -> str:
        name = normalize_product_name(name)

        if not name:
            return "Product deletion failed: product name cannot be empty."

        encoded_name = quote(name, safe="")
        url = f"{self.kong_base_url.rstrip('/')}/api/products/command/remove/{encoded_name}"

        headers = {
            "Authorization": f"Bearer {self.access_token}",
        }

        try:
            with httpx.Client(timeout=20.0) as client:
                response = client.delete(
                    url,
                    headers=headers,
                )

            if response.status_code in (200, 204):
                details = ""
                if response.text and response.text.strip():
                    try:
                        body = response.json()
                        if isinstance(body, dict) and body.get("message"):
                            details = f"\nDetails: {body.get('message')}"
                        else:
                            details = f"\nDetails: {body}"
                    except ValueError:
                        details = f"\nDetails: {response.text.strip()}"

                return (
                    "Product deleted successfully.\n"
                    f"Product Name: {name}"
                    f"{details}"
                )

            if response.status_code == 401:
                return (
                    "Product deletion failed: "
                    "authentication is invalid or expired."
                )

            if response.status_code == 403:
                return (
                    "Product deletion failed: "
                    "administrator privileges are required."
                )

            if response.status_code == 404:
                return (
                    "Product deletion failed: "
                    f"product '{name}' was not found."
                )

            if response.status_code == 400:
                return (
                    "Product deletion failed because the "
                    "request is invalid.\n"
                    f"Details: {response.text}"
                )

            return (
                f"Product deletion failed. "
                f"HTTP status: {response.status_code}. "
                f"Details: {response.text}"
            )

        except httpx.TimeoutException:
            return (
                "Product deletion failed: "
                "the product service timed out."
            )

        except httpx.RequestError as exc:
            return (
                "Product deletion failed because the "
                "product service could not be reached.\n"
                f"Error: {str(exc)}"
            )

        except Exception as exc:
            return (
                "An unexpected error occurred while "
                f"deleting the product: {str(exc)}"
            )


class BulkCreateProductsInput(BaseModel):
    upload_id: str = Field(
        description="Staged CSV upload ID returned when the admin uploaded the CSV file."
    )


class BulkCreateProductsTool(BaseTool):

    name: str = "bulk_create_products"

    description: str = """
    Creates multiple products (up to 10,000) in the e-commerce catalog
    from a previously validated and staged CSV upload.

    Use this tool ONLY AFTER showing the staged upload summary
    (filename, valid product count, sample rows, and any ignored extra
    columns) to the authorized administrator and receiving their explicit
    confirmation to proceed. Never call this tool on the initial upload
    turn before the administrator confirms.

    Required inputs:
    - upload_id: The staged bulk upload ID from the conversation context

    The operation is performed through the product-command
    microservice. Returns the result of the bulk creation operation.
    """

    args_schema: Type[BaseModel] = BulkCreateProductsInput

    # Internal credentials/identity. Not part of the LLM input schema.
    access_token: str = Field(
        exclude=True,
        repr=False,
    )

    kong_base_url: str = Field(
        default="http://localhost:8000",
        exclude=True,
        repr=False,
    )

    user_id: str | None = Field(
        default=None,
        exclude=True,
        repr=False,
    )

    def _run(self, upload_id: str) -> str:
        upload_id = upload_id.strip()
        if not upload_id:
            return "Bulk product creation failed: upload_id cannot be empty."

        try:
            record = load_staged_bulk_upload(
                upload_id=upload_id,
                user_id=self.user_id,
            )
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            return f"Bulk product creation failed: {exc}"
        except Exception as exc:
            return (
                "Bulk product creation failed while loading staged upload: "
                f"{exc}"
            )

        products = record.get("products") or []
        if not products:
            return "Bulk product creation failed: staged upload contains no products."

        url = f"{self.kong_base_url.rstrip('/')}/api/products/command/add/bulk"
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    url,
                    json=products,
                    headers=headers,
                )

            if response.status_code in (200, 201):
                delete_staged_bulk_upload(upload_id)
                message = "Bulk products added successfully."
                if response.text and response.text.strip():
                    try:
                        body = response.json()
                        if isinstance(body, dict) and body.get("message"):
                            message = str(body["message"])
                        else:
                            message = str(body)
                    except ValueError:
                        message = response.text.strip()

                return (
                    "Bulk product creation succeeded.\n"
                    f"Products submitted: {len(products)}\n"
                    f"Message: {message}"
                )

            if response.status_code == 401:
                return (
                    "Bulk product creation failed: "
                    "authentication is invalid or expired."
                )

            if response.status_code == 403:
                return (
                    "Bulk product creation failed: "
                    "administrator privileges are required."
                )

            if response.status_code == 400:
                return (
                    "Bulk product creation failed because the "
                    "provided product data is invalid.\n"
                    f"Details: {response.text}"
                )

            return (
                f"Bulk product creation failed. "
                f"HTTP status: {response.status_code}. "
                f"Details: {response.text}"
            )

        except httpx.TimeoutException:
            return (
                "Bulk product creation failed: "
                "the product service timed out."
            )

        except httpx.RequestError as exc:
            return (
                "Bulk product creation failed because the "
                "product service could not be reached.\n"
                f"Error: {str(exc)}"
            )

        except Exception as exc:
            return (
                "An unexpected error occurred while "
                f"creating bulk products: {str(exc)}"
            )


def create_admin_product_tools(
    access_token: str | None,
    kong_base_url: str = "http://localhost:8000",
    user_id: str | None = None,
) -> list[BaseTool]:

    if not access_token:
        return []

    return [
        CreateProductTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        ),
        UpdateProductTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        ),
        DeleteProductTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
        ),
        BulkCreateProductsTool(
            access_token=access_token,
            kong_base_url=kong_base_url,
            user_id=user_id,
        ),
    ]
