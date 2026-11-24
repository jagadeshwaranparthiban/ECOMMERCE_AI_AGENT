import json
from crewai.tools import tool
from app.clients.gateway_client import GatewayClient


def create_product_tools():

    gateway = GatewayClient()

    @tool("get_all_products")
    def get_all_products() -> str:
        """
        Retrieve all products from the e-commerce catalog.

        Use this tool when the user wants to browse products,
        view the catalog, or asks what products are available.
        """

        result = gateway.get("/api/products/query/get")

        return json.dumps(result, default=str)

    @tool("get_product_by_id")
    def get_product_by_id(product_id: int) -> str:
        """
        Retrieve a product using its unique product ID.

        Use this tool when the user asks about a specific
        product ID or when the product ID is known.
        """

        result = gateway.get(
            f"/api/products/query/get_id/{product_id}"
        )

        return json.dumps(result, default=str)

    @tool("get_product_by_name")
    def get_product_by_name(name: str) -> str:
        """
        Retrieve a product by its exact product name.

        Use this tool when the user asks for details about
        a product with a known name.
        """

        result = gateway.get(
            f"/api/products/query/get_name/{name}"
        )

        return json.dumps(result, default=str)

    return [
        get_all_products,
        get_product_by_id,
        get_product_by_name
    ]