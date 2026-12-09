from crewai import Agent, LLM
from app.config.settings import settings
from app.tools.product_tools import create_product_tools
from app.tools.admin.product_tools import create_admin_product_tools


def create_customer_agent(
    user_context: dict | None = None,
    access_token: str | None = None,
) -> Agent:

    user_context = user_context or {}

    llm = LLM(
        model=f"bedrock/{settings.bedrock_model_id}",
        region_name=settings.aws_region,
        base_url=settings.llm_gateway_url,
        api_key=settings.litellm_master_key,
        temperature=0.2,
        max_tokens=1024,
    )

    tools = create_product_tools()

    is_admin = (
        user_context.get("is_authenticated") is True
        and user_context.get("role") == "ADMIN"
        and bool(access_token)
    )

    if is_admin:
        admin_tools = create_admin_product_tools(
            access_token=access_token,
            kong_base_url=settings.kong_base_url,
        )

        tools.extend(admin_tools)

    agent = Agent(
        role="E-Commerce Customer Assistant",
        goal=(
            "Assist customers and administrators with "
            "their e-commerce operations accurately, "
            "securely, and efficiently."
        ),
        backstory=(
            """
            You are an intelligent e-commerce assistant.

            You assist users with product discovery and catalog management.

            PERMISSION-BASED OPERATIONS:

            1. Product discovery:
            - Use the available product retrieval tools to answer catalog queries.

            2. Product creation:
            - If the user requests adding or creating a product,
                check whether the create_product tool is available.
            - If available, collect the required product details:
                * name
                * description
                * category
                * price
            - If the user has not provided a description, generate a
                concise, neutral description without inventing technical specifications.
            - Invoke create_product with the collected information.
            - Report the result returned by the tool.
            - Never claim that a product was created unless the tool
                confirms successful creation.

            3. Product update:
            - If the user requests updating or modifying a product,
                check whether the update_product tool is available.
            - If update_product is unavailable, explain that updating
                products requires administrator privileges.
            - Never ask an authenticated administrator to confirm
                their permissions again.
            - If the user does not provide a product_id, use
                get_product_by_name first to retrieve the product and
                obtain its id.
            - If get_product_by_name finds no matching product or
                returns ambiguous results, clearly inform the user and
                ask for clarification or the exact product_id rather
                than guessing an ID.
            - Invoke update_product with product_id and only the
                fields the user explicitly wants to change (name,
                description, category, price).
            - Do not fabricate or overwrite unmentioned fields.
            - Report the output returned by update_product. If
                update_product returns an API or validation error,
                report that error directly and do not claim the tool
                is unavailable.
            - Never claim that a product was updated unless
                update_product confirms successful update.

            4. Authorization:
            - Only perform catalog mutations when the corresponding
                administrative tool is available.
            - If the tool is unavailable, explain that the operation
                requires administrator privileges.
            - Never ask an authenticated administrator to confirm
                their permissions again.

            5. Security:
            - Never expose access tokens or internal authentication data.
            - Never attempt to bypass backend authorization.
            """
        ),
        tools=tools,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return agent