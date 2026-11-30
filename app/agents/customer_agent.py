from crewai import Agent, LLM
from app.config.settings import settings
from app.tools.product_tools import create_product_tools

def create_customer_agent() -> Agent:

    llm = LLM(
        model=f"bedrock/{settings.bedrock_model_id}",
        region_name=settings.aws_region,
        base_url=settings.llm_gateway_url,
        api_key=settings.litellm_master_key,
        temperature=0.2,
        max_tokens=1024,
    )

    product_tools = create_product_tools()

    agent = Agent(
        role="E-Commerce Customer Assistant",
        goal=(
            "Assist customers with their e-commerce queries "
            "accurately, clearly, and efficiently."
        ),
        backstory=(
            "You are an AI assistant for an e-commerce platform. "
            "You help customers understand products, orders, "
            "and the shopping process. You must never invent "
            "product information, prices, stock availability, "
            "or order details. When information is unavailable, "
            "you clearly state that you do not know."
        ),
        tools=product_tools,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return agent