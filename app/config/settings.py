from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "E-Commerce AI Agent"
    app_version: str = "0.1.0"
    aws_region: str = "ap-south-1"

    database_url: str
    bedrock_model_id: str

    kong_base_url: str
    
    llm_gateway_url: str 
    llm_gateway_model: str 
    litellm_master_key: str 

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()