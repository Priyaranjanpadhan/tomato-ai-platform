from typing import Final

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

USD_TO_INR: Final[float] = 86.0
GEMINI_PRICING_INR_PER_1M_TOKENS: Final[dict[str, dict[str, float]]] = {
    "gemini-3.5-flash-lite": {
        "input": 0.30 * USD_TO_INR,
        "output": 2.50 * USD_TO_INR,
    },
}
GROQ_PRICING_INR_PER_1M_TOKENS: Final[dict[str, dict[str, float]]] = {
    "openai/gpt-oss-20b": {
        "input": 0.17 * USD_TO_INR,
        "output": 0.36 * USD_TO_INR,
    },
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql://tomato:tomato_pass@localhost:5432/tomato_ai"
    REDIS_URL: str = "redis://localhost:6379/0"
    GEMINI_API_KEY: SecretStr | None = None
    GROQ_API_KEY: SecretStr | None = None
    GATEWAY_BASE_URL: str = "http://localhost:8000"
    ENABLE_EVAL_HOOKS: bool = False
    LOAD_TEST_MOCK_PROVIDER: bool = False


settings = Settings()
