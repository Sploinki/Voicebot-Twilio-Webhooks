# config/settings.py
import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central config. Reads from environment and .env (UTF-8).
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm_mode: str = os.getenv("LLM_MODE", "live")

    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_from_number: str = os.getenv("TWILIO_FROM_NUMBER", "")
    twilio_owner_sms: str = os.getenv("TWILIO_OWNER_SMS", "")

    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "")

    database_url: str = os.getenv("DATABASE_URL", "sqlite:///voicebot.db")
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")
    eleven_api_key: str = os.getenv("ELEVEN_API_KEY", "")
    eleven_voice_id: str = os.getenv(
        "ELEVEN_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"
    )

    sample_rate_hz: int = int(os.getenv("SAMPLE_RATE_HZ", "8000"))
    audio_encoding: str = os.getenv("AUDIO_ENCODING", "mulaw")


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
