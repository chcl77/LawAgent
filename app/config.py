"""애플리케이션 설정. `.env` 값을 읽어 전역 설정 객체로 노출한다."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
UPLOAD_DIR = BASE_DIR / "uploads"


class Settings(BaseSettings):
    """.env 에서 로드되는 런타임 설정."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # 인증 키
    openai_api_key: str = ""
    google_api_key: str = Field("", validation_alias=AliasChoices("google_api_key", "gemini_api_key"))
    anthropic_api_key: str = ""
    serper_api_key: str = ""
    law_api_oc: str = "CLAIM_AI_AGENT"

    # 벡터스토어
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/law_ai"

    # LLM 공급자: auto | openai | gemini
    # auto = OpenAI 키가 있으면 OpenAI, 없고 Google(Gemini) 키가 있으면 Gemini.
    llm_provider: str = "auto"

    # 모델 (OpenAI)
    chat_model: str = "gpt-4o"
    embed_model: str = "text-embedding-3-small"
    vision_model: str = "gpt-4o"
    stt_model: str = "whisper-1"

    # 모델 (Gemini) — 이미지/오디오 입력을 직접 받으므로 OCR/STT 도 같은 계열을 쓴다.
    gemini_chat_model: str = "gemini-3.8-flash"
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_vision_model: str = "gemini-3.8-flash"
    gemini_stt_model: str = "gemini-3.8-flash"
    # 주 모델이 사용량 한도(429)·과부하(503)일 때 순서대로 시도할 대체 모델(쉼표 구분).
    # 무료 등급 한도는 모델별로 집계되므로 다른 모델로 넘기면 계속 진행된다.
    gemini_fallback_models: str = "gemini-3.5-flash-lite"

    # 에이전트 루프 안전장치 / 임계값
    max_interview_turns: int = 12
    max_revision_rounds: int = 3
    hypothesis_min_confidence: float = 0.5
    # 법리 검증(후보당 LLM 2회)을 수행할 범죄 후보 최대 수
    top_n_candidates: int = 4

    # 경로
    data_dir: Path = DATA_DIR
    output_dir: Path = OUTPUT_DIR
    upload_dir: Path = UPLOAD_DIR

    @property
    def provider(self) -> str:
        """실제로 사용할 LLM 공급자('openai' | 'gemini')."""
        choice = (self.llm_provider or "auto").strip().lower()
        if choice in ("openai", "gemini"):
            return choice
        if _is_real_key(self.openai_api_key):
            return "openai"
        if _is_real_key(self.google_api_key):
            return "gemini"
        return "openai"  # 둘 다 없으면 기존 동작(호출 시 인증 오류)을 유지

    @property
    def gemini_fallback_list(self) -> list[str]:
        return [m.strip() for m in (self.gemini_fallback_models or "").split(",") if m.strip()]

    @property
    def active_chat_model(self) -> str:
        return self.gemini_chat_model if self.provider == "gemini" else self.chat_model

    @property
    def active_embed_model(self) -> str:
        return self.gemini_embed_model if self.provider == "gemini" else self.embed_model

    @property
    def active_vision_model(self) -> str:
        return self.gemini_vision_model if self.provider == "gemini" else self.vision_model

    @property
    def active_stt_model(self) -> str:
        return self.gemini_stt_model if self.provider == "gemini" else self.stt_model


def _is_real_key(key: str) -> bool:
    """빈 값이나 .env.example 의 자리표시자("sk-...")는 키가 없는 것으로 본다."""
    key = (key or "").strip()
    return bool(key) and "..." not in key and not key.startswith("<")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings


settings = get_settings()
