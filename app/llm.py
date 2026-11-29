"""LLM / 임베딩 팩토리. 프로젝트 전역에서 채팅 모델·임베딩을 일관되게 생성한다.

공급자는 ``settings.provider`` 로 결정된다(OpenAI 키가 없고 Gemini 키가 있으면 Gemini).
호출부는 LangChain 공통 인터페이스(BaseChatModel / Embeddings)만 사용하므로
공급자가 바뀌어도 수정할 필요가 없다.

사용량 한도(429)·과부하(503) 대비: ``fallback_runnable()`` 이 주 모델 → 대체 모델들 순으로
자동 전환하는 체인을 만든다. 무료 등급의 한도는 모델별로 따로 집계되므로 다른 모델로
넘기면 계속 진행할 수 있다.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import ModelAPIError, ModelRateLimitError, ModelTimeoutError
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import _is_real_key, settings

logger = logging.getLogger(__name__)


def _gemini(model: str, temperature: float, max_retries: int) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=settings.google_api_key,
        timeout=90,
        # Google SDK 특성상 1 = 재시도 없음(0 은 SDK 기본값 사용). 일일 한도 초과(429)는
        # 재시도해도 풀리지 않으므로 대체 모델이 있으면 즉시 넘긴다.
        max_retries=max_retries,
    )


def _openai(model: str, temperature: float, max_retries: int) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.openai_api_key,
        timeout=90,
        max_retries=max_retries,
    )


def candidate_llms(temperature: float = 0.2, model: str | None = None) -> list[BaseChatModel]:
    """주 모델 + 대체 모델 목록(순서대로 시도)."""
    specs: list[tuple[str, str]] = []  # (provider, model)
    if settings.provider == "gemini":
        specs.append(("gemini", model or settings.active_chat_model))
        specs += [("gemini", m) for m in settings.gemini_fallback_list]
        if _is_real_key(settings.openai_api_key):
            specs.append(("openai", settings.chat_model))
    else:
        specs.append(("openai", model or settings.active_chat_model))
        if _is_real_key(settings.google_api_key):
            specs.append(("gemini", settings.gemini_chat_model))
            specs += [("gemini", m) for m in settings.gemini_fallback_list]

    seen: set[tuple[str, str]] = set()
    unique = [s for s in specs if not (s in seen or seen.add(s))]
    has_fallback = len(unique) > 1
    out: list[BaseChatModel] = []
    for provider, name in unique:
        if provider == "gemini":
            out.append(_gemini(name, temperature, 1 if has_fallback else 2))
        else:
            out.append(_openai(name, temperature, 2))
    return out


def get_llm(temperature: float = 0.2, model: str | None = None) -> BaseChatModel:
    """주 모델 하나를 반환한다(대체 전환 없음). 일반 호출은 ``fallback_runnable`` 을 쓴다."""
    return candidate_llms(temperature, model)[0]


def _fallback_exceptions() -> tuple[type[BaseException], ...]:
    excs: list[type[BaseException]] = [ModelRateLimitError, ModelAPIError, ModelTimeoutError]
    try:  # langchain-openai 는 openai SDK 예외를 그대로 올린다
        import openai

        excs += [openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError]
    except ImportError:
        pass
    return tuple(excs)


def fallback_runnable(
    temperature: float = 0.2,
    wrap: Callable[[BaseChatModel], Runnable] | None = None,
) -> Runnable:
    """주 모델 → 대체 모델 순으로 자동 전환하는 Runnable.

    ``wrap`` 으로 각 모델을 감싼 뒤 체인을 만든다(예: with_structured_output).
    """
    models = candidate_llms(temperature)
    runnables = [wrap(m) if wrap else m for m in models]
    if len(runnables) == 1:
        return runnables[0]
    return runnables[0].with_fallbacks(runnables[1:], exceptions_to_handle=_fallback_exceptions())


@lru_cache
def get_embeddings() -> Embeddings:
    """판례 임베딩용 모델 (Hybrid Search 벡터 파트)."""
    if settings.provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.active_embed_model,
            google_api_key=settings.google_api_key,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.active_embed_model,
        api_key=settings.openai_api_key,
    )
