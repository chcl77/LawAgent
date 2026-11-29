"""노드 공통 헬퍼."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Type, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.llm import fallback_runnable

T = TypeVar("T", bound=BaseModel)


def structured(schema: Type[T], system: str, human: str, temperature: float = 0.2) -> T:
    """구조화 출력을 강제하여 pydantic 모델 인스턴스를 반환한다.

    method='function_calling' 사용: strict json_schema 모드가 지원하지 않는 수치 제약
    (ge/le)이나 자유 dict 필드도 허용되어 스키마 거부를 피한다.
    주 모델이 한도 초과(429)·과부하(503)면 대체 모델로 자동 전환한다.
    """
    llm = fallback_runnable(
        temperature, wrap=lambda m: m.with_structured_output(schema, method="function_calling")
    )
    return llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])


def free_text(system: str, human: str, temperature: float = 0.3) -> str:
    llm = fallback_runnable(temperature)
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    # Gemini 는 content 를 블록 리스트로 돌려주므로(.content 가 str 이 아님)
    # 공급자와 무관하게 텍스트 블록만 이어 붙인 .text 를 사용한다.
    return (resp.text or "").strip()


def facts_json(state: dict) -> str:
    return json.dumps(state.get("facts", {}), ensure_ascii=False, indent=2)


def evidence_summary(state: dict, limit: int = 4000) -> str:
    parts = []
    for ev in state.get("evidence_texts", []):
        text = (ev.get("text") or "").strip()
        if text:
            parts.append(f"[{ev['name']} · {ev.get('kind','')}]\n{text[:1500]}")
    joined = "\n\n".join(parts)
    return joined[:limit] if joined else "(제출된 증거 텍스트 없음)"


def timeline_text(state: dict) -> str:
    tl = state.get("timeline", [])
    if not tl:
        return "(타임라인 없음)"
    return "\n".join(f"- {e.get('when','')}: {e.get('event','')} ({e.get('source','')})" for e in tl)


def recent_dialog(messages: list[BaseMessage], n: int = 8) -> str:
    lines = []
    for m in messages[-n:]:
        role = "사용자" if isinstance(m, HumanMessage) else ("AI" if isinstance(m, AIMessage) else "시스템")
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines) if lines else "(대화 없음)"


def event(stage: str, label: str, **data) -> dict:
    """프론트 시각화용 이벤트 레코드."""
    return {"ts": datetime.now().isoformat(timespec="seconds"), "stage": stage, "label": label, **data}
