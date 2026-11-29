"""그래프 실행 래퍼. invoke/resume 후 인터럽트(HITL) 지점을 감지해 스냅샷을 만든다."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from app.agent.graph import get_app
from app.config import settings

logger = logging.getLogger(__name__)

_RUN_CONFIG = {"recursion_limit": 150}


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, **_RUN_CONFIG}


def _serialize_messages(messages: list[BaseMessage]) -> list[dict]:
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            role = "user"
        elif isinstance(m, AIMessage):
            role = "assistant"
        elif isinstance(m, SystemMessage):
            role = "system"
        else:
            role = "other"
        out.append({"role": role, "content": m.content})
    return out


def _pending_interrupt(app, config) -> dict | None:
    snap = app.get_state(config)
    for task in snap.tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            return interrupts[0].value
    return None


def _public(values: dict, interrupt, status: str) -> dict:
    """상태 values 딕셔너리를 프론트용 공개 스냅샷으로 직렬화한다."""
    return {
        "stage": values.get("stage"),
        "status": status,
        "mode": values.get("mode"),
        "messages": _serialize_messages(values.get("messages", [])),
        "facts": values.get("facts", {}),
        "facts_complete": values.get("facts_complete", False),
        "interview_turns": values.get("interview_turns", 0),
        "timeline": values.get("timeline", []),
        "evidence": [{"name": e.get("name"), "kind": e.get("kind")} for e in values.get("evidence_texts", [])],
        "crime_candidates": values.get("crime_candidates", []),
        "legal_scores": values.get("legal_scores", []),
        "supervisor_decision": values.get("supervisor_decision", {}),
        "adversarial_review": values.get("adversarial_review", {}),
        "revision_rounds": values.get("revision_rounds", 0),
        "draft": values.get("draft", ""),
        "final_checklist": values.get("final_checklist", []),
        "expert_report": values.get("expert_report", ""),
        "submission_guide": values.get("submission_guide", {}),
        "output_docx": values.get("output_docx", ""),
        "output_pdf": values.get("output_pdf", ""),
        "events": values.get("events", []),
        "interrupt": interrupt,
    }


def _snapshot(app, config) -> dict:
    snap = app.get_state(config)
    values: dict[str, Any] = dict(snap.values or {})
    interrupt = _pending_interrupt(app, config)
    done = len(snap.next) == 0
    status = "done" if done else ("interrupted" if interrupt else "running")
    return _public(values, interrupt, status)


def stream_events(thread_id: str, graph_input):
    """그래프를 스트리밍 실행하며 (이벤트타입, 스냅샷)을 순차적으로 yield 한다.

    - 노드가 하나 끝날 때마다 ("state", 중간 스냅샷) 을 방출 → 프론트 실시간 갱신.
    - 인터럽트(HITL) 또는 완료 시 마지막에 ("final", 최종 스냅샷) 을 방출.
    LangGraph 의 blocking 스트림이므로 라우트에서 threadpool 로 감싸 소비한다.
    """
    app = get_app()
    config = _config(thread_id)
    try:
        for values in app.stream(graph_input, config=config, stream_mode="values"):
            yield "state", _public(dict(values), None, "running")
    except Exception as exc:  # noqa: BLE001
        logger.exception("그래프 스트리밍 오류")
        snap = _snapshot(app, config)
        snap["status"] = "error"
        snap["error"] = str(exc)
        yield "final", snap
        return
    yield "final", _snapshot(app, config)


def start_run(thread_id: str, initial_state: dict) -> dict:
    app = get_app()
    config = _config(thread_id)
    try:
        app.invoke(initial_state, config=config)
    except Exception as exc:  # noqa: BLE001
        logger.exception("그래프 실행 오류")
        snap = _snapshot(app, config)
        snap["status"] = "error"
        snap["error"] = str(exc)
        return snap
    return _snapshot(app, config)


def resume_run(thread_id: str, value) -> dict:
    app = get_app()
    config = _config(thread_id)
    try:
        app.invoke(Command(resume=value), config=config)
    except Exception as exc:  # noqa: BLE001
        logger.exception("그래프 재개 오류")
        snap = _snapshot(app, config)
        snap["status"] = "error"
        snap["error"] = str(exc)
        return snap
    return _snapshot(app, config)


def get_snapshot(thread_id: str) -> dict:
    return _snapshot(get_app(), _config(thread_id))


def resume_command(thread_id: str, value, evidence_files: list[dict] | None = None,
                   evidence_texts: list[dict] | None = None) -> Command:
    """HITL 재개 Command 를 만든다. 실행 중 업로드된 증거가 있으면 함께 병합한다.

    주의: 인터럽트 대기 중에 ``update_state`` 를 직접 호출하면, 마지막 실행 노드가
    Command(goto=...) 로 라우팅하는 노드(예: interview)일 때 다음 실행 대상이 비어
    그래프가 '완료'로 처리된다. 그래서 증거는 재개 시점의 Command.update 로 주입한다.
    """
    if not evidence_files and not evidence_texts:
        return Command(resume=value)
    values = get_app().get_state(_config(thread_id)).values or {}
    return Command(resume=value, update={
        "evidence_files": list(values.get("evidence_files", [])) + list(evidence_files or []),
        "evidence_texts": list(values.get("evidence_texts", [])) + list(evidence_texts or []),
    })
