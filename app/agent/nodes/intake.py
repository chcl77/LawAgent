"""1~3단계: 능동적 인터뷰 → 사실관계 검증(HITL) → 증거 처리·타임라인."""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command, interrupt

from app.agent import prompts
from app.agent.nodes.common import (
    event,
    evidence_summary,
    facts_json,
    free_text,
    recent_dialog,
    structured,
)
from app.agent.state import CaseFacts, InterviewStep, TimelineEvent
from app.services.media import extract_text


# ─────────────── 1단계: 능동적 인터뷰 ───────────────
def start_interview_node(state: dict) -> dict:
    """초기 진술/증거를 분석해 첫 사실관계와 첫 질문을 산출한다."""
    step: InterviewStep = structured(
        InterviewStep,
        prompts.SYSTEM_INTAKE,
        prompts.INTERVIEW_STEP_HUMAN.format(
            facts_json=facts_json(state),
            evidence_summary=evidence_summary(state),
            recent_dialog=recent_dialog(state.get("messages", [])),
        ),
    )
    update = {
        "stage": "interview",
        "facts": step.updated_facts.model_dump(),
        "facts_complete": step.facts_complete,
        "next_question": step.next_question,
        "interview_turns": 0,
        "events": [event("interview", "초기 진술 분석 및 인터뷰 시작", detail=step.rationale)],
    }
    # 첫 질문을 즉시 대화에 커밋 → interrupt 시점 스냅샷에 질문이 보이도록 한다.
    if not step.facts_complete and step.next_question.strip():
        update["messages"] = [AIMessage(content=step.next_question)]
    return update


def interview_node(state: dict):
    """육하원칙 핀셋 질문 루프. 충분해지거나 max turn 도달 시 검증으로 진행."""
    turns = state.get("interview_turns", 0)
    max_turns = state.get("max_interview_turns", 12)

    if state.get("facts_complete") or turns >= max_turns:
        reason = "사실관계 충분" if state.get("facts_complete") else f"최대 질문 횟수({max_turns}) 도달"
        # 검증 단계에서 재사용할 요약을 미리 1회 생성(인터럽트 재실행에 따른 중복 호출 방지)
        summary = free_text(
            prompts.SYSTEM_INTAKE,
            prompts.FACT_SUMMARY.format(facts_json=facts_json(state)),
            temperature=0.1,
        )
        return Command(
            goto="fact_verify",
            update={
                "stage": "fact_verify",
                "fact_summary": summary,
                "events": [event("interview", f"인터뷰 종료 — {reason}")],
            },
        )

    question = state.get("next_question") or "사건에 대해 좀 더 구체적으로 말씀해 주시겠어요?"

    # HITL: 사용자 답변 대기 (interrupt → resume)
    answer = interrupt({"type": "question", "stage": "interview", "question": question,
                        "turn": turns + 1, "max_turn": max_turns})
    answer = (answer or "").strip() if isinstance(answer, str) else str(answer)

    dialog = recent_dialog(state.get("messages", [])) + f"\nAI: {question}\n사용자: {answer}"
    step: InterviewStep = structured(
        InterviewStep,
        prompts.SYSTEM_INTAKE,
        prompts.INTERVIEW_STEP_HUMAN.format(
            facts_json=facts_json(state),
            evidence_summary=evidence_summary(state),
            recent_dialog=dialog,
        ),
    )
    # 방금 던진 질문(question)은 이미 대화에 커밋돼 있다. 여기서는 사용자의 답변을
    # 추가하고, 다음 질문이 있으면 그 질문까지 함께 커밋한다(다음 interrupt 전에 노출).
    new_messages = [HumanMessage(content=answer)]
    if not step.facts_complete and step.next_question.strip():
        new_messages.append(AIMessage(content=step.next_question))

    return Command(
        goto="interview",
        update={
            "messages": new_messages,
            "facts": step.updated_facts.model_dump(),
            "facts_complete": step.facts_complete,
            "next_question": step.next_question,
            "interview_turns": turns + 1,
            "events": [event("interview", f"{turns+1}턴 응답 반영", missing=CaseFacts(**step.updated_facts.model_dump()).missing_fields())],
        },
    )


# ─────────────── 2단계: 사실관계 검증(HITL) ───────────────
def fact_verify_node(state: dict):
    summary = state.get("fact_summary") or free_text(
        prompts.SYSTEM_INTAKE,
        prompts.FACT_SUMMARY.format(facts_json=facts_json(state)),
        temperature=0.1,
    )
    decision = interrupt({
        "type": "fact_verification",
        "stage": "fact_verify",
        "summary": summary,
        "facts": state.get("facts", {}),
    })
    decision = decision if isinstance(decision, dict) else {}
    approved = bool(decision.get("approved", False))
    corrections = (decision.get("corrections") or "").strip()

    # 미승인인데 수정 내용이 비어 있으면 승인으로 간주하지 않고 다시 확인을 요청한다.
    if not approved and not corrections:
        return Command(
            goto="fact_verify",
            update={"events": [event("fact_verify", "수정 내용이 비어 있어 재확인 요청")]},
        )

    if not approved:
        new_facts: CaseFacts = structured(
            CaseFacts,
            prompts.SYSTEM_INTAKE,
            prompts.APPLY_CORRECTION.format(facts_json=facts_json(state), correction=corrections),
        )
        new_summary = free_text(
            prompts.SYSTEM_INTAKE,
            prompts.FACT_SUMMARY.format(
                facts_json=json.dumps(new_facts.model_dump(), ensure_ascii=False, indent=2)
            ),
            temperature=0.1,
        )
        return Command(
            goto="fact_verify",
            update={
                "facts": new_facts.model_dump(),
                "fact_summary": new_summary,
                "messages": [HumanMessage(content=f"[사실관계 수정 요청] {corrections}")],
                "events": [event("fact_verify", "사용자 수정 반영")],
            },
        )

    return Command(
        goto="evidence_timeline",
        update={
            "stage": "evidence",
            "messages": [AIMessage(content="사실관계가 확정되었습니다. 증거를 분석합니다.")],
            "events": [event("fact_verify", "사실관계 확정")],
        },
    )


# ─────────────── 3단계: 증거 처리 및 타임라인 ───────────────
def evidence_timeline_node(state: dict) -> dict:
    # 아직 텍스트 추출이 안 된 증거가 있으면 여기서 OCR/STT 수행
    processed = {e.get("path") or e["name"] for e in state.get("evidence_texts", [])}
    new_texts: list[dict] = []
    for f in state.get("evidence_files", []):
        if f["path"] in processed or f["name"] in processed:
            continue
        path = Path(f["path"])
        if path.exists():
            new_texts.append(extract_text(path))

    all_texts = state.get("evidence_texts", []) + new_texts
    merged_state = {**state, "evidence_texts": all_texts}

    timeline: list[dict] = []
    try:
        result = structured(
            _TimelineList,
            "당신은 사건 타임라인 정리 전문가다.",
            prompts.TIMELINE.format(
                facts_json=facts_json(merged_state),
                evidence_summary=evidence_summary(merged_state),
            ),
        )
        timeline = [e.model_dump() for e in result.events]
    except Exception:  # noqa: BLE001
        timeline = []

    return {
        "stage": "hypothesis",
        "evidence_texts": all_texts,
        "timeline": timeline,
        "events": [event("evidence", f"증거 {len(all_texts)}건 처리 · 타임라인 {len(timeline)}건 생성")],
    }


# 타임라인 구조화 출력용 래퍼
from pydantic import BaseModel  # noqa: E402


class _TimelineList(BaseModel):
    events: list[TimelineEvent]
