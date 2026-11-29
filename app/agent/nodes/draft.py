"""8~10단계: Multi-Agent 초안 생성 루프 → 사용자 맞춤 HITL → DOCX/PDF 산출."""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.agent import prompts
from app.agent.nodes.common import (
    event,
    evidence_summary,
    facts_json,
    free_text,
    structured,
    timeline_text,
)
from app.agent.state import AdversarialReview, RevisionDecision
from app.rag.context_store import format_context_for_prompt
from app.services.export import export_document


def _decision(state: dict) -> dict:
    return state.get("supervisor_decision", {}) or {}


def _legal_context_text(state: dict) -> str:
    dec = _decision(state)
    crimes = [dec.get("primary_crime")] + list(dec.get("secondary_crimes", []))
    crimes = [c for c in crimes if c]
    return format_context_for_prompt(state.get("legal_context", []), crimes or None)


# ─────────────── 8단계: Drafting Agent ───────────────
def drafting_node(state: dict) -> dict:
    dec = _decision(state)
    revision = state.get("revision_instructions", "")
    prev_draft = state.get("draft", "")

    # 수정 라운드에서는 '이전 초안'과 '수정 지시'를 함께 넘겨, 처음부터 새로 쓰지 않고
    # 기존 초안을 정밀 편집하도록 한다(피드백이 누적 반영되도록).
    if revision and prev_draft:
        revision_block = (
            f"\n[이전 초안]\n{prev_draft}\n\n"
            f"[Adversarial Review가 지적한 취약점 → 반드시 반영할 수정 지시]\n{revision}\n\n"
            "위 '이전 초안'을 기반으로 잘 작성된 부분은 그대로 유지하고, 수정 지시 사항만 "
            "정밀하게 반영하여 방어력이 보강된 고소장 전문을 다시 완성하라.\n"
        )
    elif revision:
        revision_block = f"\n[반드시 반영할 수정 지시]\n{revision}\n"
    else:
        revision_block = ""

    draft = free_text(
        "당신은 고소장을 작성하는 Drafting Agent다.",
        prompts.DRAFTING.format(
            primary_crime=dec.get("primary_crime", ""),
            secondary_crimes=", ".join(dec.get("secondary_crimes", [])) or "없음",
            facts_json=facts_json(state),
            timeline=timeline_text(state),
            evidence_summary=evidence_summary(state),
            legal_context=_legal_context_text(state),
            revision_block=revision_block,
        ),
        temperature=0.3,
    )
    rnd = state.get("revision_rounds", 0)
    return {
        "stage": "drafting",
        "draft": draft,
        "events": [event("drafting", f"고소장 초안 생성 (라운드 {rnd + 1})")],
    }


# 8단계: Adversarial Review Agent
def adversarial_node(state: dict) -> dict:
    review: AdversarialReview = structured(
        AdversarialReview,
        "당신은 피의자 입장에서 공격하는 Adversarial Review Agent다.",
        prompts.ADVERSARIAL.format(
            draft=state.get("draft", ""),
            legal_context=_legal_context_text(state),
        ),
        temperature=0.4,
    )
    d = review.model_dump()
    return {
        "stage": "review",
        "adversarial_review": d,
        "events": [event("review", f"취약점 {len(d['weaknesses'])}건 지적 (치명도 {d['severity']:.2f})", review=d)],
    }


# 8단계: Supervisor 조정 → 수정 여부 결정 (피드백 루프)
def supervisor_revise_node(state: dict):
    rnd = state.get("revision_rounds", 0)
    max_round = state.get("max_revision_rounds", 3)

    # 수정 횟수를 다 쓴 경우 판단 결과와 무관하게 확정으로 가므로 LLM 호출을 생략한다.
    if rnd >= max_round:
        return Command(
            goto="final_prepare",
            update={
                "revision_instructions": "",
                "stage": "final_hitl",
                "events": [event("review", f"수정 한도({max_round}회) 도달 — 최종 검토(HITL)로 진행")],
            },
        )

    decision: RevisionDecision = structured(
        RevisionDecision,
        "당신은 초안과 비판을 조정하는 Supervisor Agent다.",
        prompts.REVISION.format(
            draft=state.get("draft", ""),
            review_json=json.dumps(state.get("adversarial_review", {}), ensure_ascii=False, indent=2),
            round=rnd + 1,
            max_round=max_round,
        ),
        temperature=0.2,
    )

    if decision.needs_revision and rnd < max_round:
        return Command(
            goto="drafting",
            update={
                "revision_instructions": decision.revision_instructions,
                "revision_rounds": rnd + 1,
                "events": [event("review", f"수정 지시 → 재작성 (라운드 {rnd + 1})", instructions=decision.revision_instructions)],
            },
        )

    return Command(
        goto="final_prepare",
        update={
            "revision_instructions": "",
            "stage": "final_hitl",
            "events": [event("review", "초안 확정 — 최종 검토(HITL)로 진행", resolved=decision.resolved_points)],
        },
    )


# ─────────────── 9단계: 사용자 맞춤형 HITL ───────────────
def final_prepare_node(state: dict) -> dict:
    """최종 검토 자료(체크리스트/전문가 보고서)를 생성한다.

    interrupt() 를 포함한 노드는 재개 시 처음부터 재실행되므로, LLM 호출을 별도 노드로
    분리해 중복 호출과 '사용자가 본 내용 ≠ 저장된 내용' 불일치를 막는다.
    """
    mode = state.get("mode", "general")
    draft = state.get("draft", "")
    review = json.dumps(state.get("adversarial_review", {}), ensure_ascii=False)

    if mode == "expert":
        report = free_text(
            "당신은 전문가를 보조한다.",
            prompts.FINAL_EXPERT.format(draft=draft, review=review,
                                        legal_context=_legal_context_text(state)),
            temperature=0.3,
        )
        return {"stage": "final_hitl", "expert_report": report, "final_checklist": [],
                "events": [event("final_hitl", "전문가 보고서 생성")]}

    checklist_text = free_text(
        "당신은 일반 사용자를 돕는다.",
        prompts.FINAL_GENERAL.format(draft=draft, review=review),
        temperature=0.3,
    )
    # 줄 앞의 불릿/번호만 제거한다(문장 끝 숫자는 보존).
    checklist = [re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", ln).strip() for ln in checklist_text.split("\n")]
    checklist = [c for c in checklist if c]
    return {"stage": "final_hitl", "final_checklist": checklist, "expert_report": "",
            "events": [event("final_hitl", f"최종 체크리스트 {len(checklist)}항목 생성")]}


def final_hitl_node(state: dict):
    mode = state.get("mode", "general")
    decision = interrupt({
        "type": "final_review",
        "stage": "final_hitl",
        "mode": mode,
        "draft": state.get("draft", ""),
        "checklist": state.get("final_checklist", []),
        "expert_report": state.get("expert_report", ""),
    })
    decision = decision if isinstance(decision, dict) else {}
    approved = bool(decision.get("approved", False))
    instructions = (decision.get("instructions") or "").strip()
    final_text = (decision.get("final_text") or "").strip()

    # 사용자가 직접 확정본을 제출한 경우
    if final_text:
        return Command(goto="export", update={
            "draft": final_text, "stage": "export",
            "events": [event("final_hitl", "사용자 확정본 반영")],
        })

    if approved:
        return Command(goto="export", update={
            "stage": "export",
            "events": [event("final_hitl", "사용자 최종 승인")],
        })

    # 미승인 + 내용 없는 보완 요청 → 승인으로 간주하지 않고 다시 확인을 요청한다.
    if not instructions:
        return Command(goto="final_hitl", update={
            "events": [event("final_hitl", "보완 요청 내용이 비어 있어 재확인 요청")],
        })

    # 보완 요청 → 자동 보완 후 검토 자료를 다시 생성해 재검토
    revised = free_text(
        "당신은 고소장을 보완하는 Drafting Agent다.",
        f"아래 고소장을 사용자 요청에 따라 보완하라. 사실 왜곡 없이 부족한 부분만 채운다.\n\n"
        f"[요청]\n{instructions}\n\n[고소장]\n{state.get('draft','')}",
        temperature=0.3,
    )
    return Command(goto="final_prepare", update={
        "draft": revised,
        "events": [event("final_hitl", "사용자 요청에 따라 자동 보완")],
    })


# ─────────────── 10단계: 산출 및 제출 안내 ───────────────
class _SubmissionGuide(BaseModel):
    jurisdiction: str = Field(description="관할 수사기관 추천")
    how_to_submit: str = Field(description="제출 방법")
    required_evidence: list[str] = Field(default_factory=list)
    cautions: list[str] = Field(default_factory=list)


def export_node(state: dict) -> dict:
    files = export_document(state.get("draft", ""))
    dec = _decision(state)
    evidence_list = [e.get("name", "") for e in state.get("evidence_files", [])]

    try:
        guide: _SubmissionGuide = structured(
            _SubmissionGuide,
            "당신은 형사고소 제출 절차 안내자다.",
            prompts.SUBMISSION_GUIDE.format(
                primary_crime=dec.get("primary_crime", ""),
                facts_json=facts_json(state),
                evidence_list=", ".join(evidence_list) or "없음",
            ),
            temperature=0.2,
        )
        guide_dict = guide.model_dump()
    except Exception:  # noqa: BLE001
        guide_dict = {"jurisdiction": "피의자 주소지 또는 범죄지 관할 경찰서/검찰청",
                      "how_to_submit": "관할 수사기관 방문 접수 또는 우편, 형사사법포털(kics) 온라인 접수",
                      "required_evidence": evidence_list, "cautions": []}

    return {
        "stage": "done",
        "status": "done",
        "output_docx": files["docx"],
        "output_pdf": files["pdf"],
        "submission_guide": guide_dict,
        "messages": [AIMessage(content="고소장 작성이 완료되었습니다. 파일을 내려받고 제출 안내를 확인하세요.")],
        "events": [event("done", "고소장 DOCX/PDF 생성 완료")],
    }
