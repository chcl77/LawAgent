"""API 요청/응답 스키마."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    mode: Literal["general", "expert"] = "general"


class CreateSessionResponse(BaseModel):
    session_id: str
    mode: str


class StartRequest(BaseModel):
    statement: str = Field("", description="사용자의 초기 진술")
    mode: Optional[Literal["general", "expert"]] = None


class RespondRequest(BaseModel):
    """HITL 재개 입력.

    - 인터뷰 질문: value=문자열 답변
    - 사실관계 검증: value={"approved": bool, "corrections": str}
    - 최종 검토: value={"approved": bool, "instructions": str, "final_text": str}
    """

    value: Any


class Snapshot(BaseModel):
    session_id: str
    stage: Optional[str] = None
    status: str
    mode: Optional[str] = None
    messages: list[dict] = []
    facts: dict = {}
    facts_complete: bool = False
    interview_turns: int = 0
    timeline: list[dict] = []
    evidence: list[dict] = []
    crime_candidates: list[dict] = []
    legal_scores: list[dict] = []
    supervisor_decision: dict = {}
    adversarial_review: dict = {}
    revision_rounds: int = 0
    draft: str = ""
    final_checklist: list[str] = []
    expert_report: str = ""
    submission_guide: dict = {}
    output_docx: str = ""
    output_pdf: str = ""
    events: list[dict] = []
    interrupt: Optional[dict] = None
    error: Optional[str] = None
