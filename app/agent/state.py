"""에이전트 상태 정의 및 구조화 출력(Structured Output) 모델.

멀티턴 대화는 요구사항대로 ``Annotated[List[BaseMessage], operator.add]`` 로 누적한다.
그 밖의 필드는 마지막 노드의 반환값으로 갱신(last-write-wins)된다.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


# ─────────────────────────── 구조화 출력 모델 ───────────────────────────
class CaseFacts(BaseModel):
    """육하원칙 기반으로 구조화된 사실관계."""

    who: str = Field("", description="누가 (피해자/피의자/관계인)")
    when: str = Field("", description="언제 (일시·기간)")
    where: str = Field("", description="어디서 (장소/플랫폼)")
    what: str = Field("", description="무엇을 (피해 대상/객체)")
    how: str = Field("", description="어떻게 (행위 태양·수단)")
    why: str = Field("", description="왜 (동기·경위)")
    damage: str = Field("", description="피해 내용 및 규모(금액 등)")
    parties: str = Field("", description="당사자 인적사항(아는 범위)")

    def is_sufficient(self) -> bool:
        core = [self.who, self.when, self.where, self.what, self.how]
        return all(bool(v.strip()) for v in core)

    def missing_fields(self) -> list[str]:
        labels = {
            "who": "누가", "when": "언제", "where": "어디서",
            "what": "무엇을", "how": "어떻게", "why": "왜(경위)",
            "damage": "피해 규모", "parties": "상대방 인적사항",
        }
        return [labels[k] for k in labels if not getattr(self, k).strip()]


class InterviewStep(BaseModel):
    """인터뷰 노드의 1턴 결과: 사실관계 갱신 + 다음 질문."""

    updated_facts: CaseFacts
    facts_complete: bool = Field(description="핵심 육하원칙이 충분히 확보되었는지")
    next_question: str = Field(description="아직 부족하면 사용자에게 던질 다음 핀셋 질문")
    rationale: str = Field("", description="무엇이 부족/충분한지에 대한 짧은 판단")


class TimelineEvent(BaseModel):
    when: str
    event: str
    source: str = Field("", description="근거 증거/진술")


class CrimeCandidate(BaseModel):
    crime: str = Field(description="죄명")
    confidence: float = Field(ge=0, le=1, description="초기 관련성 신뢰도")
    reason: str = Field(description="해당 죄가 성립할 수 있는 사실적 근거")
    legal_basis: str = Field("", description="관련 법령 조문(추정)")


class CrimeHypothesis(BaseModel):
    candidates: list[CrimeCandidate]
    note: str = Field("", description="사실관계 보강이 필요한 경우 그 사유")


class LegalScore(BaseModel):
    """다차원 Legal Score (0~1)."""

    crime: str
    element_fulfillment: float = Field(ge=0, le=1, description="구성요건 충족도")
    fact_similarity: float = Field(ge=0, le=1, description="판례 사실관계 유사도")
    evidence_consistency: float = Field(ge=0, le=1, description="증거 부합도")
    precedent_direction: float = Field(ge=0, le=1, description="법령/판례 적합성")
    final_score: float = Field(ge=0, le=1)
    reason: str = ""


class RankItem(BaseModel):
    crime: str
    score: float = Field(ge=0, le=1)
    reason: str = ""


class SupervisorDecision(BaseModel):
    primary_crime: str = Field(description="주요 검토 대상 죄명")
    secondary_crimes: list[str] = Field(default_factory=list, description="보조 검토 대상")
    excluded_crimes: list[str] = Field(default_factory=list, description="검토 제외")
    ranking: list[RankItem] = Field(default_factory=list, description="죄명별 점수·근거 랭킹")
    rationale: str = ""


class AdversarialReview(BaseModel):
    weaknesses: list[str] = Field(default_factory=list, description="증거/논리 취약점")
    defense_arguments: list[str] = Field(default_factory=list, description="피의자측 예상 반박")
    rejection_risks: list[str] = Field(default_factory=list, description="반려/각하 위험 요소")
    severity: float = Field(0.0, ge=0, le=1, description="치명도(높을수록 보강 시급)")


class RevisionDecision(BaseModel):
    needs_revision: bool
    revision_instructions: str = ""
    resolved_points: list[str] = Field(default_factory=list)


# ─────────────────────────── 그래프 상태 ───────────────────────────
class LegalContextItem(TypedDict):
    crime: str
    statutes: list[str]      # 법령 조문 텍스트
    precedents: list[dict]   # {title, summary, id, source}
    score: float


class AgentState(TypedDict, total=False):
    # 멀티턴 대화 (요구사항: operator.add 누적)
    messages: Annotated[list[BaseMessage], operator.add]

    # 세션 메타
    mode: Literal["general", "expert"]
    stage: str
    status: str  # "running" | "interrupted" | "done" | "error"

    # 1~2단계
    facts: dict           # CaseFacts.model_dump()
    facts_complete: bool
    next_question: str
    fact_summary: str
    interview_turns: int
    max_interview_turns: int

    # 3단계
    evidence_files: list[dict]   # {name, path, kind}
    evidence_texts: list[dict]   # {name, text, kind}
    timeline: list[dict]

    # 4단계
    crime_candidates: list[dict]
    hypothesis_rounds: int

    # 5~6단계
    legal_scores: list[dict]
    legal_context: list[LegalContextItem]

    # 7단계
    supervisor_decision: dict

    # 8단계
    draft: str
    adversarial_review: dict
    revision_instructions: str
    revision_rounds: int
    max_revision_rounds: int

    # 9~10단계
    final_checklist: list[str]
    expert_report: str
    output_docx: str
    output_pdf: str
    submission_guide: dict

    # HITL 파이프라인 이벤트 로그 (프론트 시각화용)
    events: Annotated[list[dict], operator.add]
