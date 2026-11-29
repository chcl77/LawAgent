"""4~7단계: 범죄 후보 생성 → 후보별 독립 Legal RAG → Legal Score → Supervisor 판단."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import AIMessage
from langgraph.types import Command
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
from app.agent.state import (
    CrimeHypothesis,
    LegalScore,
    SupervisorDecision,
)
from app.config import settings
from app.rag.context_store import build_context_item, match_crime, normalize_crime
from app.rag.law_api import collect_precedents
from app.rag.retrievers import build_precedent_hybrid_retriever, search_statutes

logger = logging.getLogger(__name__)

MAX_HYPOTHESIS_ROUNDS = 2
EXTRA_TURNS_PER_REGRESSION = 2
_SCORE_KEYS = ("element_fulfillment", "fact_similarity", "evidence_consistency", "precedent_direction")


class _RagQuery(BaseModel):
    query: str = Field(description="법령 검색용 한 문단 쿼리")
    precedent_keywords: list[str] = Field(default_factory=list, description="판례 API 검색용 짧은 키워드")


def _precedent_search_terms(crime: str, keywords: list[str]) -> list[str]:
    """판례 API 는 짧은 키워드에서만 결과가 나오므로, 구체적 → 일반적 순으로 후보 쿼리를 만든다."""
    base = normalize_crime(crime) or crime
    kws = [k.strip() for k in keywords if k and k.strip()][:4]
    terms: list[str] = []
    if kws:
        if base not in kws[0]:
            terms.append(f"{base} {kws[0]}")
        terms.extend(kws[:2])
    terms.append(base)
    seen, out = set(), []
    for t in terms:
        t = " ".join(t.split()[:3])  # 너무 긴 쿼리 방지
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ─────────────── 4단계: Crime Hypothesis Agent ───────────────
def hypothesis_node(state: dict):
    hypo: CrimeHypothesis = structured(
        CrimeHypothesis,
        "당신은 형사 쟁점 감별 전문가(Crime Hypothesis Agent)다.",
        prompts.HYPOTHESIS.format(
            facts_json=facts_json(state),
            evidence_summary=evidence_summary(state),
            timeline=timeline_text(state),
        ),
        temperature=0.3,
    )
    candidates = sorted(
        [c.model_dump() for c in hypo.candidates], key=lambda c: c["confidence"], reverse=True
    )
    rounds = state.get("hypothesis_rounds", 0)
    max_conf = candidates[0]["confidence"] if candidates else 0.0

    # 신뢰도가 낮거나 후보가 없으면 사실관계 보강을 위해 1단계로 회귀
    if (not candidates or max_conf <= settings.hypothesis_min_confidence) and rounds < MAX_HYPOTHESIS_ROUNDS:
        followup = free_text(
            prompts.SYSTEM_INTAKE,
            "아래 사실관계로는 범죄 후보의 신뢰도가 낮다. 성립 가능성을 판단하기 위해 "
            "추가로 확인해야 할 핵심 사실 1가지를 한 문장 질문으로 만들어라.\n\n" + facts_json(state),
            temperature=0.2,
        )
        # 인터뷰가 최대 턴 도달로 끝났더라도 회귀 질문에 답할 수 있도록 추가 턴을 부여한다.
        turns = state.get("interview_turns", 0)
        max_turns = max(state.get("max_interview_turns", settings.max_interview_turns),
                        turns + EXTRA_TURNS_PER_REGRESSION)
        return Command(
            goto="interview",
            update={
                "stage": "interview",
                "crime_candidates": candidates,
                "hypothesis_rounds": rounds + 1,
                "max_interview_turns": max_turns,
                "facts_complete": False,
                "fact_summary": "",
                "next_question": followup,
                # 회귀 후 던질 추가 질문도 즉시 대화에 커밋(interrupt 전 노출)
                "messages": [AIMessage(content=followup)] if followup.strip() else [],
                "events": [event("hypothesis", f"신뢰도 낮음(max={max_conf:.2f}) — 사실관계 보강 회귀", round=rounds + 1)],
            },
        )

    return Command(
        goto="legal_rag",
        update={
            "stage": "legal_rag",
            "crime_candidates": candidates,
            "hypothesis_rounds": rounds,
            "events": [event("hypothesis", f"범죄 후보 {len(candidates)}건 생성 (max={max_conf:.2f})",
                             candidates=[{"crime": c["crime"], "confidence": c["confidence"]} for c in candidates])],
        },
    )


# ─────────────── 5~6단계: 후보별 독립 RAG + Legal Score ───────────────
def _pipeline_for_crime(candidate: dict, state: dict) -> tuple[dict, dict]:
    crime = candidate["crime"]
    # (5) 검색 쿼리 구성 — 사실을 재해석하지 않고 쟁점·구성요건 키워드 추출
    rq: _RagQuery = structured(
        _RagQuery,
        "당신은 법률 검색 쿼리 작성기다.",
        prompts.RAG_QUERY.format(
            crime=crime, reason=candidate.get("reason", ""),
            facts_json=facts_json(state), evidence_summary=evidence_summary(state),
        ),
        temperature=0.1,
    )
    query = rq.query.strip() or f"{crime} {candidate.get('reason', '')}"

    # 법령: 추정 조문/죄명 직접 매칭 + BM25
    statute_docs = search_statutes(query, k=4, crime=crime, legal_basis=candidate.get("legal_basis", ""))
    statutes = [d.page_content for d in statute_docs]

    # 판례: 짧은 키워드로 API 조회(결과가 나올 때까지 점차 일반화) → Hybrid 재정렬
    fetched: list[dict] = []
    for term in _precedent_search_terms(crime, rq.precedent_keywords):
        fetched = collect_precedents(term, limit=6)
        if fetched:
            break
    precedents: list[dict] = []
    with build_precedent_hybrid_retriever(fetched, k=4) as retriever:
        if retriever is not None:
            try:
                ranked = retriever.invoke(query)
                by_id = {p.get("id"): p for p in fetched}
                for d in ranked:
                    pid = d.metadata.get("id")
                    if pid in by_id and by_id[pid] not in precedents:
                        precedents.append(by_id[pid])
            except Exception as exc:  # noqa: BLE001
                logger.warning("판례 Hybrid 검색 실패(%s): %s", crime, exc)
    if not precedents:
        precedents = fetched[:4]

    # (6) Legal Score 산출
    score: LegalScore = structured(
        LegalScore,
        "당신은 법리 검증 평가자다.",
        prompts.LEGAL_SCORE.format(
            crime=crime,
            facts_json=facts_json(state),
            evidence_summary=evidence_summary(state),
            statutes="\n---\n".join(s[:800] for s in statutes) or "(없음)",
            precedents=json.dumps(
                [{"title": p.get("title"), "summary": p.get("summary") or p.get("holding")} for p in precedents],
                ensure_ascii=False,
            )[:4000] or "(없음)",
        ),
        temperature=0.1,
    )
    score_dict = score.model_dump()
    score_dict["crime"] = crime
    # 가중 평균(각 0.25)은 LLM 에 맡기지 않고 코드로 계산한다.
    final = round(sum(score_dict[k] for k in _SCORE_KEYS) / len(_SCORE_KEYS), 3)
    score_dict["final_score"] = final
    context = build_context_item(crime, statutes, precedents, final)
    return score_dict, context


def legal_rag_score_node(state: dict) -> dict:
    candidates = state.get("crime_candidates", [])[: max(1, settings.top_n_candidates)]
    if not candidates:
        return {"stage": "supervisor", "legal_scores": [], "legal_context": [],
                "events": [event("legal_rag", "후보 없음 — 스킵")]}

    results: list[tuple[dict, dict]] = []
    # 후보별 파이프라인을 병렬 수행
    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as ex:
        futures = [ex.submit(_pipeline_for_crime, c, state) for c in candidates]
        for fut in futures:
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                logger.warning("Legal RAG 파이프라인 실패: %s", exc)

    scores = [r[0] for r in results]
    scores.sort(key=lambda s: s["final_score"], reverse=True)
    # Legal Context Store: 유의미한 점수의 Context 저장
    contexts = [r[1] for r in results if r[1]["score"] >= settings.hypothesis_min_confidence]
    if not contexts and results:
        contexts = [max(results, key=lambda r: r[1]["score"])[1]]

    return {
        "stage": "supervisor",
        "legal_scores": scores,
        "legal_context": contexts,
        "events": [event("legal_rag", f"후보 {len(scores)}건 법리검증 완료",
                         scores=[{"crime": s["crime"], "final_score": round(s["final_score"], 2)} for s in scores])],
    }


# ─────────────── 7단계: Supervisor 최종 판단 ───────────────
def _align_decision(d: dict, known: list[str]) -> dict:
    """LLM 이 쓴 죄명 표기를 실제 후보 죄명으로 맞춘다(예: '사기' → '사기죄').

    Legal Context 는 후보 죄명으로 저장되므로, 표기가 어긋나면 초안 작성 시
    법령·판례 근거가 통째로 빠진다.
    """
    primary = match_crime(d.get("primary_crime", ""), known) or (known[0] if known else d.get("primary_crime", ""))
    used = {primary}

    def _map(names: list[str]) -> list[str]:
        out = []
        for n in names:
            m = match_crime(n, known)
            if m and m not in used:
                used.add(m)
                out.append(m)
        return out

    secondary = _map(d.get("secondary_crimes", []))
    excluded = _map(d.get("excluded_crimes", []))
    # 어디에도 분류되지 않은 후보는 보조로 둔다(근거 누락 방지)
    for k in known:
        if k not in used:
            secondary.append(k)
            used.add(k)
    for r in d.get("ranking", []):
        r["crime"] = match_crime(r.get("crime", ""), known) or r.get("crime", "")
    return {**d, "primary_crime": primary, "secondary_crimes": secondary, "excluded_crimes": excluded}


def supervisor_decision_node(state: dict) -> dict:
    scores = state.get("legal_scores", [])
    if not scores:
        # 후보가 전무하면 사실관계 부족 — 그래도 진행 가능한 최소값 구성
        decision = {"primary_crime": "판단 불가", "secondary_crimes": [], "excluded_crimes": [],
                    "ranking": [], "rationale": "충분한 범죄 후보가 도출되지 않았습니다."}
        return {"stage": "drafting", "supervisor_decision": decision,
                "events": [event("supervisor", "후보 부족 — 판단 보류")]}

    decision: SupervisorDecision = structured(
        SupervisorDecision,
        "당신은 검토 범위를 결정하는 Supervisor Agent다.",
        prompts.SUPERVISOR.format(scores_json=json.dumps(scores, ensure_ascii=False, indent=2)),
        temperature=0.1,
    )
    d = _align_decision(decision.model_dump(), [s["crime"] for s in scores])
    return {
        "stage": "drafting",
        "supervisor_decision": d,
        "messages": [AIMessage(content=f"주요 검토 대상: {d['primary_crime']} / 보조: {', '.join(d['secondary_crimes']) or '없음'}")],
        "events": [event("supervisor", f"주요={d['primary_crime']}", decision=d)],
    }
