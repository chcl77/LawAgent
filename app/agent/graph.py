"""LangGraph 그래프 조립 및 실행 헬퍼.

워크플로우:
    START → interview(루프) → fact_verify(HITL) → evidence_timeline
          → hypothesis ─┬─(신뢰도 낮음)→ interview
                        └→ legal_rag → supervisor
          → drafting ↔ adversarial → supervise_revise ─┬─(수정)→ drafting
                                                        └→ final_prepare → final_hitl(HITL)
          → export → END        (final_hitl 보완 요청 시 → final_prepare 로 재검토)

HITL 은 `interrupt()` 로 일시정지하고, FastAPI 가 `Command(resume=...)` 로 재개한다.
체크포인터(InMemorySaver)가 thread_id 별 상태를 보존한다.
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    adversarial_node,
    drafting_node,
    evidence_timeline_node,
    export_node,
    fact_verify_node,
    final_hitl_node,
    final_prepare_node,
    hypothesis_node,
    interview_node,
    legal_rag_score_node,
    start_interview_node,
    supervisor_decision_node,
    supervisor_revise_node,
)
from app.agent.state import AgentState

try:  # langgraph 1.x
    from langgraph.checkpoint.memory import InMemorySaver as _Saver
except Exception:  # pragma: no cover
    from langgraph.checkpoint.memory import MemorySaver as _Saver  # type: ignore


def build_graph() -> StateGraph:
    g = StateGraph(AgentState)

    g.add_node("start_interview", start_interview_node)
    g.add_node("interview", interview_node)
    g.add_node("fact_verify", fact_verify_node)
    g.add_node("evidence_timeline", evidence_timeline_node)
    g.add_node("hypothesis", hypothesis_node)
    g.add_node("legal_rag", legal_rag_score_node)
    g.add_node("supervisor", supervisor_decision_node)
    g.add_node("drafting", drafting_node)
    g.add_node("adversarial", adversarial_node)
    g.add_node("supervise_revise", supervisor_revise_node)
    g.add_node("final_prepare", final_prepare_node)
    g.add_node("final_hitl", final_hitl_node)
    g.add_node("export", export_node)

    g.add_edge(START, "start_interview")
    g.add_edge("start_interview", "interview")
    # interview / fact_verify / hypothesis / supervise_revise / final_hitl 은
    # 각 노드가 Command(goto=...) 로 다음 노드를 직접 지정한다.
    g.add_edge("evidence_timeline", "hypothesis")
    g.add_edge("legal_rag", "supervisor")
    g.add_edge("supervisor", "drafting")
    g.add_edge("drafting", "adversarial")
    g.add_edge("adversarial", "supervise_revise")
    g.add_edge("final_prepare", "final_hitl")
    g.add_edge("export", END)

    return g


@lru_cache
def get_app():
    """컴파일된 그래프(체크포인터 포함)를 싱글턴으로 반환한다."""
    checkpointer = _Saver()
    return build_graph().compile(checkpointer=checkpointer)
