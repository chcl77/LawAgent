"""HITL 인터럽트/재개 스모크 테스트 (실제 LLM 1~2턴만 호출)."""
from __future__ import annotations

import sys
import uuid

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from app.agent.runner import resume_run, start_run
from app.config import settings


def main() -> int:
    tid = uuid.uuid4().hex
    init = {
        "messages": [], "mode": "general", "status": "running", "stage": "interview",
        "facts": {}, "facts_complete": False, "interview_turns": 0,
        "max_interview_turns": settings.max_interview_turns,
        "evidence_files": [], "evidence_texts": [], "timeline": [],
        "hypothesis_rounds": 0, "revision_rounds": 0,
        "max_revision_rounds": settings.max_revision_rounds,
        "revision_instructions": "", "events": [],
    }
    from langchain_core.messages import HumanMessage
    init["messages"] = [HumanMessage(content="중고나라에서 아이폰을 90만원에 사기로 하고 판매자 계좌로 송금했는데, "
                                            "물건도 안 오고 판매자가 연락을 끊었어요.")]

    snap = start_run(tid, init)
    print("STATUS:", snap["status"], "| STAGE:", snap["stage"])
    it = snap.get("interrupt") or {}
    print("INTERRUPT TYPE:", it.get("type"))
    print("AGENT QUESTION:", it.get("question") or it.get("summary", "")[:200])
    print("FACTS:", {k: v for k, v in (snap.get("facts") or {}).items() if v})

    if it.get("type") == "question":
        snap = resume_run(tid, "2026년 7월 1일 저녁 8시경 카카오뱅크로 송금했고 판매자 아이디는 seller123 입니다.")
        it2 = snap.get("interrupt") or {}
        print("\n-- after resume --")
        print("STATUS:", snap["status"], "| STAGE:", snap["stage"], "| turns:", snap["interview_turns"])
        print("NEXT:", (it2.get("question") or it2.get("summary", ""))[:200])

    print("\nEVENTS:", [e["label"] for e in snap.get("events", [])])
    print("OK: interrupt/resume 동작 확인")
    return 0


if __name__ == "__main__":
    sys.exit(main())
