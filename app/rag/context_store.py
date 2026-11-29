"""Legal Context Store.

Legal Score 가 높은 범죄 후보의 검증된 법령·판례 Context 를 세션 단위로 보관하여
Drafting Agent / Review Agent 가 재사용하도록 한다. 상태(State)에 직렬화되어 저장되므로
여기서는 조회/포맷 헬퍼만 제공한다.
"""
from __future__ import annotations

import re

_PAREN_RE = re.compile(r"[\(\[（【].*?[\)\]）】]")


def normalize_crime(name: str) -> str:
    """죄명 비교용 정규화: 괄호/공백/조문 표기 제거, 끝의 '죄' 제거.

    '사기죄', '사기', '사기 (형법 제347조)' → '사기'
    """
    s = _PAREN_RE.sub("", name or "")
    s = re.sub(r"(형법)?\s*제\s*\d+\s*조(의\s*\d+)?", "", s)
    s = re.sub(r"\s+", "", s)
    if len(s) > 1 and s.endswith("죄"):
        s = s[:-1]
    return s


def match_crime(name: str, known: list[str]) -> str | None:
    """`name` 을 `known` 후보 중 하나로 매칭한다(정확 → 정규화 일치 → 포함 관계)."""
    if not name:
        return None
    if name in known:
        return name
    n = normalize_crime(name)
    if not n:
        return None
    for k in known:
        if normalize_crime(k) == n:
            return k
    # 포함 관계는 가장 길이 차이가 적은 후보를 고른다(예: '컴퓨터등사용사기' vs '사기')
    contains = [k for k in known if (nk := normalize_crime(k)) and (n in nk or nk in n)]
    if contains:
        return min(contains, key=lambda k: abs(len(normalize_crime(k)) - len(n)))
    return None


def build_context_item(crime: str, statutes: list[str], precedents: list[dict], score: float) -> dict:
    return {
        "crime": crime,
        "statutes": statutes,
        "precedents": precedents,
        "score": round(score, 3),
    }


def format_context_for_prompt(items: list[dict], crimes: list[str] | None = None) -> str:
    """지정 죄명들의 법령·판례 Context 를 프롬프트용 텍스트로 직렬화."""
    lines: list[str] = []
    wanted = {normalize_crime(c) for c in crimes} if crimes else None
    for item in items:
        if wanted is not None and normalize_crime(item["crime"]) not in wanted:
            continue
        lines.append(f"### [{item['crime']}] (Legal Score={item['score']})")
        if item.get("statutes"):
            lines.append("· 관련 법령:")
            for s in item["statutes"][:5]:
                lines.append(f"  - {s.strip()[:500]}")
        if item.get("precedents"):
            lines.append("· 관련 판례:")
            for p in item["precedents"][:4]:
                head = f"{p.get('title','')} ({p.get('court','')} {p.get('casenum','')})".strip()
                summary = (p.get("summary") or p.get("holding") or "")[:400]
                lines.append(f"  - {head}: {summary}")
        lines.append("")
    return "\n".join(lines) if lines else "(참고할 법령·판례 Context 없음)"
