"""국가법령정보 공동활용(law.go.kr) 판례 API 클라이언트.

- 검색:  GET /DRF/lawSearch.do?target=prec
- 본문:  GET /DRF/lawService.do?target=prec

OC(기관코드) 미승인 등으로 조회가 실패하면 빈 리스트를 반환하여 상위 로직이
법령 근거만으로도 동작하도록 한다(그레이스풀 디그레이드).
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

_SEARCH_URL = "http://www.law.go.kr/DRF/lawSearch.do"
_SERVICE_URL = "http://www.law.go.kr/DRF/lawService.do"


def _get_json(url: str, params: dict) -> dict | None:
    try:
        resp = httpx.get(url, params=params, timeout=15.0)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if "json" in ctype or resp.text.strip().startswith("{"):
            return resp.json()
        logger.warning("판례 API 비 JSON 응답: %s", ctype)
    except Exception as exc:  # noqa: BLE001
        logger.warning("판례 API 요청 실패(%s): %s", url, exc)
    return None


def search_precedents(query: str, display: int = 10) -> list[dict]:
    """검색어로 판례 목록을 조회한다. 반환: [{id, title, court, date, casenum}]."""
    data = _get_json(
        _SEARCH_URL,
        {"OC": settings.law_api_oc, "target": "prec", "type": "JSON",
         "query": query, "display": display, "search": 2},
    )
    if not data:
        return []
    root = data.get("PrecSearch") or data.get("prec") or {}
    items = root.get("prec") if isinstance(root, dict) else None
    if isinstance(items, dict):
        items = [items]
    results: list[dict] = []
    for it in items or []:
        results.append(
            {
                "id": str(it.get("판례일련번호", "")).strip(),
                "title": (it.get("사건명") or "").strip(),
                "court": (it.get("법원명") or "").strip(),
                "date": (it.get("선고일자") or "").strip(),
                "casenum": (it.get("사건번호") or "").strip(),
            }
        )
    return [r for r in results if r["id"]]


def fetch_precedent_detail(prec_id: str) -> dict | None:
    """판례 일련번호로 판시사항/판결요지/전문을 조회한다."""
    data = _get_json(
        _SERVICE_URL,
        {"OC": settings.law_api_oc, "target": "prec", "type": "JSON", "ID": prec_id},
    )
    if not data:
        return None
    body = data.get("PrecService") or data
    def _clean(v) -> str:
        if isinstance(v, list):
            v = " ".join(str(x) for x in v)
        return (v or "").replace("<br/>", "\n").strip()

    return {
        "id": prec_id,
        "title": _clean(body.get("사건명")),
        "court": _clean(body.get("법원명")),
        "date": _clean(body.get("선고일자")),
        "casenum": _clean(body.get("사건번호")),
        "holding": _clean(body.get("판시사항")),
        "summary": _clean(body.get("판결요지")),
        "reasoning": _clean(body.get("판례내용"))[:6000],
    }


def collect_precedents(query: str, limit: int = 6) -> list[dict]:
    """검색 → 상세 조회를 묶어 본문이 포함된 판례 리스트를 반환한다."""
    hits = search_precedents(query, display=limit)
    if not hits:
        return []
    # 상세 조회는 건당 최대 15초 → 순차 호출 시 수십 초가 걸리므로 병렬로 수행한다.
    with ThreadPoolExecutor(max_workers=min(6, len(hits))) as ex:
        details = list(ex.map(lambda h: fetch_precedent_detail(h["id"]), hits))
    out: list[dict] = []
    for hit, detail in zip(hits, details):
        if detail and (detail["summary"] or detail["reasoning"]):
            out.append(detail)
        else:
            out.append(hit)  # 상세 실패 시 메타만이라도 유지
    return out
