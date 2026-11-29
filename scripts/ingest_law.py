"""법령 PDF 인덱싱 점검 스크립트.

`data/` 아래 PDF(형법 등)를 로드해 조문 단위 청킹 결과와 BM25 검색 동작을 확인한다.
실행: python -m scripts.ingest_law
"""
from __future__ import annotations

import sys

# Windows 콘솔(cp949)에서도 한글/기호가 깨지지 않도록 UTF-8 로 강제
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from app.rag.ingest import statute_documents
from app.rag.retrievers import search_statutes


def main() -> int:
    docs = statute_documents()
    print(f"[ingest] 법령 청크 {len(docs)}건 로드")
    if not docs:
        print("  ! data/ 에 형법.pdf 를 넣어주세요.")
        return 1
    for d in docs[:3]:
        art = d.metadata.get("article", "?")
        print(f"  - {art}: {d.page_content[:60].strip()}...")

    q = "타인을 기망하여 재물을 편취"
    print(f"\n[bm25] '{q}' 검색:")
    for d in search_statutes(q, k=3):
        print(f"  - {d.metadata.get('article','?')}: {d.page_content[:70].strip()}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
