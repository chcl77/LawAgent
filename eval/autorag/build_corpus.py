"""법령 조문 → AutoRAG corpus.parquet.

앱의 조문 청킹(`app.rag.ingest.statute_documents`)을 그대로 사용해 서비스와 같은 문서 단위로 만든다.
프로젝트 가상환경(myvenv)에서 실행한다:

    myvenv\\Scripts\\python -m eval.autorag.build_corpus
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from app.rag.ingest import statute_documents

OUT_DIR = Path(__file__).resolve().parent / "data"


def doc_id_of(meta: dict, idx: int) -> str:
    """'형법.pdf' + '제347조' → '형법_제347조'. 조문 번호가 없으면 순번으로."""
    law = Path(meta.get("source", "law")).stem
    article = meta.get("article") or f"chunk{idx:04d}"
    return f"{law}_{article}"


def build() -> pd.DataFrame:
    docs = statute_documents()
    if not docs:
        raise SystemExit("data/ 에 형법.pdf 가 없습니다.")
    now = datetime.now()
    rows, seen = [], set()
    for i, d in enumerate(docs):
        did = doc_id_of(d.metadata, i)
        if did in seen:  # 같은 조문 번호가 두 번 잡힌 경우(드묾) 구분
            did = f"{did}_{i}"
        seen.add(did)
        rows.append({
            "doc_id": did,
            "contents": d.page_content,
            "path": d.metadata.get("source", ""),
            "metadata": {
                "last_modified_datetime": now,
                "article": d.metadata.get("article", ""),
                "title": d.metadata.get("title", ""),
                "chapter": d.metadata.get("chapter", ""),
            },
        })
    return pd.DataFrame(rows).reset_index(drop=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build()
    out = OUT_DIR / "corpus.parquet"
    df.to_parquet(out, index=False)
    print(f"[corpus] {len(df)}건 → {out}")
    print(df[["doc_id", "contents"]].head(3).to_string(max_colwidth=50))
    return 0


if __name__ == "__main__":
    sys.exit(main())
