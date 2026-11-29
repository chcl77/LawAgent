"""검색기 구성.

- 법령: BM25Retriever (키워드 검색)
- 판례: Hybrid Search = EnsembleRetriever(BM25Retriever + PGVector Vector Search)

요구사항에 따라 BM25Retriever / EnsembleRetriever 는 ``langchain_classic.retrievers`` 에서,
벡터스토어는 ``langchain_postgres.PGVector`` 를 사용한다. Postgres 연결이 불가하면
``InMemoryVectorStore`` 로 자동 폴백하여 데모 환경에서도 동작한다.
"""
from __future__ import annotations

import logging
import re
import threading
import uuid
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from app.config import settings
from app.llm import get_embeddings
from app.rag.ingest import statute_documents

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[가-힣]+|[A-Za-z]+|\d+")


def korean_preprocess(text: str) -> list[str]:
    """한국어 BM25 토크나이저(외부 형태소 분석기 불필요).

    기본 BM25 는 공백 분리라 '재물을' 과 '재물' 을 다른 단어로 본다. 한글 어절은 원형과
    음절 bigram 을 함께 색인해 조사·어미가 붙어도 매칭되도록 한다.
    """
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text or ""):
        tok = tok.lower()
        is_hangul = "가" <= tok[0] <= "힣"
        if is_hangul and len(tok) == 1:  # '제', '조', '후' 등 1음절은 잡음
            continue
        tokens.append(tok)
        if is_hangul and len(tok) >= 3:
            tokens.extend(tok[i:i + 2] for i in range(len(tok) - 1))
    return tokens


_ARTICLE_REF_RE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")


# ─────────────────────────── 법령 BM25 ───────────────────────────
@lru_cache
def statute_bm25() -> BM25Retriever | None:
    docs = statute_documents()
    if not docs:
        logger.warning("법령 문서가 없습니다. data/ 에 형법.pdf 를 두세요.")
        return None
    return BM25Retriever.from_documents(docs, preprocess_func=korean_preprocess)


def _direct_statutes(crime: str, legal_basis: str) -> list[Document]:
    """추정 조문 번호(legal_basis)·죄명과 정확히 일치하는 조문을 직접 찾는다."""
    from app.rag.context_store import normalize_crime

    docs = statute_documents()
    wanted_articles = [
        f"제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")
        for m in _ARTICLE_REF_RE.finditer(legal_basis or "")
    ]
    hits = [d for a in wanted_articles for d in docs if d.metadata.get("article") == a]
    n = normalize_crime(crime)
    if n:
        hits += [
            d for d in docs
            if any(normalize_crime(t) == n for t in re.split(r"[,ㆍ·]", d.metadata.get("title", "")))
        ]
    return hits


def search_statutes(query: str, k: int = 4, crime: str = "", legal_basis: str = "") -> list[Document]:
    """법령 검색: 조문번호/죄명 직접 매칭을 우선 배치하고 나머지를 BM25 로 채운다."""
    direct = _direct_statutes(crime, legal_basis) if (crime or legal_basis) else []
    retriever = statute_bm25()
    if retriever is None:
        return direct[:k]
    # 공유 인스턴스의 k 를 바꾸면 병렬 스레드 간 경쟁이 생기므로 사본으로 검색한다.
    bm25_hits = retriever.model_copy(update={"k": k + len(direct)}).invoke(f"{crime} {query}".strip())
    out: list[Document] = []
    seen: set[tuple[str, str]] = set()
    for d in [*direct, *bm25_hits]:  # BM25 는 사본 객체를 반환하므로 내용으로 중복 제거
        key = (d.metadata.get("article", ""), d.page_content[:80])
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
        if len(out) >= k:
            break
    return out


# ─────────────────────────── 판례 Hybrid ───────────────────────────
_pg_lock = threading.Lock()
_pg_available: bool | None = None  # None=미확인, False=연결 실패 이력(재시도 안 함)


def _make_vectorstore(docs: list[Document], collection: str):
    """PGVector 우선, 실패 시 InMemoryVectorStore 로 폴백. (store, is_pg) 반환."""
    global _pg_available
    embeddings = get_embeddings()
    if _pg_available is not False:
        try:
            from langchain_postgres import PGVector

            store = PGVector(
                embeddings=embeddings,
                collection_name=collection,
                connection=settings.database_url,
                use_jsonb=True,
                pre_delete_collection=True,
            )
            store.add_documents(docs)
            _pg_available = True
            logger.info("PGVector 컬렉션 '%s' 에 판례 %d건 색인", collection, len(docs))
            return store, True
        except Exception as exc:  # noqa: BLE001
            with _pg_lock:
                _pg_available = False
            logger.warning("PGVector 사용 불가 → 이후 인메모리로 동작: %s", exc)
    store = InMemoryVectorStore(embeddings)
    store.add_documents(docs)
    return store, False


@contextmanager
def build_precedent_hybrid_retriever(
    precedents: list[dict], k: int = 4
) -> Iterator[BaseRetriever | None]:
    """가져온 판례 데이터를 Document 로 변환 후 BM25+Vector 앙상블 검색기를 만든다.

    컨텍스트 매니저로 사용하며, 종료 시 요청 단위로 만든 PGVector 컬렉션을 삭제한다.
    """
    if not precedents:
        yield None
        return

    docs: list[Document] = []
    for p in precedents:
        content = "\n".join(
            filter(
                None,
                [
                    f"사건명: {p.get('title','')}",
                    f"법원: {p.get('court','')} 선고일: {p.get('date','')}",
                    f"판시사항: {p.get('holding','')}",
                    f"판결요지: {p.get('summary','')}",
                    p.get("reasoning", "")[:2000],
                ],
            )
        )
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "type": "precedent",
                    "id": p.get("id", ""),
                    "title": p.get("title", ""),
                    "court": p.get("court", ""),
                    "date": p.get("date", ""),
                    "casenum": p.get("casenum", ""),
                },
            )
        )

    bm25 = BM25Retriever.from_documents(docs, preprocess_func=korean_preprocess)
    bm25.k = k

    collection = f"prec_{uuid.uuid4().hex[:12]}"
    vs, is_pg = _make_vectorstore(docs, collection)
    vector_retriever = vs.as_retriever(search_kwargs={"k": k})

    try:
        # Hybrid Search: 키워드(BM25) + 의미(Vector) 결합
        yield EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.5, 0.5])
    finally:
        if is_pg:
            try:
                vs.delete_collection()
            except Exception as exc:  # noqa: BLE001
                logger.warning("PGVector 컬렉션 '%s' 삭제 실패: %s", collection, exc)
