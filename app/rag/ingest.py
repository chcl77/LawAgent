"""형법 PDF 등 법령 문서를 로드하고 조문 단위로 청킹한다.

BM25Retriever 가 소비할 ``Document`` 리스트를 생성한다. 결과는 프로세스 내에서
캐시되어 반복 로드를 피한다.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

# 조문 헤더: 줄 맨 앞(들여쓰기 없음)의 "제347조(사기)" / "제347조의2(컴퓨터등 사용사기)" / "제5조 삭제".
# - 본문 중 인용("제347조의 죄를 범한…")은 괄호 제목이 없으므로 매칭되지 않는다.
# - 목차 항목은 들여쓰기가 있어 제외된다.
_ARTICLE_RE = re.compile(
    r"^(제\s?\d+\s?조(?:의\s?\d+)?)(?:\(([^)\n]{1,40})\)|(?=\s+삭제))", re.MULTILINE
)
_CHAPTER_RE = re.compile(r"^\s*(제\s?\d+\s?장\s+[^\n]+)$", re.MULTILINE)
_ADDENDA_RE = re.compile(r"^\s*부칙\b", re.MULTILINE)
_FOOTER_RE = re.compile(r"^법제처\s+\d+\s+국가법령정보센터\s*\n(?:[^\n]{0,20}\n)?", re.MULTILINE)


def _clean_text(text: str) -> str:
    """페이지 머리말/꼬리말을 제거하고 부칙 이후를 잘라낸다(부칙의 '제1조(시행일)' 오염 방지)."""
    text = _FOOTER_RE.sub("", text)
    m = _ADDENDA_RE.search(text)
    return text[: m.start()] if m else text


def _read_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        parts.append(txt)
    return "\n".join(parts)


def _split_by_article(text: str, source: str) -> list[Document]:
    """조문 헤더를 기준으로 분할한다. 실패 시 문자 기반 스플리터로 폴백."""
    text = _clean_text(text)
    matches = list(_ARTICLE_RE.finditer(text))
    chapters = [(m.start(), m.group(1).strip()) for m in _CHAPTER_RE.finditer(text)]
    docs: list[Document] = []
    if len(matches) >= 3:
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            # 다음 조문 앞의 장(章) 제목은 본문에서 제거
            body = _CHAPTER_RE.sub("", text[start:end]).strip()
            if len(body) < 10:
                continue
            article = m.group(1).replace(" ", "")
            title = (m.group(2) or "").strip()
            chapter = next((c for pos, c in reversed(chapters) if pos < start), "")
            # 장 제목은 본문에 섞으면 같은 장의 짧은 조문(상습범·미수범 등)이 BM25 상위를
            # 독식하므로 메타데이터로만 보관한다.
            docs.append(
                Document(
                    page_content=body,
                    metadata={"source": source, "article": article, "title": title,
                              "chapter": chapter, "type": "statute"},
                )
            )
    if docs:
        return docs

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    return [
        Document(page_content=c, metadata={"source": source, "type": "statute"})
        for c in splitter.split_text(text)
    ]


@lru_cache
def load_statute_documents() -> tuple[Document, ...]:
    """`data/` 아래 모든 PDF(형법 등)를 로드해 조문 단위 Document 로 반환."""
    docs: list[Document] = []
    data_dir: Path = settings.data_dir
    if not data_dir.exists():
        return tuple()
    for pdf in sorted(data_dir.glob("*.pdf")):
        try:
            text = _read_pdf_text(pdf)
        except Exception:  # noqa: BLE001 - 손상된 PDF는 건너뛴다
            continue
        docs.extend(_split_by_article(text, source=pdf.name))
    return tuple(docs)


def statute_documents() -> list[Document]:
    return list(load_statute_documents())
