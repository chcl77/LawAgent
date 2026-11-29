"""최종 고소장을 DOCX / PDF 로 생성한다.

- DOCX: python-docx
- PDF: reportlab (한글은 내장 CID 폰트 HYSMyeongJo-Medium 사용 → 외부 TTF 불필요)
"""
from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime
from pathlib import Path

from docx import Document as Docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.config import settings

logger = logging.getLogger(__name__)

_KOR_FONT = "HYSMyeongJo-Medium"
_font_registered = False


def _ensure_font() -> None:
    global _font_registered
    if not _font_registered:
        pdfmetrics.registerFont(UnicodeCIDFont(_KOR_FONT))
        _font_registered = True


def _basename(prefix: str = "고소장") -> str:
    # 초 단위 타임스탬프만으로는 동시 세션 간 파일명이 충돌하므로 짧은 난수를 덧붙인다.
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_TITLE_TEXTS = {"고소장", "고 소 장"}


def _parse_line(raw: str) -> tuple[str, str]:
    """한 줄을 (종류, 텍스트) 로 분류한다. 종류: title | heading | body | blank.

    LLM 출력에 섞인 마크다운(#, **, __, `)은 제거한다.
    """
    line = raw.rstrip()
    if not line.strip():
        return "blank", ""
    is_heading = bool(_HEADING_RE.match(line))
    text = _HEADING_RE.sub("", line)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = text.replace("`", "").strip()
    if text.strip("*_ ") in _TITLE_TEXTS:
        return "title", text.strip("*_ ")
    if re.fullmatch(r"[-*_]{3,}", text):  # 마크다운 수평선
        return "blank", ""
    return ("heading" if is_heading else "body"), text


def _set_korean_font(run, name: str = "맑은 고딕") -> None:
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def to_docx(text: str, filename: str | None = None) -> Path:
    doc = Docx()
    style = doc.styles["Normal"]
    style.font.name = "맑은 고딕"
    style.font.size = Pt(11)
    # 한글(동아시아) 글꼴은 eastAsia 속성을 따로 지정해야 적용된다.
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "맑은 고딕")

    for raw in text.split("\n"):
        kind, line = _parse_line(raw)
        p = doc.add_paragraph()
        if kind == "blank":
            continue
        run = p.add_run(line)
        _set_korean_font(run)
        if kind == "title":
            run.bold = True
            run.font.size = Pt(18)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "heading":
            run.bold = True
            run.font.size = Pt(13)

    out = settings.output_dir / f"{filename or _basename()}.docx"
    doc.save(str(out))
    return out


def to_pdf(text: str, filename: str | None = None) -> Path:
    _ensure_font()
    out = settings.output_dir / f"{filename or _basename()}.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        topMargin=20 * mm, bottomMargin=20 * mm,
        leftMargin=22 * mm, rightMargin=22 * mm,
    )
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontName=_KOR_FONT,
                          fontSize=11, leading=18)
    title = ParagraphStyle("title", parent=styles["Title"], fontName=_KOR_FONT,
                           fontSize=18, leading=24, alignment=1)
    heading = ParagraphStyle("heading", parent=body, fontSize=13, spaceBefore=8,
                             spaceAfter=4, leading=20)

    flow = []
    styles_by_kind = {"title": title, "heading": heading, "body": body}
    for raw in text.split("\n"):
        kind, line = _parse_line(raw)
        if kind == "blank":
            flow.append(Spacer(1, 6))
            continue
        safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        flow.append(Paragraph(safe, styles_by_kind[kind]))
    doc.build(flow)
    return out


def export_document(text: str) -> dict:
    base = _basename()
    docx_path = to_docx(text, base)
    try:
        pdf_path = to_pdf(text, base)
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF 생성 실패: %s", exc)
        pdf_path = None
    return {
        "docx": str(docx_path),
        "pdf": str(pdf_path) if pdf_path else "",
    }
