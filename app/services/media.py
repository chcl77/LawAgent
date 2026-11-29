"""증거 파일에서 텍스트를 추출한다.

- PDF/TXT: 로컬 파서(pypdf)
- 이미지: OpenAI 비전 모델(gpt-4o) 또는 Gemini 로 OCR
- 오디오: OpenAI Whisper 또는 Gemini 로 STT

공급자는 ``settings.provider`` 를 따른다(OpenAI 키가 없고 Gemini 키가 있으면 Gemini).
키가 없거나 호출이 실패하면 빈 텍스트와 사유를 반환하여 파이프라인을 막지 않는다.
"""
from __future__ import annotations

import base64
import logging
import mimetypes
from pathlib import Path

from pypdf import PdfReader

from app.config import settings

logger = logging.getLogger(__name__)

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".flac"}
TEXT_EXT = {".txt", ".md", ".csv"}


def classify(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in TEXT_EXT:
        return "text"
    return "unknown"


OCR_PROMPT = (
    "이 이미지(계좌이체 내역, 대화 캡처, 문서 사진 등)의 "
    "모든 한국어/숫자 텍스트를 원문 그대로 추출해줘. 설명 없이 텍스트만."
)
STT_PROMPT = (
    "이 오디오의 발화를 한국어 원문 그대로 받아써줘. 요약·설명·화자 추정 없이 "
    "들리는 말만 텍스트로 출력해."
)

# Windows 의 mimetypes 레지스트리에 없는 경우가 많아 오디오 MIME 은 직접 지정한다.
_AUDIO_MIME = {
    ".mp3": "audio/mp3", ".wav": "audio/wav", ".m4a": "audio/mp4", ".ogg": "audio/ogg",
    ".webm": "audio/webm", ".flac": "audio/flac",
}
# Gemini 요청 본문 인라인 한도(약 20MB)보다 크면 Files API 로 업로드한다.
_GEMINI_INLINE_LIMIT = 15 * 1024 * 1024


def _client():
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key)


def _gemini_client():
    from google import genai

    return genai.Client(api_key=settings.google_api_key)


def _gemini_generate(path: Path, mime: str, prompt: str, model: str) -> str:
    """파일 1개 + 지시문으로 Gemini 를 호출해 텍스트를 반환한다.

    주 모델이 한도 초과(429)·과부하(5xx)면 ``GEMINI_FALLBACK_MODELS`` 순으로 재시도한다.
    """
    from google.genai import errors, types

    client = _gemini_client()
    if path.stat().st_size > _GEMINI_INLINE_LIMIT:
        media = client.files.upload(file=str(path), config={"mime_type": mime})
    else:
        media = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)

    models = list(dict.fromkeys([model, *settings.gemini_fallback_list]))
    for i, name in enumerate(models):
        try:
            resp = client.models.generate_content(
                model=name,
                contents=[media, prompt],
                config=types.GenerateContentConfig(temperature=0),
            )
            return (resp.text or "").strip()
        except errors.APIError as exc:
            retryable = exc.code == 429 or (exc.code or 0) >= 500
            if not retryable or i == len(models) - 1:
                raise
            logger.warning("Gemini %s 사용 불가(%s) → %s 로 전환", name, exc.code, models[i + 1])
    return ""


def _extract_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF 추출 실패 %s: %s", path, exc)
        return ""


def _ocr_image(path: Path) -> str:
    try:
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
        if settings.provider == "gemini":
            return _gemini_generate(path, mime, OCR_PROMPT, settings.active_vision_model)
        b64 = base64.b64encode(path.read_bytes()).decode()
        resp = _client().chat.completions.create(
            model=settings.active_vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
            temperature=0,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("이미지 OCR 실패 %s: %s", path, exc)
        return ""


def _stt_audio(path: Path) -> str:
    try:
        if settings.provider == "gemini":
            mime = _AUDIO_MIME.get(path.suffix.lower()) or mimetypes.guess_type(str(path))[0] or "audio/mpeg"
            return _gemini_generate(path, mime, STT_PROMPT, settings.active_stt_model)
        with path.open("rb") as f:
            tr = _client().audio.transcriptions.create(model=settings.active_stt_model, file=f)
        return (getattr(tr, "text", "") or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("오디오 STT 실패 %s: %s", path, exc)
        return ""


def extract_text(path: Path) -> dict:
    """단일 증거 파일 → {name, kind, text}."""
    kind = classify(path)
    if kind == "pdf":
        text = _extract_pdf(path)
    elif kind == "image":
        text = _ocr_image(path)
    elif kind == "audio":
        text = _stt_audio(path)
    elif kind == "text":
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    else:
        text = ""
    return {"name": path.name, "path": str(path), "kind": kind, "text": text}
