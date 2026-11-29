"""FastAPI 진입점. `uvicorn app.main:app --reload` 로 실행한다."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import router
from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="고소장 작성 AI Agent",
    description="LangGraph 기반 고소장 초안 작성 · 증거 검토 에이전트",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # 쿠키 인증을 쓰지 않으므로 credentials 는 끈다(와일드카드 origin 과 함께 켜면 위험).
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "law_api_oc": settings.law_api_oc})


@app.get("/")
async def index():
    if FRONTEND.exists():
        return FileResponse(str(FRONTEND), media_type="text/html")
    return JSONResponse({"detail": "frontend/index.html 이 없습니다."}, status_code=404)
