"""세션 생성 / 시작 / HITL 재개 / 증거 업로드 / 산출물 다운로드 라우트."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from app.agent.runner import get_snapshot, resume_command, stream_events
from app.api.schemas import (
    CreateSessionRequest,
    CreateSessionResponse,
    RespondRequest,
    Snapshot,
    StartRequest,
)
from app.config import settings
from app.services.media import extract_text

router = APIRouter(prefix="/api")

# 세션 메타 저장소 (그래프 상태 자체는 체크포인터가 보관)
SESSIONS: dict[str, dict] = {}


def _require(session_id: str) -> dict:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    return sess


def _snap(session_id: str, snap: dict) -> Snapshot:
    return Snapshot(session_id=session_id, **snap)


@router.post("/sessions", response_model=CreateSessionResponse)
async def create_session(req: CreateSessionRequest):
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"mode": req.mode, "started": False,
                     "pending_files": [], "pending_texts": []}
    return CreateSessionResponse(session_id=sid, mode=req.mode)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # Whisper STT 업로드 한도와 동일


def _unique_path(directory: Path, filename: str) -> Path:
    """같은 이름의 증거가 이미 있으면 덮어쓰지 않고 '이름 (2).ext' 로 저장한다."""
    name = Path(filename or "").name or f"evidence_{uuid.uuid4().hex[:6]}"
    dest = directory / name
    stem, suffix, n = dest.stem, dest.suffix, 2
    while dest.exists():
        dest = directory / f"{stem} ({n}){suffix}"
        n += 1
    return dest


@router.post("/sessions/{session_id}/evidence", response_model=Snapshot)
async def upload_evidence(session_id: str, files: list[UploadFile] = File(...)):
    sess = _require(session_id)
    sess_dir = settings.upload_dir / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)

    new_files, new_texts = [], []
    for uf in files:
        data = await uf.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413,
                                detail=f"'{uf.filename}' 파일이 너무 큽니다(최대 25MB).")
        dest = _unique_path(sess_dir, uf.filename)
        dest.write_bytes(data)
        info = await run_in_threadpool(extract_text, dest)
        new_files.append({"name": dest.name, "path": str(dest), "kind": info["kind"]})
        new_texts.append(info)

    # 시작 전: start 시 초기 상태로 주입 / 실행 중: 다음 respond 의 Command.update 로 주입
    sess["pending_files"].extend(new_files)
    sess["pending_texts"].extend(new_texts)
    pending = [{"name": f["name"], "kind": f["kind"]} for f in sess["pending_files"]]

    if sess["started"]:
        snap = _snap(session_id, get_snapshot(session_id))
        snap.evidence = snap.evidence + pending
        return snap
    return Snapshot(session_id=session_id, status="pending", evidence=pending)


_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # nginx 등 프록시 버퍼링 비활성화
}


async def _sse(session_id: str, graph_input) -> "StreamingResponse":
    """LangGraph 스트림을 SSE 이벤트로 중계한다. 각 노드 완료마다 스냅샷을 push."""
    async def gen():
        # stream_events 는 blocking 제너레이터 → threadpool 로 비동기 소비
        async for typ, snap in iterate_in_threadpool(stream_events(session_id, graph_input)):
            snap["session_id"] = session_id
            yield f"event: {typ}\ndata: {json.dumps(snap, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/sessions/{session_id}/start")
async def start_session(session_id: str, req: StartRequest):
    """세션을 시작하고 그래프 진행 상황을 SSE 로 스트리밍한다."""
    sess = _require(session_id)
    if sess["started"]:
        raise HTTPException(status_code=400, detail="이미 시작된 세션입니다.")
    mode = req.mode or sess["mode"]
    sess["mode"] = mode
    sess["started"] = True

    messages = [HumanMessage(content=req.statement)] if req.statement.strip() else []
    initial_state = {
        "messages": messages,
        "mode": mode,
        "status": "running",
        "stage": "interview",
        "facts": {},
        "facts_complete": False,
        "interview_turns": 0,
        "max_interview_turns": settings.max_interview_turns,
        "evidence_files": sess.pop("pending_files"),
        "evidence_texts": sess.pop("pending_texts"),
        "timeline": [],
        "hypothesis_rounds": 0,
        "revision_rounds": 0,
        "max_revision_rounds": settings.max_revision_rounds,
        "revision_instructions": "",
        "events": [],
    }
    sess["pending_files"], sess["pending_texts"] = [], []
    return await _sse(session_id, initial_state)


@router.post("/sessions/{session_id}/respond")
async def respond(session_id: str, req: RespondRequest):
    """HITL 재개. 그래프 진행 상황을 SSE 로 스트리밍한다."""
    sess = _require(session_id)
    if not sess["started"]:
        raise HTTPException(status_code=400, detail="아직 시작되지 않은 세션입니다.")
    files, texts = sess["pending_files"], sess["pending_texts"]
    sess["pending_files"], sess["pending_texts"] = [], []
    cmd = await run_in_threadpool(resume_command, session_id, req.value, files, texts)
    return await _sse(session_id, cmd)


@router.get("/sessions/{session_id}", response_model=Snapshot)
async def get_session(session_id: str):
    _require(session_id)
    return _snap(session_id, get_snapshot(session_id))


@router.get("/sessions/{session_id}/download/{fmt}")
async def download(session_id: str, fmt: str):
    _require(session_id)
    if fmt not in {"pdf", "docx"}:
        raise HTTPException(status_code=400, detail="지원 형식: pdf, docx")
    snap = get_snapshot(session_id)
    path = snap.get("output_pdf") if fmt == "pdf" else snap.get("output_docx")
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="아직 생성된 문서가 없습니다.")
    media = "application/pdf" if fmt == "pdf" else \
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    return FileResponse(path, media_type=media, filename=Path(path).name)
