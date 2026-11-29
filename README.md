# 고소장 작성 AI Agent

LangGraph 1.x 기반 멀티 에이전트로 **고소장 초안 작성**과 **증거 검토**를 수행하고,
FastAPI 백엔드 + 웹 프론트엔드로 에이전트의 동작 과정을 실시간으로 확인할 수 있는
실제 구현 레벨 프로젝트입니다.

## 아키텍처

```
브라우저(frontend/index.html)
        │  REST (세션/시작/HITL 재개/업로드/다운로드)
        ▼
FastAPI (app/main.py, app/api/*)
        │  start_run / resume_run
        ▼
LangGraph StateGraph (app/agent/graph.py)  ── InMemorySaver 체크포인터
  START → interview(루프) → fact_verify(HITL) → evidence_timeline
        → hypothesis ─(신뢰도 낮음)→ interview
                     └→ legal_rag → supervisor
        → drafting ↔ adversarial → supervise_revise ─(수정)→ drafting
                                                       └→ final_prepare → final_hitl(HITL)
        → export → END
        │
        ├─ RAG (app/rag): 형법.pdf BM25 + 판례 API + Hybrid(BM25+PGVector)
        └─ Services (app/services): OCR/STT(OpenAI), DOCX/PDF(python-docx/reportlab)
```

### 워크플로우 10단계 매핑
| 단계 | 구현 |
|---|---|
| 1. 능동적 인터뷰 | `nodes/intake.py: start_interview / interview` (육하원칙 핀셋 질문, `interrupt()`) |
| 2. 사실관계 검증(HITL) | `nodes/intake.py: fact_verify` (`interrupt()` → 승인/수정) |
| 3. 증거·타임라인 | `nodes/intake.py: evidence_timeline` + `services/media.py`(OCR/STT) |
| 4. Crime Hypothesis | `nodes/legal.py: hypothesis` (복수 후보 + 신뢰도, 낮으면 1단계 회귀) |
| 5. 후보별 독립 Legal RAG | `nodes/legal.py: _pipeline_for_crime` (병렬, 법령 BM25 + 판례 Hybrid) |
| 6. Legal Score | 구성요건/사실유사/증거부합/법령적합 4지표 종합 |
| 7. Supervisor 판단 | `nodes/legal.py: supervisor_decision` (주요/보조/제외) |
| 8. Multi-Agent 초안 루프 | `nodes/draft.py: drafting ↔ adversarial ↔ supervise_revise` |
| 9. 사용자 맞춤 HITL | `nodes/draft.py: final_prepare`(일반=체크리스트 / 전문가=보고서 생성) → `final_hitl`(`interrupt()`) |
| 10. 산출 & 제출 안내 | `nodes/draft.py: export` (DOCX/PDF + 제출 가이드) |

## 요구사항 반영
- **LangChain / LangGraph 1.x**
- 멀티턴: `Annotated[List[BaseMessage], operator.add]` (`app/agent/state.py`)
- LLM: `ChatOpenAI` (`app/llm.py`)
- 벡터스토어: `from langchain_postgres import PGVector` (연결 실패 시 인메모리 폴백)
- Hybrid Search: `from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever`
- HITL: `interrupt()` + `Command(resume=...)`
- 무한 루프 방지: 인터뷰 `MAX_INTERVIEW_TURNS`, 수정 `MAX_REVISION_ROUNDS`, 가설 회귀 `MAX_HYPOTHESIS_ROUNDS`

## 설치 & 실행

```powershell
# 1) 가상환경 & 의존성
myvenv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2) 환경변수 (.env) — .env.example 참고. OPENAI_API_KEY 필수.
#    DATABASE_URL 은 선택(Postgres+pgvector). 없으면 인메모리로 자동 동작.

# 3) (선택) 법령 인덱싱 점검
python -m scripts.ingest_law

# 4) 서버 실행
uvicorn app.main:app --reload --port 8000
```

브라우저에서 http://localhost:8000 접속 → 모드 선택 → 상황 입력/증거 업로드 → 상담 시작.

## PGVector (선택)
Postgres + pgvector 를 쓰려면:
```sql
CREATE DATABASE law_ai;
\c law_ai
CREATE EXTENSION IF NOT EXISTS vector;
```
`.env` 의 `DATABASE_URL` 을 실제 접속정보로 설정합니다. 미설정/연결 실패 시
판례 벡터 검색은 `InMemoryVectorStore` 로 폴백되어 데모가 그대로 동작합니다.

## 주의
- 본 도구의 산출물은 **참고용 초안**이며 법률 자문을 대체하지 않습니다.
- 판례 API(law.go.kr)는 승인된 `LAW_API_OC` 가 필요하며, 조회 실패 시 법령 근거만으로 진행됩니다.
프로젝트 개요
LangGraph 1.x 기반 고소장 작성 · 증거 검토 AI Agent. 사용자의 진술/증거로부터 육하원칙 사실관계를 구조화하고, 범죄 후보를 감별해 후보별 법리 검증(RAG)을 수행한 뒤, 멀티 에이전트 피드백 루프로 고소장 초안을 완성해 DOCX/PDF 로 산출한다. FastAPI 백엔드 + 웹 프론트로 에이전트 동작을 실시간 시각화한다. 전체 워크플로우와 단계별 매핑은 README.md 참고.

