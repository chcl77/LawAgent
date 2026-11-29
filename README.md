# 고소장 작성 AI Agent

LangGraph 1.x 기반 멀티 에이전트로 **고소장 초안 작성**과 **증거 검토**를 수행하고,
FastAPI 백엔드 + 웹 프론트엔드로 에이전트의 동작 과정을 실시간으로 확인할 수 있는
실제 구현 레벨 프로젝트입니다.

## 실행 화면

> 아래 화면은 실제 웹 프론트엔드(`frontend/index.html`)에 **중고거래 사기 예시 사건 데이터**를 넣어 렌더링한 것입니다.
> 인물·계좌 정보는 가상이며, 점수·문구는 실제 실행 시 사건과 모델에 따라 달라집니다.

### 1. 상담 시작
사용자 유형(일반/전문가)을 고르고 상황을 자유롭게 적은 뒤, 이체 내역·대화 캡처·녹음 같은 증거 파일을 올립니다.
이미지는 OCR, 오디오는 STT로 텍스트를 자동 추출합니다.

![상담 시작 화면](docs/images/01_start.png)

### 2. 능동적 인터뷰
AI가 육하원칙 중 빠진 사실을 한 번에 하나씩 질문합니다. 상단에 10단계 진행 상황이 실시간으로 표시됩니다.

![인터뷰 화면](docs/images/02_interview.png)

### 3. 사실관계 확인 (HITL)
인터뷰로 정리한 사실관계를 사용자가 확인하고, 틀린 부분은 고쳐 달라고 요청할 수 있습니다.

![사실관계 확인 화면](docs/images/03_fact_verify.png)

### 4. 범죄 후보 · 법리 검증 · 검토 범위
범죄 후보별로 법령·판례를 검색해 구성요건 충족·판례 사실 유사·증거 부합·법령 적합 4개 지표로 점수를 매기고,
Supervisor가 고소장에 담을 주요/보조/제외 죄명을 정합니다.

![법리 검증 화면](docs/images/04_analysis.png)

### 5. 반박 검토 · 최종 확인 (HITL)
피의자 입장에서 초안의 약점을 공격하는 반박 검토를 거쳐 초안을 보완한 뒤, 사용자가 체크리스트로 최종 확인합니다.
(전문가 모드는 체크리스트 대신 법리 검토 보고서가 제공됩니다.)

![최종 확인 화면](docs/images/05_final_review.png)

### 6. 문서 산출 · 제출 안내
고소장을 Word/PDF로 내려받고, 관할 수사기관·제출 방법·함께 낼 증거 안내를 받습니다.

![완료 화면](docs/images/06_done.png)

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
        ├─ LLM (app/llm.py): OpenAI 또는 Gemini 자동 선택 + 한도 초과 시 대체 모델 전환
        ├─ RAG (app/rag): 형법.pdf BM25 + 판례 API + Hybrid(BM25+PGVector)
        └─ Services (app/services): OCR/STT(OpenAI 또는 Gemini), DOCX/PDF(python-docx/reportlab)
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
- LLM: `ChatOpenAI` / `ChatGoogleGenerativeAI` 자동 선택 (`app/llm.py`, 아래 [LLM 공급자](#llm-공급자-openai--gemini) 참고)
- 벡터스토어: `from langchain_postgres import PGVector` (연결 실패 시 인메모리 폴백)
- Hybrid Search: `from langchain_classic.retrievers import BM25Retriever, EnsembleRetriever`
- HITL: `interrupt()` + `Command(resume=...)`
- 무한 루프 방지: 인터뷰 `MAX_INTERVIEW_TURNS`, 수정 `MAX_REVISION_ROUNDS`, 가설 회귀 `MAX_HYPOTHESIS_ROUNDS`

## 설치 & 실행

Python 3.12 기준입니다.

```powershell
# 1) 가상환경 & 의존성
python -m venv myvenv
myvenv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2) 환경변수 — .env.example 을 복사한 뒤 API 키를 넣는다.
Copy-Item .env.example .env
#    OPENAI_API_KEY 또는 GOOGLE_API_KEY(Gemini) 중 하나는 필수.
#    DATABASE_URL 은 선택(Postgres+pgvector). 없으면 인메모리로 자동 동작.

# 3) (선택) 법령 인덱싱 점검
python -m scripts.ingest_law

# 4) 서버 실행
uvicorn app.main:app --reload --port 8000
```

브라우저에서 http://localhost:8000 접속 → 모드 선택 → 상황 입력/증거 업로드 → 상담 시작.

> PowerShell 에서 `Activate.ps1` 실행이 막히면 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 를 먼저 실행하세요.

## LLM 공급자 (OpenAI / Gemini)

`.env` 의 키에 따라 공급자가 자동으로 정해집니다(`app/config.py: Settings.provider`).

| `.env` 상태 | 사용 공급자 |
|---|---|
| `OPENAI_API_KEY` 있음 | OpenAI (`CHAT_MODEL`, `EMBED_MODEL`, `VISION_MODEL`, `STT_MODEL`) |
| OpenAI 키가 비었거나 `"sk-..."` 그대로 + `GOOGLE_API_KEY`(또는 `GEMINI_API_KEY`) 있음 | Gemini (`GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, `GEMINI_VISION_MODEL`, `GEMINI_STT_MODEL`) |
| 둘 다 있음 | OpenAI. `LLM_PROVIDER="gemini"` 로 강제 지정 가능 |

- 에이전트 노드는 LangChain 공통 인터페이스(`BaseChatModel`, `Embeddings`)만 사용하므로 공급자와 무관하게 동작합니다.
- Gemini 는 이미지·오디오를 직접 입력받으므로 증거 OCR/STT 도 같은 모델 계열로 처리합니다(`app/services/media.py`).
- **대체 모델 전환**: 주 모델이 사용량 한도(429)·과부하(503)이면 `GEMINI_FALLBACK_MODELS`(기본 `gemini-3.5-flash-lite`) → (키가 있으면) OpenAI 순으로 자동 전환합니다. 무료 등급 한도는 모델별로 집계되므로 다른 모델로 넘기면 계속 진행됩니다.

### Gemini 무료 등급에서 쓸 때
무료 등급은 생성 모델이 **모델당 하루 20회**라, 상담 1회(LLM 호출 약 25~40회)를 끝까지 진행하기 어렵습니다. 호출 수를 줄이려면 `.env` 에 다음을 설정하세요(약 15~22회로 감소).

```env
MAX_REVISION_ROUNDS="1"   # 초안 수정 라운드
TOP_N_CANDIDATES="2"      # 법리 검증할 범죄 후보 수(후보당 LLM 2회)
```

안정적으로 쓰려면 유료 등급(결제 등록)을 권장합니다.

## PGVector (선택)
Postgres + pgvector 를 쓰려면:
```sql
CREATE DATABASE law_ai;
\c law_ai
CREATE EXTENSION IF NOT EXISTS vector;
```
`.env` 의 `DATABASE_URL` 을 실제 접속정보로 설정합니다. 미설정/연결 실패 시
판례 벡터 검색은 `InMemoryVectorStore` 로 폴백되어 데모가 그대로 동작합니다.

## 검색 품질 평가 (AutoRAG)

[AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG)(legacy 버전)로 **법령 검색** 조합을 오프라인에서 비교합니다.
AutoRAG 는 서비스 실행에 넣지 않고, 가장 좋은 설정만 `app/rag/retrievers.py` 에 옮기는 용도입니다. 코드는 `eval/autorag/` 에 있습니다.

| 파일 | 역할 | 실행 환경 |
|---|---|---|
| `build_corpus.py` | 형법 조문 408개 → `corpus.parquet` (서비스와 같은 조문 단위 청킹) | `myvenv` |
| `qa_spec.py`, `build_qa.py` | 평가 질문 생성: 조문 41개 × 사례 5개(Gemini 합성) + 수기 경계 사례 24개, dev/test 7:3 분할 | `myvenv` |
| `baseline_eval.py` | 서비스 검색(죄명 직접 매칭 + BM25)과 개선 후보를 같은 지표로 측정. AutoRAG 가 흉내 낼 수 없는 서비스 구조를 직접 계산 | `myvenv` |
| `run_eval.py`, `config_*.yaml` | AutoRAG trial 실행(BM25 토크나이저 · Gemini 의미 검색 · 하이브리드 비교) | AutoRAG 전용 가상환경 |
| `compare.py` | AutoRAG 결과와 기존 방식 성적을 한 표로 비교 | `myvenv` |

```powershell
# 데이터 만들기 (Gemini 호출 약 10회)
myvenv\Scripts\python -m eval.autorag.build_corpus
myvenv\Scripts\python -m eval.autorag.build_qa

# 기존 방식 측정 (API 호출 없음) / 의미 검색 후보 포함 (임베딩 호출, 결과 캐시)
myvenv\Scripts\python -m eval.autorag.baseline_eval
myvenv\Scripts\python -m eval.autorag.baseline_eval --semantic

# AutoRAG trial — 별도 가상환경(경로가 짧아야 함, 아래 참고)
C:\venvs\law-autorag\Scripts\python eval\autorag\run_eval.py --gemini --config eval\autorag\config_phase2.yaml --qa qa_unnamed_dev.parquet --project phase2_unnamed_dev
myvenv\Scripts\python -m eval.autorag.compare --split dev
```

### 지금까지 결과 (법령 검색, recall@4 / MRR)

| 방식 | 죄명 포함 질문 | 사실관계만 있는 질문 |
|---|---|---|
| 현재 서비스: 죄명 직접 매칭 → bigram BM25로 채움 | 1.000 / 0.951 | 0.156 / 0.125 |
| Gemini 의미 검색만 | 0.975 / 0.926 | **0.811** / 0.641 |
| 직접 매칭 → BM25 + 의미 검색 RRF 로 채움 (후보) | **1.000 / 0.974** | 0.672 / 0.367 |
| AutoRAG BM25 (`ko_kiwi`) | 0.508 / 0.357 | 0.066 / 0.044 |

- dev 데이터(122문항) 기준입니다. test 데이터 확인과 서비스 반영은 아직 진행 전입니다.
- 일상어로 쓴 사실관계를 법률 용어로 된 조문과 이어 주는 데는 키워드 검색보다 의미 검색이 크게 유리합니다.
- 평가 질문의 죄명을 조문 제목과 같게 만들었으므로 "죄명 포함" 결과는 서비스에 유리한 조건입니다.

### AutoRAG 설치 시 주의 (Windows)
- **경로 길이 제한**: 프로젝트 폴더 안에 가상환경을 만들면 260자 제한으로 설치가 실패하므로 짧은 경로에 만듭니다.
  ```powershell
  python -m venv C:\venvs\law-autorag
  C:\venvs\law-autorag\Scripts\python -m pip install "AutoRAG[ko]"
  ```
- **cp949 인코딩**: 한글이 든 YAML 을 읽다 실패하므로 `run_eval.py` 가 UTF-8 모드(`-X utf8`)로 스스로 다시 실행합니다.
- **AutoRAG 0.3.27 의 Gemini 임베딩**: YAML 의 `type: openai_like` 가 검증에서 거부되므로 `run_eval.py --gemini` 가 코드로 등록합니다.
- **Gemini 임베딩 무료 한도**: 분당 100건, 하루 1,000건(텍스트 1개 = 1건). 임베딩 결과는 `eval/autorag/data/`, `runs/chroma` 에 캐시됩니다.

## 주의
- 본 도구의 산출물은 **참고용 초안**이며 법률 자문을 대체하지 않습니다.
- 판례 API(law.go.kr)는 승인된 `LAW_API_OC` 가 필요하며, 조회 실패 시 법령 근거만으로 진행됩니다.
프로젝트 개요
LangGraph 1.x 기반 고소장 작성 · 증거 검토 AI Agent. 사용자의 진술/증거로부터 육하원칙 사실관계를 구조화하고, 범죄 후보를 감별해 후보별 법리 검증(RAG)을 수행한 뒤, 멀티 에이전트 피드백 루프로 고소장 초안을 완성해 DOCX/PDF 로 산출한다. FastAPI 백엔드 + 웹 프론트로 에이전트 동작을 실시간 시각화한다. 전체 워크플로우와 단계별 매핑은 README.md 참고.

