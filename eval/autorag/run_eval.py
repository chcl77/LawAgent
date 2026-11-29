"""AutoRAG trial 실행기. AutoRAG 전용 가상환경(C:\\venvs\\law-autorag)에서 실행한다.

    C:\\venvs\\law-autorag\\Scripts\\python eval\\autorag\\run_eval.py --config eval\\autorag\\config_phase0_bm25.yaml --qa qa_mini.parquet --project phase0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def register_gemini_embeddings() -> None:
    """Gemini 임베딩을 AutoRAG 에 등록한다(설정 파일에서 이름으로 참조).

    AutoRAG 0.3.27 은 YAML dict 형식의 `type: openai_like` 를 검증 단계에서 거부하므로
    (`_check_keys` 허용 목록 누락) LazyInit 으로 직접 등록하고 YAML 에서는 문자열 이름을 쓴다.
    키는 프로젝트 .env 의 GOOGLE_API_KEY / GEMINI_API_KEY 에서 읽는다.
    """
    import os

    from autorag import LazyInit
    # 0.3.27: 등록표는 autorag.embedding_models 가 아니라 이 모듈의 딕셔너리다
    # (벡터DB 가 EmbeddingModel.load(이름) 으로 여기서 찾는다).
    from autorag.embedding.base import embedding_models
    from dotenv import dotenv_values
    from llama_index.embeddings.openai_like import OpenAILikeEmbedding

    env = dotenv_values(PROJECT_ROOT / ".env")
    key = env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not key or "..." in key:
        raise SystemExit("GOOGLE_API_KEY 가 .env 에 없습니다.")
    for name, model in {"gemini_embedding_001": "gemini-embedding-001"}.items():
        embedding_models[name] = LazyInit(
            OpenAILikeEmbedding, model_name=model, api_base=GEMINI_OPENAI_BASE,
            api_key=key, embed_batch_size=50,
        )
    print("[gemini] 임베딩 등록: gemini_embedding_001")


def main() -> int:
    # 한국어 Windows 는 open() 기본 인코딩이 cp949 라 AutoRAG 가 한글이 든 YAML 을 읽다 실패한다
    # (extract_best_config 등). UTF-8 모드가 아니면 -X utf8 로 다시 실행한다.
    if not sys.flags.utf8_mode:
        import subprocess

        return subprocess.call([sys.executable, "-X", "utf8", *sys.argv])

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--qa", default="qa.parquet", help="data/ 아래 QA 파일 이름")
    ap.add_argument("--corpus", default="corpus.parquet", help="data/ 아래 corpus 파일 이름")
    ap.add_argument("--project", required=True, help="runs/ 아래 결과 폴더 이름")
    ap.add_argument("--gemini", action="store_true", help="Gemini 임베딩(gemini_embedding_001) 등록")
    args = ap.parse_args()

    if args.gemini:
        register_gemini_embeddings()
    from autorag.evaluator import Evaluator

    project_dir = HERE / "runs" / args.project
    project_dir.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator(
        qa_data_path=str(HERE / "data" / args.qa),
        corpus_data_path=str(HERE / "data" / args.corpus),
        project_dir=str(project_dir),
    )
    # skip_validation: 사전 검증은 QA·코퍼스 일부만 뽑아 미리 돌려 보는데, 공유 Chroma 컬렉션
    # (조문 408개 전체)이 표본에 없는 조문을 돌려주면 "doc_id not found in corpus_data" 로 실패한다.
    # 데이터 형식은 0단계에서 확인했으므로 건너뛴다.
    evaluator.start_trial(str(Path(args.config).resolve()), skip_validation=True)
    print(f"[done] 결과: {project_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
