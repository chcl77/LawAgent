"""평가용 조문 의미 검색 인덱스 (앱의 get_embeddings() 경로 그대로 사용).

- 조문 임베딩: task_type=RETRIEVAL_DOCUMENT, 한 번 계산해 data/emb_statutes_<model>.npz 에 저장.
- 질문 임베딩: task_type=RETRIEVAL_QUERY, 묶음 요청(최대 100개/요청). 텍스트 해시로 캐시
  (data/emb_queries_<model>.npz) → 같은 질문은 다시 호출하지 않는다.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"


def _h(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# Gemini 무료 등급 임베딩 한도: 분당 100건(묶음 요청 안의 텍스트 1개 = 1건).
PER_MINUTE = 80


def _embed_paced(emb, texts: list[str], task_type: str, on_chunk=None) -> list[list[float]]:
    """분당 PER_MINUTE 건 이하로 나눠 임베딩한다. 429 면 65초 기다렸다 재시도(최대 5회)."""
    import time

    out: list[list[float]] = []
    for i in range(0, len(texts), PER_MINUTE):
        chunk = texts[i:i + PER_MINUTE]
        started = time.time()
        for attempt in range(5):
            try:
                vecs = emb.embed_documents(chunk, batch_size=100, task_type=task_type)
                break
            except Exception as exc:  # noqa: BLE001
                if "429" not in str(exc) or attempt == 4:
                    raise
                print(f"  [embed] 한도 초과 → 65초 대기 후 재시도 ({attempt + 1}/5)", flush=True)
                time.sleep(65)
        out += vecs
        if on_chunk:
            on_chunk(chunk, vecs)
        print(f"  [embed] {task_type} {min(i + PER_MINUTE, len(texts))}/{len(texts)}", flush=True)
        if i + PER_MINUTE < len(texts):
            time.sleep(max(0.0, 61 - (time.time() - started)))
    return out


class SemanticIndex:
    def __init__(self) -> None:
        from app.config import settings
        from app.llm import get_embeddings

        self.emb = get_embeddings()
        model = settings.active_embed_model.replace("/", "_")
        self.doc_cache = DATA / f"emb_statutes_{model}.npz"
        self.q_cache = DATA / f"emb_queries_{model}.npz"
        corpus = pd.read_parquet(DATA / "corpus.parquet")
        self.ids = corpus["doc_id"].tolist()
        self.docs = self._doc_vectors(corpus["contents"].tolist())
        self._q: dict[str, np.ndarray] = {}
        if self.q_cache.exists():
            z = np.load(self.q_cache)
            self._q = dict(zip(z["keys"].tolist(), z["vecs"]))
        self.calls = 0

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)

    def _doc_vectors(self, texts: list[str]) -> np.ndarray:
        if self.doc_cache.exists():
            z = np.load(self.doc_cache)
            if z["ids"].tolist() == self.ids:
                return z["vecs"]
        vecs = np.array(_embed_paced(self.emb, texts, "RETRIEVAL_DOCUMENT"), dtype=np.float32)
        vecs = self._norm(vecs)
        np.savez(self.doc_cache, ids=np.array(self.ids), vecs=vecs)
        return vecs

    def warm(self, queries: list[str]) -> None:
        """아직 없는 질문 임베딩을 묶음으로 계산해 캐시에 넣는다."""
        todo = list(dict.fromkeys(q for q in queries if _h(q) not in self._q))
        if not todo:
            return
        def save(chunk, vecs):  # 묶음마다 저장 → 중간에 멈춰도 이어서 진행
            for q, v in zip(chunk, self._norm(np.array(vecs, dtype=np.float32))):
                self._q[_h(q)] = v
            keys = list(self._q.keys())
            np.savez(self.q_cache, keys=np.array(keys), vecs=np.stack([self._q[k] for k in keys]))

        _embed_paced(self.emb, todo, "RETRIEVAL_QUERY", on_chunk=save)
        self.calls += len(todo)

    def search(self, query: str, k: int) -> list[str]:
        v = self._q.get(_h(query))
        if v is None:
            self.warm([query])
            v = self._q[_h(query)]
        sims = self.docs @ v
        return [self.ids[i] for i in np.argsort(-sims)[:k]]
