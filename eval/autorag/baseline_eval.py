"""서비스 법령 검색과 개선 후보를 AutoRAG 와 같은 지표로 측정한다.

AutoRAG 는 서비스의 '죄명·조문번호 직접 매칭 → 나머지 채우기' 구조를 흉내 낼 수 없으므로 직접 계산한다.
지표(정답 조문 1개 기준, AutoRAG 정의와 동일):
    recall@k = 상위 k 안에 정답이 있으면 1 / MRR = 1/정답 순위 / nDCG@k = 1/log2(순위+1)

방식:
    A_service        서비스 그대로: 직접 매칭 + bigram BM25          search_statutes(사실, crime=죄명)
    B_bm25_named     BM25 만, "죄명 사실"
    C_bm25_unnamed   BM25 만, "사실"
    S_sem_named      의미 검색만(Gemini), "죄명 사실"                 --semantic
    S_sem_unnamed    의미 검색만(Gemini), "사실"                     --semantic
    AS_service_sem   직접 매칭 + 남은 자리를 의미 검색으로 채움        --semantic  ← 적용 후보
견고성(test 의 경계 사례, 범죄 후보 죄명이 '헷갈리는 상대 죄명'으로 틀렸을 때):
    *_wrong          위 방식에 틀린 죄명을 넣어 정답 조문을 여전히 찾는지 측정
(legal_basis 는 정답 조문 번호가 들어 있어 누설이 되므로 넣지 않는다 → 서비스 실제 성적보다 보수적)

    myvenv\\Scripts\\python -m eval.autorag.baseline_eval              # A/B/C 만(호출 없음)
    myvenv\\Scripts\\python -m eval.autorag.baseline_eval --semantic   # 의미 검색 포함(임베딩 호출, 캐시됨)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from app.rag.retrievers import _direct_statutes, search_statutes
from eval.autorag.qa_spec import EDGE_CASES, TARGETS

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "runs" / "baseline"
K = 4


def _doc_id(d) -> str:
    return f"{Path(d.metadata.get('source', 'law')).stem}_{d.metadata.get('article', '')}"


def _score(ranked: list[str], gold: str) -> tuple[float, float, float]:
    if gold not in ranked[:K]:
        return 0.0, 0.0, 0.0
    r = ranked.index(gold) + 1
    return 1.0, 1.0 / r, 1.0 / math.log2(r + 1)


def _dedup(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def build_methods(sem) -> dict:
    m = {
        "A_service": lambda crime, facts: [_doc_id(d) for d in search_statutes(facts, k=K, crime=crime)],
        "B_bm25_named": lambda crime, facts: [_doc_id(d) for d in search_statutes(f"{crime} {facts}", k=K)],
        "C_bm25_unnamed": lambda crime, facts: [_doc_id(d) for d in search_statutes(facts, k=K)],
    }
    if sem is not None:
        def service_sem(crime, facts):
            direct = _dedup([_doc_id(d) for d in _direct_statutes(crime, "")])
            fill = sem.search(f"{crime} {facts}", K + len(direct))
            return _dedup(direct + fill)[:K]

        def service_rrf(crime, facts, depth=20, c=60):
            """직접 매칭 → 남은 자리를 BM25 와 의미 검색 순위의 RRF 로 채운다.

            직접 매칭이 제목 표기 차이로 실패해도(예: '위조사문서행사' vs '위조사문서등의 행사')
            BM25 가 죄명 글자로 정답을 잡고, 의미 검색이 사실관계에 맞는 조문을 보탠다.
            """
            direct = _dedup([_doc_id(d) for d in _direct_statutes(crime, "")])
            q = f"{crime} {facts}"
            bm = [_doc_id(d) for d in search_statutes(q, k=depth)]
            se = sem.search(q, depth)
            score: dict[str, float] = {}
            for ranked in (bm, se):
                for i, x in enumerate(ranked):
                    score[x] = score.get(x, 0.0) + 1.0 / (c + i + 1)
            return _dedup(direct + sorted(score, key=lambda x: -score[x]))[:K]

        m |= {
            "S_sem_named": lambda crime, facts: sem.search(f"{crime} {facts}", K),
            "S_sem_unnamed": lambda crime, facts: sem.search(facts, K),
            "AS_service_sem": service_sem,
            "ASB_service_rrf": service_rrf,
        }
    return m


def evaluate(split: str, methods: dict) -> pd.DataFrame:
    qa = pd.read_parquet(DATA / f"qa_named_{split}.parquet")
    recs = []
    for _, row in qa.iterrows():
        gold = row["retrieval_gt"][0][0]
        for name, fn in methods.items():
            ranked = fn(row["crime"], row["facts"])
            rc, mrr, ndcg = _score(ranked, gold)
            recs.append({"split": split, "method": name, "source": row["source"], "crime": row["crime"],
                         "gold": gold, "top": " ".join(ranked), "recall": rc, "mrr": mrr, "ndcg": ndcg,
                         "facts": row["facts"]})
    return pd.DataFrame(recs)


def robustness(methods: dict) -> pd.DataFrame:
    """경계 사례에 '헷갈리는 상대 조문'의 죄명을 넣었을 때 정답을 여전히 찾는가."""
    label_of = {}
    for doc_id, label in TARGETS:
        label_of.setdefault(doc_id, label)
    recs = []
    for right, facts, gold, rival in EDGE_CASES:
        wrong = label_of.get(rival)
        if not wrong:
            continue
        for name in ("A_service", "AS_service_sem", "ASB_service_rrf", "S_sem_named", "B_bm25_named"):
            if name not in methods:
                continue
            ranked = methods[name](wrong, facts)
            rc, mrr, ndcg = _score(ranked, gold)
            recs.append({"method": f"{name}_wrong", "right": right, "wrong_label": wrong, "gold": gold,
                         "top": " ".join(ranked), "recall": rc, "mrr": mrr, "ndcg": ndcg})
    return pd.DataFrame(recs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic", action="store_true", help="Gemini 의미 검색 방식 포함(임베딩 호출)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sem = None
    if args.semantic:
        from eval.autorag.semantic_index import SemanticIndex

        # 임베딩 하루 한도(1,000건) 절약: 의미 검색은 test 만 측정한다(dev 는 2단계 AutoRAG 로 측정 완료).
        # 필요 건수: 조문 408(최초 1회, 이후 캐시) + test 질문 204 + 견고성 24 ≈ 636
        sem = SemanticIndex()
        qs = []
        for split in ("test",):
            qa = pd.read_parquet(DATA / f"qa_named_{split}.parquet")
            qs += [f"{c} {f}" for c, f in zip(qa["crime"], qa["facts"])] + qa["facts"].tolist()
        label_of = {d: l for d, l in reversed(TARGETS)}
        qs += [f"{label_of[r]} {f}" for _, f, _, r in EDGE_CASES if r in label_of]
        sem.warm(qs)
        print(f"[semantic] 새로 임베딩한 질문 {sem.calls}건 (캐시 제외)")

    methods = build_methods(sem)
    splits = ("test",) if sem is not None else ("dev", "test")
    df = pd.concat([evaluate(s, methods) for s in splits], ignore_index=True)
    df.to_csv(OUT / "per_question.csv", index=False, encoding="utf-8-sig")

    agg = (df.groupby(["split", "method"])[["recall", "mrr", "ndcg"]].mean().round(3)
           .rename(columns={"recall": f"recall@{K}", "ndcg": f"ndcg@{K}"}))
    agg.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    print(f"[eval] 전체 (k={K})\n{agg.to_string()}\n")

    test = df[df.split == "test"]
    by_src = (test.groupby(["method", "source"])[["recall", "mrr"]].mean().round(3)
              .rename(columns={"recall": f"recall@{K}"}).unstack("source"))
    print(f"[eval] test 세부 (합성 synth / 경계 edge)\n{by_src.to_string()}\n")

    rob = robustness(methods)
    if not rob.empty:
        rob.to_csv(OUT / "robustness.csv", index=False, encoding="utf-8-sig")
        r = rob.groupby("method")[["recall", "mrr"]].mean().round(3).rename(columns={"recall": f"recall@{K}"})
        print(f"[robust] 죄명이 틀렸을 때 (경계 사례 {rob['gold'].nunique()}건)\n{r.to_string()}\n")

    key = "AS_service_sem" if sem is not None else "A_service"
    miss = df[(df.split == "test") & (df.method == key) & (df.recall == 0)]
    print(f"[eval] {key} 가 test 에서 놓친 {len(miss)}문항 (앞 8개):")
    for _, r in miss.head(8).iterrows():
        print(f"  - [{r['source']}] {r['crime']} 정답 {r['gold']} → {r['top']}")
    print(f"\n결과 파일: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
