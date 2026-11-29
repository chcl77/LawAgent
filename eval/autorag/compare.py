"""AutoRAG trial 결과 + 기존 방식(baseline) 성적을 한 표로 비교한다.

    myvenv\\Scripts\\python -m eval.autorag.compare --split dev
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

RUNS = Path(__file__).resolve().parent / "runs"
METRICS = ["retrieval_recall", "retrieval_mrr", "retrieval_ndcg"]
# baseline 방식 ↔ AutoRAG 질문 형태
BASELINE_FOR = {"named": ["A_service", "B_bm25_named"], "unnamed": ["C_bm25_unnamed"]}


def latest_trial(project: Path) -> Path | None:
    trials = sorted((p for p in project.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    return trials[-1] if trials else None


def autorag_rows(variant: str, split: str) -> list[dict]:
    project = RUNS / f"phase2_{variant}_{split}"
    if not project.exists() or (trial := latest_trial(project)) is None:
        return []
    rows = []
    for summary in sorted(trial.glob("*/*/summary.csv")):
        node = summary.parent.name
        df = pd.read_csv(summary)
        for _, r in df.iterrows():
            params = str(r.get("module_params", ""))
            rows.append({
                "variant": variant, "method": f"{node}:{r['module_name']}",
                "params": params.replace("'top_k': 4, ", ""),
                "recall@4": r["retrieval_recall"], "mrr": r["retrieval_mrr"], "ndcg@4": r["retrieval_ndcg"],
                "best_in_node": bool(r.get("is_best", False)),
            })
    return rows


def baseline_rows(variant: str, split: str) -> list[dict]:
    f = RUNS / "baseline" / "summary.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f)
    df = df[(df["split"] == split) & (df["method"].isin(BASELINE_FOR[variant]))]
    return [{"variant": variant, "method": f"baseline:{r['method']}", "params": "",
             "recall@4": r["recall@4"], "mrr": r["mrr"], "ndcg@4": r["ndcg@4"], "best_in_node": False}
            for _, r in df.iterrows()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    out = []
    for variant in ("named", "unnamed"):
        rows = baseline_rows(variant, args.split) + autorag_rows(variant, args.split)
        if not rows:
            continue
        df = pd.DataFrame(rows).sort_values(["recall@4", "mrr"], ascending=False)
        out.append(df)
        print(f"\n=== {variant} ({args.split}) — recall@4 · mrr 내림차순 ===")
        print(df.drop(columns=["variant"]).round(3).to_string(index=False, max_colwidth=60))
    if out:
        pd.concat(out).to_csv(RUNS / f"compare_{args.split}.csv", index=False, encoding="utf-8-sig")
        print(f"\n저장: {RUNS / f'compare_{args.split}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
