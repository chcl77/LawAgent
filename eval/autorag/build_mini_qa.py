"""0단계 확인용 미니 QA(5문항, 수기 작성 — LLM 호출 없음) → data/qa_mini.parquet.

질문은 서비스의 법령 검색어 형태(`f"{crime} {query}"`: 죄명 + 사실관계 한 문단)를 따른다.

    myvenv\\Scripts\\python -m eval.autorag.build_mini_qa
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

DATA = Path(__file__).resolve().parent / "data"

MINI = [
    ("사기", "중고거래 앱에서 물건을 보낼 생각 없이 판매 글을 올려 피해자를 속이고 대금 90만원을 송금받은 뒤 연락을 끊음",
     ["형법_제347조"]),
    ("횡령", "회사 경리 직원이 보관하던 회사 자금 3천만원을 개인 계좌로 옮겨 생활비로 사용하고 반환을 거부함",
     ["형법_제355조"]),
    ("명예훼손", "단체 대화방에 피해자가 회사 돈을 빼돌렸다는 사실과 다른 내용을 여러 사람이 볼 수 있게 게시함",
     ["형법_제307조"]),
    ("폭행", "술자리에서 시비가 붙어 상대방의 뺨을 손바닥으로 한 차례 때렸으나 상처는 생기지 않음",
     ["형법_제260조"]),
    ("협박", "돈을 갚지 않으면 가족을 해치겠다는 문자 메시지를 반복해서 보내 피해자에게 겁을 줌",
     ["형법_제283조"]),
]


def main() -> int:
    corpus = pd.read_parquet(DATA / "corpus.parquet")
    ids = set(corpus["doc_id"])
    rows = []
    for i, (crime, facts, gt) in enumerate(MINI):
        missing = [g for g in gt if g not in ids]
        if missing:
            raise SystemExit(f"정답 doc_id 가 corpus 에 없음: {missing}")
        rows.append({
            "qid": f"mini-{i:03d}",
            "query": f"{crime} {facts}",
            "retrieval_gt": [gt],          # 2차원: [[정답1, 정답2(OR)]]
            "generation_gt": [f"{crime}죄 ({', '.join(gt)})"],
        })
    df = pd.DataFrame(rows).reset_index(drop=True)
    df.to_parquet(DATA / "qa_mini.parquet", index=False)
    print(f"[qa_mini] {len(df)}문항 → {DATA / 'qa_mini.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
