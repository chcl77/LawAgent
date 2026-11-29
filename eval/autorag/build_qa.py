"""평가용 QA 생성 → data/qa_{named,unnamed}_{dev,test}.parquet

1) 합성: qa_spec.TARGETS 의 조문마다 사실관계 5개를 Gemini 로 생성한다.
   한 번 호출에 조문 5개(=사례 25개)를 묶어 호출 수를 줄인다(41조문 → 9회).
   배치 결과는 data/qa_gen_cache.jsonl 에 저장되어, 한도 초과로 멈춰도 다시 실행하면 이어서 진행한다.
2) 수기 경계 사례(qa_spec.EDGE_CASES)를 더한다. 경계 사례는 전부 test 로 보낸다(튜닝에 쓰지 않음).
3) 질문 두 가지 형태를 만든다.
   - named:   "{죄명} {사실관계}"  ← 서비스의 법령 검색어 형태(f"{crime} {query}")
   - unnamed: "{사실관계}"         ← 죄명 없이 사실만으로 찾는 어려운 조건
4) 조문별로 dev 70% / test 30% 분할(고정 시드).

실행(프로젝트 가상환경):
    myvenv\\Scripts\\python -m eval.autorag.build_qa            # 생성 + 조립
    myvenv\\Scripts\\python -m eval.autorag.build_qa --assemble # 캐시로 조립만(호출 없음)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from eval.autorag.qa_spec import EDGE_CASES, TARGETS

DATA = Path(__file__).resolve().parent / "data"
CACHE = DATA / "qa_gen_cache.jsonl"
PER_ARTICLE = 5
BATCH = 5
SEED = 42
GEN_MODEL = "gemini-3.5-flash-lite"  # 무료 등급 한도가 주 모델과 따로 집계됨

_ARTICLE_NO = re.compile(r"제\s*\d+\s*조")


class _Item(BaseModel):
    key: str = Field(description="입력에 주어진 key 를 그대로")
    facts: list[str] = Field(description=f"서로 다른 사건 사실관계 {PER_ARTICLE}개")


class _Batch(BaseModel):
    items: list[_Item]


PROMPT = """당신은 형사 고소 사건의 사실관계를 만드는 데이터 작성자다.
아래 각 조문(key)마다, 그 조문의 범죄가 성립하는 서로 다른 현실적인 사건 사실관계를 정확히 {n}개씩 작성하라.

작성 규칙:
- 피해자 상담 내용을 정리한 듯한 한국어 줄글 1~3문장. 누가·언제·어디서·무엇을·어떻게가 드러나게.
- 죄명, 조문 번호, '~죄', 법률 용어(기망, 편취, 절취, 공연성 등)를 쓰지 말고 일상어로 사실만 적는다.
- 같은 조문 안에서도 장소·수단·관계·금액을 다양하게 바꾼다.
- 정보통신망법·특정경제범죄법 등 특별법이 우선 적용될 사례(인터넷 게시판 명예훼손, 5억원 이상 사기 등)는 피한다.
- 해당 조문의 핵심 구성요건이 분명히 드러나야 하며, 비슷한 다른 조문으로 오인될 사례는 피한다.

조문 목록:
{articles}"""


def _llm():
    """flash-lite 우선, 한도 초과 시 앱 설정의 주/대체 모델로 넘어가는 구조화 출력 체인."""
    from app.config import settings
    from app.llm import _fallback_exceptions, _gemini

    names = list(dict.fromkeys([GEN_MODEL, *settings.gemini_fallback_list, settings.active_chat_model]))
    runs = [_gemini(n, 0.8, 1).with_structured_output(_Batch, method="function_calling") for n in names]
    return runs[0].with_fallbacks(runs[1:], exceptions_to_handle=_fallback_exceptions()), names


def _load_cache() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["key"]] = rec["facts"]
    return out


def _clean(facts: list[str], label: str) -> list[str]:
    """정답 누설(죄명·조문번호) 사례를 제거하고 공백 정리."""
    lab = label.replace(" ", "")
    kept = []
    for f in facts:
        f = " ".join((f or "").split())
        if len(f) < 15 or _ARTICLE_NO.search(f) or lab in f.replace(" ", ""):
            continue
        kept.append(f)
    return kept


def generate() -> None:
    from app.config import settings

    if settings.provider != "gemini":
        print(f"[warn] 현재 공급자는 {settings.provider} — Gemini 키가 필요합니다.")
    corpus = pd.read_parquet(DATA / "corpus.parquet").set_index("doc_id")
    cache = _load_cache()
    keyed = [(f"{doc_id}|{label}", doc_id, label) for doc_id, label in TARGETS]
    todo = [k for k in keyed if k[0] not in cache]
    print(f"[gen] 대상 {len(keyed)}개 중 남은 {len(todo)}개 → 호출 약 {-(-len(todo) // BATCH)}회")
    if not todo:
        return
    llm, names = _llm()
    print(f"[gen] 모델 순서: {' → '.join(names)}")
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        articles = "\n\n".join(
            f"[key: {k}]\n죄명: {label}\n조문: {corpus.loc[doc_id, 'contents'][:600]}"
            for k, doc_id, label in chunk
        )
        t = time.time()
        try:
            res: _Batch = llm.invoke(PROMPT.format(n=PER_ARTICLE, articles=articles))
        except Exception as exc:  # noqa: BLE001
            print(f"[gen] 배치 {i // BATCH + 1} 실패 — 지금까지 결과는 저장됨. 나중에 다시 실행하세요: {exc}")
            return
        got = {it.key.strip(): it.facts for it in res.items}
        with CACHE.open("a", encoding="utf-8") as fp:
            for k, _doc, label in chunk:
                facts = _clean(got.get(k, []), label)
                if not facts:
                    print(f"  ! {k}: 사용할 사례 없음(다음 실행에서 재시도)")
                    continue
                fp.write(json.dumps({"key": k, "facts": facts[:PER_ARTICLE]}, ensure_ascii=False) + "\n")
        print(f"[gen] 배치 {i // BATCH + 1}: {len(chunk)}조문 ({time.time() - t:.1f}s)")


def assemble() -> None:
    cache = _load_cache()
    ids = set(pd.read_parquet(DATA / "corpus.parquet")["doc_id"])
    rng = random.Random(SEED)
    rows = {"dev": [], "test": []}
    for doc_id, label in TARGETS:
        facts = cache.get(f"{doc_id}|{label}", [])
        if doc_id not in ids:
            raise SystemExit(f"corpus 에 없는 정답: {doc_id}")
        facts = facts[:]
        rng.shuffle(facts)
        n_test = max(1, round(len(facts) * 0.3)) if len(facts) > 1 else 0
        for j, f in enumerate(facts):
            rows["test" if j < n_test else "dev"].append(("synth", label, f, doc_id))
    for label, f, doc_id, _rival in EDGE_CASES:
        if doc_id not in ids:
            raise SystemExit(f"corpus 에 없는 정답: {doc_id}")
        rows["test"].append(("edge", label, f, doc_id))

    summary = []
    for split, items in rows.items():
        for variant in ("named", "unnamed"):
            recs = [{
                "qid": f"{split}-{variant}-{i:04d}",
                "query": f"{label} {facts}" if variant == "named" else facts,
                "retrieval_gt": [[doc_id]],
                "generation_gt": [label],
                "source": src,
                "crime": label,
                "facts": facts,
            } for i, (src, label, facts, doc_id) in enumerate(items)]
            df = pd.DataFrame(recs).reset_index(drop=True)
            out = DATA / f"qa_{variant}_{split}.parquet"
            df.to_parquet(out, index=False)
            summary.append(f"{out.name}: {len(df)}문항 (합성 {sum(r['source'] == 'synth' for r in recs)}, 경계 {sum(r['source'] == 'edge' for r in recs)})")
    missing = [f"{d}|{l}" for d, l in TARGETS if f"{d}|{l}" not in cache]
    print("[assemble]\n  " + "\n  ".join(summary))
    if missing:
        print(f"[assemble] 아직 생성 안 된 조문 {len(missing)}개: {missing[:5]}{'…' if len(missing) > 5 else ''}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble", action="store_true", help="호출 없이 캐시로 조립만")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if not args.assemble:
        generate()
    assemble()
    return 0


if __name__ == "__main__":
    sys.exit(main())
