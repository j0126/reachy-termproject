"""E1 언어 이해 정확도: 정답을 단 문장 세트로 규칙만(R) · 규칙+LLM(R+L, 지금 시스템) · LLM만(L)을 비교한다.

    .venv\\Scripts\\python -X utf8 tools\\nlu_bench.py results\\eval\\e1_heldout.jsonl [--no-llm] [--repeat 1]

문장 한 줄(JSONL): id, category, context(menu|options|cart|recommend), pending, cart, recommended, text, lang,
gold(order|option|edit|remove|cancel|checkout|confirm|deny|recommend|explain|staff|food|ignore|…), gold_lines, gold_option.
설계는 docs/quantitative_eval.md 2절.

채점 (문장마다 셋 중 하나)
- 정답: 시스템이 하는 일이 정답과 같음. 주문이면 메뉴·잔 수·옵션이 모두 같아야 함 (말하지 않은 옵션은 비어 있어야 함)
- 되묻기: 못 알아들어 다시 물음 (안전한 실패). 잡담(ignore)에 되물으면 되묻기로 셈
- 오답: 다른 일을 함 (다른 메뉴·옵션, 잡담을 주문으로 받음 등)

같은 행동으로 이어지는 의도는 같은 것으로 본다 (FSM이 그렇게 처리하므로): 장바구니 확인에서 '예'와 '결제',
추천 중의 '아니요'·거절·취향은 모두 '추천'(다른 메뉴로), 장바구니에 있는 메뉴의 '하나 더'·옵션 바꾸기는 '고치기'.

결과: results/eval/e1_<세트>_<시각>.csv (문장별), _summary.json (요약). 그래프는 tools/eval_figures.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reachy_cafe.config import CONFIG_DIR, load_config  # noqa: E402
from reachy_cafe.dialogue import fsm as _fsm  # noqa: E402
from reachy_cafe.dialogue.menu import Menu  # noqa: E402
from reachy_cafe.dialogue.nlu import NLU, Intent, compact, normalize  # noqa: E402

CATEGORIES = {"C1": "한 잔 주문", "C2": "옵션 대답", "C3": "여러 메뉴", "C4": "장바구니 고치기", "C5": "추천·취향",
              "C6": "예·아니오·결제", "C7": "영어", "C8": "잡담(주문 아님)", "C9": "직원·음식"}


# ---- 상황 문장 (fsm._situation과 같은 꼴) ----------------------------------------------------------------
def situation(row: dict[str, Any], menu: Menu) -> str:
    name = lambda i: (menu.get(i).label("ko") if menu.get(i) else i)  # noqa: E731
    ctx = row["context"]
    if ctx == "options" and row.get("pending"):
        what = {"temp": "온도(따뜻하게/아이스)", "size": "사이즈(레귤러/라지)"}.get(row["pending"].get("asking"), "옵션")
        return f"로봇이 {name(row['pending']['item'])}의 {what}를 물음"
    if ctx == "cart" and row.get("cart"):
        return "장바구니(" + ", ".join(f"{name(c['item'])} {c.get('qty', 1)}잔" for c in row["cart"]) + ")를 보여 주고 이대로 주문할지 물음"
    if ctx == "recommend" and row.get("recommended"):
        return f"로봇이 {name(row['recommended'])}를 추천하고 이걸로 할지 물음"
    if ctx == "recommend":
        return "로봇이 어떤 음료가 좋은지 물음"
    return "로봇이 메뉴를 고르라고 함"


# ---- 시스템 결과 → 평가 라벨 ------------------------------------------------------------------------------
def label_of(it: Intent | None, row: dict[str, Any]) -> str:
    if it is None:
        return "unknown"
    ctx, name = row["context"], it.name
    cart_items = {c["item"] for c in (row.get("cart") or [])}
    if name == "chatter":
        return "ignore"
    if name == "unknown":
        return "unknown"
    if name == "order_item":
        if ctx == "recommend" and row.get("recommended") and it.item == row["recommended"] and not it.items:
            return "confirm"  # 추천한 메뉴를 주문 = 받아들임 (FSM에서 같은 동작)
        if ctx == "cart" and it.item in cart_items and not it.items:
            return "edit"  # 담긴 메뉴: 하나 더·옵션 바꾸기·그대로 (FSM _cart_edit·_restates_cart_item)
        if ctx == "options" and row.get("pending") and it.item == row["pending"]["item"] and not it.items:
            return "option"  # 묻던 메뉴 이름 + 옵션: 옵션 대답으로 처리됨
        return "order"
    if name in ("set_option",):
        return "edit" if ctx == "cart" else "option"
    if name in ("change_qty", "edit_lines"):
        return "edit"
    if name in ("remove_item",):
        return "remove"
    if name == "cancel":
        return "cancel"
    if name in ("confirm", "checkout"):
        if ctx == "cart":
            return "checkout"
        if ctx == "recommend":
            return "confirm"
        return "checkout" if name == "checkout" else "confirm"
    if name in ("deny", "reject_feedback", "ask_recommend", "preference", "compare", "reject_item"):
        if name == "deny" and ctx != "recommend":
            return "deny"
        return "recommend"
    if name == "explain_item":
        return "explain"
    if name in ("out_of_scope", "staff"):
        return "staff"
    if name == "food":
        return "food"
    if name == "to_menu":
        return "to_menu"
    if name == "set_lang":
        return "lang"
    return "other"


def gold_of(row: dict[str, Any]) -> str:
    g, ctx = row["gold"], row["context"]
    if ctx == "cart" and g == "confirm":
        return "checkout"
    if ctx == "recommend" and g == "deny":
        return "recommend"
    return g


def lines_of(it: Intent) -> list[tuple[str, int, str | None, str | None]]:
    rows = it.items or [{"item": it.item, "qty": it.qty, "temp": it.temp, "size": it.size}]
    return sorted((r["item"], int(r.get("qty") or 1), r.get("temp"), r.get("size")) for r in rows)


def gold_lines(row: dict[str, Any]) -> list[tuple[str, int, str | None, str | None]]:
    return sorted((g["item"], int(g.get("qty") or 1), g.get("temp"), g.get("size")) for g in row.get("gold_lines") or [])


def outcome(it: Intent | None, row: dict[str, Any]) -> tuple[str, str]:
    """(결과: correct|reask|wrong, 시스템 라벨)."""
    lab, gold = label_of(it, row), gold_of(row)
    if gold == "ignore":
        return ("correct" if lab == "ignore" else "reask" if lab == "unknown" else "wrong"), lab
    if lab == "unknown":
        return "reask", lab
    if lab != gold:
        return "wrong", lab
    if gold == "order" and it is not None and lines_of(it) != gold_lines(row):
        return "wrong", lab
    if gold == "option" and it is not None:
        want = row.get("gold_option") or {}
        if (it.temp, it.size) != (want.get("temp"), want.get("size")):
            return "wrong", lab
    return "correct", lab


# ---- 통계 -------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """짝지은 두 방법: b = A만 맞힘, c = B만 맞힘. 양측 정확 검정 p."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


# ---- 실행 -------------------------------------------------------------------------------------------------
def run(path: Path, use_llm: bool) -> dict[str, Any]:
    cfg = load_config(env={})
    menu = Menu.load(CONFIG_DIR / "menu.json")
    nlu = NLU(menu, min_score=float(cfg["speech"]["nlu_min_score"]))
    llm = None
    if use_llm:
        from reachy_cafe.dialogue.llm_nlu import LLMInterpreter

        llm = LLMInterpreter(cfg["llm"], menu)
        if not llm.healthy():
            print("LLM 서버가 없습니다 (start_windows.bat llm). 규칙만 잽니다.")
            llm = None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out: list[dict[str, Any]] = []
    for row in rows:
        text, ctx = row["text"], row["context"]
        t0 = time.perf_counter()
        rule = nlu.parse(text, ctx)
        rule_ms = (time.perf_counter() - t0) * 1000
        r_out, r_lab = outcome(rule, row)
        rec: dict[str, Any] = {"id": row["id"], "category": row["category"], "context": ctx, "lang": row.get("lang"),
                               "text": text, "gold": gold_of(row), "R_label": r_lab, "R": r_out, "R_ms": round(rule_ms, 2)}
        if llm is not None:
            sit = situation(row, menu)
            t0 = time.perf_counter()
            l_int = llm.interpret(text, sit)
            l_ms = (time.perf_counter() - t0) * 1000
            l_out, l_lab = outcome(l_int, row) if l_int is not None else ("reask", "error")
            rec.update(L_label=l_lab, L=l_out, L_ms=round(l_ms))
            # R+L: 지금 시스템의 조건 (fsm.llm_request): 규칙이 못 알아들음 / 여러 메뉴 중 하나만 잡음 / 긴 말의 단어 하나짜리 결과
            missed_multi = rule.name == "order_item" and not rule.items and nlu.distinct_items(text) >= 2
            if hasattr(_fsm, "weak_rule_result"):
                weak_long = _fsm.weak_rule_result(nlu, rule, text)
            else:  # 예전 코드(12/1 전)로 같은 세트를 잴 때
                weak_long = (len(compact(normalize(text))) >= _fsm.LONG_UTTERANCE_CHARS
                             and (rule.name in _fsm.KEYWORD_INTENTS
                                  or (rule.name == "order_item" and not nlu.order_cue(text))))
            asked = rule.name == "unknown" or missed_multi or weak_long
            final = (l_int if (asked and l_int is not None) else rule)
            rl_out, rl_lab = outcome(final, row)
            rec.update(RL_label=rl_lab, RL=rl_out, RL_llm=asked, RL_ms=round(rule_ms + (l_ms if asked else 0.0), 2))
        out.append(rec)
    return {"rows": out, "llm": llm is not None}


def summarize(rows: list[dict[str, Any]], systems: list[str]) -> dict[str, Any]:
    n = len(rows)
    s: dict[str, Any] = {"n": n, "systems": {}, "by_category": {}, "by_lang": {}}
    for sysname in systems:
        k = {o: sum(1 for r in rows if r[sysname] == o) for o in ("correct", "reask", "wrong")}
        lo, hi = wilson(k["correct"], n)
        chat = [r for r in rows if r["gold"] == "ignore"]
        info = {**{o: k[o] for o in k}, "correct_rate": k["correct"] / n, "ci95": [lo, hi],
                "reask_rate": k["reask"] / n, "wrong_rate": k["wrong"] / n,
                "chatter_acted": sum(1 for r in chat if r[sysname] == "wrong"), "chatter_n": len(chat)}
        ms = [r[f"{sysname}_ms"] for r in rows if f"{sysname}_ms" in r]
        if ms:
            info["ms_median"] = statistics.median(ms)
            info["ms_p90"] = sorted(ms)[int(0.9 * (len(ms) - 1))]
        if sysname == "RL":
            info["llm_called"] = sum(1 for r in rows if r.get("RL_llm"))
        s["systems"][sysname] = info
        for cat in sorted({r["category"] for r in rows}):
            sub = [r for r in rows if r["category"] == cat]
            s["by_category"].setdefault(cat, {"n": len(sub), "name": CATEGORIES.get(cat, cat)})[sysname] = \
                sum(1 for r in sub if r[sysname] == "correct") / len(sub)
        for lang in sorted({r.get("lang") or "?" for r in rows}):
            sub = [r for r in rows if (r.get("lang") or "?") == lang]
            s["by_lang"].setdefault(lang, {"n": len(sub)})[sysname] = sum(1 for r in sub if r[sysname] == "correct") / len(sub)
    if "RL" in systems:
        b = sum(1 for r in rows if r["R"] == "correct" and r["RL"] != "correct")
        c = sum(1 for r in rows if r["R"] != "correct" and r["RL"] == "correct")
        s["mcnemar_R_vs_RL"] = {"R_only": b, "RL_only": c, "p": mcnemar_exact(b, c)}
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences", type=Path)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--label", default="", help="결과 파일 이름에 붙일 표시 (예: before, after)")
    args = ap.parse_args()
    res = run(args.sentences, use_llm=not args.no_llm)
    rows = res["rows"]
    systems = ["R"] + (["RL", "L"] if res["llm"] else [])
    summary = summarize(rows, systems)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.sentences.stem if args.sentences.stem.startswith("e1_") else f"e1_{args.sentences.stem}"
    base = out_dir / f"{stem}_{args.label + '_' if args.label else ''}{stamp}"
    with base.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    (base.parent / (base.name + "_summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    names = {"R": "규칙만", "RL": "규칙+LLM", "L": "LLM만"}
    print(f"문장 {summary['n']}개 ({args.sentences.name})")
    for k, v in summary["systems"].items():
        extra = f", LLM 호출 {v['llm_called']}번" if "llm_called" in v else ""
        print(f"  {names[k]:6} 정답 {v['correct']:3d} ({v['correct_rate'] * 100:4.1f}%, 95% {v['ci95'][0] * 100:.0f}–{v['ci95'][1] * 100:.0f}%) "
              f"되묻기 {v['reask']:3d} 오답 {v['wrong']:3d} | 잡담→행동 {v['chatter_acted']}/{v['chatter_n']} "
              f"| 처리 중앙값 {v.get('ms_median', 0):.0f} ms{extra}")
    for cat, v in summary["by_category"].items():
        print(f"  {cat} {v['name']:10} n={v['n']:2d} " + "  ".join(f"{names[k]} {v[k] * 100:3.0f}%" for k in systems))
    if "mcnemar_R_vs_RL" in summary:
        m = summary["mcnemar_R_vs_RL"]
        print(f"  McNemar (규칙만 vs 규칙+LLM): 규칙만 맞힘 {m['R_only']}, 규칙+LLM만 맞힘 {m['RL_only']}, p = {m['p']:.3f}")
    print(f"→ {base.with_suffix('.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
