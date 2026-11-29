"""LLM 보조 해석 점검: 실제 시연 로그의 문장과 '와다다' 주문을 로컬 LLM 서버에 보내 정답·지연을 잰다.

    start_windows.bat llm            (다른 창에서 서버를 먼저 띄운다)
    .venv\\Scripts\\python.exe tools\\llm_eval.py [--repeat 3]

결과는 logs/llm_eval_<시각>.json. 서버가 없으면 바로 끝난다.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reachy_cafe.config import CONFIG_DIR, ROOT, load_config  # noqa: E402
from reachy_cafe.dialogue.llm_nlu import LLMInterpreter  # noqa: E402
from reachy_cafe.dialogue.menu import Menu  # noqa: E402

MENU_Q = "로봇이 메뉴를 고르라고 함"
# (손님 말, 상황, 기대: intent와 (item, qty, temp, size) 목록 또는 옵션)
CASES = [
    # 11/29 시연 로그 (사이즈 대답 오인식)
    ("레게 러브.", "로봇이 아메리카노의 사이즈(레귤러/라지)를 물음", ("set_option", {"size": "regular"})),
    ("레고롱.", "로봇이 바닐라 라떼의 사이즈(레귤러/라지)를 물음", ("set_option", {"size": "regular"})),
    ("라쥐로요", "로봇이 카페라떼의 사이즈(레귤러/라지)를 물음", ("set_option", {"size": "large"})),
    # 와다다 주문 (규칙이 메뉴별로 못 나누는 것)
    ("아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔", MENU_Q,
     ("order", [("americano", 4, "hot", "regular"), ("latte", 3, "ice", "regular")])),
    ("바닐라 라떼 하나 카페모카 하나 둘 다 아이스로", MENU_Q,
     ("order", [("vanilla_latte", 1, "ice", None), ("cafe_mocha", 1, "ice", None)])),
    ("아메리카노 따뜻한 거 두 잔 차가운 거 한 잔", MENU_Q,
     ("order", [("americano", 2, "hot", None), ("americano", 1, "ice", None)])),
    ("녹차라떼 큰거 아이스 하나 캐모마일 티 따뜻하게 하나", MENU_Q,
     ("order", [("green_tea_latte", 1, "ice", "large"), ("chamomile_tea", 1, "hot", None)])),
    ("딸기라떼 두 잔 아아 세 잔 다 작은 걸로", MENU_Q,
     ("order", [("strawberry_latte", 2, "ice", "regular"), ("americano", 3, "ice", "regular")])),  # 딸기라떼는 아이스만
    # 장바구니·더 주문
    ("아 그리고 딸기라떼도 하나 더요", "장바구니(아메리카노 1잔)를 보여 주고 이대로 주문할지 물음",
     ("order", [("strawberry_latte", 1, None, None)])),
    # 옆 사람과의 대화 (시연 로그)
    ("고양이들 안 돼요.", "카드 결제를 기다림", ("chatter", None)),
    ("몇 번 성공하는지는 시스템도 곧 친 다음에 하는 게 낫다고 생각하면 오늘은 몇만 지루고 하는 게 좋을 것 같아요.",
     "로봇이 카페모카의 온도(따뜻하게/아이스)를 물음", ("chatter", None)),
    ("매일 일요일 업로드됩니다.", "로봇이 아메리카노의 사이즈(레귤러/라지)를 물음", ("chatter|unknown", None)),
]


def check(intent, expect) -> bool:
    name, want = expect
    if intent is None:
        return False
    got = {"order_item": "order"}.get(intent.name, intent.name)
    if got not in name.split("|"):
        return False
    if name == "set_option":
        return all(getattr(intent, k) == v for k, v in want.items())
    if name == "order":
        lines = intent.items or [{"item": intent.item, "qty": intent.qty, "temp": intent.temp, "size": intent.size}]
        got_lines = sorted((e["item"], e["qty"] or 1, e["temp"], e["size"]) for e in lines)
        return got_lines == sorted((i, q or 1, t, s) for i, q, t, s in want)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    cfg = load_config()
    llm = LLMInterpreter({**cfg["llm"], "timeout_s": 15.0}, Menu.load(CONFIG_DIR / "menu.json"))
    if not llm.healthy(3.0):
        print(f"LLM 서버가 없습니다: {llm.base_url} (start_windows.bat llm)")
        return 1
    llm.interpret("아메리카노 주세요", MENU_Q)  # 첫 호출은 프롬프트 캐시를 채운다 (측정에서 뺌)
    rows, times, ok = [], [], 0
    for text, situation, expect in CASES:
        for _ in range(args.repeat):
            intent = llm.interpret(text, situation)
            passed = check(intent, expect)
            ok += passed
            ms = llm.last.get("ms")
            times.append(ms)
            rows.append({"text": text, "situation": situation, "pass": passed, "ms": ms, "raw": llm.last.get("raw"),
                         "error": llm.last.get("error")})
            print(f"{'OK  ' if passed else 'FAIL'} {ms:5} ms  {text[:34]:34s} -> {llm.last.get('raw') or llm.last.get('error')}")
    n = len(rows)
    summary = {"pass": ok, "total": n, "median_ms": statistics.median(times), "max_ms": max(times)}
    print(f"\n정답 {ok}/{n}, 지연 중앙값 {summary['median_ms']} ms, 최대 {summary['max_ms']} ms")
    out = ROOT / "logs" / f"llm_eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"결과: {out}")
    return 0 if ok == n else 2


if __name__ == "__main__":
    sys.exit(main())
