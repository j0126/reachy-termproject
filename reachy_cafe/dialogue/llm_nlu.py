"""LLM 보조 해석: 규칙 NLU가 못 알아들은 말·여러 메뉴를 한꺼번에 말한 주문만 로컬 LLM에 맡긴다.

왜: Whisper(HW3와 같은 large-v3-turbo)는 0.5초짜리 한 단어 대답("레귤러")을 "레게 러브"처럼 받아 적는다. HW3에서는 LLM이
대화 맥락으로 이런 오류를 덮었지만 규칙 NLU는 글자 그대로 쓴다. 또 "아메리카노 4잔 따뜻한 거 작은 거 라떼 시원한 거 작은 거
3잔"처럼 이음말 없이 이어 말하는 주문은 규칙이 메뉴별로 나누지 못한다 (11/29 실제 로봇).

- 서버: HW3 A0와 같은 llama.cpp llama-server + Gemma 4 E4B Q4_0 (OpenAI 호환 /v1/chat/completions), reachy_cafe/llm_server.py
- 출력: JSON 스키마로 제한한 의도 하나. 메뉴 id·온도·사이즈는 메뉴 정의 안의 값만 받는다 (검증 후 Intent로 바꿈)
- 대화 흐름(FSM)은 규칙 그대로다. 이 모듈은 Intent 하나를 돌려줄 뿐이고, 실패·시간 초과면 None (규칙 결과를 쓴다)
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any

from .menu import Menu
from .nlu import Intent

log = logging.getLogger(__name__)

INTENTS = ("order", "set_option", "change_qty", "add_more", "checkout", "confirm", "deny", "cancel", "recommend", "help",
           "repeat", "chatter", "unknown")
# LLM 의도 → 규칙 NLU와 같은 Intent 이름 (FSM은 그대로)
TO_INTENT = {"order": "order_item", "set_option": "set_option", "change_qty": "change_qty", "add_more": "add_more",
             "checkout": "checkout",
             "confirm": "confirm", "deny": "deny", "cancel": "cancel", "recommend": "ask_recommend", "help": "help",
             "repeat": "repeat", "chatter": "chatter", "unknown": "unknown"}

RULES_KO = """너는 카페 키오스크 로봇의 음성 주문 해석기다. 손님 말은 음성 인식 결과라 비슷한 발음의 다른 말로 잘못 적혔을 수 있다.
지금 상황을 보고 손님 말을 JSON 하나로만 바꾼다.

intent:
- order: 메뉴를 주문함. 말한 메뉴마다 items에 하나씩 (같은 메뉴라도 옵션이 다르면 따로)
- set_option: 로봇이 방금 물은 온도·사이즈에 대한 대답 (temp, size에 넣음)
- change_qty: 이미 담은 메뉴의 잔 수만 고침. qty와 qty_mode(set: 그 잔 수로 / add: 더 / remove: 빼기). 메뉴를 말했으면
  items에 그 메뉴 하나, 안 말했으면 items는 빈 배열 ("같은 거 세 잔"은 같은 옵션으로 세 잔 = set 3, 새 주문이 아니다)
- add_more: 메뉴를 더 고르겠다 / checkout: 이대로 결제·주문 끝 / confirm: 네·좋아요 / deny: 아니요
- cancel: 주문 취소 / recommend: 추천해 달라 / help: 도와 달라·어떻게 해요 / repeat: 다시 말해 달라
- chatter: 키오스크에게 하는 말이 아님 (옆 사람과의 대화, 혼잣말, 질문과 관계없는 긴 말)
- unknown: 키오스크에게 한 말 같지만 뜻을 확신할 수 없음

값:
- item: 아래 메뉴 id만. qty: 잔 수 (말 안 했으면 null). "둘 다 아이스"처럼 공통 옵션은 각 메뉴에 넣는다
- temp: hot (따뜻한, 뜨거운, 핫, 뜨아) | ice (아이스, 시원한, 차가운, 아아) | null
- size: regular (레귤러, 작은, 스몰, 톨, 보통) | large (라지, 큰, 그란데) | null
- 잘못 적힌 예: "레게 러브"·"레고롱"·"레귤라" → 레귤러, "라쥐" → 라지, "아메리카로" → 아메리카노. 로봇이 사이즈를 물었는데
  메뉴 이름 하나만 들리면 메뉴 주문이 아니라 사이즈를 잘못 들은 것일 수 있으니 확신이 없으면 unknown
- 추측이 지나치면 안 된다: 확신이 없으면 unknown, 키오스크와 관계없는 말이면 chatter
- 뜻이 없는 짧은 말("칼데이도.", "루지애도.")은 메뉴 이름이 들어 있지 않으면 unknown. 장바구니에 있는 메뉴를 지어내 주문하지 않는다

예:
상황: 로봇이 메뉴를 고르라고 함 / 손님: "아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔"
{"intent":"order","items":[{"item":"americano","qty":4,"temp":"hot","size":"regular"},{"item":"latte","qty":3,"temp":"ice","size":"regular"}],"temp":null,"size":null,"qty":null,"qty_mode":null}
상황: 로봇이 메뉴를 고르라고 함 / 손님: "바닐라 라떼 하나 카페모카 하나 둘 다 아이스로"
{"intent":"order","items":[{"item":"vanilla_latte","qty":1,"temp":"ice","size":null},{"item":"cafe_mocha","qty":1,"temp":"ice","size":null}],"temp":null,"size":null,"qty":null,"qty_mode":null}
상황: 로봇이 아메리카노의 사이즈(레귤러/라지)를 물음 / 손님: "레게 러브."
{"intent":"set_option","items":[],"temp":null,"size":"regular","qty":null,"qty_mode":null}
상황: 장바구니를 보여 주고 이대로 주문할지 물음 / 손님: "아 그리고 딸기라떼도 하나 더요"
{"intent":"order","items":[{"item":"strawberry_latte","qty":1,"temp":null,"size":null}],"temp":null,"size":null,"qty":null,"qty_mode":null}
상황: 장바구니(아이스 아메리카노 4잔)를 보여 주고 이대로 주문할지 물음 / 손님: "음 둘은 빼 주실래요"
{"intent":"change_qty","items":[],"temp":null,"size":null,"qty":2,"qty_mode":"remove"}
상황: 장바구니(카페라떼 1잔, 아메리카노 1잔)를 보여 주고 이대로 주문할지 물음 / 손님: "라떼는 그냥 세 개로 할게"
{"intent":"change_qty","items":[{"item":"latte","qty":3,"temp":null,"size":null}],"temp":null,"size":null,"qty":3,"qty_mode":"set"}
상황: 카드 결제를 기다림 / 손님: "야 이거 진짜 신기하다 로봇이 말을 하네"
{"intent":"chatter","items":[],"temp":null,"size":null,"qty":null,"qty_mode":null}"""


def _schema(menu: Menu) -> dict[str, Any]:
    ids = [item.id for item in menu.items]
    nullable = lambda values: {"enum": [*values, None]}  # noqa: E731
    return {
        "type": "object",
        "properties": {
            "intent": {"enum": list(INTENTS)},
            "items": {"type": "array", "maxItems": 8, "items": {
                "type": "object",
                "properties": {"item": {"enum": ids}, "qty": {"type": ["integer", "null"], "minimum": 1, "maximum": 20},
                               "temp": nullable(["hot", "ice"]), "size": nullable(["regular", "large"])},
                "required": ["item", "qty", "temp", "size"]}},
            "temp": nullable(["hot", "ice"]),
            "size": nullable(["regular", "large"]),
            "qty": {"type": ["integer", "null"], "minimum": 1, "maximum": 20},
            "qty_mode": nullable(["set", "add", "remove"]),
        },
        "required": ["intent", "items", "temp", "size", "qty", "qty_mode"],
    }


def menu_table(menu: Menu) -> str:
    rows = []
    for item in menu.items:
        temps = "/".join(item.temps) or "-"
        sizes = "/".join(item.sizes) or "-"
        stock = "" if item.in_stock else " (오늘 품절)"
        rows.append(f"- {item.id}: {item.label('ko')} / {item.label('en')} / 온도 {temps} / 사이즈 {sizes}{stock}")
    return "메뉴:\n" + "\n".join(rows)


class LLMInterpreter:
    def __init__(self, cfg: dict[str, Any], menu: Menu):
        self.menu = menu
        self.base_url = str(cfg.get("base_url", "http://127.0.0.1:8091/v1")).rstrip("/")
        self.model = str(cfg.get("model", "gemma-4-E4B-it-Q4_0"))
        self.timeout_s = float(cfg.get("timeout_s", 4.0))
        self.max_tokens = int(cfg.get("max_tokens", 256))
        self.retry_s = float(cfg.get("retry_s", 15.0))  # 서버가 안 되면 이 시간 동안은 묻지 않고 규칙만
        self.min_conf = float(cfg.get("min_conf", 0.5))  # 음성 인식 신뢰도가 이보다 낮으면 묻지 않는다 (지어내기 방지)
        self._down_until = 0.0
        self.last: dict[str, Any] = {}  # 마지막 호출 기록 (로그용: ms, raw, error)

    # ---- 서버 -----------------------------------------------------------------
    def healthy(self, timeout_s: float = 1.0) -> bool:
        try:
            with urllib.request.urlopen(self.base_url.rsplit("/v1", 1)[0] + "/health", timeout=timeout_s) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    # ---- 해석 -----------------------------------------------------------------
    def messages(self, text: str, situation: str) -> list[dict[str, str]]:
        system = RULES_KO + "\n\n" + menu_table(self.menu)
        return [{"role": "system", "content": system},
                {"role": "user", "content": f"상황: {situation} / 손님: \"{text}\""}]

    def interpret(self, text: str, situation: str) -> Intent | None:
        """손님 말 → Intent. 서버가 없거나 시간 초과·형식 오류면 None (FSM은 규칙 결과를 쓴다)."""
        now = time.monotonic()
        self.last = {"text": text, "situation": situation}
        if now < self._down_until:
            self.last["error"] = "server down (waiting to retry)"
            return None
        body = {"model": self.model, "messages": self.messages(text, situation), "temperature": 0.0,
                "max_tokens": self.max_tokens, "cache_prompt": True,
                "response_format": {"type": "json_schema", "json_schema": {"name": "kiosk_intent",
                                                                           "schema": _schema(self.menu)}}}
        t0 = time.perf_counter()
        try:
            reply = self._post(body)
            raw = reply["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:  # 서버는 떠 있음 (모델 로딩 중 503 등)
            self.last.update(ms=round((time.perf_counter() - t0) * 1000), error=f"HTTP {exc.code}")
            return None
        except urllib.error.URLError as exc:
            # 접속 단계 실패 = 서버 꺼짐. Windows는 닫힌 localhost 포트에도 약 2 s 재시도하다 '시간 초과'를 내므로
            # 이유와 관계없이 한동안 묻지 않는다 (매 발화마다 2 s씩 기다리지 않게)
            self.last.update(ms=round((time.perf_counter() - t0) * 1000), error=f"URLError: {exc.reason}")
            self._down_until = now + self.retry_s
            return None
        except (TimeoutError, ConnectionError, OSError) as exc:  # 접속 뒤 응답이 늦음: 서버는 있으니 다음에 다시
            self.last.update(ms=round((time.perf_counter() - t0) * 1000), error=f"{type(exc).__name__}: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 - 응답 형식
            self.last.update(ms=round((time.perf_counter() - t0) * 1000), error=f"{type(exc).__name__}: {exc}")
            return None
        self.last.update(ms=round((time.perf_counter() - t0) * 1000), raw=raw)
        try:
            data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError) as exc:
            self.last["error"] = f"bad json: {exc}"
            return None
        return self.to_intent(data, text)

    def to_intent(self, data: dict[str, Any], text: str) -> Intent | None:
        """검증: 메뉴에 있는 id, 그 메뉴가 고를 수 있는 온도·사이즈, 잔 수 1–20만 남긴다."""
        name = TO_INTENT.get(str(data.get("intent")))
        if name is None:
            return None
        lang = "en" if text and all(ord(c) < 128 for c in text) else "ko"
        if name == "order_item":
            items = []
            for raw in data.get("items") or []:
                item = self.menu.get(str(raw.get("item")))
                if item is None:
                    continue
                qty = raw.get("qty")
                qty = int(qty) if isinstance(qty, int) and 1 <= qty <= 20 else None
                temp = raw.get("temp") if raw.get("temp") in item.temps else None
                size = raw.get("size") if raw.get("size") in item.sizes else None
                items.append({"item": item.id, "qty": qty, "temp": temp, "size": size, "notes": []})
            if not items:
                return Intent("unknown", text=text, lang=lang)
            first = items[0]
            return Intent("order_item", text=text, lang=lang, item=first["item"], qty=first["qty"],
                          temp=first["temp"], size=first["size"], score=100.0,
                          items=items if len(items) > 1 else [])
        temp = data.get("temp") if data.get("temp") in ("hot", "ice") else None
        size = data.get("size") if data.get("size") in ("regular", "large") else None
        if name == "change_qty":
            qty, mode = data.get("qty"), data.get("qty_mode")
            if not (isinstance(qty, int) and 1 <= qty <= 20) or mode not in ("set", "add", "remove"):
                return Intent("unknown", text=text, lang=lang)
            items = data.get("items") or []
            item = self.menu.get(str(items[0].get("item"))) if items else None
            return Intent("change_qty", text=text, lang=lang, item=item.id if item else None, qty=qty, qty_mode=mode)
        if name == "set_option" and not (temp or size):
            return Intent("unknown", text=text, lang=lang)
        return Intent(name, text=text, lang=lang, temp=temp, size=size)
