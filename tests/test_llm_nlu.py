"""LLM 보조 해석 (reachy_cafe/dialogue/llm_nlu.py): 검증, OpenAI 호환 HTTP 왕복(가짜 서버), FSM이 부르는 조건, 앱의 전달."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from conftest import Harness

from reachy_cafe.bus import Event
from reachy_cafe.dialogue.llm_nlu import LLMInterpreter
from reachy_cafe.dialogue.menu import Menu
from reachy_cafe.dialogue.nlu import Intent


# ---- 검증 ---------------------------------------------------------------------------------
def test_llm_output_is_validated_against_the_menu(menu: Menu) -> None:
    llm = LLMInterpreter({}, menu)
    it = llm.to_intent({"intent": "order", "items": [
        {"item": "americano", "qty": 4, "temp": "hot", "size": "regular"},
        {"item": "latte", "qty": 3, "temp": "ice", "size": "regular"},
        {"item": "pizza", "qty": 1, "temp": None, "size": None},           # 메뉴에 없음 → 버림
    ], "temp": None, "size": None}, "아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔")
    assert it is not None and it.name == "order_item" and it.item == "americano" and it.qty == 4
    assert [(e["item"], e["qty"], e["temp"], e["size"]) for e in it.items] == [
        ("americano", 4, "hot", "regular"), ("latte", 3, "ice", "regular")]
    one = llm.to_intent({"intent": "order", "items": [{"item": "latte", "qty": 99, "temp": "warm", "size": None}],
                         "temp": None, "size": None}, "라떼")
    assert one is not None and one.items == [] and one.qty is None and one.temp is None  # 범위 밖 값은 버림
    assert llm.to_intent({"intent": "set_option", "items": [], "temp": None, "size": "regular"}, "레게 러브").size == "regular"
    assert llm.to_intent({"intent": "set_option", "items": [], "temp": None, "size": None}, "음").name == "unknown"
    assert llm.to_intent({"intent": "chatter", "items": [], "temp": None, "size": None}, "야 신기하다").name == "chatter"
    assert llm.to_intent({"intent": "fly", "items": [], "temp": None, "size": None}, "?") is None


# ---- 가짜 llama-server -------------------------------------------------------------------------
class _Fake(BaseHTTPRequestHandler):
    reply: dict[str, Any] = {}
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.bodies.append(body)
        out = json.dumps({"choices": [{"message": {"content": json.dumps(_Fake.reply, ensure_ascii=False)}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def fake_server():
    server = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Fake.bodies = []
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_interpret_round_trip_with_json_schema(menu: Menu, fake_server: str) -> None:
    _Fake.reply = {"intent": "set_option", "items": [], "temp": None, "size": "regular"}
    llm = LLMInterpreter({"base_url": fake_server, "model": "gemma-4-E4B-it-Q4_0"}, menu)
    assert llm.healthy()
    it = llm.interpret("레게 러브.", "로봇이 아메리카노의 사이즈(레귤러/라지)를 물음")
    assert it is not None and it.name == "set_option" and it.size == "regular"
    body = _Fake.bodies[-1]
    assert body["model"] == "gemma-4-E4B-it-Q4_0" and body["temperature"] == 0.0
    schema = body["response_format"]["json_schema"]["schema"]
    assert "einspanner" in schema["properties"]["items"]["items"]["properties"]["item"]["enum"]
    assert "사이즈(레귤러/라지)" in body["messages"][-1]["content"] and "레게 러브" in body["messages"][-1]["content"]
    assert "아인슈페너" in body["messages"][0]["content"] and "오늘 품절" in body["messages"][0]["content"]
    assert llm.last["ms"] is not None


def test_server_down_returns_none_and_backs_off(menu: Menu) -> None:
    llm = LLMInterpreter({"base_url": "http://127.0.0.1:9/v1", "timeout_s": 0.5, "retry_s": 30}, menu)
    assert llm.interpret("레게 러브", "사이즈") is None and "error" in llm.last
    assert llm.interpret("레게 러브", "사이즈") is None and "waiting to retry" in llm.last["error"]


# ---- FSM: 언제 LLM에 묻나 ----------------------------------------------------------------------
def test_unknown_while_asking_size_goes_to_the_llm(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    req = h.fsm.llm_request("레게 러브.")
    assert req is not None and req["rule"] == "unknown"
    assert req["situation"] == "로봇이 아메리카노의 사이즈(레귤러/라지)를 물음"
    assert h.fsm.llm_request("레귤러") is None                       # 규칙이 알아들으면 LLM 없이


def test_missed_multi_item_order_goes_to_the_llm(h: Harness) -> None:
    h.human("ENGAGED")
    h.advance(0.1)
    assert h.fsm.llm_request("아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔") is not None
    assert h.fsm.llm_request("따뜻한 아메리카노 네 잔이랑 아이스 라떼 세 잔") is None  # 규칙이 나눠 잡음


def test_no_llm_for_idle_chat_or_speech_while_looking_away(h: Harness) -> None:
    assert h.fsm.llm_request("성공률이 좀 낮을 것 같긴 한데") is None   # 대기 중
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    h.cues(zone="personal", attention="away")
    assert h.fsm.llm_request("야 이거 신기하다") is None


def test_llm_multi_item_order_flows_through_the_fsm(h: Harness, menu: Menu) -> None:
    h.human("ENGAGED")
    llm = LLMInterpreter({}, menu)
    it = llm.to_intent({"intent": "order", "items": [
        {"item": "americano", "qty": 4, "temp": "hot", "size": "regular"},
        {"item": "latte", "qty": 3, "temp": "ice", "size": "regular"}], "temp": None, "size": None},
        "아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔")
    h.fsm.handle(Event("speech.utterance", {"text": it.text, "intent": it}), h.now)
    assert h.state == "CART"
    lines = [(l.item_id, l.qty, l.temp, l.size) for l in h.fsm.session.cart.lines]
    assert lines == [("americano", 4, "hot", "regular"), ("latte", 3, "ice", "regular")]


def test_llm_chatter_is_ignored(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    count = len(h.out.says())
    h.fsm.handle(Event("speech.utterance", {"text": "야 신기하다", "intent": Intent("chatter", text="야 신기하다")}), h.now)
    assert len(h.out.says()) == count


# ---- 앱: LLM 결과를 FSM으로 ---------------------------------------------------------------------
def test_app_hands_the_llm_result_to_the_fsm(cfg: dict[str, Any]) -> None:
    from unittest.mock import patch

    from reachy_cafe.app import App

    class FakeLLM:
        last: dict[str, Any] = {"ms": 120, "raw": "{}"}

        def interpret(self, text: str, situation: str) -> Intent:
            return Intent("set_option", text=text, size="regular")

    async def run() -> tuple[Any, ...]:
        app = App(cfg, log_to_file=False)
        app.fsm.handle(Event("human.state", {"state": "ENGAGED"}), 1.0)  # 앱에서는 추정기가 매 틱 넣는다
        app.route(Event("speech.utterance", {"text": "아이스 아메리카노 주세요"}), 1.1)
        assert str(app.fsm.state) == "OPTIONS"
        app.llm = FakeLLM()  # type: ignore[assignment]
        event = Event("speech.utterance", {"text": "레게 러브."})
        request = app.fsm.llm_request("레게 러브.")
        assert request is not None
        await app._interpret(event, request)
        line = app.fsm.session.cart.lines[-1]
        return str(app.fsm.state), line.item_id, line.temp, line.size

    with patch("reachy_cafe.app.EventLog.log"):
        assert asyncio.run(run()) == ("CART", "americano", "ice", "regular")
