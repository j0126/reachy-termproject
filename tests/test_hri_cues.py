"""의도가 읽히는 행동 (11/29 HRI 분석 → 재설계) + 카메라 썸네일.

- 들었어요: 말을 꺼내는 순간이 아니라 알아들은 뒤 대답 직전에 끄덕임 / 메뉴를 고르면 '좋아요'(approve)
- 네 차례예요: 질문을 다 한 뒤 '듣기' 자세 (말하는 동안이 아니라)
- 생각 중: 손님 말이 끝나면 대답이 올 때까지 '생각' 자세
- 이걸 보세요: 화면 힐끗보기는 화면을 가리키는 말에만
- 헷갈려요: 갸웃은 되묻기 첫 번째만
- 카메라 썸네일: 얼굴 박스가 그려진 JPEG (오퍼레이터 원본, 청중 화면 블러), 저장하지 않음
"""

from __future__ import annotations

import asyncio
import io
from typing import Any

import numpy as np
from conftest import Harness
from test_behavior import SCALE, make

from reachy_cafe.behavior.acts import Act
from reachy_cafe.dialogue.menu import Menu


def _records(records: list[dict[str, Any]], kind: str, key: str) -> list[Any]:
    return [r.get(key) for r in records if r["kind"] == kind]


# ---- 행동 매니저 --------------------------------------------------------------------------
def test_listening_posture_comes_after_the_question_not_while_speaking(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("ask", say="ask_size", posture="listening", listen="open"))
        await asyncio.sleep(0.05)
        during = _records(records, "robot.posture", "posture")      # 말하는 동안
        await asyncio.sleep(6.0 * SCALE + 0.3)
        return [during, _records(records, "robot.posture", "posture")]

    during, after = asyncio.run(run())
    assert "listening" not in during and after[-1] == "listening"


def test_thinking_posture_from_speech_end_until_the_reply(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.thinking_delay_s = 0.05
        behavior.thinking_min_s = 0.0
        behavior.on_user_speech_end()
        await asyncio.sleep(0.1)                                         # 대답이 늦다: 생각 자세
        thinking = _records(records, "robot.posture", "posture")[-1]
        behavior.perform(Act("reply", say="ask_temp", listen="open"))   # 대답이 나오면 거둔다
        await asyncio.sleep(0.05)
        return [thinking, _records(records, "robot.posture", "posture")[-1], behavior._thinking]

    thinking, after, still = asyncio.run(run())
    assert thinking == "thinking" and after == "neutral" and still is False


def test_quick_reply_skips_the_thinking_posture(cfg: dict[str, Any], menu: Menu) -> None:
    """11/29 21:49: 대답이 0.35 s 만에 와서 생각 자세(옆으로 8°)가 바로 거둬지며 고개가 좌우로 움찔했다."""
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.on_user_speech_end()
        await asyncio.sleep(0.3)                                         # 규칙 해석: 음성 인식 뒤 바로 대답
        behavior.perform(Act("reply", say="ask_temp", listen="open"))
        await asyncio.sleep(behavior.thinking_delay_s + 0.1)
        return _records(records, "robot.posture", "posture")

    assert "thinking" not in asyncio.run(run())


def test_thinking_posture_reverts_when_no_reply_comes(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.thinking_delay_s = 0.05
        behavior.thinking_max_s = 0.15
        behavior.thinking_min_s = 0.0
        behavior.on_user_speech_end()                                  # 잡담으로 무시된 말 등
        await asyncio.sleep(0.3)
        return _records(records, "robot.posture", "posture")

    assert asyncio.run(run())[-2:] == ["thinking", "neutral"]


def test_screen_glance_only_for_lines_about_the_screen(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("ask", say="ask_temp", screen="options", glance="screen", listen="open"))   # 질문: 손님을 보고
        await asyncio.sleep(0.5)
        behavior._last_glance = -1e9
        behavior.perform(Act("menu", say="menu_prompt", screen="menu", glance="screen", listen="open"))  # "화면에서 골라 주세요"
        await asyncio.sleep(0.5)
        return _records(records, "robot.glance", "target")

    assert asyncio.run(run()) == ["screen"]


# ---- FSM: 알아들었다는 신호, 갸웃 -------------------------------------------------------------
def test_acknowledgement_after_understanding(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    gestures = [a.gesture for a in h.out.acts if a.gesture]
    assert gestures[-1] == "approve"                   # 메뉴를 고름: 좋아요 (끄덕임 + 안테나)
    h.say("레귤러")
    assert [a.gesture for a in h.out.acts if a.gesture][-1] == "nod"    # 옵션 대답: 끄덕임
    ack = next(i for i, a in enumerate(h.out.acts) if a.gesture == "nod")
    assert h.out.acts[ack + 1].say == "confirm_cart"   # 끄덕인 다음 대답


def test_no_approval_for_a_sold_out_item(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아인슈페너 주세요")
    assert h.state == "SOLD_OUT" and "approve" not in [a.gesture for a in h.out.acts]


def test_confusion_tilt_only_on_the_first_repair(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    h.cues(zone="personal", attention="robot")
    h.say("어 그 저기")
    h.say("음 그러니까 뭐더라")
    repairs = [a for a in h.out.acts if a.name == "repair"]
    assert [a.posture for a in repairs] == ["tilt", None]


# ---- 카메라 썸네일 ---------------------------------------------------------------------------
def test_thumbnails_are_jpegs_with_face_boxes_and_a_blurred_copy() -> None:
    from PIL import Image

    from reachy_cafe.robot.vision import make_thumbnails

    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    rgb[:, ::40] = 255                                   # 줄무늬: 흐리게 하면 달라진다
    thumbs = make_thumbnails(rgb, [(0.4, 0.3, 0.6, 0.7)], [7], primary=0)
    raw, blur = (Image.open(io.BytesIO(thumbs[k])) for k in ("raw", "blur"))
    assert raw.format == "JPEG" and raw.size == (240, 135) and blur.size == (240, 135)
    px = raw.convert("RGB").getpixel((int(0.4 * 240), int(0.5 * 135)))
    assert px[0] > 180 and px[1] < 160                  # 주 손님 박스는 주황
    assert thumbs["raw"] != thumbs["blur"]


def test_camera_endpoint_serves_the_latest_thumbnail() -> None:
    from fastapi.testclient import TestClient

    from reachy_cafe.bus import EventBus
    from reachy_cafe.kiosk_server.hub import Hub
    from reachy_cafe.kiosk_server.server import create_app
    from test_server import UI_DIR

    frames = {"raw": b"\xff\xd8raw", "blur": b"\xff\xd8blur"}
    client = TestClient(create_app(Hub(), EventBus(), UI_DIR, camera=lambda blur: frames["blur" if blur else "raw"]))
    r = client.get("/camera.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content == frames["raw"]
    assert client.get("/camera.jpg?blur=1").content == frames["blur"]
    assert "no-store" in r.headers["cache-control"]                      # 캐시에도 남기지 않는다
    none = TestClient(create_app(Hub(), EventBus(), UI_DIR))
    assert none.get("/camera.jpg").status_code == 204                    # mock: 카메라 없음


# ---- 11/29 20:26 시연 뒤 ------------------------------------------------------------------
def test_order_number_says_beon(menu: Menu) -> None:
    from reachy_cafe.dialogue.nlg import NLG

    assert NLG(menu).text("done", "ko", number=4).startswith("주문번호는 4번이에요.")   # 예전: "주문번호는 4예요."


def test_speaking_posture_is_neutral_then_listening_after_the_question(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[Any]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("offer", say="offer_help", posture="tilt", listen="yesno"))   # 갸웃하며 묻는다
        await asyncio.sleep(6.0 * SCALE + 0.3)
        behavior.thinking_delay_s = 0.0
        behavior.thinking_min_s = 0.0
        behavior.on_user_speech_end()
        behavior.perform(Act("cart", say="confirm_cart", slots={"lines": [], "total": 0}, listen="yesno"))
        await asyncio.sleep(0.05)
        return _records(records, "robot.posture", "posture")

    seq = asyncio.run(run())
    # 갸웃(묻는 동안) → 듣기(묻고 나서) → 생각(손님 말 끝) → 기본(로봇이 대답하는 동안). 예전: 대답하는 동안 갸웃이 남았다
    assert seq[-4:] == ["tilt", "listening", "thinking", "neutral"]


def test_cart_phrases_from_the_test_run(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 자몽 허니 티 라지")
    h.say("같은 걸로 레귤러 사이즈를 하나 추가해줘.")      # 예전: 라지 한 잔이 레귤러 한 잔으로 바뀜
    got = {(l.temp, l.size): l.qty for l in h.fsm.session.cart.lines}
    assert got == {("ice", "large"): 1, ("ice", "regular"): 1}
    h.say("달콤한 음료 하나 추천해줘.")                   # 예전: 수량 1로 바꾸기
    assert h.state == "RECOMMEND" and len(h.fsm.session.cart.lines) == 2


def test_order_it_means_checkout(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("그럼 주문해줘.")                             # 예전: 못 알아듣고 무시
    assert h.state == "PAY_WAIT_CARD"


def test_silence_at_the_cart_gets_a_short_reminder(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.human("NO_RESPONSE", "hesitation")
    assert h.out.last_say().say == "confirm_again"       # 긴 장바구니 문장을 처음부터 다시 읽지 않는다


def test_very_low_confidence_speech_is_not_sent_to_the_llm(cfg: dict[str, Any]) -> None:
    from unittest.mock import patch

    from reachy_cafe.app import App
    from reachy_cafe.bus import Event

    asked: list[str] = []

    class SpyLLM:
        min_conf = 0.5
        last: dict[str, Any] = {}

        def interpret(self, text: str, situation: str) -> None:
            asked.append(text)

    async def run() -> None:
        app = App(cfg, log_to_file=False)
        app.llm = SpyLLM()  # type: ignore[assignment]
        app.fsm.handle(Event("human.state", {"state": "ENGAGED"}), 1.0)
        app.route(Event("speech.utterance", {"text": "아이스 아메리카노 레귤러"}), 1.1)
        await app.bus._queue.put(Event("speech.utterance", {"text": "칼데이도.", "conf": 0.38}))
        task = asyncio.create_task(app._dispatch())
        await asyncio.sleep(0.2)
        task.cancel()

    with patch("reachy_cafe.app.EventLog.log"):
        asyncio.run(run())
    assert asked == []                                    # 예전: 장바구니의 자몽 허니 티를 주문으로 지어냈다
