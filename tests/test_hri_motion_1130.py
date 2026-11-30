"""11/30 영어 시연(logs/20261130_015235) 모션 분석 뒤 수정한 HRI 신호.

1. 힐끗보기에서 돌아온 0.3 s 뒤 손님의 왼쪽 위(로봇의 오른쪽 위)를 15–28° 쳐다봄: 얼굴이 없는 프레임에서는 머리 움직임을
   기록하지 않아, 돌아온 직후의 늦은 프레임으로 방향을 계산했다
2. 끄덕임 8°·0.5 s가 실제로는 3–4°: 0.7 s·12°, 좋아요 0.9 s·10°
3. 끄덕임과 힐끗보기가 같은 순간 (24번 중 약 10번): 끄덕임이 끝난 뒤 힐끗보기, 말은 기다리지 않음
4. 대답하지 않을 말에도 생각 자세를 1–3 s 보임 / 생각 자세 0.4 s 만에 갸웃으로 바뀌며 움찔: 무시하면 바로 거두고, 보였으면 0.8 s 유지
5. 주문번호 문장을 그 자리에서 합성하느라 1.4–1.8 s 조용, 끄덕임은 0.7°: 결제를 기다리는 동안 미리 합성, 작별은 좋아요,
   감정 모션 중에 온 제스처는 끝난 뒤에
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from conftest import Harness
from test_behavior import make

from reachy_cafe.behavior.acts import Act
from reachy_cafe.behavior.motion_catalog import GESTURE_S
from reachy_cafe.dialogue.menu import Menu


def _kinds(records: list[dict[str, Any]]) -> list[str]:
    return [r["kind"] for r in records]


def _postures(records: list[dict[str, Any]]) -> list[str]:
    return [r["posture"] for r in records if r["kind"] == "robot.posture"]


# ---- 1. 힐끗보기 뒤 엉뚱한 곳 ------------------------------------------------------------
def test_frames_without_a_face_still_record_head_motion() -> None:
    pytest.importorskip("reachy_mini")
    from test_vision import face, make as make_vision, rot_y

    _bus, lm, rays, perception = make_vision()
    frame = np.zeros((480, 640, 3), np.uint8)
    lm.next = ([face(0.4, 0.3, 0.6, 0.7)], [rot_y(0.0)])
    perception.process(frame, rot_y(0.0))                # 손님을 봄
    assert len(rays) == 1
    lm.next = ([], [])
    perception.process(frame, rot_y(25.0))               # 힐끗보기: 얼굴이 화면 밖
    lm.next = ([face(0.8, 0.05, 0.95, 0.4)], [rot_y(0.0)])
    perception.process(frame, rot_y(0.0))                # 돌아온 직후: 늦은 프레임이라 얼굴이 오른쪽 위에 있다
    assert len(rays) == 1 and perception.rays_skipped == 1   # 예전: 이 프레임으로 방향을 계산해 오른쪽 위로 돌았다


# ---- 2. 끄덕임 크기 ---------------------------------------------------------------------
def test_gestures_are_long_enough_to_show() -> None:
    assert GESTURE_S["nod"] >= 0.7 and GESTURE_S["approve"] >= 0.9
    pytest.importorskip("reachy_motion")
    from reachy_cafe.robot import motion

    assert motion.GESTURES is GESTURE_S                   # 길이는 한 곳에서만 정한다 (BehaviorManager도 같은 표)
    assert motion.NOD_PITCH_DEG >= 12.0 and motion.APPROVE_PITCH_DEG >= 10.0


# ---- 3. 끄덕임 다음 힐끗보기 --------------------------------------------------------------
def test_glance_waits_for_the_nod_but_speech_does_not(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> tuple[list[str], list[str]]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("ack", gesture="nod"))
        behavior.perform(Act("cart", say="confirm_cart", slots={"lines": [], "total": 0}, screen="cart", glance="screen",
                             listen="yesno"))
        await asyncio.sleep(0.2)
        early = _kinds(records)
        await asyncio.sleep(GESTURE_S["nod"])
        return early, _kinds(records)

    early, late = asyncio.run(run())
    assert "say" in early and "robot.glance" not in early    # 끄덕이며 말을 시작하고
    assert "robot.glance" in late                            # 끄덕임이 끝난 뒤 화면을 본다


def test_without_a_nod_the_glance_still_leads_the_speech(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[str]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("cart", say="confirm_cart", slots={"lines": [], "total": 0}, screen="cart", glance="screen",
                             listen="yesno"))
        await asyncio.sleep(0.5)
        return [k for k in _kinds(records) if k in ("robot.glance", "say")]

    assert asyncio.run(run())[:2] == ["robot.glance", "say"]   # "저기 보세요" 순서는 그대로


# ---- 4. 생각 자세 -------------------------------------------------------------------------
def test_ignored_speech_never_shows_the_thinking_posture(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[str]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.thinking_delay_s = 0.1
        behavior.on_user_speech_end()
        await asyncio.sleep(0.05)
        behavior.on_speech_ignored()                         # 잡담·힌트 베끼기로 버린 말
        await asyncio.sleep(0.3)
        return _postures(records)

    assert "thinking" not in asyncio.run(run())


def test_thinking_is_withdrawn_soon_when_no_reply_will_come(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[str]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior._posture_target = "listening"
        behavior.thinking_delay_s, behavior.thinking_min_s = 0.0, 0.2
        behavior.on_user_speech_end()
        await asyncio.sleep(0.05)
        behavior.on_speech_ignored()
        await asyncio.sleep(0.4)                              # thinking_max_s(4 s)까지 기다리지 않는다
        return _postures(records)

    assert asyncio.run(run())[-2:] == ["thinking", "listening"]


def test_thinking_is_held_briefly_instead_of_flicking(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> tuple[list[str], list[str]]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.thinking_delay_s = 0.0
        behavior.on_user_speech_end()
        await asyncio.sleep(0.1)
        behavior.perform(Act("repair", say="repair", posture="tilt", listen="open"))   # LLM 대답이 금방 옴
        await asyncio.sleep(0.3)
        mid = _postures(records)
        await asyncio.sleep(behavior.thinking_min_s)
        return mid, _postures(records)

    mid, end = asyncio.run(run())
    assert mid[-1] == "thinking"                              # 예전: 0.4 s 만에 생각 → 갸웃
    assert end[-1] != "thinking"


def test_app_withdraws_thinking_when_the_fsm_does_not_answer(cfg: dict[str, Any]) -> None:
    from reachy_cafe.app import App
    from reachy_cafe.bus import Event

    calls: list[str] = []

    async def run() -> None:
        app = App(cfg, log_to_file=False)
        app.behavior.on_speech_ignored = lambda: calls.append("ignored")  # type: ignore[method-assign]
        app.route(Event("speech.utterance", {"text": "어제 그 영화 봤어?"}), 1.0)   # 아무도 없음: 버림
        assert calls == ["ignored"]
        app.route(Event("speech.ignored", {"reason": "prompt_echo"}), 1.1)          # 음성 인식 단계에서 버림
        assert calls == ["ignored", "ignored"]
        app.fsm.handle(Event("human.state", {"state": "ENGAGED"}), 2.0)
        app.route(Event("speech.utterance", {"text": "아이스 아메리카노 레귤러"}), 2.1)  # 대답함
        assert calls == ["ignored", "ignored"]

    with patch("reachy_cafe.app.EventLog.log"):
        asyncio.run(run())


# ---- 5. 마무리 ----------------------------------------------------------------------------
def test_gesture_during_an_emotion_motion_waits_until_it_ends(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> tuple[list[str], list[str]]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior._motion_until = time.monotonic() + 0.3        # Success 모션이 도는 중
        behavior.perform(Act("done", gesture="approve"))
        await asyncio.sleep(0.1)
        early = _kinds(records)
        await asyncio.sleep(0.4)
        return early, _kinds(records)

    early, late = asyncio.run(run())
    assert "robot.gesture" not in early and "robot.gesture" in late


def test_order_number_line_is_prepared_while_waiting_for_the_card(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[tuple[str, str]]:
        behavior, robot, _hub, _records = make(cfg, menu)
        prepared: list[tuple[str, str]] = []
        robot.prepare_speech = prepared.extend  # type: ignore[attr-defined]
        behavior.perform(Act("pay_request", say="pay_request", prepare=[("done", {"number": 7})]))
        await asyncio.sleep(0)
        return prepared

    [(text, lang)] = asyncio.run(run())
    assert lang == "ko" and text.startswith("주문번호는 7번이에요.")


def test_fsm_prepares_the_number_it_will_announce_and_says_goodbye_with_approve(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 카페라떼 레귤러")
    h.say("네")
    assert h.state == "PAY_WAIT_CARD"
    pay = h.out.last_say()
    assert pay.prepare == [("done", {"number": 1})]
    h.card("in")
    h.advance(2.1)
    h.card("out")
    done = h.out.last_say()
    assert done.say == "done" and done.slots == {"number": 1} and done.gesture == "approve"


# ---- 6. 가만히 있는 손님 앞에서 좌우로 살랑살랑 (카메라 배율) -------------------------------------
@pytest.mark.parametrize("scale, hunts", [(1.0, True), (2.0, False)])
def test_head_settles_on_a_still_customer_with_the_right_camera_scale(scale: float, hunts: bool) -> None:
    """11/30 02:36 기록: 손님이 15°에 가만히 있는데 고개가 9° ↔ 21°를 약 3 s마다 오갔다(몸통도 0 ↔ 9°). 다시 겨눌 때마다
    지나친 배율이 기록 네 번에서 1.9–2.0이었다: SDK 카메라 행렬의 초점거리가 실제의 절반이라 얼굴이 벗어난 각도를 2배로
    계산했다. 배율 2에서는 겨눌 때마다 손님 반대편 같은 거리에 멈춰 끝없이 오간다."""
    import math

    pytest.importorskip("reachy_mini")
    from test_field_fixes_1129_night import _player, _ray, _yaw
    from test_vision import make as make_vision

    _bus, _lm, _rays, perception = make_vision()
    p = _player()
    p.set_gaze("user")
    t0 = time.perf_counter()
    gain = 2.0 / scale                                   # 실제 초점거리는 SDK 값의 2배
    face, dt, head = 15.0, 0.02, 20.0
    targets: list[float] = []
    for k in range(int(20.0 / dt)):
        t = k * dt
        if k % 3 == 0:                                   # 카메라 약 15 fps
            a = math.radians(head)
            pose = np.array([[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0],
                             [0, 0, 0, 1.0]])
            if not perception._head_moving(pose, now=t):
                seen = gain * (face - head)              # 카메라 행렬로 계산한 '벗어난 각도'
                p.set_user_ray(_ray(head + seen), cam=(math.radians(seen), 0.0))
                p._user_ray_t = t0 + t
        target = _yaw(p, t0 + t)
        targets.append(target)
        head += (target - head) * min(1.0, dt / 0.2)
    steps = [b - a for a, b in zip(targets, targets[1:]) if abs(b - a) > 0.3]
    reversals = sum(1 for a, b in zip(steps, steps[1:]) if a * b < 0)
    p.close()
    if hunts:
        assert reversals >= 3                            # 보정 전: 좌우로 계속 오간다
    else:
        assert reversals == 0 and abs(head - face) < 7.0


def test_focal_scale_only_changes_the_focal_length() -> None:
    from reachy_cafe.robot.connection import with_focal_scale

    model = {"K": np.array([[667.0, 0.0, 635.0], [0.0, 556.0, 369.0], [0.0, 0.0, 1.0]]), "D": np.zeros(5)}
    scaled = with_focal_scale(model, 2.0)
    assert scaled["K"][0, 0] == 1334.0 and scaled["K"][1, 1] == 1112.0
    assert scaled["K"][0, 2] == 635.0 and model["K"][0, 0] == 667.0     # 주점 그대로, 원본은 바꾸지 않음
    assert with_focal_scale(model, 1.0) is model


# ---- 7. 11/30 02:31: 손님 방향을 모를 때 화면 쪽에 22초 박힘 ---------------------------------------------
def test_glance_returns_to_where_it_looked_when_the_customer_direction_is_unknown() -> None:
    import math

    pytest.importorskip("reachy_mini")
    from reachy_motion.library.pose import REST

    from test_field_fixes_1129_night import _player, _yaw

    p = _player()
    p.set_gaze("user")                                   # 인사 직후: 아직 손님 방향(얼굴 광선)이 없다
    t0 = time.perf_counter()
    assert abs(_yaw(p, t0)) < 1.0
    p.glance("screen", 1.0)
    during = math.degrees(p._target_state(t0 + 0.5, REST).head.yaw)
    after = _yaw(p, t0 + 3.0)
    p.close()
    assert 40.0 < during <= 45.5                         # 화면 끝까지 (11/30 19:19: 60%는 옆 허공을 보는 것 같았다)
    assert abs(after) < 1.0                              # 예전: 45°·아래 18°에 남아 22초 동안 바닥 쪽을 봄


def test_nod_waits_for_a_glance_in_progress(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> tuple[list[str], list[str]]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior._start_glance("screen", 0.2)            # 장바구니 확인 힐끗보기 중
        await asyncio.sleep(0)
        behavior.perform(Act("ack", gesture="nod"))       # "작은 걸로요" → 끄덕임
        await asyncio.sleep(0.3)
        early = _kinds(records)
        await asyncio.sleep(1.4)
        return early, _kinds(records)

    early, late = asyncio.run(run())
    assert "robot.gesture" not in early and "robot.gesture" in late   # 예전: 돌아오는 중에 끄덕여 0.2°


def test_stale_recognition_results_are_dropped() -> None:
    from types import SimpleNamespace

    from reachy_cafe.robot.speech import KioskSpeech

    published: list[tuple[str, dict[str, Any]]] = []
    bus = SimpleNamespace(publish_threadsafe=lambda kind, **d: published.append((kind, d)),
                          log_threadsafe=lambda kind, **d: published.append((kind, d)))
    s = KioskSpeech.__new__(KioskSpeech)
    s.bus, s.prompts, s.max_no_speech, s.menu_low_conf, s.max_latency = bus, {}, 0.7, 0.6, 4.0
    s._configure_asr = lambda lang: None
    s.asr = SimpleNamespace(transcribe=lambda audio, rate: SimpleNamespace(text="지금 잘 되셨으면 좋겠어요.",
                                                                           no_speech_prob=0.0, avg_logprob=-0.7))
    old = SimpleNamespace(audio=None, sample_rate=16000, speech_duration_s=1.2,
                          t_endpoint_ns=time.perf_counter_ns() - int(8.0e9))   # 8 s 전에 끝난 말 (모델 읽는 동안 쌓임)
    fresh = SimpleNamespace(audio=None, sample_rate=16000, speech_duration_s=1.2, t_endpoint_ns=time.perf_counter_ns())
    s._transcribe(old, "ko", "listening")
    s._transcribe(fresh, "ko", "listening")
    assert [(k, d.get("reason")) for k, d in published] == [("speech.ignored", "stale"), ("speech.utterance", None)]


# ---- 8. 11/30 19:19: '여기 보세요'가 애매함 ------------------------------------------------------
def test_screen_glance_only_when_new_content_appears_and_lasts(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[dict[str, Any]]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.perform(Act("cart", say="confirm_cart", slots={"lines": [], "total": 0}, screen="cart",
                             glance="screen", listen="yesno"))
        await asyncio.sleep(0.4)
        behavior._last_glance = -1e9
        behavior.perform(Act("cart", say="confirm_cart", slots={"lines": [], "total": 0}, screen="cart",
                             glance="screen", listen="yesno"))   # 같은 화면에서 다시 확인: 힐끗보기 없음
        await asyncio.sleep(0.4)
        return [r for r in records if r["kind"] == "robot.glance"]

    glances = asyncio.run(run())
    assert len(glances) == 1 and glances[0]["hold_s"] >= 1.5   # 예전: 1 s, 장바구니 확인마다


def test_kiosk_highlights_what_the_robot_looks_at(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[dict[str, Any]]:
        behavior, _robot, hub, _records = make(cfg, menu)
        behavior.perform(Act("menu", say="menu_prompt", screen="menu", glance="screen", listen="open"))
        await asyncio.sleep(0.4)
        return hub.views

    views = asyncio.run(run())
    cues = [v.get("cue") for v in views if v.get("cue")]
    assert cues and cues[-1]["n"] == 1 and cues[-1]["hold"] >= 1.5


def test_follow_and_touch_glances_are_off_by_default(cfg: dict[str, Any], menu: Menu) -> None:
    async def run() -> list[str]:
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior.on_cues({"zone": "personal", "attention": "screen"})   # 손님이 화면을 봄
        behavior.on_touch()                                              # 손님이 화면을 누름
        await asyncio.sleep(0.3)
        return _kinds(records)

    kinds = asyncio.run(run())
    assert "robot.glance" not in kinds and "joint_attention" not in kinds


# ---- 9. 11/30 20:13: 대기 중 지루함이 뚝뚝 끊기고 지루해 보이지 않음 ----------------------------------------
def test_bored_idle_is_a_posture_not_a_clip() -> None:
    import math

    pytest.importorskip("reachy_mini")
    from reachy_motion.library.pose import REST

    from reachy_cafe.robot.motion import BORED_ANT, BORED_PITCH
    from test_field_fixes_1129_night import _player

    p = _player()
    p.set_gaze("wander")
    now = time.perf_counter()
    p._wander_seg = (now - 10.0, 1.0, 9.0, 0.0, 9.0, 0.0, now + 100.0)   # 9° 쪽을 보고 멈춰 있음
    before = p._target_state(now, REST)
    p._start_bored()
    assert p._bored_weight(time.perf_counter()) < 0.05    # 바로 툭 떨어지지 않는다
    p._bored_since = time.perf_counter() - 3.0             # 다 들어감
    now = time.perf_counter()
    bored = p._target_state(now, REST)
    assert bored.head.pitch - before.head.pitch == pytest.approx(BORED_PITCH, abs=math.radians(0.5))   # 고개 조금 숙임
    assert bored.antennas[0] - before.antennas[0] == pytest.approx(BORED_ANT[0], abs=0.01)           # 안테나 처짐
    p.cancel_idle_motion()                                  # 사람이 옴: 부드럽게 풀림
    t0 = time.perf_counter()
    assert 0.5 < p._bored_weight(t0 + 0.1) < 1.0 and p._bored_weight(t0 + 0.7) == 0.0
    p.close()


def _wander_track(p, seconds: float, bored: bool) -> tuple[list[float], list[float], list[tuple]]:
    """둘러보기를 50 Hz로 seconds만큼 돌려 기본 시선 yaw(도)·pitch와 구간들을 모은다."""
    import math

    from reachy_motion.library.pose import REST

    p.set_gaze("wander")
    t0 = time.perf_counter()
    if bored:
        p._bored_since = t0 - 5.0
    yaws, pitches, segs = [], [], []
    for i in range(int(seconds * 50)):
        st = p._target_state(t0 + i * 0.02, REST)
        yaws.append(math.degrees(p._base[0]))
        pitches.append(math.degrees(st.head.pitch))
        if not segs or segs[-1] != p._wander_seg:
            segs.append(p._wander_seg)
    return yaws, pitches, segs


@pytest.mark.parametrize("bored", [False, True])
def test_look_around_moves_quickly_then_holds_instead_of_creeping(bored: bool) -> None:
    """11/30 20:29: 14 s 사인(최고 5°/s)으로 천천히 훑으면 실제 로봇이 덜덜·멈칫했다 (명령은 매끄러웠음).
    모터는 1–10°/s 명령에서 14–38% 멈칫하고 15°/s 넘으면 1% 이하 → 보고 멈췄다가 빠르게 옮긴다."""
    import numpy as np

    pytest.importorskip("reachy_mini")
    from reachy_cafe.robot.motion import BORED_WANDER_AMP_DEG, WANDER_AMP_DEG
    from test_field_fixes_1129_night import _player

    p = _player()
    yaws, _, segs = _wander_track(p, 60.0, bored)
    v = np.abs(np.diff(yaws)) * 50.0
    creep = float(np.mean((v > 1.0) & (v < 10.0)))
    still = float(np.mean(v < 0.05))
    assert creep < 0.12, creep                    # 예전 사인: 시간의 약 90%가 1–10°/s
    assert still > (0.6 if bored else 0.45), still   # 대부분은 한 곳을 보고 멈춰 있다
    amp = BORED_WANDER_AMP_DEG if bored else WANDER_AMP_DEG
    assert max(abs(y) for y in yaws) <= amp + 1e-6
    big = [s for s in segs[1:] if abs(s[4] - s[2]) >= 8.0]
    assert big and all(abs(s[4] - s[2]) / s[1] >= 13.0 for s in big)    # 옮길 때 평균 속도 (최고는 1.875배)
    p.close()


def test_bored_sigh_happens_while_holding() -> None:
    import math

    pytest.importorskip("reachy_mini")
    from reachy_cafe.robot.motion import SIGH_PITCH
    from test_field_fixes_1129_night import _player

    p = _player()
    yaws, pitches, segs = _wander_track(p, 30.0, bored=True)
    assert p._sigh_t is not None                           # 30 s 안에 한숨이 있었다
    deepest = max(pitches)
    assert deepest - min(pitches) >= math.degrees(SIGH_PITCH) - 0.5
    # 한숨이 가장 깊을 때 고개는 옮기는 중이 아니다
    i = pitches.index(deepest)
    assert abs(yaws[i] - yaws[i - 5]) < 0.05
    p.close()


def test_player_does_not_play_the_boredom_clip_by_default() -> None:
    pytest.importorskip("reachy_mini")
    from test_field_fixes_1129_night import _player

    p = _player()
    played: list[str] = []
    p.play = lambda *a, **k: played.append(a[0])          # type: ignore[method-assign]
    p.set_idle("boredom", "expressive", 0.05)
    p.start()
    try:
        time.sleep(0.3)
        assert played == [] and p._bored_since is not None
    finally:
        p.close()


def test_gaze_eases_back_after_a_motion_is_cut() -> None:
    import math

    pytest.importorskip("reachy_mini")
    from reachy_motion.library.pose import Pose6, RobotState

    from test_field_fixes_1129_night import _player

    p = _player()
    cur = RobotState(head=Pose6(), antennas=(0.0, 0.0), body_yaw=0.0)
    tgt = RobotState(head=Pose6.from_deg_mm(pitch_deg=-24.0), antennas=(0.0, 0.0), body_yaw=0.0)
    fast = p._approach(cur, tgt, 0.02)
    p._resume_t = time.perf_counter()                      # 감정 모션이 방금 잘림
    slow = p._approach(cur, tgt, 0.02)
    assert abs(slow.head.pitch) < 0.4 * abs(fast.head.pitch)   # 처음엔 30% 속도 (예전: 0.2 s에 24°)
    assert math.degrees(abs(fast.head.pitch)) == pytest.approx(120.0 * 0.02, abs=0.05)
    p.close()
