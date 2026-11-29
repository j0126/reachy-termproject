"""11/29 21:11 실제 로봇 시연 뒤 수정의 회귀 테스트.

1. 손님을 보는 동안 고개가 좌우로 살살 흔들림: 듣기·말하기 자세를 오갈 때마다 손님 방향 추정이 약 3° 바뀌고, 올려다볼 때
   머리가 명령보다 덜 가서 추정이 조금씩 밀렸다 → 얼굴이 카메라 가운데 근처면 다시 겨누지 않고, 자기 자세를 바꾼 직후는 기다림
2. 주문번호 "5번"을 TTS가 "다섯 번"으로 읽음 → "오번"
3. 결제: Success(띠링)가 카드를 뺄 때 나옴 → 승인 순간. 슬롯 쪽으로 고개가 끝까지 휙 돌아감 → 70%만
"""

from __future__ import annotations

import math
import time

import pytest
from conftest import Harness

from reachy_cafe.robot.speech import sino_ko, spoken_ko


def _player(**cfg):
    pytest.importorskip("reachy_motion")
    from reachy_motion.backends.mock import MockBackend

    from reachy_cafe.robot.motion import MotionPlayer

    return MotionPlayer(MockBackend(structure="robot"), motion_cfg=cfg)


def _ray(yaw_deg: float, pitch_deg: float = 0.0) -> list[float]:
    """yaw(왼쪽 +)·pitch(위 -)를 보는 월드 방향."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)]


def _yaw(p, now: float) -> float:
    from reachy_motion.library.pose import REST

    return math.degrees(p._target_state(now, REST).head.yaw)


# ---- 1. 좌우로 살살 흔들림 ----------------------------------------------------------------
def test_face_near_the_camera_center_keeps_the_head_still() -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(3.0), cam=(0.0, 0.0))
    assert _yaw(p, now) == pytest.approx(3.0, abs=0.2)
    # 실제 기록: 듣기 자세로 바뀐 뒤 추정이 6°로 밀렸지만 얼굴은 카메라 가운데에서 4.6° 안 (예전: 2.5° 넘을 때마다 다시 겨눔)
    p.set_user_ray(_ray(6.0), cam=(math.radians(4.6), 0.0))
    assert _yaw(p, now + 0.1) == pytest.approx(3.0, abs=0.2)
    # 손님이 정말 옆으로 움직이면(카메라 가운데에서 9°) 따라간다
    p.set_user_ray(_ray(12.0), cam=(math.radians(9.0), 0.0))
    assert _yaw(p, now + 0.2) == pytest.approx(12.0, abs=0.2)
    p.close()


def test_no_re_aiming_right_after_the_robot_changes_its_own_posture() -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(0.0), cam=(0.0, 0.0))
    _yaw(p, now)
    from reachy_cafe.robot.motion import POSTURES

    off = math.degrees(POSTURES["thinking"][0].yaw)
    p.set_posture("thinking")                          # 고개를 옆으로 돌리는 자세: 얼굴이 가운데에서 벗어나 보인다
    p.set_user_ray(_ray(off - 1.0), cam=(math.radians(off), 0.0))
    assert _yaw(p, now + 0.1) == pytest.approx(0.0 + off, abs=0.3)   # 기본 시선 0° + 자세 오프셋
    p.set_user_ray(_ray(20.0), cam=(math.radians(14.0), 0.0))       # 그래도 크게 움직이면 따라간다
    assert _yaw(p, now + 0.2) == pytest.approx(20.0 + off, abs=0.3)
    p.close()


def test_face_above_the_pitch_limit_does_not_keep_re_aiming() -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(0.0, -40.0), cam=(0.0, math.radians(-15.0)))   # 끝까지(25°) 올려다봐도 얼굴은 더 위
    first = _yaw(p, now)
    p.set_user_ray(_ray(3.0, -42.0), cam=(math.radians(3.0), math.radians(-16.0)))
    assert _yaw(p, now + 0.1) == pytest.approx(first, abs=0.2)
    p.close()


def test_vision_passes_where_the_face_is_in_the_camera() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("reachy_mini")
    from test_vision import CFG, MODEL, FakeBus, FakeLandmarker, face

    from reachy_cafe.robot.vision import FacePerception

    got = []
    lm = FakeLandmarker()
    perception = FacePerception(CFG, mini=None, bus=FakeBus(), model_path=None, camera_model=lambda: MODEL,
                                on_user_ray=lambda ray, cam: got.append(cam), landmarker=lm)
    perception._mp_image = staticmethod(lambda rgb: rgb)
    lm.next = ([face(0.6, 0.3, 0.8, 0.7)], [np.eye(4)])                # 오른쪽에 있는 얼굴
    perception.process(np.zeros((480, 640, 3), np.uint8), np.eye(4))
    assert got and got[-1][0] > math.radians(5.0)


# ---- 2. 주문번호 읽기 ---------------------------------------------------------------------
def test_order_number_is_read_as_a_number_not_a_count() -> None:
    assert spoken_ko("주문번호는 5번이에요. 감사합니다!") == "주문번호는 오번이에요. 감사합니다!"
    assert spoken_ko("주문번호는 12번이에요.") == "주문번호는 십이번이에요."
    assert spoken_ko("두 번 눌러 주세요") == "두 번 눌러 주세요"        # 다른 '번'은 그대로 (HW3 숫자 읽기에 맡김)
    assert [sino_ko(n) for n in (1, 10, 21, 105, 1000)] == ["일", "십", "이십일", "백오", "천"]


# ---- 3. 결제 순서 -------------------------------------------------------------------------
def _to_payment(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 레귤러 하나 주세요")
    h.say("네")
    assert h.state == "PAY_WAIT_CARD"


def test_success_chime_comes_when_the_payment_is_approved(h: Harness) -> None:
    _to_payment(h)
    h.card("in")
    h.advance(2.1)
    assert h.state == "PAY_REMOVE_CARD"
    assert h.out.motions()[-1] == "success"
    assert h.out.says()[-2:] == ["paid", "take_card"]                  # "결제가 완료됐어요!" → "카드를 빼 주세요."
    n = len(h.out.motions())
    h.card("out")
    assert h.state == "DONE" and len(h.out.motions()) == n             # 카드를 뺄 때는 Success를 다시 하지 않는다
    assert h.out.last_say().gesture == "approve"                       # 11/30: 작은 끄덕임은 거의 안 보여서 좋아요


def test_screen_payment_still_celebrates_at_the_order_number(h: Harness) -> None:
    _to_payment(h)
    h.touch("pay_fallback")
    h.advance(2.1)
    assert h.state == "DONE" and h.out.last_say().motion == "success"


# ---- 4. 손님이 카메라 밖으로 나갈 때 --------------------------------------------------------
def test_lost_face_is_held_briefly_then_the_head_returns_to_the_front() -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(40.0), cam=(0.0, 0.0))        # 왼쪽 끝까지 따라감
    assert _yaw(p, now) == pytest.approx(40.0, abs=0.3)
    assert _yaw(p, now + 1.5) == pytest.approx(40.0, abs=0.3)     # 얼굴 정보 끊김 (1 s 지남): 그 자리를 본다
    assert _yaw(p, now + 3.0) == pytest.approx(40.0, abs=0.3)     # 2 s까지는 그대로
    assert 0.0 < _yaw(p, now + 4.75) < 40.0                        # 정면으로 천천히 돌아오는 중
    assert _yaw(p, now + 6.2) == pytest.approx(0.0, abs=0.3)      # 예전: 빈 곳을 13초 동안 보고 있었다
    # 정면에서 다시 보인 손님: 옛 방향(40°)으로 돌아가지 않고 거기서부터 본다
    p.set_user_ray(_ray(3.0), cam=(math.radians(3.0), 0.0))
    p._user_ray_t = now + 6.3
    assert _yaw(p, now + 6.3) == pytest.approx(0.0, abs=0.5)
    p.close()


def test_glancing_away_is_not_counted_as_losing_the_customer() -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(20.0), cam=(0.0, 0.0))
    _yaw(p, now)
    p._glance = ("screen", now + 3.5)                  # 3.5 s 동안 화면을 봄 (얼굴은 카메라 밖)
    _yaw(p, now + 1.5)
    _yaw(p, now + 3.4)
    assert _yaw(p, now + 3.6) == pytest.approx(20.0, abs=0.3)     # 힐끗보기가 끝나면 손님이 있던 쪽으로
    p.close()


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_search_starts_on_the_side_where_the_customer_left(side: float) -> None:
    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray(_ray(side * 40.0), cam=(0.0, 0.0))
    _yaw(p, now)
    _yaw(p, now + 1.5)                                 # 얼굴을 놓침
    p.set_gaze("wander")                               # 일시정지: 둘러보기
    _yaw(p, now + 7.0)
    assert side * _yaw(p, now + 8.5) > 5.0             # 예전: 시각에 따라 아무 쪽이나 (21:11에는 반대쪽부터)
    p.close()


def test_no_hesitation_prompt_at_the_moment_the_face_disappears(cfg) -> None:
    from test_human_state import NEAR, Sim

    from reachy_cafe.perception.human_state import NO_RESPONSE

    sim = Sim(cfg)
    sim.run(1.5, NEAR)
    awaiting = sim.now
    sim.run(7.5, NEAR, awaiting=awaiting)
    assert sim.run(0.5, [], awaiting=awaiting) != NO_RESPONSE        # 얼굴이 막 사라짐: 묻지 않는다
    assert sim.run(2.0, NEAR, awaiting=awaiting) == NO_RESPONSE      # 다시 보이면(참여 확인 1 s 뒤) 묻는다


def test_customer_waiting_after_the_order_is_watched_not_bored_at(h: Harness) -> None:
    _to_payment(h)
    h.card("in")
    h.advance(2.1)
    h.card("out")
    assert h.state == "DONE"
    h.advance(8.1)
    assert h.state == "IDLE"
    assert h.out.idle[-1] is False                      # 지루함 모션 끔 (예전: 서 있는 손님 앞에서 20초 뒤 Boredom)
    assert h.out.acts[-1].gaze == "user"
    h.human("ABSENT")                                  # 손님이 떠남 → 다시 대기
    assert h.out.idle[-1] is True and h.out.acts[-1].gaze == "wander"


# ---- 5. 21:49 시연 뒤: 긍정 대답, 대답할 때마다 움찔, 힐끗보기 뒤 움찔 ---------------------------
@pytest.mark.parametrize("text", ["그래", "좋아", "해줘", "해 줘", "그래 해줘", "그렇게 해줘", "이걸로 해 주세요", "좋습니다", "좋네요",
                                  "오케이", "콜", "그럼요", "당연하지", "그러자", "그럼 이거 추가해줘.", "응", "네"])
def test_short_yes_answers_are_understood(menu, text: str) -> None:
    from reachy_cafe.dialogue.nlu import NLU

    nlu = NLU(menu)
    for context in ("offer_help", "recommend", "cart"):
        assert nlu.parse(text, context).name == "confirm", (text, context)


@pytest.mark.parametrize("text, want", [("안 좋아요", "deny"), ("좋지 않아요", "deny"), ("별로예요", "reject_feedback"), ("안 해도 돼요", "deny"),
                                        ("추천해줘", "ask_recommend"), ("취소해줘", "cancel"), ("주문해줘", "checkout")])
def test_yes_words_do_not_swallow_other_answers(menu, text: str, want: str) -> None:
    from reachy_cafe.dialogue.nlu import NLU

    assert NLU(menu).parse(text, "offer_help").name == want


def test_short_answers_are_not_dropped_by_the_voice_detector(cfg) -> None:
    pytest.importorskip("reachy_s2s")
    from reachy_cafe.robot.speech import load_hw3_config

    hw3 = load_hw3_config(cfg)
    assert hw3.vad.min_speech_ms <= 150                 # HW3 기본 250 ms: "그래·좋아"(0.15-0.25 s)가 로그도 없이 버려졌다
    assert cfg["speech"]["min_utterance_s"] <= 0.15


def test_face_direction_waits_for_the_late_video_after_the_head_moves(cfg) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("reachy_mini")
    from test_vision import make, rot_y

    _bus, _lm, _rays, perception = make()
    assert perception.ray_window_s >= 1.0               # 영상이 머리 자세보다 약 1 s 늦다 (21:49 기록)
    glance, back = rot_y(0.0), rot_y(25.0)
    assert not perception._head_moving(glance, now=0.0)
    assert perception._head_moving(back, now=0.3)      # 힐끗보기에서 돌아옴
    assert perception._head_moving(back, now=1.0)      # 머리는 멈췄지만 영상은 아직 돌아오는 중의 것
    assert not perception._head_moving(back, now=1.6)


@pytest.mark.parametrize("window, hunts", [(0.35, True), (None, False)])
def test_head_does_not_hunt_while_the_customer_stands_still(window, hunts) -> None:
    """21:49 기록: 손님이 가만히 있어도 고개가 0.3-0.6 s마다 5-15°씩 좌우로 움찔했다. 영상이 약 1 s 늦은데 머리가 멈추고
    0.35 s 뒤부터 옛 프레임으로 방향을 계산해 엉뚱한 곳을 다시 겨누고, 그 움직임이 또 다음 오차를 만들었다 (닫힌 고리)."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("reachy_mini")
    from test_vision import make

    _bus, _lm, _rays, perception = make()
    if window is not None:
        perception.ray_window_s = window
    p = _player()
    p.set_gaze("user")
    t0 = time.perf_counter()
    face, delay, dt = 10.0, 1.0, 0.02                  # 손님은 10°에 가만히, 영상은 1 s 늦게 온다
    head, history, targets = 0.0, [], []
    for k in range(int(20.0 / dt)):
        t = k * dt
        history.append((t, head))
        if k % 3 == 0:                                 # 카메라 약 15 fps
            a = math.radians(head)
            pose = np.array([[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            if not perception._head_moving(pose, now=t):
                old = [h for tt, h in history if tt <= t - delay]
                cam = face - (old[-1] if old else 0.0)  # 1 s 전 머리 방향에서 찍힌 프레임
                p.set_user_ray(_ray(head + cam), cam=(math.radians(cam), 0.0))  # 지금 머리 자세로 계산 (실제 코드와 같음)
                p._user_ray_t = t0 + t
        target = _yaw(p, t0 + t)
        targets.append(target)
        head += (target - head) * min(1.0, dt / 0.2)   # 실제 머리는 약 0.2 s 늦게 따라간다
    steps = [b - a for a, b in zip(targets, targets[1:]) if abs(b - a) > 0.3]
    reversals = sum(1 for a, b in zip(steps, steps[1:]) if a * b < 0)
    p.close()
    if hunts:
        assert reversals >= 3                          # 예전 설정은 이 고리를 재현한다
    else:
        assert reversals == 0 and abs(head - face) < 7.0
