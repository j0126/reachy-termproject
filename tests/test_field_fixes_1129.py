"""11/29 실제 로봇 시연에서 나온 문제들의 회귀 테스트.

1. Whisper가 잘 안 들리는 말을 initial_prompt의 메뉴 나열("카페모카, 아인슈페너")로 채워 두 잔 주문이 됨
2. 여러 메뉴 중 품절 메뉴의 안내가 앞 메뉴 옵션을 다 물은 뒤에 나와 "작은 걸로 줘"의 대답처럼 들림
3. 장바구니에서 "다른 메뉴도 주문하고 싶어요"·"하나 더 주문할게요"를 못 알아듣거나 결제로 받음
4. 옆 사람과의 대화마다 되묻기·카드 안내 반복, 대기 중 잡담 한마디로 새 주문 시작
5. 화면을 힐끗 보는 동안 얼굴을 놓치면 손님 쪽으로 돌아오지 않음
6. 힐끗보기·끄덕임이 너무 잦아 고개가 산만함
"""

from __future__ import annotations

import math
import time

import pytest
from conftest import Harness

from reachy_cafe.dialogue.menu import Menu
from reachy_cafe.robot.speech import menu_prompt, prompt_echo


# ---- 1. 메뉴 힌트 베끼기 -------------------------------------------------------------
def test_prompt_echo_catches_runs_of_menu_names_only(menu: Menu) -> None:
    prompt = menu_prompt(menu, "ko")
    assert prompt_echo("카페모카, 아인슈페너", prompt)        # 실제 로그 (신뢰도 0.47, 두 번)
    assert prompt_echo("카페모카, 아인슈페너.", prompt)
    assert prompt_echo("바닐라 라떼, 캐러멜 마키아토, 카페모카", prompt)
    # 실제 주문은 그대로
    assert not prompt_echo("카페모카", prompt)
    assert not prompt_echo("카페모카 주세요", prompt)
    assert not prompt_echo("카페모카랑 아인슈페너요", prompt)
    assert not prompt_echo("아인슈페너, 카페모카", prompt)     # 프롬프트 순서가 아니면 실제로 말한 것
    assert not prompt_echo("작은걸로 줘", prompt)
    assert not prompt_echo("카페모카, 아인슈페너", "")


# ---- 2. 여러 메뉴 중 품절 ---------------------------------------------------------------
def test_sold_out_item_in_a_multi_order_is_announced_at_once(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("카페모카랑 아인슈페너 주세요")
    assert h.state == "OPTIONS"
    notice, question = [a for a in h.out.acts if a.say][-2:]
    assert notice.say == "sold_out_skip" and notice.slots == {"items": ["einspanner"]}
    assert question.say == "ask_temp_item" and question.interrupt is False  # 안내를 끊지 않고 그 뒤에 묻는다
    h.say("따뜻하게")
    h.say("작은 걸로 줘")
    assert h.state == "CART"                          # 예전: 여기서 SOLD_OUT ("아인슈페너는 품절이에요")
    assert [line.item_id for line in h.fsm.session.cart.lines] == ["cafe_mocha"]


# ---- 3. 더 주문하기 ---------------------------------------------------------------------
@pytest.mark.parametrize("text", ["다른 메뉴도 주문하고 싶어요", "하나 더 주문할게요", "다른 거 시킬래요"])
def test_order_more_from_the_cart_goes_back_to_the_menu(h: Harness, text: str) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 하나 주세요")
    h.touch("set_option", key="size", value="regular")
    assert h.state == "CART"
    h.say(text)
    assert h.state == "MENU" and h.out.last_say().say == "add_more"


def test_checkout_words_still_pay(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 하나 주세요")
    h.touch("set_option", key="size", value="regular")
    h.say("주문할게요")
    assert h.state == "PAY_WAIT_CARD"


# ---- 4. 옆 사람과의 대화 ------------------------------------------------------------------
def test_unclear_chat_while_idle_does_not_start_an_order(h: Harness) -> None:
    h.human("PRESENT")
    h.advance(0.1)
    before = h.fsm.session
    h.say("성공률이 좀 낮을 것 같긴 한데")           # 실제 로그: 대기 중 잡담으로 새 세션이 열렸다
    assert h.fsm.session is before and h.state in ("IDLE", "GREET")
    assert "repair" not in h.out.says()


def test_order_words_while_idle_still_start_an_order(h: Harness) -> None:
    h.say("아이스 아메리카노 주세요")
    assert h.state == "OPTIONS"


def test_unclear_speech_while_looking_away_is_not_answered(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 하나 주세요")
    count = len(h.out.says())
    h.cues(zone="personal", attention="away")
    h.say("야 이거 되게 신기하다")
    assert len(h.out.says()) == count                 # 되묻지 않는다
    h.cues(zone="personal", attention="robot")
    h.say("어 그 저기")
    assert h.out.last_say().say.startswith("repair")  # 로봇을 보며 한 말은 되묻는다


def test_unclear_speech_while_waiting_for_the_card_does_not_repeat_the_prompt(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 하나 주세요")
    h.touch("set_option", key="size", value="regular")
    h.say("네")
    assert h.state == "PAY_WAIT_CARD"
    for text in ("고양이들 안 돼요", "뭔가 되게 짜취인데", "일단 수정할 필요가 없고"):  # 실제 로그: 14초에 5번 반복
        h.advance(1.0)
        h.say(text)
    assert h.out.says().count("pay_repeat") == 0
    h.say("어떻게 해요")                              # 도움 요청은 바로 다시 안내
    assert h.out.last_say().say == "pay_repeat"


# ---- 5. 힐끗보기 뒤 손님 쪽으로 ------------------------------------------------------------
def test_gaze_returns_to_the_last_seen_customer_after_a_glance() -> None:
    from reachy_motion.backends.mock import MockBackend
    from reachy_motion.library.pose import REST

    from reachy_cafe.robot.motion import MotionPlayer

    player = MotionPlayer(MockBackend(structure="robot"), motion_cfg={})
    player.set_gaze("user")
    player.set_user_ray([0.3, -0.15, 0.0])            # 손님: 오른쪽 약 27°
    now = time.perf_counter()
    user_yaw = player._target_state(now, REST).head.yaw
    assert user_yaw < math.radians(-20)
    player.glance("screen", 0.8)                     # 화면: 왼쪽 (손님 쪽에서 60%만)
    assert player._target_state(now + 0.1, REST).head.yaw > user_yaw + math.radians(25)
    # 힐끗보는 동안 얼굴이 카메라 밖으로 나가 손님 방향이 끊김 (1 s 넘게 갱신 없음)
    back = player._target_state(now + 2.5, REST).head.yaw
    assert abs(back - user_yaw) < math.radians(1)    # 예전: 화면 쪽에 그대로 머물렀다
    player.close()


# ---- 6. 고개 움직임 줄이기 ---------------------------------------------------------------
class _Robot:
    def __init__(self) -> None:
        self.glances: list[str] = []
        self.gestures: list[str] = []
        self.postures: list[str] = []

    async def glance(self, target: str, hold_s: float) -> None:
        self.glances.append(target)

    def gesture(self, name: str) -> None:
        self.gestures.append(name)

    def posture(self, name: str) -> None:
        self.postures.append(name)

    def is_speaking(self) -> bool:
        return False


def _manager(cfg):
    from reachy_cafe.behavior.manager import BehaviorManager

    class _Log:
        def log(self, *a, **k) -> None:
            pass

    class _Hub:
        def set_status(self, *a, **k) -> None:
            pass

        def set_view(self, *a, **k) -> None:
            pass

    m = BehaviorManager.__new__(BehaviorManager)  # 채널 없이 힐끗보기·끄덕임 규칙만 확인
    m.robot, m.log, m.hub = _Robot(), _Log(), _Hub()
    m.features = {k: bool(v) for k, v in cfg["features"].items()}
    m.status_fields = {}
    m.follow_cooldown = 0.0
    m._last_follow = -1e9
    m.glance_cooldown = float(cfg["timing"]["glance_cooldown_s"])
    m._last_glance = -1e9
    m._attention = "none"
    m._gaze_off_until = 0.0
    m._side = set()
    m._thinking, m._thinking_token, m.thinking_max_s = False, None, 4.0
    m._posture_target = "neutral"
    m.thinking_min_s, m._thinking_shown_t = 0.8, -1e9
    m._gesture_until = m._motion_until = m._glance_until = 0.0
    m.spoken_acts = 0
    # 11/30 19:19 뒤 기본은 끔: 이 파일은 간격 규칙을 보므로 켜고 본다
    m.touch_glance = m.follow_glance = True
    m.screen_glance_hold, m._cue_n, m.view = 1.5, 0, {}
    return m


def test_screen_glances_are_spaced_but_slot_glances_are_not(cfg) -> None:
    import asyncio

    async def run() -> list[str]:
        m = _manager(cfg)
        for _ in range(4):
            m.on_touch()                              # 터치할 때마다 힐끗 보던 것
        m._spawn_glance("slot", 1.0)                   # 결제 안내는 항상
        await asyncio.sleep(0)
        return m.robot.glances

    assert asyncio.run(run()) == ["screen", "slot"]


def test_speech_onset_gets_a_listening_posture_not_a_nod(cfg) -> None:
    m = _manager(cfg)
    m.on_cues({"zone": "personal", "attention": "away"})
    m.on_user_speech_start()
    assert m.robot.gestures == [] and m.robot.postures == []   # 옆 사람에게 하는 말: 반응 없음
    m.on_cues({"zone": "personal", "attention": "robot"})
    m._gaze_off_until = 0.0
    m.on_user_speech_start()
    assert m.robot.gestures == [] and m.robot.postures == ["listening"]  # 끄덕임은 알아들은 뒤에 (FSM)


# ---- 7. 사이즈 대답이 "라떼"로 들림 (11/29 두 번째 시연) --------------------------------------
def test_low_confidence_menu_lists_in_any_order_are_detected(menu: Menu) -> None:
    from reachy_cafe.robot.speech import menu_names_only

    prompt = menu_prompt(menu, "ko")
    assert menu_names_only("카페모카, 아메리카노", prompt) == 2     # 실제 로그 (신뢰도 0.43): 프롬프트 순서가 아님
    assert menu_names_only("카페모카", prompt) == 1
    assert menu_names_only("아메리카노 주세요", prompt) == 0
    assert menu_names_only("레귤러", prompt) == 0


def test_option_questions_switch_the_asr_prompt_to_option_words(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아메리카노 주세요")
    assert h.state == "OPTIONS" and h.out.last_say().listen == "options"
    h.say("아이스")
    assert h.out.last_say().say == "ask_size" and h.out.last_say().listen == "options"


def test_speech_uses_the_option_prompt_while_asking_options() -> None:
    from dataclasses import dataclass

    from reachy_cafe.robot.speech import OPTION_PROMPTS, KioskSpeech

    @dataclass
    class Cfg:
        language: str = "ko"
        initial_prompt: str = ""

    class Seg:
        _silence_timeout = 0.0

    class Vad:
        segmenter = Seg()

    s = KioskSpeech.__new__(KioskSpeech)  # 모델 없이 프롬프트 전환만 확인
    s.asr = type("A", (), {"cfg": Cfg()})()
    s.prompts = {"ko": "카페 주문: 아메리카노, 카페라떼."}
    s.silence_ms = {"open": 800.0, "options": 800.0, "yesno": 500.0}
    s.vad = Vad()
    s.listen_context("options")
    s._configure_asr("ko")
    assert s.asr.cfg.initial_prompt == OPTION_PROMPTS["ko"] and "라떼" not in OPTION_PROMPTS["ko"]
    s.listen_context("open")
    s._configure_asr("ko")
    assert s.asr.cfg.initial_prompt == "카페 주문: 아메리카노, 카페라떼."


@pytest.mark.parametrize("text, size", [("레귤러", "regular"), ("레귤라요", "regular"), ("레굴러", "regular"),
                                        ("스몰", "regular"), ("라지로 주세요", "large"), ("큰 거", "large")])
def test_size_words_and_common_asr_variants(nlu, text: str, size: str) -> None:
    it = nlu.parse(text, "options")
    assert it.name == "set_option" and it.size == size


def test_bare_drink_name_while_asking_size_does_not_change_the_drink(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    assert h.out.last_say().say == "ask_size"
    h.say("라떼.")                                   # 실제 로그: "레귤러"가 "라떼."로 들림 → 카페라떼로 바뀌었다
    assert h.state == "OPTIONS" and h.fsm.session.pending.item_id == "americano"
    assert h.out.last_say().say == "ask_size"
    h.say("레귤러")
    assert h.state == "CART" and [l.item_id for l in h.fsm.session.cart.lines] == ["americano"]


def test_explicit_change_while_asking_size_still_changes_the_drink(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 주세요")
    h.say("라떼로 바꿔 주세요")
    assert h.fsm.session.pending.item_id == "latte"


def test_order_with_size_in_one_sentence(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 라지로 주세요")
    assert h.state == "CART"
    line = h.fsm.session.cart.lines[-1]
    assert (line.item_id, line.temp, line.size) == ("americano", "ice", "large")


# ---- 8. FSM 사이사이 어색한 부분 (11/29 로그·시나리오 점검) -----------------------------------
def test_no_greeting_right_after_cancelling_to_the_same_person(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("라떼 주세요")
    h.say("주문 취소할게요")
    assert h.state == "IDLE" and h.out.last_say().say == "cancelled"
    h.advance(15.0)
    h.human("ENGAGED")                                # 같은 사람이 계속 서 있음 (얼굴 판정만 바뀜)
    assert h.state == "IDLE" and h.out.last_say().say == "cancelled"  # 예전: 0.4초 만에 "안녕하세요!"
    h.human("ABSENT")
    h.advance(1.0)
    h.human("ENGAGED")                                # 떠났다가 온 사람 = 새 손님
    assert h.state == "GREET"


def test_quick_return_after_pause_continues_without_asking(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    h.human("ABSENT")
    h.advance(2.5)
    assert h.overlay == "PAUSED" and h.out.last_say().say == "pause"
    h.human("ENGAGED")                                # 1초 뒤 다시 보임
    assert h.overlay == "NONE" and h.out.last_say().say == "ask_size"   # 예전: "주문을 이어서 하시겠어요?"


def test_long_absence_still_asks_to_resume(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    h.human("ABSENT")
    h.advance(30.0)
    h.human("ENGAGED")
    assert h.overlay == "PAUSED" and h.out.last_say().say == "resume_prompt"


def test_yes_after_the_menu_prompt_does_not_repeat_it(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("메뉴 보여 주세요")
    assert h.out.last_say().say == "menu_prompt"
    count = len(h.out.says())
    h.say("네")
    assert len(h.out.says()) == count and h.out.acts[-1].gesture == "nod"


def test_restating_the_same_option_in_the_cart_gets_a_short_answer(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("작은 걸로요")
    assert h.state == "CART" and h.out.last_say().say == "cart_unchanged"
    h.say("큰 걸로요")                                 # 바뀌면 바뀐 장바구니를 다시 읽는다
    assert h.out.last_say().say == "confirm_cart" and h.fsm.session.cart.lines[-1].size == "large"


def test_second_person_notice_once_and_the_question_comes_back(h: Harness) -> None:
    h.fsm.features["multi_person_prompt"] = True        # 11/30 19:19 뒤 기본은 끔 (켰을 때의 동작)
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    h.human("AMBIGUOUS")
    busy, again = [a for a in h.out.acts if a.say][-2:]
    assert busy.say == "busy_with_other" and again.say == "ask_size" and again.interrupt is False
    h.human("ENGAGED")
    h.advance(40.0)
    h.human("AMBIGUOUS")                              # 예전: 30초 뒤 또 안내
    assert h.out.says().count("busy_with_other") == 1


# ---- 9. 대기 중 시선·안테나, 힐끗보기, 수량 고치기 (11/29 19:20 모션 기록) ---------------------
def test_gaze_returns_to_the_customer_after_a_pause(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    h.human("ABSENT")
    h.advance(2.5)
    assert h.out.acts[-1].gaze == "wander"            # 일시정지: 둘러보기
    h.human("ENGAGED")                                # 곧 돌아옴 → 하던 질문으로
    gazes = [a.gaze for a in h.out.acts if a.gaze]
    assert gazes[-1] == "user"                        # 예전: 세션 끝까지 둘러보기(좌우 ±18°)로 남았다


def _player(**cfg):
    from reachy_motion.backends.mock import MockBackend

    from reachy_cafe.robot.motion import MotionPlayer

    return MotionPlayer(MockBackend(structure="robot"), motion_cfg=cfg)


def test_small_face_jitter_does_not_move_the_head() -> None:
    from reachy_motion.library.pose import REST

    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray([1.0, 0.0, 0.0])
    first = p._target_state(now, REST).head.yaw
    p.set_user_ray([1.0, math.tan(math.radians(1.5)), 0.0])   # 1.5° 흔들림
    assert p._target_state(now + 0.05, REST).head.yaw == pytest.approx(first)
    p.set_user_ray([1.0, math.tan(math.radians(6.0)), 0.0])   # 6° 이동은 따라간다
    assert math.degrees(p._target_state(now + 0.1, REST).head.yaw) == pytest.approx(6.0, abs=0.2)
    p.close()


def test_screen_glance_turns_only_part_way_and_lasts_long_enough() -> None:
    from reachy_motion.library.pose import REST

    p = _player()
    p.set_gaze("user")
    now = time.perf_counter()
    p.set_user_ray([1.0, 0.0, 0.0])                    # 손님: 정면
    p._target_state(now, REST)
    p.glance("screen", 0.6)
    yaw = math.degrees(p._target_state(now + 0.1, REST).head.yaw)
    full = math.degrees(p._points["screen"].yaw)
    # 11/30 19:19: 60%만 돌면 눈높이에서 멈춰 화면이 아니라 옆 허공을 보는 것 같았다 → 화면 끝까지 (각도 상한 45°)
    assert yaw == pytest.approx(min(full, 45.0), abs=0.5)
    assert p._glance[1] - time.perf_counter() > 0.8   # 0.6 s를 요청해도 최소 1 s
    p.glance("slot", 1.5)                              # 카드 슬롯 안내도 70%만 (11/29 21:11: 끝까지 휙 돌면 어색)
    slot = p._target_state(time.perf_counter(), REST).head
    assert math.degrees(slot.yaw) == pytest.approx(0.7 * math.degrees(p._points["slot"].yaw), abs=0.5)
    p.close()


@pytest.mark.parametrize("text, qty", [("같은 거 세 잔 줘", 3), ("그냥 두 개만 주문할게", 2), ("두 잔 빼 줘", 2),
                                       ("하나 더요", 5), ("두 잔이요", 2)])
def test_quantity_edits_in_the_cart_keep_the_options(h: Harness, text: str, qty: int) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러 네 잔")
    assert h.state == "CART" and h.fsm.session.cart.lines[0].qty == 4
    h.say(text)
    line = h.fsm.session.cart.lines[0]
    assert h.state == "CART" and (line.qty, line.temp, line.size) == (qty, "ice", "regular")
    assert h.out.last_say().say == "confirm_cart"     # 옵션을 다시 묻지 않고 바뀐 장바구니를 읽는다


def test_removing_everything_by_quantity_empties_the_cart(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("한 잔 빼 주세요")
    assert h.state == "MENU" and h.out.last_say().say == "cart_empty"


def test_quantity_with_a_name_changes_only_that_line(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러랑 따뜻한 라떼 레귤러")
    h.say("라떼는 세 잔으로 해 주세요")
    qty = {line.item_id: line.qty for line in h.fsm.session.cart.lines}
    assert qty == {"americano": 1, "latte": 3}


def test_checkout_while_asked_an_option_goes_straight_to_payment(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("라떼도 하나요")                             # 라떼 온도를 묻는 중
    assert h.state == "OPTIONS"
    h.say("계산해 줘")                                 # 19:20: 같은 질문 반복, 20:26: 장바구니 확인을 한 번 더 거침
    assert h.state == "PAY_WAIT_CARD" and [l.item_id for l in h.fsm.session.cart.lines] == ["americano"]


def test_llm_change_qty_is_validated(menu: Menu) -> None:
    from reachy_cafe.dialogue.llm_nlu import LLMInterpreter

    llm = LLMInterpreter({}, menu)
    it = llm.to_intent({"intent": "change_qty", "items": [], "temp": None, "size": None, "qty": 2, "qty_mode": "remove"},
                       "음 둘은 빼 주실래요")
    assert it is not None and (it.name, it.item, it.qty, it.qty_mode) == ("change_qty", None, 2, "remove")
    bad = llm.to_intent({"intent": "change_qty", "items": [], "temp": None, "size": None, "qty": None, "qty_mode": "set"}, "?")
    assert bad is not None and bad.name == "unknown"


# ---- 10. 19:34 시연: 힐끗보기 뒤 머리 튐, 옵션별로 나누기 ---------------------------------------
def _vision_stub():
    from reachy_cafe.robot.vision import FacePerception

    v = FacePerception.__new__(FacePerception)  # 카메라·MediaPipe 없이 방향 갱신 규칙만
    v.ray_window_s, v.ray_max_motion = 0.35, math.radians(6.0)
    v._pose_hist, v.rays_skipped = [], 0
    return v


def _yaw_pose(deg: float):
    import numpy as np

    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def test_no_customer_direction_from_frames_while_the_head_turns_fast() -> None:
    v = _vision_stub()
    assert not v._head_moving(_yaw_pose(0.0), now=10.0)
    assert not v._head_moving(_yaw_pose(2.0), now=10.1)       # 천천히 따라감 (20°/s 미만)은 갱신
    assert v._head_moving(_yaw_pose(25.0), now=10.2)          # 힐끗보기로 빠르게 돌아감 → 갱신 안 함
    assert v._head_moving(_yaw_pose(10.0), now=10.4)          # 돌아오는 중
    assert not v._head_moving(_yaw_pose(10.5), now=10.9)      # 멈춘 뒤 다시 갱신


@pytest.mark.parametrize("text, want", [
    ("라지 사이즈 2개 추가해줘", {("ice", "regular"): 3, ("ice", "large"): 2}),       # 실제 로그: 라지 2잔으로 바뀌었다
    ("레귤러 3잔은 라지 2잔 이렇게죠", {("ice", "regular"): 3, ("ice", "large"): 2}),  # 실제 로그: 라지 3잔이 됐다
    ("아이스 두 잔 따뜻한 거 한 잔", {("ice", "regular"): 2, ("hot", "regular"): 1}),
])
def test_split_one_drink_into_option_lines_in_the_cart(h: Harness, text: str, want: dict) -> None:
    h.human("ENGAGED")
    h.say("아이스 카페라떼 레귤러 세 잔")
    assert [(l.qty, l.temp, l.size) for l in h.fsm.session.cart.lines] == [(3, "ice", "regular")]
    h.say(text)
    got = {(l.temp, l.size): l.qty for l in h.fsm.session.cart.lines}
    assert h.state == "CART" and got == want and h.out.last_say().say == "confirm_cart"


def test_split_while_asked_the_size(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 라떼 세 잔")
    assert h.out.last_say().say == "ask_size"
    h.say("레귤러 두 잔 라지 한 잔")
    got = {(l.temp, l.size): l.qty for l in h.fsm.session.cart.lines}
    assert h.state == "CART" and got == {("ice", "regular"): 2, ("ice", "large"): 1}
