"""11/30 21:46 사용자 설문 시험(logs/20261130_214617)과 21:49 재시작(…_214946)에서 나온 문제의 회귀 테스트.

1. Whisper가 같은 낱말을 되풀이한 결과("카페모카, 카페모카, 카페모카, 카페모카" 0.61, "카페모카, 아인슈페모카 ×3" 0.63)와
   "한글자막 by 한효정"을 손님 말로 받음 → 인사 중에 주문이 시작되고, 되묻기가 나옴
2. 손님이 떠난 뒤(아무도 안 보임) 주변 대화로 새 주문이 시작되고("카페모카, 아인슈페모카…", "작은 거."),
   일시정지 중 8.6 s짜리 잡담 속 "아니"로 주문이 취소됨
3. "커피이고 그다음에 달아야 되고 위에 휘핑크림 올라가는 걸로" → 취향 없이 인기 메뉴 아메리카노를 추천.
   옵션 질문 중 "커피인데 달달한 거 또 다른 거" → '너무 달다'로 받고 메뉴 화면으로 돌아감

21:57 다음 시험(…_215719):
4. LLM을 기다리는 2 s 사이 손님의 다음 말("아이스 아메리카노.")을 먼저 처리했는데, 지난 말("내가 눌러야 돼?", LLM: 잡담)을
   규칙으로 다시 해석해 사이즈 질문 직후에 "죄송해요, 다시 한 번…"
5. 0.19 s 소리가 그리스·키릴 문자와 "떄.떄.떄…"가 섞인 약 120자로 받아 적혀 장바구니 확인 중에 되묻기
6. 카드 슬롯 에이전트가 키오스크를 켜고 78 s 뒤에야 붙음 (test_card_agent.py)
"""

from __future__ import annotations

import pytest
from conftest import Harness

from reachy_cafe.bus import Event
from reachy_cafe.dialogue.nlu import NLU, Intent
from reachy_cafe.robot.speech import garbled, is_hallucination, repeat_loop


# ---- 1. 되풀이 고리·자막 환각 ----------------------------------------------------------------------
@pytest.mark.parametrize("text", ["카페모카, 카페모카, 카페모카, 카페모카", "카페모카, 아인슈페모카, 아인슈페모카, 아인슈페모카",
                                  "아메리카노, 아메리카노, 아메리카노,"])
def test_repeated_word_loops_are_dropped(text: str) -> None:
    assert repeat_loop(text)


@pytest.mark.parametrize("text", ["네, 네, 네", "Latte, latte.", "아이스 아메리카노 라지 두 잔 그리고 아이스 아메리카노 레귤러",
                                  "카페라떼 2잔이랑 바닐라 라떼 1잔", "Einspänner, Einspänner."])
def test_real_orders_are_not_loops(text: str) -> None:
    assert not repeat_loop(text)


def test_subtitle_credit_variants_are_hallucinations() -> None:
    assert is_hallucination("한글자막 by 한효정")
    assert is_hallucination("시청해 주셔서 감사합니다!")
    assert not is_hallucination("한 잔 주세요")


# ---- 2. 아무도 안 보일 때 ------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["카페모카, 아인슈페모카", "작은 거.", "네", "추천해 줘"])
def test_nothing_starts_an_order_from_background_talk(h: Harness, text: str) -> None:
    h.say(text)                                           # 아무도 안 보임
    assert h.state == "IDLE" and h.fsm.session is None


def test_a_clear_order_or_hello_still_starts_without_a_face(h: Harness) -> None:
    h.say("따뜻한 라떼 하나 주세요")                        # 카메라가 놓친 손님의 분명한 주문은 받는다
    assert h.state == "OPTIONS"


def test_long_chatter_with_no_in_it_does_not_cancel_a_paused_order(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 하나 주세요")
    h.human("ABSENT")
    h.advance(4.0)
    assert h.overlay == "PAUSED"
    h.say("편집을 하고 있을게요. 아, 예. 여기서 12시까지 안 된다는 거 같지? 오늘, 이건 바로 안 된다. 아니, 빨리 빨리 "
          "하게 되니까. 그러시죠. 저는 학원을 바로 보내드릴게요. 아, 네. 알겠습니다.")   # 실제 로그 그대로
    assert h.overlay == "PAUSED" and h.fsm.session is not None and "cancelled" not in h.out.says()


# ---- 3. 취향 ----------------------------------------------------------------------------------
def test_sweet_coffee_with_cream_is_understood(nlu: NLU) -> None:
    intent = nlu.parse("커피이고 그다음에 달아야 되고 위에 휘핑크림 올라가는 걸로.", "recommend")
    assert intent.name == "preference"
    assert {"coffee", "sweet", "creamy"} <= set(intent.prefs["tags"])
    assert nlu.parse("커피 말고 상큼한 거", "menu").prefs == {"caffeine": False, "tags": ["refreshing"]}
    assert nlu.parse("너무 달아요", "recommend").reason == "sweet"


def _sweet_coffee(h: Harness, item_id: str | None) -> bool:
    item = h.fsm.menu.get(item_id) if item_id else None
    return item is not None and "coffee" in item.tags and "sweet" in item.tags


def test_preference_picks_a_sweet_coffee_not_the_popular_americano(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("뭐가 맛있어요")
    assert h.state == "RECOMMEND"
    h.say("커피이고 그다음에 달아야 되고 위에 휘핑크림 올라가는 걸로.")
    assert _sweet_coffee(h, h.fsm.session.rec_item), h.fsm.session.rec_item   # 예전: 아메리카노 (인기)


def test_llm_recommend_request_keeps_the_preferences_in_the_words(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("뭐가 맛있어요")
    text = "음 그 뭐냐 달달한 커피 쪽으로"
    h.fsm.handle(Event("speech.utterance", {"text": text, "intent": Intent("ask_recommend", text=text)}), h.now)
    assert _sweet_coffee(h, h.fsm.session.rec_item), h.fsm.session.rec_item


def test_asking_for_something_else_sweet_while_choosing_options_recommends_again(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아메리카노요")
    assert h.state == "OPTIONS"
    h.say("커피인데 달달한 거 또 다른 거.")                  # 실제 로그 그대로
    assert h.state == "RECOMMEND"                          # 예전: 메뉴 화면 "다른 메뉴를 말씀하시거나…"
    assert "americano" in h.fsm.session.rejected
    assert _sweet_coffee(h, h.fsm.session.rec_item), h.fsm.session.rec_item


# ---- 4. 늦게 온 LLM 결과 ---------------------------------------------------------------------------
def test_a_superseded_unknown_utterance_is_not_asked_again(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노.")
    assert h.out.last_say().say == "ask_size"
    # LLM을 기다리는 사이 위 말을 먼저 처리했다 (app._interpret이 superseded로 표시해 넘김)
    h.fsm.handle(Event("speech.utterance", {"text": "내가 눌러야 돼? 말로 해놓고 말로.", "superseded": True}), h.now)
    assert h.out.last_say().say == "ask_size" and "repair" not in h.out.says()


def test_a_superseded_answer_that_fits_the_new_question_is_still_used(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노.")
    h.fsm.handle(Event("speech.utterance", {"text": "라지요", "superseded": True}), h.now)
    assert h.state == "CART"


# ---- 5. 깨진 받아쓰기 -----------------------------------------------------------------------------
def test_garbled_transcripts_are_dropped() -> None:
    garbage = ("ρεί트.떴 뎔 비트.떄ел의 라이브 캐릭터에.떄을 다 그려줄 수 있는 � mommy 네 맨.떄에." + ".떄" * 30)
    assert garbled(garbage, 0.19)
    assert garbled("떄" * 40, 0.3)                       # 문자는 멀쩡해도 소리 길이에 비해 너무 김


@pytest.mark.parametrize("text, speech_s", [("레귤러, 사이즈.", 0.7), ("아이스.", 0.26), ("Can I get an iced latte, please?", 1.4),
                                            ("I'd like a large iced americano", 1.0),
                                            ("편집을 하고 있을게요. 아, 예. 여기서 12시까지 안 된다는 거 같지? 오늘, 이건 바로 안 된다. "
                                             "아니, 빨리 빨리 하게 되니까. 그러시죠. 저는 학원을 바로 보내드릴게요. 아, 네. 알겠습니다.", 8.64)])
def test_normal_transcripts_are_kept(text: str, speech_s: float) -> None:
    assert not garbled(text, speech_s)


# ---- 7. 감정 모션 뒤 시선이 돌아가는 중의 좋아요 (21:46) ----------------------------------------------------
def test_gesture_after_an_emotion_motion_waits_for_the_gaze_to_settle(cfg, menu) -> None:
    """Success 모션이 끝나자마자 '좋아요'를 하면 고개가 손님 쪽(위 20°)으로 돌아가는 움직임에 묻혀 명령에서도 0°였다."""
    import asyncio
    import time

    from test_behavior import make

    from reachy_cafe.behavior.acts import Act
    from reachy_cafe.behavior.motion_catalog import timeline

    async def run() -> float:
        behavior, _robot, _hub, _records = make(cfg, menu)
        t0 = time.monotonic()
        behavior.perform(Act("paid", motion="success"))
        await asyncio.sleep(0.05)
        return behavior._motion_until - t0

    duration, _labels = timeline("success", "expressive")
    assert asyncio.run(run()) >= duration + 0.4 + 0.9


# =====================================================================================================
# 남은 실행 분석 뒤 (19:58·20:51·20:53·20:55·21:00·21:49·22:01·22:03) — 차례 주고받기·결제·대화
# =====================================================================================================
def _app(cfg):
    from reachy_cafe.app import App

    return App(cfg, log_to_file=False)


def test_no_nudging_while_the_customer_is_talking_or_being_understood(cfg) -> None:
    """21:46: 3 s 동안 취향을 말하는 손님에게 "어떤 음료가 좋으세요?"를 다시 물음. 21:00·21:49: LLM을 기다리는 사이 같은 질문."""
    from unittest.mock import patch

    with patch("reachy_cafe.app.EventLog.log"):
        app = _app(cfg)
        seen: list[float | None] = []
        app.estimator.step = lambda now, awaiting, use_attention=True: (seen.append(awaiting), app.estimator.state)[1]
        app.fsm.awaiting_since = 0.0
        app.route(Event("speech.start", {}), 10.0)
        app.step(12.0)
        assert app.customer_turn(12.0) and seen[-1] == 12.0          # 말하는 중: 무반응 시계가 멈춘다
        app.route(Event("speech.end", {}), 13.0)
        app.step(14.0)
        assert seen[-1] == 14.0                                         # 인식 결과를 기다리는 중
        app.route(Event("speech.ignored", {"reason": "prompt_echo"}), 14.2)
        app.step(15.0)
        assert not app.customer_turn(15.0) and seen[-1] != 15.0         # 손님 차례가 끝나면 다시 센다


def test_customer_starting_to_talk_ends_a_glance_and_blocks_new_ones(cfg, menu) -> None:
    import asyncio
    import time

    from test_behavior import make

    async def run():
        behavior, _robot, _hub, records = make(cfg, menu)
        behavior._glance_until = time.monotonic() + 2.0                # 화면을 보는 중
        behavior.on_user_speech_start()
        behavior.user_speaking = True
        allowed = behavior._glance_allowed("screen")
        return [r["kind"] for r in records], allowed

    kinds, allowed = asyncio.run(run())
    assert "robot.glance_end" in kinds and not allowed


def test_touching_start_does_not_pause_right_away(h: Harness) -> None:
    """22:01: 얼굴이 안 보이는 채로 '주문 시작'을 누르자 0.1 s 뒤 "잠시 기다릴게요"."""
    h.human("ABSENT")
    h.advance(30.0)
    h.touch("start")
    h.advance(1.0)
    assert h.overlay != "PAUSED"


def test_card_wiggle_during_payment_is_not_a_failure(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("네")
    h.card("in")
    h.advance(1.0)
    h.card("out")                                                       # 21:00: 0.09 s 뒤 다시 들어옴
    h.advance(0.1)
    h.card("in")
    h.advance(1.5)
    assert h.state == "PAY_REMOVE_CARD" and "card_reinsert" not in h.out.says()


def test_card_instruction_is_not_repeated_for_chatter_right_after_it(h: Harness) -> None:
    """21:00: 옆 사람과의 잡담이 "결제"·"좋아"로 잡혀 15 s에 카드 안내 4번."""
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("네")
    assert h.state == "PAY_WAIT_CARD"
    before = h.out.says().count("pay_repeat") + h.out.says().count("pay_request")
    h.advance(1.0)
    h.say("원래 룰베이스드가 깔려있다 보니까 약간 결제로 궁금해서.")
    h.say("좋아 그래.")
    assert h.out.says().count("pay_repeat") + h.out.says().count("pay_request") == before


def test_menu_names_heard_in_front_of_a_served_customer_do_not_start_an_order(h: Harness) -> None:
    h.human("ENGAGED")
    h.fsm.force("DONE", h.now)
    h.say("카페모카, 아인슈페모카")                                     # 21:00: 주문을 마친 뒤 새 주문이 시작됨
    assert h.state == "DONE"
    h.say("카페라떼 하나 더 주세요")                                    # 주문 단서가 있으면 받는다
    assert h.state != "DONE"


def test_asking_for_another_sweeter_one_gets_a_different_drink(h: Harness) -> None:
    """22:03: "조금 더 단 거 없어?" → "그래도 자몽 허니 티가 제일 잘 맞아요"."""
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는 것")
    first = h.fsm.session.rec_item
    h.say("조금 더 단 거 없어?")
    assert h.fsm.session.rec_item not in (None, first) and "recommend_same" not in h.out.says()


def test_this_one_times_two_orders_the_recommended_drink(h: Harness) -> None:
    """22:03: "이거 두 개 주세요"를 규칙이 못 알아들어 LLM으로 2 s."""
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는 것")
    item = h.fsm.session.rec_item
    h.say("이거 두 개 주세요")
    assert h.state == "OPTIONS" and h.fsm.session.pending.item_id == item and h.fsm.session.pending.qty == 2


def test_long_chatter_with_a_keyword_is_checked_by_the_llm(h: Harness) -> None:
    """19:58·20:51·21:00·21:46: 긴 대화 속 "모르겠"·"아니"·"결제"·메뉴 이름이 추천·취소·결제·주문이 됐다."""
    h.human("ENGAGED")
    h.touch("start")
    long = "휴리스틱 같아요. 너무 휴리스틱해서 자기가 어느 기준에 맞춰야 될지 모르겠어요."
    assert h.fsm.llm_request(long) is not None                          # 규칙은 추천 요청으로 봄 → LLM이 다시 봄
    assert h.fsm.llm_request("추천해 줘") is None                         # 짧은 말은 규칙 그대로
    assert h.fsm.llm_request("아이스 아메리카노 라지 한 잔이랑 따뜻한 카페라떼 두 잔 주세요") is None   # 주문 단서 있는 주문


def test_preference_question_uses_the_preference_hint() -> None:
    from dataclasses import dataclass
    from types import SimpleNamespace

    from reachy_cafe.robot.speech import PREF_PROMPTS, KioskSpeech

    @dataclass
    class Cfg:
        language: str = "ko"
        initial_prompt: str = ""

    s = KioskSpeech.__new__(KioskSpeech)
    s.asr, s.prompts, s.prompt_mode = SimpleNamespace(cfg=Cfg()), {"ko": "카페 주문: 아메리카노"}, "prefs"
    s._configure_asr("ko")
    assert s.asr.cfg.initial_prompt == PREF_PROMPTS["ko"] and "카페인 없는 거" in PREF_PROMPTS["ko"]


def test_utterance_audio_can_be_saved_for_offline_comparison(tmp_path) -> None:
    import json
    import wave
    from types import SimpleNamespace

    import numpy as np

    from reachy_cafe.robot.speech import KioskSpeech

    s = KioskSpeech.__new__(KioskSpeech)
    s.save_dir, s._saved, s.context, s.asr = tmp_path / "audio", 0, "open", None
    utt = SimpleNamespace(audio=np.zeros(8000, dtype=np.float32), sample_rate=16000)
    s._save_audio(utt, "라떼요", None, SimpleNamespace(avg_logprob=-0.3), {"speech_s": 0.5})
    with wave.open(str(tmp_path / "audio" / "0001.wav")) as w:
        assert w.getframerate() == 16000 and w.getnframes() == 8000
    row = json.loads((tmp_path / "audio" / "index.jsonl").read_text(encoding="utf-8"))
    assert row["text"] == "라떼요" and row["file"] == "0001.wav"


# ---- 11/30 23:10: Wi-Fi가 나빠 카메라가 초당 1–2장 -------------------------------------------------------
def _est(cfg):
    from reachy_cafe.perception.human_state import HumanStateEstimator

    return HumanStateEstimator(cfg["timing"], cfg["vision"])


def test_sparse_camera_frames_do_not_make_an_empty_room_look_occupied(cfg) -> None:
    """초당 1–2장만 오자 '불확실 ↔ 있음(얼굴 0개)'을 오가며 아무도 없는데 12초마다 안테나를 흔들어 불렀다."""
    from reachy_cafe.perception.human_state import ABSENT, PRESENT, UNCERTAIN

    est = _est(cfg)
    now, states = 0.0, []
    for _ in range(30):                                   # 처음 3 s: 평소처럼 초당 10장, 아무도 없음
        now = round(now + 0.1, 3)
        est.update_faces([], now)
        est.step(now)
    assert est.state == ABSENT
    for i in range(300):                                  # 30 s: 초당 1.5장쯤 띄엄띄엄, 아무도 없음
        now = round(now + 0.1, 3)
        if i % 7 == 0:
            est.update_faces([], now)
        new = est.step(now)
        if new:
            states.append(new)
    assert PRESENT not in states and est.state == UNCERTAIN
    for _ in range(50):                                   # 다시 초당 10장: 아무도 없음
        now = round(now + 0.1, 3)
        est.update_faces([], now)
        est.step(now)
    assert est.state == ABSENT


def test_a_customer_is_kept_through_a_camera_hiccup(cfg) -> None:
    from reachy_cafe.perception.human_state import ENGAGED, UNCERTAIN, Face

    est = _est(cfg)
    now = 0.0
    for _ in range(30):
        now = round(now + 0.1, 3)
        est.update_faces([Face(1, 0.3)], now)
        est.step(now)
    assert est.state == ENGAGED
    for _ in range(20):                                   # 2 s 동안 프레임 없음
        now = round(now + 0.1, 3)
        est.step(now)
    assert est.state == UNCERTAIN
    for _ in range(5):                                    # 프레임이 돌아왔는데 얼굴이 잠깐 안 잡힘: 바로 이탈 아님
        now = round(now + 0.1, 3)
        est.update_faces([], now)
        est.step(now)
    assert est.state != "ABSENT"


# ---- 11/30 23:25: 고르다가 다른 메뉴·이미 담긴 메뉴 때문에 주문이 섞임 --------------------------------------
def _recommended(h: Harness) -> str | None:
    return h.fsm.session.rec_item


def test_another_one_after_a_recommendation_is_a_different_drink(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는.")
    first = _recommended(h)
    h.say("또 단거.")                                         # 예전: "그래도 자몽 허니 티가 제일 잘 맞아요"
    assert _recommended(h) not in (None, first) and "recommend_same" not in h.out.says()


def test_naming_a_drink_already_in_the_cart_does_not_add_another(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는.")
    h.say("부드러운 거는.")                                   # 실제 기록처럼 카페인 없음 + 부드러움
    assert _recommended(h) == "strawberry_latte"
    h.say("이거 시원하고 큰 거 한잔 줘.")
    assert h.state == "CART"
    h.say("이렇게 딸기 라떼.")                                 # 예전: 새 주문 → 사이즈 질문 → 두 잔
    assert h.state == "CART" and h.out.last_say().say == "cart_unchanged"
    assert [(ln.item_id, ln.qty) for ln in h.fsm.session.cart.lines] == [("strawberry_latte", 1)]
    h.say("따뜻한 딸기 라떼는 변조.")                          # 아이스만 있음: 안내만, 한 줄 더 만들지 않음
    assert h.state == "CART" and "temp_only" in h.out.says()
    assert [(ln.item_id, ln.qty, ln.temp) for ln in h.fsm.session.cart.lines] == [("strawberry_latte", 1, "ice")]
    h.say("딸기 라떼 하나 더요")                               # 더 담는 말은 그대로
    assert h.fsm.session.cart.lines[0].qty == 2


def test_restating_a_cart_drink_with_another_option_changes_that_line(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 카페라떼 레귤러")
    assert h.state == "CART"
    h.say("따뜻한 카페라떼로 할게요")
    assert [(ln.item_id, ln.qty, ln.temp) for ln in h.fsm.session.cart.lines] == [("latte", 1, "hot")]


def test_asking_for_a_recommendation_while_choosing_options_moves_on(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("딸기 라떼")
    assert h.state == "OPTIONS"
    h.say("그럼 다른 따뜻한 음료를 추천해줘.")                 # 예전: 사이즈 질문만 두 번 되풀이
    assert h.state == "RECOMMEND" and h.fsm.session.pending is None
    item = h.fsm.menu.get(_recommended(h))
    assert item is not None and item.id != "strawberry_latte" and "hot" in item.temps


def test_another_drink_after_stating_preferences_recommends_again(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는 거")
    first = _recommended(h)
    h.say("네")                                               # 추천 메뉴로 → 옵션 질문
    assert h.state == "OPTIONS"
    h.say("이 음료 말고 다른 음료.")                           # 예전: 메뉴 화면 "다른 메뉴를 말씀하시거나…"
    assert h.state == "RECOMMEND" and _recommended(h) not in (None, first)


def test_food_question_gets_an_honest_answer(h: Harness, nlu: NLU) -> None:
    assert nlu.parse("혹시 음료 말고 먹을 거는 있어?", "cart").name == "food"
    assert nlu.parse("아이스 라떼 먹을래요", "menu").name == "order_item"
    h.human("ENGAGED")
    h.say("아이스 카페라떼 레귤러")
    h.say("혹시 음료 말고 먹을 거는 있어?")                    # 예전: LLM이 잡담으로 보고 대답 없음
    assert "no_food" in h.out.says() and h.state == "CART"


def test_a_short_low_confidence_menu_name_is_asked_again_not_ordered(h: Harness) -> None:
    """23:25: 추천 뒤 0.26 s 소리가 "바닐라 라떼."(0.43)로 받아 적혀 추천하지 않은 바닐라 라떼가 담겼다."""
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는 거")
    rec = h.fsm.session.rec_item
    h.fsm.handle(Event("speech.utterance", {"text": "바닐라 라떼.", "conf": 0.433, "speech_s": 0.26}), h.now)
    assert h.state == "RECOMMEND" and h.fsm.session.rec_item == rec and h.fsm.session.pending is None
    assert h.out.last_say().say == "repair"
    h.fsm.handle(Event("speech.utterance", {"text": "바닐라 라떼로 할게요.", "conf": 0.81, "speech_s": 1.1}), h.now)
    assert h.state == "OPTIONS" and h.fsm.session.pending.item_id == "vanilla_latte"   # 분명히 말하면 받는다


def test_yes_no_questions_use_a_yes_no_hint() -> None:
    from dataclasses import dataclass
    from types import SimpleNamespace

    from reachy_cafe.robot.speech import YESNO_PROMPTS, KioskSpeech

    @dataclass
    class Cfg:
        language: str = "ko"
        initial_prompt: str = ""

    s = KioskSpeech.__new__(KioskSpeech)
    s.asr, s.prompts, s.prompt_mode = SimpleNamespace(cfg=Cfg()), {"ko": "카페 주문: 아메리카노, 바닐라 라떼"}, "yesno"
    s._configure_asr("ko")
    assert s.asr.cfg.initial_prompt == YESNO_PROMPTS["ko"] and "바닐라" not in s.asr.cfg.initial_prompt


# ---- 11/30 23:44: 추천이 엉킴 (같은 자몽 허니 티만 계속) ------------------------------------------------------
def test_negated_preferences_are_avoided(nlu: NLU) -> None:
    assert nlu.parse("그냥 따뜻한 게 좋지, 상큼한 건 빼줘.", "recommend").prefs == {"temp": "hot", "avoid": ["refreshing"]}
    assert nlu.parse("아니, 상큼한 거 말고.", "recommend").prefs == {"avoid": ["refreshing"]}
    assert nlu.parse("상큼하고 시원한 거.", "recommend").prefs == {"temp": "ice", "tags": ["refreshing"]}
    assert nlu.parse("카페인이 있는 걸로.", "recommend").prefs == {"caffeine": True}
    assert nlu.parse("아니, 메뉴로 나가자.", "recommend").name == "to_menu"


def _rec_flow(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해줘.")
    h.say("상큼하고 시원한 거.")
    assert h.fsm.session.rec_item == "honey_grapefruit_tea"


def test_asking_from_the_cart_for_another_warm_drink_does_not_repeat_the_cart_item(h: Harness) -> None:
    _rec_flow(h)
    h.say("좋아요.")
    h.say("큰 걸로요.")
    assert h.state == "CART"
    h.say("다른 따뜻한 음료 하나 추천해줘.")                 # 예전: 담긴 자몽 허니 티를 또 추천 ('상큼한'이 남아서)
    item = h.fsm.menu.get(h.fsm.session.rec_item)
    assert item is not None and item.id != "honey_grapefruit_tea" and "hot" in item.temps
    assert "refreshing" not in h.fsm.session.prefs.tags


def test_no_plus_another_preference_moves_off_the_current_drink(h: Harness) -> None:
    _rec_flow(h)
    h.say("아니, 상큼한 거 말고.")                            # 예전: "자몽 허니 티는 따뜻하게도 드릴 수 있어요" ×3
    item = h.fsm.menu.get(h.fsm.session.rec_item)
    assert item is not None and "refreshing" not in item.tags and "fruity" not in item.tags
    assert "recommend_same" not in h.out.says()


def test_wanting_caffeine_recommends_a_caffeinated_drink(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("카페인 없는 거")
    h.say("아니 그냥 이거 말고 카페인 있는 음료로 추천해줘.")
    item = h.fsm.menu.get(h.fsm.session.rec_item)
    assert item is not None and item.caffeine                 # 예전: 캐모마일 티 (카페인 없음이 남아서)


def test_lets_go_to_the_menu_goes_to_the_menu(h: Harness) -> None:
    _rec_flow(h)
    h.say("아니, 메뉴로 나가자.")                             # 예전: 히비스커스 티를 또 추천
    assert h.state == "MENU" and h.out.last_say().say == "menu_ok"


# ---- 12/1 E1 (규칙 모르는 사람이 쓴 문장 세트로 찾은 빈틈) ---------------------------------------------------
def test_multi_drink_orders_with_shared_options_and_each(nlu: NLU) -> None:
    lines = lambda t: [(e["item"], e["qty"], e["temp"], e["size"]) for e in nlu.parse(t, "menu").items]  # noqa: E731
    assert lines("녹차라떼 두 잔이랑 카페모카 한 잔 모두 따뜻하게") == [("green_tea_latte", 2, "hot", None),
                                                                ("cafe_mocha", 1, "hot", None)]
    assert lines("히비스커스랑 자몽허니티 하나씩이요") == [("hibiscus_tea", 1, None, None), ("honey_grapefruit_tea", 1, None, None)]
    assert lines("카페모카 하나 아인슈페너 하나") == [("cafe_mocha", 1, None, None), ("einspanner", 1, None, None)]
    assert lines("a latte and a mocha, both iced please") == [("latte", None, "ice", None), ("cafe_mocha", None, "ice", None)]
    # 수량 뒤에 옵션이 오면 어느 메뉴 것인지 모호: 나누지 않고 LLM에 맡긴다 (규칙은 한 메뉴만)
    assert nlu.parse("아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔", "menu").items == []
    assert nlu.parse("딸기랑 바닐라 중에 뭐가 나아요?", "menu").name == "compare"


def test_more_aliases_and_remove_words(nlu: NLU) -> None:
    it = nlu.parse("따아 한 잔요", "menu")
    assert (it.item, it.temp) == ("americano", "hot")
    assert nlu.parse("카라멜 마키아또 주세요", "menu").item == "caramel_macchiato"
    assert nlu.parse("카페모카 없애 주세요", "cart").name == "remove_item"


def test_allergy_is_never_handed_to_the_llm_and_chatter_with_drink_names_is(h: Harness) -> None:
    """E1: LLM 확인이 "우유 알레르기가 있어서요"를 잡담으로 바꿔 직원을 부르지 않았다 → 직원·알레르기는 규칙 그대로."""
    h.human("ENGAGED")
    h.touch("start")
    assert h.fsm.llm_request("혹시 두유로 바꿀 수 있어요? 제가 우유 알레르기가 있어서요") is None
    assert h.fsm.llm_request("걔는 맨날 바닐라 라떼만 마시더라 질리지도 않나 봐") is not None   # 주문 단서 없는 메뉴 이름
    assert h.fsm.llm_request("바닐라 라떼요") is None                                            # 짧은 주문은 규칙 그대로
