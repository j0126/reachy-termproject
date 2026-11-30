"""11/30 영어 시연(logs/20261130_015235)에서 나온 문제들의 회귀 테스트.

1. "Einspänner, Einspänner."(이름을 되풀이)가 두 잔 주문이 되어, 캐모마일을 담은 뒤 품절 안내·실망 모션이 한 번 더 나옴
2. 아무도 말하지 않았는데 옵션 힌트 "Hot or iced."가 받아 적혀 아이스로 잡힘 (두 번)
3. 따뜻한 것만 있는 캐모마일에 아이스를 말하자 안내 없이 끄덕이고 사이즈만 다시 물음
4. "Two hot Americano"가 "Too hot Americano."로 받아 적혀 한 잔만 담김
"""

from __future__ import annotations

import pytest
from conftest import Harness

from reachy_cafe.dialogue.menu import Menu
from reachy_cafe.dialogue.nlg import NLG
from reachy_cafe.dialogue.nlu import NLU
from reachy_cafe.robot.speech import OPTION_PROMPTS, option_echo


def _english(h: Harness) -> None:
    h.human("ENGAGED")
    h.touch("lang", lang="en")


# ---- 1. 되풀이한 품절 메뉴 -------------------------------------------------------------
def test_repeated_sold_out_name_is_announced_once(h: Harness) -> None:
    _english(h)
    h.say("Einspänner, Einspänner.")                   # 실제 로그 그대로
    assert h.state == "SOLD_OUT" and h.fsm.session.queue == []
    h.say("Camomile Tea.")
    assert h.out.last_say().say == "ask_size"          # 예전: "And the Chamomile Tea: ..." (여러 잔 주문으로 남음)
    h.say("Large size.")
    assert h.state == "CART"                            # 예전: 여기서 다시 SOLD_OUT
    assert h.out.says().count("sold_out") == 1
    assert [line.item_id for line in h.fsm.session.cart.lines] == ["chamomile_tea"]


def test_multi_order_where_everything_is_sold_out_leaves_nothing_queued(h: Harness) -> None:
    h.fsm.menu.get("cafe_mocha").in_stock = False
    h.human("ENGAGED")
    h.say("아인슈페너랑 카페모카 주세요")
    assert h.state == "SOLD_OUT" and h.fsm.session.queue == [] and not h.fsm.session.multi
    h.say("따뜻한 라떼 레귤러")
    assert h.state == "CART" and h.out.says().count("sold_out") == 1


def test_repeated_name_is_not_two_items_but_different_options_are(nlu: NLU) -> None:
    assert nlu.parse("Latte, latte.").items == []
    assert nlu.parse("아메리카노, 아메리카노").items == []
    assert len(nlu.parse("Iced latte, hot latte").items) == 2
    assert len(nlu.parse("라떼 두 잔, 라떼 한 잔 아이스로").items) == 2


# ---- 2. 옵션 힌트 베끼기 ---------------------------------------------------------------
@pytest.mark.parametrize("text", ["Hot or iced.", "hot or iced", "Size: regular or large.", "Regular or large."])
def test_english_option_hint_echo_is_ignored(text: str) -> None:
    assert option_echo(text, OPTION_PROMPTS["en"])


def test_korean_option_hint_echo_is_ignored() -> None:
    assert option_echo("따뜻하게, 아이스.", OPTION_PROMPTS["ko"])
    assert option_echo("레귤러, 라지", OPTION_PROMPTS["ko"])


@pytest.mark.parametrize("text", ["Iced.", "Ice.", "Large please.", "Hot.", "Regular.", "", "Hot, regular."])
def test_real_option_answers_are_not_echo(text: str) -> None:
    assert not option_echo(text, OPTION_PROMPTS["en"])


@pytest.mark.parametrize("text", ["라지", "아이스로 주세요", "따뜻하게요", "작은 거요"])
def test_real_korean_option_answers_are_not_echo(text: str) -> None:
    assert not option_echo(text, OPTION_PROMPTS["ko"])


@pytest.mark.parametrize("text", ["Hot or iced.", "Regular or large?", "레귤러 아니면 라지?", "아이스 말고 따뜻하게"])
def test_naming_both_choices_does_not_pick_one(nlu: NLU, text: str) -> None:
    intent = nlu.parse(text, "options")
    assert intent.name != "set_option" or (intent.temp is None and intent.size is None)
    assert intent.temp is None and intent.size is None


def test_single_choices_still_work(nlu: NLU) -> None:
    assert nlu.parse("Iced.", "options").temp == "ice"
    assert nlu.parse("Hot, regular.", "options").temp == "hot"
    assert nlu.parse("Hot, regular.", "options").size == "regular"
    assert nlu.parse("아이스 라지", "options").size == "large"


# ---- 3. 없는 온도 ----------------------------------------------------------------------
def test_iced_for_a_hot_only_item_is_explained_not_nodded(h: Harness) -> None:
    _english(h)
    h.say("Camomile Tea.")
    before = len(h.out.acts)
    h.say("I'm what ice.")                               # 실제 로그 ("I want iced")
    new = h.out.acts[before:]
    assert "nod" not in [a.gesture for a in new]         # 예전: 끄덕이고 사이즈만 다시 물음
    notice, question = [a for a in new if a.say]
    assert notice.say == "temp_only" and notice.slots == {"item": "chamomile_tea", "temp": "hot"}
    assert question.say == "ask_size" and question.interrupt is False
    assert h.fsm.session.pending.temp == "hot"


def test_ordering_a_hot_only_item_iced_is_explained(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 캐모마일 티 주세요")
    says = [a.say for a in h.out.acts if a.say]
    assert says[-2:] == ["temp_only", "ask_size"] and h.fsm.session.pending.temp == "hot"


def test_changing_a_cart_line_to_a_missing_temp_is_explained(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("딸기 라떼 레귤러")
    assert h.state == "CART"
    h.say("따뜻하게 바꿔 주세요")
    says = [a.say for a in h.out.acts if a.say]
    assert says[-2:] == ["temp_only", "cart_unchanged"]
    assert h.fsm.session.cart.lines[0].temp == "ice"


def test_temp_only_lines(menu: Menu) -> None:
    nlg = NLG(menu)
    assert nlg.text("temp_only", "ko", item="chamomile_tea", temp="hot") == "캐모마일 티는 따뜻한 것만 있어요."
    assert nlg.text("temp_only", "ko", item="strawberry_latte", temp="ice") == "딸기 라떼는 아이스로만 있어요."
    assert nlg.text("temp_only", "en", item="chamomile_tea", temp="hot") == "Sorry, Chamomile Tea only comes hot."


def test_available_temp_gets_no_notice(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 캐모마일 티 주세요")
    assert "temp_only" not in h.out.says()


# ---- 4. "two"가 "too/to"로 ------------------------------------------------------------
@pytest.mark.parametrize("text", ["Too hot Americano.", "To iced lattes, please.", "Can I get to vanilla lattes?",
                                  "Too Americano.", "Um, too large lattes."])
def test_two_heard_as_too_or_to(nlu: NLU, text: str) -> None:
    assert nlu.parse(text, "menu").qty == 2


@pytest.mark.parametrize("text, context", [
    ("It's too hot.", "cart"),                       # 메뉴 없음: 불만
    ("The latte is too hot.", "cart"),               # 문장 맨 앞이 아님
    ("Change it to large.", "cart"),                 # 바꾸기
    ("Switch to latte.", "cart"),
    ("I want to order an americano.", "menu"),
    ("I'd like to hot americano.", "menu"),          # want·like 뒤의 to는 부정사
    ("Iced americano to go.", "menu"),
    ("Hot americano.", "menu"),
])
def test_to_and_too_that_are_not_two(nlu: NLU, text: str, context: str) -> None:
    assert nlu.parse(text, context).qty is None


def test_too_hot_americano_orders_two(h: Harness) -> None:
    _english(h)
    h.say("Too hot Americano.")
    assert h.state == "OPTIONS" and h.fsm.session.pending.qty == 2


# ---- 11/30 02:36 시연: 추천을 옵션과 함께 받기 -------------------------------------------------
def _recommended(h: Harness) -> str:
    h.human("ENGAGED")
    h.say("추천해 줘")
    assert h.state == "RECOMMEND" and h.out.last_say().say == "ask_preference"
    h.say("따뜻하고 부드러운 거.")                       # 실제 로그
    assert h.out.last_say().say == "recommend"
    return h.fsm.session.rec_item


def test_accepting_a_recommendation_with_options(h: Harness) -> None:
    item = _recommended(h)
    h.say("그러면 따뜻하고 큰 사이즈로 줘.")             # 실제 로그: 예전에는 같은 메뉴를 다시 추천 (세 번)
    assert h.state == "CART"
    [line] = h.fsm.session.cart.lines
    assert (line.item_id, line.temp, line.size) == (item, "hot", "large")
    assert h.out.motions().count("aha_recommend") == 1


def test_same_item_again_is_a_short_check_without_aha(h: Harness) -> None:
    _recommended(h)
    h.say("따뜻한 거요")                                 # 조건을 더 말했지만 같은 메뉴가 또 제일 맞음
    last = h.out.last_say()
    assert last.say == "recommend_same" and last.motion is None and last.gesture == "nod"
    assert h.out.motions().count("aha_recommend") == 1


def test_temp_answer_to_the_preference_question_recommends(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    h.say("따뜻하게요")                                  # 추천 전: 받을 메뉴가 없으니 취향으로
    assert h.out.last_say().say == "recommend" and h.fsm.session.prefs.temp == "hot"


def test_ordering_the_explained_item_with_a_size(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("카페모카가 뭐예요?")
    assert h.out.last_say().say == "explain_item"
    h.say("이걸로 라지로 주세요")
    assert h.state == "OPTIONS" and h.fsm.session.pending.item_id == "cafe_mocha"
    assert h.fsm.session.pending.size == "large" and h.out.last_say().say == "ask_temp"


def test_order_it_phrases_are_checkout_by_rule(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 레귤러")
    h.say("어, 주문할래요.")                              # 실제 로그: 규칙이 몰라 LLM을 1 s 기다림
    assert h.state == "PAY_WAIT_CARD"


@pytest.mark.parametrize("text, context, temp, size", [
    ("그러면 따뜻하고 큰 사이즈로 줘.", "recommend", "hot", "large"),
    ("이걸로 따뜻하고 큰 사이즈로 줘.", "recommend", "hot", "large"),
    ("따뜻하게 줘", "recommend", "hot", None),
    ("라지로요", "recommend", None, "large"),
    ("I'll take it iced, large.", "recommend", "ice", "large"),
    ("Hot, please.", "recommend", "hot", None),
    ("그걸로 아이스로 줘", "sold_out", "ice", None),
    ("이걸로 라지 주세요", "explain", None, "large"),
])
def test_pointed_item_accepted_with_options(nlu: NLU, text: str, context: str, temp: str | None,
                                            size: str | None) -> None:
    intent = nlu.parse(text, context)
    assert (intent.name, intent.temp, intent.size) == ("confirm", temp, size)


@pytest.mark.parametrize("text", ["따뜻하고 부드러운 거.", "따뜻한 거 없어요?", "Something hot.", "커피 말고 따뜻한 거"])
def test_preferences_stay_preferences(nlu: NLU, text: str) -> None:
    assert nlu.parse(text, "recommend").name == "preference"


# ---- 11/30 02:31 시연 -------------------------------------------------------------------
def test_side_talk_that_only_sounds_like_a_menu_does_not_start_an_order(nlu: NLU) -> None:
    assert nlu.parse("카페모션이 약간 애매해가지고 와 진짜 기질이 있네?", "greet").name == "unknown"   # 실제 로그 (86점)
    assert nlu.parse("카페 모카 주세요", "greet").item == "cafe_mocha"
    assert nlu.parse("카페모카", "greet").item == "cafe_mocha"


def test_filler_alone_gets_no_repair(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("추천해 줘")
    before = len(h.out.says())
    h.say("어.")                                       # 실제 로그: "다시 한 번 말씀해 주시겠어요?"
    assert len(h.out.says()) == before


def test_asking_for_a_recommendation_again_recommends_instead_of_repeating(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("메뉴 추천해주세요.")
    assert h.out.last_say().say == "ask_preference"
    h.say("메뉴 추천해줘.")                             # 실제 로그: 같은 긴 질문을 처음부터 다시
    assert h.out.last_say().say == "recommend"


# ---- 11/30 03:16 시연 -------------------------------------------------------------------
def test_adding_a_new_item_with_options_from_the_cart(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 카페라떼 레귤러")
    assert h.state == "CART"
    before = len(h.out.says())
    h.say("아이스 아메리카노 라지 사이즈 2잔 추가해줘.")   # 실제 로그: 세 번 말해도 대답이 없었다
    assert h.state == "CART" and len(h.out.says()) > before
    got = {(l.item_id, l.temp, l.size): l.qty for l in h.fsm.session.cart.lines}
    assert got[("americano", "ice", "large")] == 2 and got[("latte", "hot", "regular")] == 1


@pytest.mark.parametrize("text", ["아니 이거 말고.", "아메리칸으로 싫어.", "다른 음료"])
def test_saying_no_while_asked_options_drops_the_item(h: Harness, text: str) -> None:
    h.human("ENGAGED")
    h.say("아메리카노")
    assert h.state == "OPTIONS" and h.out.last_say().say == "ask_temp"
    h.say(text)                                         # 예전: 같은 온도 질문을 되풀이
    assert h.state == "MENU" and h.out.last_say().say == "menu_again" and h.fsm.session.pending is None


def test_hello_in_the_middle_gets_a_nod_not_the_whole_question(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    before = len(h.out.says())
    h.say("안녕!")                                      # 실제 로그: 장바구니 문장을 처음부터 다시
    assert len(h.out.says()) == before and h.out.acts[-1].gesture == "nod"


def test_repeating_an_item_already_in_the_cart_is_not_a_second_order(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("아메리카노")                                 # 실제 로그: 두 번째 아메리카노 온도를 물었다
    assert h.state == "CART" and h.out.last_say().say == "cart_unchanged"
    h.say("아메리카노 하나 더")
    assert sum(l.qty for l in h.fsm.session.cart.lines) == 2


# ---- 11/30 19:19 시연: 여러 명·옆 대화·말로 언어 바꾸기 -----------------------------------------
def test_second_person_gets_no_spoken_intervention_by_default(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    before = h.out.says()[:]
    h.human("AMBIGUOUS")                                # 일행이 옆에 섬
    assert h.out.says() == before                       # 예전: "지금은 이분 주문을 먼저 도와드릴게요."
    assert "busy_with_other" not in h.out.says()


def test_two_people_at_the_kiosk_are_greeted_normally(h: Harness) -> None:
    h.cues(zone="personal")
    h.human("AMBIGUOUS")
    assert h.state == "GREET" and h.overlay == "NONE"   # 예전: "한 분씩… 시작 버튼을 눌러 주세요"
    assert "one_at_a_time" not in h.out.says()


def test_the_customer_who_started_is_locked_as_primary(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노")
    assert h.locked >= 1                                # 옆에 일행이 서도 이 손님을 계속 본다


def test_served_customer_is_not_greeted_again_when_approach_flickers(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("네")
    h.card("in")
    h.advance(2.2)
    h.card("out")
    assert h.state == "DONE"
    h.advance(9.0)
    assert h.state == "IDLE"
    greets = h.out.says().count("greet")
    h.human("AMBIGUOUS")
    h.cues(zone="personal", approaching=True)            # 일행 때문에 얼굴 크기가 흔들려 '다가옴'으로 보임
    h.human("ENGAGED")
    assert h.state == "IDLE" and h.out.says().count("greet") == greets   # 예전: 4초 만에 다시 고개 숙여 인사


def test_menu_names_said_while_looking_away_are_side_talk(h: Harness) -> None:
    h.human("ENGAGED")
    h.touch("start")
    h.cues(zone="personal", attention="away")
    h.say("카페모카, 아인슈페모카, 아인슈페모카")        # 일행끼리의 말 (실제 로그)
    assert h.state == "MENU"
    h.say("카페모카 하나 주세요")                        # 주문 단서가 있으면 딴 곳을 봐도 주문
    assert h.state == "OPTIONS"


def test_llm_is_asked_for_a_multi_order_even_when_looking_away(h: Harness) -> None:
    h.human("ENGAGED")
    h.touch("start")
    h.cues(zone="personal", attention="away")
    assert h.fsm.llm_request("아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔") is not None
    assert h.fsm.llm_request("이렇게 막 저장되네 한 번 지인인데") is None     # 딴 곳을 보며 한 못 알아들은 말


def test_no_llm_after_the_order_is_done(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아이스 아메리카노 레귤러")
    h.say("네")
    h.card("in")
    h.advance(2.2)
    h.card("out")
    assert h.state == "DONE" and h.fsm.llm_request("간단하게 뭐...") is None   # 예전: 추천 요청이 됐다


def test_multi_order_joined_with_e(nlu: NLU) -> None:
    items = nlu.parse("카페라떼 2잔에 바닐라 라떼 1잔.", "menu").items     # 실제 로그: 바닐라 라떼 2잔이 됐다
    assert [(e["item"], e["qty"]) for e in items] == [("latte", 2), ("vanilla_latte", 1)]
    assert nlu.parse("아메리카노에 샷 추가", "menu").notes == ["extra_shot"]


@pytest.mark.parametrize("text, yes", [("시청할까? 그래도.", False), ("그래서 뭐", False), ("그래", True), ("그래요", True),
                                       ("그래 좋아", True)])
def test_geurae_do_is_not_yes(nlu: NLU, text: str, yes: bool) -> None:
    assert (nlu.parse(text, "cart").name == "confirm") is yes


@pytest.mark.parametrize("text, staff", [("아마 와이파이 문제인 것 같긴 한데 이 정도는.", False),
                                         ("와이파이 비번 알려주세요", True), ("화장실 어디예요?", True),
                                         ("땅콩 알레르기가 있는데", True)])
def test_staff_only_for_questions_or_requests(nlu: NLU, text: str, staff: bool) -> None:
    assert (nlu.parse(text, "options").name == "out_of_scope") is staff


@pytest.mark.parametrize("text, lang", [("잉글, 잉글.", "en"), ("영어로 해줘", "en"), ("English please", "en"),
                                        ("한국어로 바꿔 주세요", "ko")])
def test_language_by_voice(h: Harness, text: str, lang: str) -> None:
    h.human("ENGAGED")
    if lang == "ko":
        h.touch("lang", lang="en")
    h.say(text)
    assert h.fsm.lang == lang


def test_long_side_talk_about_english_does_not_switch(nlu: NLU) -> None:
    assert nlu.parse("영어로 하는 건 좋으려나요? 영어로 하는 게...", "done").name != "set_lang"


def test_picking_a_sold_out_alternative_gets_success_not_approve(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("아인슈페너 주세요")
    before = len(h.out.acts)
    h.say("바닐라 라떼로 줘")
    new = h.out.acts[before:]
    assert "approve" not in [a.gesture for a in new] and "success" in [a.motion for a in new]
