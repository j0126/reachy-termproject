"""12/1 E2 실제 로봇 시행(logs/20261201_012725, 과제 5개 × 5번)에서 나온 문제의 회귀 테스트.

E2-3(카페라떼 아이스 레귤러 2잔 + 바닐라 라떼 따뜻한 라지 1잔을 한 문장으로)이 5번 중 3번 다른 주문으로 결제됐다.
1. Whisper가 "카페라테"(표준 표기)·"바니라라테"·"2장과"·"레글러"·"레길러"로 받아 적음 → 메뉴를 둘로 못 나누고
   바닐라 라떼 두 잔, 또는 카페라떼 한 줄이 더 담김
2. 옵션을 묻는 중 여러 메뉴 주문을 통째로 다시 말하면 묻던 메뉴의 옵션만 받고 나머지 메뉴를 버림
3. 장바구니 확인 중 같은 주문을 되풀이하면 모두 두 배로 담김
4. 메뉴 이름이 깨진 조각("카페르테 … 2잔과 바닐라 라떼 … 1잔")의 수량을 다른 메뉴에 붙임
"""

from __future__ import annotations

import pytest
from conftest import Harness

from reachy_cafe.dialogue.nlu import NLU, normalize

GOAL = [("latte", 2, "ice", "regular"), ("vanilla_latte", 1, "hot", "large")]
ORDER = "카페라테 아이스 레귤러 2잔과 바닐라 라떼 따뜻한 라지 1잔 주세요."


def lines(h: Harness) -> list[tuple]:
    return [(line.item_id, line.qty, line.temp, line.size) for line in h.fsm.session.cart.lines]


@pytest.mark.parametrize("text", [
    "카페라테 아이스 레귤러 2장과 바닐라 라떼 따뜻한 라지 1장 주세요.",      # 실제 로그 그대로 (세션 7)
    "카페라테 아이스레글러 2장과 바닐라 라떼 따뜻한 라지 1잔 주세요.",       # 세션 11
    "카페라떼 아이스 레길러 2잔과 바닐라 라떼 따뜻한 라지 1잔 주세요.",       # 세션 19
    "카페라테 아이스 레귤러 두 잔과 바닐라 라떼 따뜻한 걸로 라지 한 잔 줘.",  # 세션 23
    "카페라테 아이스 레귤러 2잔과 바니라라테 따뜻한 라지 1잔 주세요.",        # 세션 19 두 번째 말
])
@pytest.mark.parametrize("context", ["menu", "options"])
def test_whisper_spellings_of_the_two_drink_order_are_understood(nlu: NLU, text: str, context: str) -> None:
    intent = nlu.parse(text, context)
    assert [(i["item"], i["qty"], i["temp"], i["size"]) for i in intent.items] == GOAL


def test_spelling_variants_are_normalized_only_where_they_mean_the_menu() -> None:
    assert normalize("카페라테") == "카페라떼"
    assert normalize("바니라라테") == "바닐라라떼"
    assert normalize("아이스레글러") == "아이스레귤러"
    assert normalize("레길러로") == "레귤러로"
    assert normalize("2장과 1장.") == "2잔과 1잔"
    assert normalize("두 장 주세요") == "두 잔 주세요"
    assert normalize("포장해 주세요") == "포장해 주세요"            # 수량 말 뒤가 아닌 "장"은 그대로
    assert normalize("네 장바구니 맞아요") == "네 장바구니 맞아요"


def test_a_garbled_first_drink_is_asked_again_not_guessed(nlu: NLU) -> None:
    for context in ("menu", "options", "cart"):
        # 세션 23: 예전에는 바닐라 라떼 아이스 레귤러 2잔 + 바닐라 라떼 따뜻한 라지 1잔으로 담겼다
        assert nlu.parse("카페르테 아이스 레귤러 2잔과 바닐라 라떼 따뜻한 라지 1잔.", context).name == "unknown"
    # 같은 메뉴를 옵션별로 나누는 말은 그대로
    assert nlu.parse("레귤러 3잔은 라지 2잔 이렇게요", "options").name == "edit_lines"
    assert nlu.parse("바닐라 라떼 아이스 2잔이랑 따뜻한 거 1잔으로 해 주세요", "cart").name == "edit_lines"


def test_the_whole_order_in_one_sentence_goes_straight_to_the_cart(h: Harness) -> None:
    h.human("ENGAGED")
    h.advance(1.0)
    h.say(ORDER)
    assert h.state == "CART" and lines(h) == GOAL


def test_restating_the_whole_order_during_an_option_question_keeps_every_drink(h: Harness) -> None:
    h.human("ENGAGED")
    h.advance(1.0)
    h.say("카페라떼 주세요")
    h.advance(1.0)
    assert h.state == "OPTIONS"
    h.say(ORDER)                       # 예전: 카페라떼 아이스 레귤러 2잔만 담고 바닐라 라떼를 버렸다
    assert h.state == "CART" and lines(h) == GOAL


def test_restating_while_asked_about_the_second_drink_does_not_add_the_first_again(h: Harness) -> None:
    h.human("ENGAGED")
    h.advance(1.0)
    h.say("카페라떼 2잔이랑 바닐라 라떼 주세요")
    h.advance(1.0)
    h.say("아이스 레귤러")
    h.advance(1.0)
    assert h.state == "OPTIONS" and lines(h) == [GOAL[0]]
    h.say("카페라떼 아이스 레귤러 2잔이랑 바닐라 라떼 따뜻한 라지 1잔")
    assert h.state == "CART" and lines(h) == GOAL


@pytest.mark.parametrize("first, again, expected", [
    (ORDER, ORDER, GOAL),
    ("아이스 아메리카노 라지 한 잔 주세요", "아이스 아메리카노 라지 한 잔 주세요", [("americano", 1, "ice", "large")]),
])
def test_repeating_the_same_order_during_the_cart_readback_does_not_double_it(
        h: Harness, first: str, again: str, expected: list[tuple]) -> None:
    h.human("ENGAGED")
    h.advance(1.0)
    h.say(first)
    h.advance(2.0)
    h.say(again)
    assert lines(h) == expected
    assert h.out.says()[-1] == "cart_unchanged"


@pytest.mark.parametrize("again, expected", [
    ("아이스 아메리카노 라지 한 잔 더 주세요", [("americano", 2, "ice", "large")]),
    ("아이스 아메리카노 라지 두 잔으로 해 주세요", [("americano", 2, "ice", "large")]),
    ("카페라떼 아이스 레귤러 한 잔 추가해 주세요", [("americano", 1, "ice", "large"), ("latte", 1, "ice", "regular")]),
])
def test_adding_or_changing_during_the_readback_still_works(h: Harness, again: str, expected: list[tuple]) -> None:
    h.human("ENGAGED")
    h.advance(1.0)
    h.say("아이스 아메리카노 라지 한 잔 주세요")
    h.advance(2.0)
    h.say(again)
    assert lines(h) == expected
