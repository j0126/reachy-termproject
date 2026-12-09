from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import analyze_logs  # noqa: E402


def write(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")


def test_sessions_are_grouped_with_trial_and_metrics(tmp_path: Path) -> None:
    log = tmp_path / "run1" / "events.jsonl"
    log.parent.mkdir()
    write(log, [
        {"t": 0.0, "kind": "trial", "participant": "P01", "condition": "A", "task": "T1"},
        {"t": 0.5, "kind": "condition", "condition": "A"},  # 조건은 실제로 켠 기능으로 정한다 (기록 칸 값이 아니라)
        {"t": 1.0, "kind": "session.start", "session": 1, "lang": "ko"},
        {"t": 2.0, "kind": "speech.utterance", "text": "라떼"},
        {"t": 3.2, "kind": "say", "key": "ask_temp"},
        {"t": 4.0, "kind": "act", "act": "repair"},
        {"t": 6.0, "kind": "act", "act": "pay_request"},
        {"t": 9.5, "kind": "card", "state": "in"},
        {"t": 14.0, "kind": "order.done", "number": 1, "total": 4500, "lines": [{}]},
        {"t": 20.0, "kind": "session.start", "session": 2, "lang": "en"},
        {"t": 25.0, "kind": "session.cancel"},
    ])
    sessions = analyze_logs.analyze_file(log)
    assert [s["outcome"] for s in sessions] == ["done", "cancelled"]
    first = sessions[0]
    assert first["participant"] == "P01" and first["condition"] == "A"
    assert first["duration_s"] == 13.0 and first["repairs"] == 1
    assert first["card_insert_s"] == 3.5 and first["median_reply_s"] == 1.2
    assert first["condition_mismatch"] is False
    summary = analyze_logs.summarize(sessions)
    assert summary[0]["completion_rate"] == 0.5


def analyze(tmp_path: Path, records: list[dict]) -> list[dict]:
    log = tmp_path / "run" / "events.jsonl"
    log.parent.mkdir(exist_ok=True)
    write(log, records)
    return analyze_logs.analyze_file(log)


def test_condition_comes_from_the_features_that_were_really_on(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 0.0, "kind": "trial", "participant": "P02", "condition": "B", "task": "T1"},  # 기록 칸은 B (기본값)
        {"t": 0.5, "kind": "condition", "condition": "A"},                                    # 실제로는 A로 진행
        {"t": 1.0, "kind": "session.start", "session": 1},
        {"t": 5.0, "kind": "order.done", "total": 4000, "lines": [{}]},
        {"t": 6.0, "kind": "feature", "key": "motion", "value": True},                        # 기능 하나만 켬
        {"t": 7.0, "kind": "session.start", "session": 2},
        {"t": 9.0, "kind": "order.done", "total": 4000, "lines": [{}]},
    ])
    assert sessions[0]["condition"] == "A" and sessions[0]["condition_mismatch"] is True
    assert sessions[1]["condition"] == "mixed"


def test_operator_help_and_preview_touches_are_counted_as_assisted(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 1.0, "kind": "session.start", "session": 1},
        {"t": 2.0, "kind": "operator", "action": "say", "text": "라떼 주세요"},
        {"t": 2.0, "kind": "speech.utterance", "text": "라떼 주세요", "source": "operator"},
        {"t": 3.0, "kind": "touch", "action": "set_option", "source": "preview"},   # 패널 미리보기에서 누름
        {"t": 4.0, "kind": "touch", "action": "confirm"},                            # 참가자가 누름
        {"t": 4.5, "kind": "operator", "action": "stock", "item": "latte"},          # 설정 동작은 개입이 아님
        {"t": 5.0, "kind": "order.done", "total": 4500, "lines": [{}]},
    ])
    assert sessions[0]["assisted"] == 2 and sessions[0]["touches"] == 2


def test_input_that_starts_the_session_belongs_to_it(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 0.9, "kind": "speech.utterance", "text": "라떼 하나 주세요", "latency_s": 0.8},  # 세션 시작보다 먼저 기록됨
        {"t": 1.0, "kind": "session.start", "session": 1, "lang": "ko"},
        {"t": 1.5, "kind": "say", "key": "ask_temp"},
        {"t": 3.0, "kind": "lang", "lang": "en"},
        {"t": 8.0, "kind": "order.done", "total": 4500, "lines": [{}]},
    ])
    s = sessions[0]
    assert s["utterances"] == 1 and s["median_reply_s"] == 0.6 and s["median_asr_s"] == 0.8
    assert s["lang"] == "en"                                                      # 세션 중 바꾼 마지막 언어


def test_session_ends_when_the_kiosk_returns_to_idle(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 1.0, "kind": "session.start", "session": 1},
        {"t": 4.0, "kind": "fsm.state", "prev": "GREET", "state": "IDLE"},          # 손님이 떠남
        {"t": 60.0, "kind": "session.start", "session": 2},
        {"t": 70.0, "kind": "order.done", "total": 4500, "lines": [{}]},
    ])
    assert sessions[0]["outcome"] == "abandoned" and sessions[0]["duration_s"] == 3.0


def test_recovery_times_and_wrong_step_cards(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 1.0, "kind": "session.start", "session": 1},
        {"t": 2.0, "kind": "fsm.state", "prev": "MENU", "state": "SOLD_OUT"},
        {"t": 6.5, "kind": "fsm.state", "prev": "SOLD_OUT", "state": "OPTIONS"},
        {"t": 8.0, "kind": "act", "act": "repair"},
        {"t": 9.0, "kind": "fsm.state", "prev": "OPTIONS", "state": "CART"},
        {"t": 9.5, "kind": "act", "act": "not_payment_step"},
        {"t": 12.0, "kind": "order.done", "total": 5000, "lines": [{}]},
    ])
    s = sessions[0]
    assert s["sold_out_recovery_s"] == 4.5 and s["repair_recovery_s"] == 1.0 and s["wrong_step_cards"] == 1


def test_unanswered_utterance_is_not_paired_with_a_late_reminder(tmp_path: Path) -> None:
    sessions = analyze(tmp_path, [
        {"t": 1.0, "kind": "session.start", "session": 1},
        {"t": 2.0, "kind": "speech.utterance", "text": "음"},
        {"t": 22.0, "kind": "say", "key": "pay_repeat"},                            # 20 s 뒤 카드 재안내
        {"t": 30.0, "kind": "order.done", "total": 4500, "lines": [{}]},
    ])
    assert sessions[0]["median_reply_s"] is None


def test_staff_calls_are_counted_once_per_call_with_reasons(tmp_path: Path) -> None:
    log = tmp_path / "run1" / "events.jsonl"
    log.parent.mkdir()
    write(log, [
        {"t": 1.0, "kind": "session.start", "session": 1, "lang": "ko"},
        {"t": 2.0, "kind": "staff.call", "reason": "allergy", "again": False},
        {"t": 3.0, "kind": "staff.call", "reason": "request", "again": True},   # "직원 아직이에요?": 새 호출이 아님
        {"t": 9.0, "kind": "staff.done", "reason": "request"},
        {"t": 12.0, "kind": "staff.call", "reason": "repair", "again": False},
        {"t": 20.0, "kind": "order.done", "number": 1, "total": 4500, "lines": [{}]},
    ])
    sessions = analyze_logs.analyze_file(log)
    assert sessions[0]["staff_calls"] == 2 and sessions[0]["staff_reasons"] == "allergy+repair"
    assert analyze_logs.summarize(sessions)[0]["staff_sessions"] == 1


def test_cli_writes_csv(tmp_path: Path) -> None:
    log = tmp_path / "run" / "events.jsonl"
    log.parent.mkdir()
    write(log, [{"t": 0.0, "kind": "session.start", "session": 1},
                {"t": 5.0, "kind": "order.done", "total": 4000, "lines": [{}]}])
    out = tmp_path / "summary.csv"
    assert analyze_logs.main([str(tmp_path), "--out", str(out)]) == 0
    assert "duration_s" in out.read_text(encoding="utf-8-sig").splitlines()[0]


# ---- E2 과제 카드 채점 (results/eval/e2_goals.json) --------------------------------------------------------------
GOALS = Path(__file__).resolve().parent.parent / "results" / "eval" / "e2_goals.json"


def _trial(t: float, task: str, sid: int) -> list[dict]:
    return [{"t": t, "kind": "trial", "participant": "S1", "condition": "B", "task": task},
            {"t": t + 0.5, "kind": "session.start", "session": sid, "lang": "ko"}]


def test_e2_trials_are_scored_against_the_task_cards(tmp_path: Path) -> None:
    import json

    records = [{"t": 0.0, "kind": "llm.starting", "pid": 1}]
    # E2-1 성공: 아이스 아메리카노 라지 1잔
    records += _trial(1.0, "E2-1", 1) + [
        {"t": 40.0, "kind": "order.done", "lines": [{"item": "americano", "qty": 1, "temp": "ice", "size": "large"}]}]
    # E2-4 성공: 로봇이 권한 대안(카페모카)을 아이스 레귤러로
    records += _trial(50.0, "E2-4", 2) + [
        {"t": 55.0, "kind": "act", "act": "sold_out", "slots": {"item": "einspanner", "alts": ["vanilla_latte", "cafe_mocha"]}},
        {"t": 90.0, "kind": "order.done", "lines": [{"item": "cafe_mocha", "qty": 1, "temp": "ice", "size": "regular"}]}]
    # E2-3 실패: 라떼가 한 잔만 담김
    records += _trial(100.0, "E2-3", 3) + [
        {"t": 150.0, "kind": "order.done", "lines": [{"item": "latte", "qty": 1, "temp": "ice", "size": "regular"},
                                                     {"item": "vanilla_latte", "qty": 1, "temp": "hot", "size": "large"}]}]
    # E2-1 도움 받은 성공: 오퍼레이터가 대신 입력
    records += _trial(160.0, "E2-1", 4) + [
        {"t": 170.0, "kind": "operator", "action": "say", "text": "아이스 아메리카노 라지"},
        {"t": 200.0, "kind": "order.done", "lines": [{"item": "americano", "qty": 1, "temp": "ice", "size": "large"}]}]
    # E2-6 실패: 3분 넘김
    records += _trial(210.0, "E2-6", 5) + [
        {"t": 420.0, "kind": "order.done", "lines": [{"item": "americano", "qty": 3, "temp": "ice", "size": "regular"}]}]
    sessions = analyze(tmp_path, records)
    analyze_logs.score_goals(sessions, json.loads(GOALS.read_text(encoding="utf-8")))
    assert [s["e2_result"] for s in sessions] == ["success", "success", "fail", "assisted", "fail"]
    assert all(s["llm"] == "on" for s in sessions)
    assert sessions[0]["order"] == "americano×1 ice large"
    lines = analyze_logs.summarize_e2(sessions, json.loads(GOALS.read_text(encoding="utf-8")))
    assert any("E2-1" in line and "성공 1/2" in line for line in lines)


def test_a_wrong_sold_out_alternative_or_option_is_a_failure() -> None:
    goal = {"lines": [{"item": "$alt", "qty": 1, "temp": "ice", "size": "regular"}]}
    assert analyze_logs.goal_match([{"item": "cafe_mocha", "qty": 1, "temp": "ice", "size": "regular"}], goal, ["cafe_mocha"])
    assert not analyze_logs.goal_match([{"item": "latte", "qty": 1, "temp": "ice", "size": "regular"}], goal, ["cafe_mocha"])
    assert not analyze_logs.goal_match([{"item": "cafe_mocha", "qty": 1, "temp": "hot", "size": "regular"}], goal, ["cafe_mocha"])
    assert not analyze_logs.goal_match([], goal, ["cafe_mocha"])


def test_success_follows_what_the_participant_said_and_first_try_is_counted(tmp_path: Path) -> None:
    """12/1 기준: 시행자가 카드와 다른 옵션을 말하고("작은 거") 로봇이 말한 대로 담았으면 성공 (같은 과제 구조).
    카드 그대로 기준(card_match)도 남긴다. 결제 안내 전 손님 입력이 과제 최소 횟수를 넘으면 '재시도 후 성공'."""
    import json

    utter = lambda t, text: {"t": t, "kind": "speech.utterance", "text": text}  # noqa: E731
    records = [{"t": 0.0, "kind": "llm.starting", "pid": 1}]
    # 1) 첫 시도 성공: 주문 한 번 + "네" (E2-1 최소 2번)
    records += _trial(1.0, "E2-1", 1) + [utter(2.0, "아이스 아메리카노 라지 한 잔"), utter(5.0, "네"),
                                         {"t": 6.0, "kind": "act", "act": "pay_request"}, utter(8.0, "감사합니다"),
                                         {"t": 20.0, "kind": "order.done", "lines": [
                                             {"item": "americano", "qty": 1, "temp": "ice", "size": "large"}]}]
    # 2) 카드와 다르게 말함("작은 거") + 사이즈를 다시 물어 3번: 말한 대로 담았으니 성공, 재시도 후
    records += _trial(30.0, "E2-1", 2) + [utter(31.0, "아이스 아메리카노 주세요"), utter(34.0, "작은 거"), utter(37.0, "네"),
                                          {"t": 38.0, "kind": "act", "act": "pay_request"},
                                          {"t": 50.0, "kind": "order.done", "lines": [
                                              {"item": "americano", "qty": 1, "temp": "ice", "size": "regular"}]}]
    # 3) 빼고 따로 세는 시행 (값이 문자열)
    records += _trial(60.0, "E2-1", 3) + [
        {"t": 80.0, "kind": "order.done", "lines": [{"item": "latte", "qty": 1, "temp": "hot", "size": "regular"}]}]
    sessions = analyze(tmp_path, records)
    goals = json.loads(GOALS.read_text(encoding="utf-8"))
    run = sessions[0]["file"]
    spoken = {f"{run}#2": {"note": "카드 라지, 시행자 '작은 거'",
                           "lines": [{"item": "americano", "qty": 1, "temp": "ice", "size": "regular"}]},
              f"{run}#3": "시행자가 과제를 잘못 앎"}
    analyze_logs.score_goals(sessions, goals, spoken)
    assert [s["e2_result"] for s in sessions] == ["success", "success", "excluded"]
    assert [s["turns_to_pay"] for s in sessions[:2]] == [2, 3]       # 결제 안내 뒤의 "감사합니다"는 세지 않음
    assert [s["e2_path"] for s in sessions[:2]] == ["first_try", "recovered"]
    assert [s["card_match"] for s in sessions[:2]] == [True, False]
    assert sessions[1]["goal_source"] == "spoken" and sessions[1]["e2_note"].startswith("카드 라지")
    lines = analyze_logs.summarize_e2(sessions, goals)
    total = [line for line in lines if line.startswith("  전체")][0]
    assert "성공 2/2" in total and "첫 시도 성공 1/2" in total and "카드 그대로 기준 1/2" in total and "제외 1번" in total
