"""tools/motion_audit.py: 합성한 시연 기록으로 항목마다 문제를 잡고, 문제없는 기록은 통과시키는지."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import motion_audit as ma  # noqa: E402


def write_run(folder: Path, events: list[dict[str, Any]], pose: Any = None, dt: float = 0.02,
              span: float = 30.0) -> Path:
    """pose(t) -> (yaw, pitch) 도. 명령과 측정을 같게 쓴다 (meas_pose가 따로 있으면 측정만 바꿈)."""
    folder.mkdir(parents=True, exist_ok=True)
    events = sorted(events, key=lambda e: e["t"])
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8")
    if pose is not None:
        cmd, meas = ["t,kind,source,x,y,z,roll,pitch,yaw,ant_r,ant_l,body_yaw,duration"], ["t,type,v0,v1,v2,v3,v4,v5"]
        n = int(span / dt)
        for k in range(n):
            t = k * dt
            (cy, cp), (my, mp) = pose(t) if isinstance(pose(t)[0], tuple) else (pose(t), pose(t))
            cmd.append(f"{t:.3f},set,gaze,0,0,0,0,{math.radians(cp):.5f},{math.radians(cy):.5f},0,0,0,")
            meas.append(f"{t:.3f},h,0,0,0,0,{math.radians(mp):.5f},{math.radians(my):.5f}")
        (folder / "motion_cmd.csv").write_text("\n".join(cmd), encoding="utf-8")
        (folder / "motion_meas.csv").write_text("\n".join(meas), encoding="utf-8")
    return folder


def ev(t: float, kind: str, **data: Any) -> dict[str, Any]:
    return {"t": t, "kind": kind, **data}


ENGAGED = [ev(0.0, "fsm.state", state="MENU"), ev(0.0, "human.state", state="ENGAGED"), ev(0.0, "act", act="menu", gaze="user")]


def result(folder: Path, key: str) -> dict[str, Any]:
    return next(c for c in ma.audit(folder)["checks"] if c["key"] == key)


def nod_pose(t0: float, amp: float, length: float = 0.7):
    def pose(t: float) -> tuple[float, float]:
        dtt = t - t0
        return 0.0, (-15.0 + amp * math.sin(math.pi * dtt / length)) if 0 <= dtt <= length else -15.0
    return pose


# ---- 끄덕임 -------------------------------------------------------------------------------------
@pytest.mark.parametrize("amp, ok", [(10.0, True), (3.0, False)])
def test_nod_must_actually_move(tmp_path: Path, amp: float, ok: bool) -> None:
    run = write_run(tmp_path / "r", ENGAGED + [ev(10.0, "robot.gesture", gesture="nod")], nod_pose(10.0, amp))
    r = result(run, "gesture_visible")
    assert r["ok"] is ok
    if not ok:
        assert r["misses"][0]["t"] == 10.0 and "nod 3.0°" in r["misses"][0]["what"]


@pytest.mark.parametrize("glance_t, ok", [(10.2, False), (10.8, True)])
def test_glance_during_a_nod_is_an_overlap(tmp_path: Path, glance_t: float, ok: bool) -> None:
    events = ENGAGED + [ev(10.0, "robot.gesture", gesture="nod"), ev(glance_t, "robot.glance", target="screen", hold_s=1.0)]
    run = write_run(tmp_path / "r", events, nod_pose(10.0, 10.0))
    assert result(run, "cue_overlap")["ok"] is ok


def test_gesture_during_an_emotion_motion_is_an_overlap(tmp_path: Path) -> None:
    events = ENGAGED + [ev(9.0, "robot.motion_started", key="success:expressive", duration_s=2.4),
                        ev(10.0, "robot.gesture", gesture="approve")]
    assert result(write_run(tmp_path / "r", events), "cue_overlap")["ok"] is False


# ---- 생각 자세 -----------------------------------------------------------------------------------
@pytest.mark.parametrize("hold, say, problem", [
    (0.3, True, "움찔"),
    (1.0, True, None),
    (2.5, False, "대답 없이"),
])
def test_thinking_posture(tmp_path: Path, hold: float, say: bool, problem: str | None) -> None:
    events = ENGAGED + [ev(10.0, "robot.posture", posture="thinking"), ev(10.0 + hold, "robot.posture", posture="neutral")]
    if say:
        events.append(ev(10.0 + hold, "say", key="ask_size", text="사이즈는요?"))
    r = result(write_run(tmp_path / "r", events), "thinking")
    assert r["ok"] is (problem is None)
    if problem:
        assert problem in r["misses"][0]["what"]


def test_processing_posture_is_not_judged(tmp_path: Path) -> None:
    events = ENGAGED + [ev(10.0, "act", act="processing", posture="thinking"), ev(10.0, "robot.posture", posture="thinking"),
                        ev(12.0, "robot.posture", posture="neutral")]
    assert result(write_run(tmp_path / "r", events), "thinking")["ok"] is None   # 결제 처리 중 자세뿐


# ---- 가만히 있는 손님 앞 흔들림 ---------------------------------------------------------------------
def hunting_pose(t: float) -> tuple[float, float]:
    """11/30 02:36처럼 9° ↔ 21°를 1.5 s마다 (0.5 s에 걸쳐 이동)."""
    k, f = divmod(t, 1.5)
    a, b = (9.0, 21.0) if int(k) % 2 == 0 else (21.0, 9.0)
    return (a + (b - a) * min(1.0, f / 0.5)), -18.0


def test_hunting_in_front_of_a_still_customer_is_caught(tmp_path: Path) -> None:
    run = write_run(tmp_path / "r", ENGAGED + [ev(30.0, "robot.posture", posture="listening")], hunting_pose)
    hunt, gain = result(run, "still_hunting"), result(run, "reaim_gain")
    assert hunt["ok"] is False and "오감" in hunt["result"]
    assert gain["ok"] is False and 1.8 <= float(gain["result"].split("중앙값 ")[1]) <= 2.2


def test_still_head_passes(tmp_path: Path) -> None:
    run = write_run(tmp_path / "r", ENGAGED + [ev(30.0, "robot.posture", posture="listening")], lambda t: (15.0, -18.0))
    assert result(run, "still_hunting")["ok"] is True and result(run, "reaim_gain")["ok"] is True


# ---- 힐끗보기·감정 모션·반응 ----------------------------------------------------------------------
def test_glance_after_the_nod_and_before_speech(tmp_path: Path) -> None:
    def pose(t: float) -> tuple[float, float]:
        return (27.0, 10.0) if 10.8 <= t <= 11.8 else (0.0, -15.0)
    good = ENGAGED + [ev(10.0, "robot.gesture", gesture="nod"), ev(10.0, "act", act="cart", say="confirm_cart", glance="screen"),
                      ev(10.0, "say", key="confirm_cart", text="…"), ev(10.75, "robot.glance", target="screen", hold_s=1.0)]
    assert result(write_run(tmp_path / "a", good, pose), "glance")["ok"] is True
    early = [e if e["kind"] != "robot.glance" else ev(10.1, "robot.glance", target="screen", hold_s=1.0) for e in good]
    assert result(write_run(tmp_path / "b", early, pose), "glance")["ok"] is False


def test_emotion_cut_short_and_speech_off_its_keyframe(tmp_path: Path) -> None:
    events = ENGAGED + [ev(10.0, "act", act="recommend", motion="aha_recommend", say="recommend"),
                        ev(10.0, "robot.motion_started", key="aha_recommend:expressive", duration_s=3.5),
                        ev(11.7, "robot.motion_label", key="aha_recommend:expressive", label="present"),
                        ev(10.1, "say", key="recommend", text="…"),                      # 키프레임보다 1.6 s 먼저
                        ev(11.0, "robot.motion_stop")]                                   # 끊김
    r = result(write_run(tmp_path / "r", events), "emotion")
    assert r["ok"] is False and len(r["misses"]) == 2


def test_response_time(tmp_path: Path) -> None:
    events = ENGAGED + [ev(5.0, "speech.end"), ev(5.35, "speech.utterance", text="라떼 주세요"),
                        ev(5.35, "robot.gesture", gesture="approve"), ev(5.4, "say", key="ask_temp", text="…")]
    r = result(write_run(tmp_path / "r", events), "response")
    assert r["ok"] is True and "규칙 1번" in r["result"]


def test_mock_run_without_motion_records(tmp_path: Path) -> None:
    run = write_run(tmp_path / "r", ENGAGED + [ev(10.0, "robot.gesture", gesture="nod")])
    report = ma.audit(run)
    assert report["measured"] is False
    assert next(c for c in report["checks"] if c["key"] == "gesture_visible")["ok"] is None
    md = ma.to_markdown(report)
    assert md.startswith("# 모션 검수") and "| 항목 | 기준 | 결과 | 판정 |" in md


# ---- 자세: 흔들흔들 없이 구별되는가 ----------------------------------------------------------------------
def write_posture_run(folder: Path, roll_by_posture: dict[str, float], ant_by_posture: dict[str, tuple[float, float]]) -> Path:
    """듣기 ↔ 기본을 3 s마다 (11/30 03:16처럼), 생각은 한 번. 측정 자세의 roll과 안테나만 자세에 따라 바꾼다."""
    seq = [(5.0 + 3.0 * i, "listening" if i % 2 == 0 else "neutral") for i in range(16)] + [(55.0, "thinking"), (57.0, "neutral")]
    events = ENGAGED + [ev(t, "robot.posture", posture=name) for t, name in seq]
    write_run(folder, events, lambda t: (0.0, -18.0), span=60.0)

    def posture_at(t: float) -> str:
        cur = "neutral"
        for tt, name in seq:
            if tt <= t:
                cur = name
        return cur

    meas = ["t,type,v0,v1,v2,v3,v4,v5,v6,v7,v8"]
    for k in range(3000):
        t = k * 0.02
        name = posture_at(t - 0.2)                          # 실제 로봇은 약 0.2 s 늦게
        r, l = ant_by_posture[name]
        meas.append(f"{t:.3f},h,0,0,0,{math.radians(roll_by_posture[name]):.5f},{math.radians(-18.0):.5f},0")
        meas.append(f"{t:.3f},j,0,0,0,0,0,0,0,{math.radians(r):.5f},{math.radians(l):.5f}")
    (folder / "motion_meas.csv").write_text("\n".join(meas), encoding="utf-8")
    return folder


def test_rocking_and_indistinct_postures_are_caught(tmp_path: Path) -> None:
    """11/30 03:16의 실측: 듣기 = 갸웃 6°·안테나 17°, 생각 = 반대로 4°·한쪽 26°."""
    run = write_posture_run(tmp_path / "old", {"listening": 6.0, "neutral": 0.0, "thinking": -4.3},
                            {"listening": (7.2, -7.2), "neutral": (-10.1, 9.9), "thinking": (15.8, 7.1)})
    r = result(run, "posture")
    assert r["ok"] is False and "갸웃 흔들" in r["result"]
    assert any("듣기 자세 안테나" in m["what"] for m in r["misses"])


def test_new_postures_pass(tmp_path: Path) -> None:
    """새 자세: 고개는 그대로, 듣기 = 안테나 둘 다 34° 세움, 생각 = 한쪽 43°·다른 쪽 내림."""
    run = write_posture_run(tmp_path / "new", {"listening": 0.0, "neutral": 0.0, "thinking": 0.0},
                            {"listening": (24.0, -24.0), "neutral": (-10.0, 10.0), "thinking": (33.0, 19.0)})
    assert result(run, "posture")["ok"] is True


# ---- 둘러보기 (11/30 20:29) ---------------------------------------------------------------------------
IDLE = [ev(0.0, "fsm.state", state="IDLE"), ev(0.0, "act", act="idle", gaze="wander"), ev(40.0, "vision.stats", faces=0)]


def test_slow_sine_look_around_and_stalling_head_are_caught(tmp_path: Path) -> None:
    """예전 14 s 사인(최고 5°/s): 명령이 늘 1–10°/s, 실제 머리는 0.3 s마다 걸렸다 풀렸다."""
    def pose(t: float):
        cmd = 18.0 * math.sin(2 * math.pi * t / 14.0)
        meas = 18.0 * math.sin(2 * math.pi * (t - 0.2 - 0.15 * ((t * 3.3) % 1.0)) / 14.0)  # 걸렸다 풀렸다
        stuck = 18.0 * math.sin(2 * math.pi * (math.floor((t - 0.2) / 0.6) * 0.6) / 14.0)
        return (cmd, 0.0), (stuck if int(t * 5) % 3 == 0 else meas, 0.0)
    r = result(write_run(tmp_path / "r", IDLE, pose, span=40.0), "wander_smooth")
    assert r["ok"] is False
    assert any("기어감" in m["what"] for m in r["misses"])


def test_look_then_hold_passes(tmp_path: Path) -> None:
    """보고 멈췄다가 최소 저크로 빠르게 옮김 (실제 머리는 200 ms 늦게 그대로 따라옴)."""
    def target(t: float) -> float:
        k = (t % 3.0) / 0.9                    # 3 s마다 0.9 s 동안 옮기고 2.1 s 멈춤
        k = min(1.0, k)
        s = k ** 3 * (10 - 15 * k + 6 * k * k)
        n = int(t // 3.0)
        y0, y1 = (18.0, -18.0) if n % 2 else (-18.0, 18.0)
        return y0 + s * (y1 - y0)
    def pose(t: float):
        return (target(t), 0.0), (target(max(0.0, t - 0.2)), 0.0)
    r = result(write_run(tmp_path / "r", IDLE, pose, span=40.0), "wander_smooth")
    assert r["ok"] is True, r


def test_wander_check_skips_runs_without_wander(tmp_path: Path) -> None:
    r = result(write_run(tmp_path / "r", ENGAGED, lambda t: (0.0, -15.0)), "wander_smooth")
    assert r["ok"] is None and r["result"] == "둘러보기 없음"


# ---- 손님 말 중 재촉·마이크 소리 (11/30 밤) ----------------------------------------------------------
def test_nudging_while_the_customer_talks_is_caught(tmp_path: Path) -> None:
    events = ENGAGED + [ev(10.0, "speech.start"), ev(12.8, "human.state", state="NO_RESPONSE"),
                        ev(12.8, "say", key="ask_preference"), ev(13.0, "speech.end"),
                        ev(30.0, "human.state", state="NO_RESPONSE"), ev(30.0, "say", key="ask_temp")]
    r = result(write_run(tmp_path / "r", events), "interrupt")
    assert r["ok"] is False and len(r["misses"]) == 1


def test_mic_audio_loss_is_reported(tmp_path: Path) -> None:
    bad = result(write_run(tmp_path / "a", ENGAGED + [ev(60.0, "audio.stats", mic_lost_s=9.2, mic_wall_s=155.0, mic_gaps=200)]),
                 "mic_audio")
    good = result(write_run(tmp_path / "b", ENGAGED + [ev(60.0, "audio.stats", mic_lost_s=0.1, mic_wall_s=155.0, mic_gaps=3)]),
                  "mic_audio")
    assert bad["ok"] is False and good["ok"] is True
