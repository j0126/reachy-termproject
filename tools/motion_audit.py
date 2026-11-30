"""모션 검수: 시연 기록 하나로 "로봇의 신호가 제때, 충분히 크게, 겹치지 않고 나왔는가"를 항목별 합격/불합격 표로 낸다.

    .venv\\Scripts\\python.exe tools\\motion_audit.py                       # 가장 최근 시연 (logs/ 안)
    .venv\\Scripts\\python.exe tools\\motion_audit.py logs\\20261130_023628  # 특정 시연
    .venv\\Scripts\\python.exe tools\\motion_audit.py logs\\... --md results\\1130\\audit_023628.md

읽는 것: <세션 폴더>/events.jsonl(대화·행동 이벤트), motion_cmd.csv(보낸 머리 명령), motion_meas.csv(로봇이 보고한 실제
자세). 모션 기록이 없으면(mock) 측정이 필요한 항목은 건너뛴다. MuJoCo·로봇 라이브러리 없이 numpy만 쓴다
(머리-몸통 간격·추종 오차는 tools/motion_replay.py).

항목과 기준은 아래 CHECKS·상수에 있다. 기준은 11/29–11/30 실제 로봇 기록에서 문제가 된 값과 고친 뒤의 목표로 정했다
(docs/motion_review.md). 결과: 화면 표 + <세션 폴더>/motion_audit.json (+ --md 파일)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reachy_cafe.behavior.motion_catalog import GESTURE_S  # noqa: E402

# ---- 기준 ---------------------------------------------------------------------------------------------
NOD_MIN_DEG = {"nod": 6.0, "approve": 5.0}  # 실제로 움직인 숙임. 11/30 01:52: 8° 명령이 3–4°뿐이라 안 보였다
GLANCE_MIN_DEG = 10.0       # 힐끗보기에서 머리가 실제로 돈 각도 (화면 60% ≈ 27°)
GLANCE_LEAD_S = (0.0, 0.8)  # 끄덕임이 없을 때: 시선이 말보다 이만큼 먼저 ("저기 보세요")
THINKING_MIN_S = 0.6        # 생각 자세가 이보다 짧으면 움찔로 보인다 (설정 thinking_min_s 0.8에서 측정 여유)
THINKING_SILENT_S = 1.2     # 대답하지 않을 말이면 최소 유지(0.8 s) 뒤 바로 거둔다. 이보다 길게 생각하고 대답이 없으면 문제
HUNT_MOVE_DEG = 3.0         # 이보다 큰 다시 겨눔을 센다
HUNT_RATE_MAX = 1.0         # 가만히 있는 손님 앞에서 10 s당 다시 겨눔 수
HUNT_GAP_S = 1.5            # 다시 겨눈 뒤 이 안에 반대쪽으로 다시 겨누면 '오감'(헌팅)
STILL_MIN_S = 4.0           # 이만큼 아무 신호 없이 손님을 보는 구간만 흔들림을 본다
SETTLE_S = 1.5              # 신호가 끝난 뒤 이만큼은 빼고 본다
GAIN_OK = (0.6, 1.4)        # 다시 겨눌 때 지나친 배율 (11/30: 1.9–2.0 → 좌우로 살랑살랑)
SYNC_MAX_S = 0.5            # 감정 모션의 키프레임과 말 시작의 차이
ROCK_DEG = 4.0              # 자세를 바꿀 때 고개가 이보다 크게 갸웃하면 '흔들'로 센다 ('헷갈려요' 갸웃은 제외)
ROCK_PER_MIN = 1.0          # 11/30 03:16: 1분에 12번 좌우로 흔들흔들
LISTEN_RAISE_DEG = 25.0     # 듣기 자세가 기본 자세보다 안테나를 이만큼 더 세워야 구별된다 (03:16: 17°라 구별 안 됨)
THINK_ASYM_DEG = 30.0       # 생각 자세의 안테나 좌우 차이 (03:16: 23°)
RESPONSE_P90_S = {"rule": 1.0, "llm": 2.5}   # 손님 말이 끝나고 첫 반응(말·끄덕임)까지
SYNC_LABELS = {"aha_recommend": "present", "failure": "slump", "success": "nod-down", "greeting": "bow"}
# 둘러보기·지루함 (11/30 20:29): 모터는 느린 명령에서 멈칫한다 (0.3 s 창, 13개 시연: 1–3°/s 38%, 3–6°/s 24%, 6–10°/s 14%,
# 15°/s 이상 1% 이하). 14 s 사인 둘러보기는 명령 시간의 84–88%가 1–10°/s였다
MIC_LOST_MAX = 0.01         # 마이크 소리가 빠진 비율 (11/30 03:16 0%, 20:13 3%, 21:46 6%)
WANDER_CREEP_MAX = 0.20     # 둘러보기 명령이 1–10°/s로 기어가는 시간 비율
WANDER_STALL_MAX = 0.05     # 0.3 s 창에서 실제 머리가 명령의 25%도 못 움직인 비율 (사인 둘러보기 6–10%, 지루함 18%)
WANDER_MIN_WINDOWS = 30     # 움직인 창이 이보다 적으면 멈칫 비율은 판단하지 않음 (21:46: 17개 중 1개 = 6%)
MEAS_LAG_S = 0.2            # 명령 → 실제 머리 지연 (13개 시연 180–260 ms)
BREAKS = {"robot.glance", "robot.gesture", "robot.motion_started", "robot.posture", "joint_attention", "touch",
          "robot.motion_stop", "robot.motion_bored_end"}   # bored_end: 대기 중 지루함 자세가 풀리며 고개가 든다


# ---- 기록 읽기 ----------------------------------------------------------------------------------------
@dataclass
class Run:
    folder: Path
    events: list[dict[str, Any]]
    cmd: dict[str, np.ndarray] | None = None    # t, roll, pitch, yaw (도), gaze(bool: 시선 레이어가 보낸 명령)
    meas: dict[str, np.ndarray] | None = None   # t, roll, pitch, yaw (도)
    ant: dict[str, np.ndarray] | None = None    # t, right, left: 실제 안테나 관절 (도)

    def of(self, *kinds: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] in kinds]

    @property
    def span(self) -> float:
        return float(self.events[-1]["t"] - self.events[0]["t"]) if self.events else 0.0


def load_run(folder: Path) -> Run:
    path = folder / "events.jsonl"
    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []
    run = Run(folder, events)
    cmd_path, meas_path = folder / "motion_cmd.csv", folder / "motion_meas.csv"
    if cmd_path.is_file():
        rows = [l.split(",") for l in cmd_path.read_text(encoding="utf-8").splitlines()[1:] if l.count(",") >= 11]
        if rows:
            a = np.array([[float(r[0]), float(r[6]), float(r[7]), float(r[8])] for r in rows])
            run.cmd = {"t": a[:, 0], "roll": np.degrees(a[:, 1]), "pitch": np.degrees(a[:, 2]),
                       "yaw": np.degrees(a[:, 3]), "gaze": np.array([r[2] == "gaze" for r in rows])}
    if meas_path.is_file():
        rows = [l.split(",") for l in meas_path.read_text(encoding="utf-8").splitlines()[1:]]
        h = [r for r in rows if len(r) >= 8 and r[1] == "h"]
        if h:
            a = np.array([[float(r[0]), float(r[5]), float(r[6]), float(r[7])] for r in h])
            run.meas = {"t": a[:, 0], "roll": np.degrees(a[:, 1]), "pitch": np.degrees(a[:, 2]), "yaw": np.degrees(a[:, 3])}
        j = [r for r in rows if len(r) >= 11 and r[1] == "j"]
        if j:
            a = np.array([[float(r[0]), float(r[9]), float(r[10])] for r in j])
            run.ant = {"t": a[:, 0], "right": np.degrees(a[:, 1]), "left": np.degrees(a[:, 2])}
    return run


def at(series: dict[str, np.ndarray], key: str, t: float) -> float:
    i = min(int(np.searchsorted(series["t"], t)), len(series["t"]) - 1)
    return float(series[key][i])


def window(series: dict[str, np.ndarray], key: str, t0: float, t1: float) -> np.ndarray:
    m = (series["t"] >= t0) & (series["t"] <= t1)
    return series[key][m]


# ---- 결과 ---------------------------------------------------------------------------------------------
@dataclass
class Check:
    key: str
    title: str
    criterion: str
    result: str = ""
    ok: bool | None = None          # None = 판단할 자료 없음
    misses: list[dict[str, Any]] = field(default_factory=list)   # 불합격 장면 (시각·설명)


def context(run: Run, t: float) -> str:
    """그 순간의 FSM 상태·로봇이 마지막으로 한 말·손님이 마지막으로 한 말 (영상에서 찾아볼 때).
    손님 말은 ' · 손님 "…"'로 끝에 붙인다 (마크다운 파일에서는 뺀다: logs/를 git에 올리지 않는 것과 같은 이유)."""
    state, said, heard = "", "", ""
    for e in run.events:
        if e["t"] > t:
            break
        if e["kind"] == "fsm.state":
            state = e.get("state", "")
        elif e["kind"] == "say":
            said = e.get("text", "")
        elif e["kind"] == "speech.utterance":
            heard = e.get("text", "")
    short = lambda s: s if len(s) <= 24 else s[:23] + "…"  # noqa: E731
    return f"{state} · 로봇 \"{short(said)}\" · 손님 \"{short(heard)}\""


def miss(run: Run, t: float, what: str) -> dict[str, Any]:
    return {"t": round(t, 2), "what": what, "context": context(run, t)}


# ---- 항목 ---------------------------------------------------------------------------------------------
def check_gestures(run: Run) -> Check:
    c = Check("gesture_visible", "끄덕임·좋아요가 보이는가",
              f"실제 숙임 끄덕임 ≥ {NOD_MIN_DEG['nod']:.0f}°, 좋아요 ≥ {NOD_MIN_DEG['approve']:.0f}° (힐끗보기와 겹친 것은 다음 항목)")
    gestures = [e for e in run.of("robot.gesture") if e.get("gesture") in NOD_MIN_DEG]
    if run.meas is None or not gestures:
        c.result = "측정 없음" if run.meas is None else "제스처 없음"
        return c
    starts = [e["t"] for e in run.of("robot.glance", "robot.motion_started")]
    motion_ends = [e["t"] + float(e.get("duration_s", 0.0)) for e in run.of("robot.motion_started")]
    amps: list[float] = []
    for e in gestures:
        t, name = e["t"], e["gesture"]
        length = GESTURE_S.get(name, 0.7)
        if any(t - 0.2 <= s <= t + length for s in starts):
            continue
        seg = window(run.meas, "pitch", t, t + length + 0.4)
        if len(seg) < 3:
            continue
        amp = float(seg.max() - at(run.meas, "pitch", t))
        amps.append(amp)
        if amp < NOD_MIN_DEG[name]:
            sent = window(run.cmd, "pitch", t, t + length) if run.cmd is not None else np.array([])
            note = f" (명령 {float(sent.max() - sent[0]):.1f}°)" if len(sent) else ""
            after = next((t - m for m in motion_ends if 0.0 <= t - m < 1.5), None)
            note += f", 감정 모션이 끝나고 {after:.1f} s 뒤" if after is not None else ""
            c.misses.append(miss(run, t, f"{name} {amp:.1f}°{note}"))
    if not amps:
        c.result = "겹치지 않은 제스처 없음"
        return c
    c.ok = not c.misses
    c.result = f"{len(amps) - len(c.misses)}/{len(amps)} 통과, 중앙값 {statistics.median(amps):.1f}°"
    return c


def check_overlap(run: Run) -> Check:
    c = Check("cue_overlap", "신호가 겹치지 않는가", "끄덕임 도중 힐끗보기·감정 모션이 시작되지 않음 (0번)")
    gestures = run.of("robot.gesture")
    if not gestures:
        c.result = "제스처 없음"
        return c
    starts = [(e["t"], e["kind"]) for e in run.of("robot.glance", "robot.motion_started")]
    motions = [(e["t"], e["t"] + float(e.get("duration_s", 0.0))) for e in run.of("robot.motion_started")]
    glances = [(e["t"], e["t"] + max(float(e.get("hold_s", 1.0)), 1.0) + 0.4) for e in run.of("robot.glance")]
    for e in gestures:
        t, length = e["t"], GESTURE_S.get(e.get("gesture", ""), 0.7)
        hit = next((k for s, k in starts if t - 0.05 <= s < t + length - 0.1), None)
        in_motion = any(a < t < b - 0.1 for a, b in motions)
        in_glance = any(a < t < b for a, b in glances)
        if hit or in_motion or in_glance:
            what = "감정 모션" if in_motion or hit == "robot.motion_started" else "힐끗보기"
            c.misses.append(miss(run, t, f"{e.get('gesture')} + {what}"))
    c.ok = not c.misses
    c.result = f"{len(gestures)}번 중 {len(c.misses)}번 겹침"
    return c


def check_thinking(run: Run) -> Check:
    c = Check("thinking", "생각 자세가 뜻대로인가",
              f"보이면 {THINKING_MIN_S} s 이상 (움찔 아님), 생각한 뒤 반드시 대답 (결제 처리 중 자세는 제외)")
    postures = run.of("robot.posture")
    processing = {round(e["t"], 1) for e in run.of("act") if e.get("posture") == "thinking"}
    # 감정 모션도 대답이다: 추천은 Aha!로 시작하고 말은 present 키프레임(1.7 s 뒤)에 나온다 (11/30 21:46 오탐)
    says = [e["t"] for e in run.of("say", "robot.motion_started")]
    speech_starts = [e["t"] for e in run.of("speech.start")]
    shown = 0
    for i, e in enumerate(postures):
        if e.get("posture") != "thinking" or round(e["t"], 1) in processing:
            continue
        shown += 1
        t = e["t"]
        end = postures[i + 1]["t"] if i + 1 < len(postures) else t + 4.0
        resumed = any(t <= s <= end for s in speech_starts)   # 손님이 다시 말을 꺼냄: 듣기 자세로 바뀌는 게 맞다
        if end - t < THINKING_MIN_S and not resumed:
            c.misses.append(miss(run, t, f"생각 자세 {end - t:.2f} s만에 바뀜 (움찔)"))
        elif end - t > THINKING_SILENT_S and not resumed and not any(t <= s <= end + 0.3 for s in says):
            c.misses.append(miss(run, t, f"생각 자세 {end - t:.1f} s 뒤 대답 없이 돌아감"))
    if not shown:
        c.result = "생각 자세 없음"
        return c
    c.ok = not c.misses
    c.result = f"{shown}번 중 {len(c.misses)}번 문제"
    return c


def _moves(t: np.ndarray, v: np.ndarray, min_deg: float = HUNT_MOVE_DEG) -> list[tuple[float, float, float, float]]:
    """연속으로 움직인 구간 (시작 시각, 시작 값, 끝 시각, 끝 값) 중 min_deg보다 큰 것."""
    out, k = [], 0
    while k < len(t) - 1:
        if abs(v[k + 1] - v[k]) > 0.15:
            s = k
            while k < len(t) - 1 and abs(v[k + 1] - v[k]) > 0.05:
                k += 1
            if abs(v[k] - v[s]) > min_deg:
                out.append((float(t[s]), float(v[s]), float(t[k]), float(v[k])))
        k += 1
    return out


def still_windows(run: Run) -> list[tuple[float, float]]:
    """손님이 보이고(ENGAGED) 시선이 손님인데 로봇이 아무 신호도 내지 않은 구간."""
    out: list[tuple[float, float]] = []
    human, state, gaze, last, busy = "ABSENT", "IDLE", "wander", None, 0.0
    for e in run.events:
        k, t = e["kind"], e["t"]
        if k in BREAKS or (k == "human.state" and e.get("state") != human) or k == "fsm.state" or \
                (k == "act" and e.get("gaze") and e.get("gaze") != gaze):
            if last is not None and human == "ENGAGED" and state != "IDLE" and gaze == "user":
                a, b = max(last + SETTLE_S, busy), t - 0.2
                if b - a >= STILL_MIN_S:
                    out.append((a, b))
            last = t
            # 신호가 실제로 끝나는 때: 감정 모션·힐끗보기는 이벤트 뒤에도 몇 초 이어지고, 끝나면 손님 쪽으로 돌아온다
            if k == "robot.motion_started":
                busy = max(busy, t + float(e.get("duration_s", 3.0)) + SETTLE_S)
            elif k in ("robot.glance", "joint_attention"):
                busy = max(busy, t + max(float(e.get("hold_s", 1.0)), 1.0) + 0.5 + SETTLE_S)
        if k == "human.state":
            human = e.get("state", human)
        elif k == "fsm.state":
            state = e.get("state", state)
        elif k == "act" and e.get("gaze"):
            gaze = e["gaze"]
    return out


def check_hunting(run: Run) -> Check:
    c = Check("still_hunting", "가만히 있는 손님 앞에서 고개가 멈춰 있는가",
              f"{STILL_MIN_S:.0f} s 넘게 신호가 없는 구간에서 {HUNT_MOVE_DEG:.0f}° 넘는 다시 겨눔 10 s당 ≤ {HUNT_RATE_MAX:.0f}번, "
              f"{HUNT_GAP_S} s 안에 반대로 다시 겨눔(오감) 0번")
    if run.cmd is None:
        c.result = "측정 없음"
        return c
    wins = still_windows(run)
    if not wins:
        c.result = "가만히 보는 구간 없음"
        return c
    g = run.cmd["gaze"]
    total_s, total_moves, reversals = 0.0, 0, 0
    for a, b in wins:
        m = g & (run.cmd["t"] >= a) & (run.cmd["t"] <= b)
        t = run.cmd["t"][m]
        moves = sorted(_moves(t, run.cmd["yaw"][m]) + _moves(t, run.cmd["pitch"][m]))
        total_s += b - a
        total_moves += len(moves)
        rev = sum(1 for (s1, h1, e1, r1), (s2, h2, e2, r2) in zip(moves, moves[1:])
                  if s2 - e1 < HUNT_GAP_S and (r1 - h1) * (r2 - h2) < 0)
        reversals += rev
        if len(moves) / (b - a) * 10 > HUNT_RATE_MAX or rev:
            c.misses.append(miss(run, a, f"{b - a:.1f} s 동안 다시 겨눔 {len(moves)}번, 오감 {rev}번"))
    rate = total_moves / total_s * 10
    c.ok = rate <= HUNT_RATE_MAX and reversals == 0
    c.result = f"구간 {len(wins)}개 {total_s:.0f} s, 10 s당 {rate:.1f}번, 오감 {reversals}번"
    return c


def check_gain(run: Run) -> Check:
    c = Check("reaim_gain", "다시 겨눌 때 손님을 지나치지 않는가",
              f"바로 반대로 다시 겨눈 쌍에서 계산한 지나침 배율 중앙값 {GAIN_OK[0]}–{GAIN_OK[1]} (1이 정확, 2면 좌우로 계속 오감)")
    if run.cmd is None:
        c.result = "측정 없음"
        return c
    busy = [(e["t"] - 0.1, e["t"] + float(e.get("hold_s", 1.0)) + 1.0) for e in run.of("robot.glance")]
    busy += [(e["t"], e["t"] + float(e.get("duration_s", 3.0)) + 0.5) for e in run.of("robot.motion_started")]
    # 끄덕임(아래→위)·자세 바꿈(생각 자세 옆으로 8° → 되돌림)도 '오감'처럼 보인다: 다시 겨눔만 센다
    busy += [(e["t"] - 0.2, e["t"] + GESTURE_S.get(e.get("gesture", ""), 0.9) + 0.4) for e in run.of("robot.gesture")]
    busy += [(e["t"] - 0.2, e["t"] + 1.2) for e in run.of("robot.posture")]
    busy += [(e["t"], e["t"] + 1.0) for e in run.of("robot.motion_bored_end")]   # 지루함이 풀리며 고개를 드는 것
    g = run.cmd["gaze"]
    t = run.cmd["t"][g]
    gains: list[float] = []
    for key in ("yaw", "pitch"):
        moves = _moves(t, run.cmd[key][g])
        for (s1, h1, e1, r1), (s2, h2, e2, r2) in zip(moves, moves[1:]):
            if any(a <= s1 <= b or a <= s2 <= b for a, b in busy):
                continue
            if s2 - e1 < HUNT_GAP_S and (r1 - h1) * (r2 - h2) < 0 and abs(r1 - h1) > 5.0:
                gains.append(1.0 + (r1 - r2) / (r1 - h1))
    if len(gains) < 3:
        c.ok = True
        c.result = f"오간 쌍 {len(gains)}개 (판단할 만큼 없음 = 좋음)"
        return c
    med = statistics.median(gains)
    c.ok = GAIN_OK[0] <= med <= GAIN_OK[1]
    c.result = f"오간 쌍 {len(gains)}개, 배율 중앙값 {med:.2f}"
    if not c.ok:
        c.misses.append({"t": None, "what": f"배율 {med:.2f}: 카메라 초점거리([vision] camera_focal_scale)를 확인",
                         "context": ""})
    return c


def check_glances(run: Run) -> Check:
    c = Check("glance", "힐끗보기가 보이고 말과 맞는가",
              f"실제로 {GLANCE_MIN_DEG:.0f}° 이상 돎, 끄덕임이 없으면 말보다 {GLANCE_LEAD_S[0]}–{GLANCE_LEAD_S[1]} s 먼저, "
              "끄덕임이 있으면 끄덕임이 끝난 뒤")
    glances = run.of("robot.glance")
    if not glances:
        c.result = "힐끗보기 없음"
        return c
    acts = [e for e in run.of("act") if e.get("glance")]
    says = run.of("say")
    gestures = run.of("robot.gesture")
    seen = 0
    for e in glances:
        t = e["t"]
        if run.meas is not None:
            y0, p0 = at(run.meas, "yaw", t), at(run.meas, "pitch", t)
            seg_y = window(run.meas, "yaw", t, t + 1.2)
            seg_p = window(run.meas, "pitch", t, t + 1.2)
            if len(seg_y):
                turn = max(float(np.abs(seg_y - y0).max()), float(np.abs(seg_p - p0).max()))
                seen += 1
                if turn < GLANCE_MIN_DEG:
                    c.misses.append(miss(run, t, f"{e.get('target')} 힐끗보기 {turn:.0f}°만 돎"))
        act = next((a for a in reversed(acts) if a["t"] <= t + 0.01 and t - a["t"] < GESTURE_S["approve"] + 0.5), None)
        if act is None or not act.get("say"):
            continue                                   # 터치·따라 보기 힐끗: 말과 묶이지 않음
        # 끄덕임은 감정 모션·힐끗보기가 끝날 때까지 미뤄질 수 있다 (BehaviorManager._gesture)
        nod = next((g for g in reversed(gestures) if act["t"] - 0.2 <= g["t"] <= t + 0.05), None)
        say = next((s for s in says if s["t"] >= act["t"] - 0.01 and s.get("key") == act["say"]), None)
        if nod is not None:
            end = nod["t"] + GESTURE_S.get(nod.get("gesture", ""), 0.7)
            if t < end - 0.1:
                c.misses.append(miss(run, t, "끄덕임이 끝나기 전에 힐끗보기"))
        elif say is not None:
            lead = say["t"] - t
            if not GLANCE_LEAD_S[0] <= lead <= GLANCE_LEAD_S[1]:
                c.misses.append(miss(run, t, f"힐끗보기와 말 차이 {lead:+.2f} s"))
    c.ok = not c.misses
    c.result = f"{len(glances)}번 중 {len(c.misses)}번 문제" + ("" if seen else " (측정 없음: 타이밍만)")
    return c


def check_emotions(run: Run) -> Check:
    c = Check("emotion", "감정 모션이 끝까지, 말과 맞게 나오는가",
              f"다음 모션·멈춤에 끊기지 않음, 키프레임(Aha!=present 등)과 말 시작 차이 ≤ {SYNC_MAX_S} s")
    starts = run.of("robot.motion_started")
    if not starts:
        c.result = "감정 모션 없음"
        return c
    cuts = run.of("robot.motion_started", "robot.motion_stop")
    labels = run.of("robot.motion_label")
    says = run.of("say")
    acts = run.of("act")
    for i, e in enumerate(starts):
        t, dur = e["t"], float(e.get("duration_s", 0.0))
        name = str(e.get("key", "")).split(":")[0]
        nxt = next((x for x in cuts if t < x["t"] < t + dur - 0.3), None)
        if nxt is not None:
            c.misses.append(miss(run, t, f"{name} {nxt['t'] - t:.1f}/{dur:.1f} s에서 끊김"))
        label = SYNC_LABELS.get(name)
        lab = next((x for x in labels if x.get("label") == label and t <= x["t"] <= t + dur), None)
        # 그 모션을 낸 액트의 말만 비교한다 (그 사이에 다른 액트의 말이 끼면 잘못 불합격이 됐다)
        act = next((a for a in reversed(acts) if a.get("motion") == name and t - 0.6 <= a["t"] <= t + 0.05), None)
        key = act.get("say") if act else None
        say = next((s for s in says if s.get("key") == key and t - 0.5 <= s["t"] <= t + dur), None) if key else None
        if lab is not None and say is not None and abs(say["t"] - lab["t"]) > SYNC_MAX_S:
            c.misses.append(miss(run, t, f"{name}: 말이 '{label}'보다 {say['t'] - lab['t']:+.2f} s"))
    c.ok = not c.misses
    c.result = f"{len(starts)}번 중 {len(c.misses)}번 문제"
    return c


def check_response(run: Run) -> Check:
    c = Check("response", "손님 말에 제때 반응하는가",
              f"말이 끝나고 첫 반응(말·끄덕임·감정 모션)까지 90백분위: 규칙 ≤ {RESPONSE_P90_S['rule']} s, "
              f"LLM ≤ {RESPONSE_P90_S['llm']} s")
    ends = [e["t"] for e in run.of("speech.end")]
    # 추천처럼 Aha! 모션이 먼저 나오고 말은 키프레임에서 시작하는 경우도 반응이 시작된 것으로 본다
    replies = sorted(e["t"] for e in run.of("say", "robot.gesture", "robot.motion_started"))
    llm_texts = {e.get("text") for e in run.of("nlu") if e.get("source") == "llm"}
    lat: dict[str, list[float]] = {"rule": [], "llm": []}
    ignored = 0
    for u in run.of("speech.utterance"):
        te = max((t for t in ends if t <= u["t"] and u["t"] - t < 3.0), default=None)
        if te is None:
            continue
        r = next((t for t in replies if u["t"] - 0.01 <= t <= u["t"] + 3.0), None)
        if r is None:
            ignored += 1
            continue
        kind = "llm" if u.get("text") in llm_texts else "rule"
        lat[kind].append(r - te)
        if r - te > RESPONSE_P90_S[kind]:
            c.misses.append(miss(run, u["t"], f"{kind} 반응 {r - te:.2f} s"))
    parts, ok = [], True
    for kind, xs in lat.items():
        if xs:
            p90 = float(np.percentile(xs, 90))
            ok = ok and p90 <= RESPONSE_P90_S[kind]
            parts.append(f"{'규칙' if kind == 'rule' else 'LLM'} {len(xs)}번 중앙값 {statistics.median(xs):.2f} s·90% {p90:.2f} s")
    if not parts:
        c.result = "손님 말 없음"
        return c
    c.ok = ok
    # 어디서 시간이 드나: 음성 인식·LLM (말이 끝났다고 확정하기까지의 조용한 0.5–0.8 s는 이 앞에 따로 있다)
    asr = [float(u["asr_ms"]) / 1000.0 for u in run.of("speech.utterance") if u.get("asr_ms") is not None]
    llm = [float(e["ms"]) / 1000.0 for e in run.of("nlu.llm") if e.get("ms") is not None]
    if asr:
        parts.append(f"인식 중앙값 {statistics.median(asr):.2f} s")
    if llm:
        parts.append(f"LLM 중앙값 {statistics.median(llm):.2f} s·최대 {max(llm):.2f} s")
    c.result = ", ".join(parts) + (f", 대답 안 한 말 {ignored}번" if ignored else "")
    return c


def _speech_segments(run: Run) -> list[tuple[float, float]]:
    """손님이 말한 구간 (VAD speech.start → speech.end)."""
    segs: list[tuple[float, float]] = []
    start = None
    for e in run.of("speech.start", "speech.end"):
        if e["kind"] == "speech.start":
            start = e["t"]
        elif start is not None:
            segs.append((start, e["t"]))
            start = None
    return segs


def check_interrupt(run: Run) -> Check:
    c = Check("interrupt", "손님이 말하는 중에 로봇이 재촉하지 않는가",
              "손님이 말하는 중(VAD)에 시작한 재촉(무반응이라 다시 묻기·카드 재안내·이어서 할지 묻기) 0번")
    segs = _speech_segments(run)
    if not segs:
        c.result = "손님 말 없음"
        return c
    nudges = [e["t"] for e in run.of("human.state") if e.get("state") == "NO_RESPONSE"]
    nudges += [e["t"] for e in run.of("act") if e.get("act") in ("pay_repeat", "resume_prompt")]
    says = [e["t"] for e in run.of("say")]
    count = 0
    for t in sorted(nudges):
        if not any(t - 0.01 <= s <= t + 0.5 for s in says):
            continue  # 말로 재촉하지 않음
        if any(a < t < b for a, b in segs):
            count += 1
            c.misses.append(miss(run, t, "손님이 말하는 중에 다시 물음"))
    c.ok = count == 0
    c.result = f"재촉 {sum(1 for t in nudges if any(t - 0.01 <= s <= t + 0.5 for s in says))}번 중 말하는 중 {count}번"
    return c


def _mic_from_speech_log(folder: Path) -> tuple[float, float, int] | None:
    """audio.stats가 없는 예전 기록: speech_events.jsonl의 audio.gap(받은 소리 위치·시각)으로 빠진 소리를 계산."""
    path = folder / "speech_events.jsonl"
    if not path.is_file():
        return None
    gaps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if '"audio.gap"' in line:
            try:
                gaps.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if len(gaps) < 2:
        return (0.0, 0.0, len(gaps))
    a, b = gaps[0], gaps[-1]
    wall = float(b["t"]) - float(a["t"])
    got = (int(b["at_index"]) - int(a["at_index"])) / 16000.0
    return (max(0.0, wall - got), wall, len(gaps))


def check_mic(run: Run) -> Check:
    c = Check("mic_audio", "마이크 소리가 끊기지 않았나",
              f"Wi-Fi로 빠진 마이크 소리 ≤ {MIC_LOST_MAX * 100:.0f}% (빠지면 낱말 중간이 사라져 음성 인식이 틀린다)")
    stats = run.of("audio.stats")
    if stats:
        last = stats[-1]
        lost, wall, gaps = float(last.get("mic_lost_s", 0.0)), float(last.get("mic_wall_s", 0.0)), int(last.get("mic_gaps", 0))
    else:
        got = _mic_from_speech_log(run.folder)
        if got is None:
            c.result = "기록 없음"
            return c
        lost, wall, gaps = got
    if wall <= 0:
        c.ok = True
        c.result = f"끊김 {gaps}번"
        return c
    frac = lost / wall
    c.ok = frac <= MIC_LOST_MAX
    c.result = f"{wall:.0f} s 중 {lost:.1f} s 빠짐 ({frac * 100:.1f}%), 끊김 {gaps}번"
    if not c.ok:
        c.misses.append({"t": None, "what": f"마이크 소리 {frac * 100:.1f}% 빠짐: Wi-Fi 확인", "context": ""})
    return c


def check_postures(run: Run) -> Check:
    c = Check("posture", "자세가 흔들림 없이 구별되는가",
              f"자세를 바꿀 때 고개 갸웃 > {ROCK_DEG:.0f}° 1분에 ≤ {ROCK_PER_MIN:.0f}번 ('헷갈려요' 제외), 실측 안테나로 "
              f"듣기가 기본보다 ≥ {LISTEN_RAISE_DEG:.0f}° 더 서고 생각은 좌우 차이 ≥ {THINK_ASYM_DEG:.0f}°")
    postures = run.of("robot.posture")
    if run.meas is None or not postures:
        c.result = "측정 없음" if run.meas is None else "자세 바뀜 없음"
        return c
    rocks = 0
    prev = "neutral"
    # 감정 모션(Aha! 등)이 도는 동안의 갸웃은 모션의 일부: 자세 흔들로 세지 않는다 (11/30 23:44 오탐: 추천 때마다 4–5°)
    motions = [(e["t"], e["t"] + float(e.get("duration_s", 0.0)) + 0.4) for e in run.of("robot.motion_started")]
    for e in postures:
        name, t = e.get("posture", ""), e["t"]
        in_motion = any(a - 0.2 <= t <= b for a, b in motions)
        if "tilt" not in (name, prev) and not in_motion:
            seg = window(run.meas, "roll", t, t + 1.0)
            if len(seg) >= 3 and float(np.abs(seg - seg[0]).max()) > ROCK_DEG:
                rocks += 1
                if rocks <= 5:
                    c.misses.append(miss(run, t, f"{prev} → {name}: 고개 {float(np.abs(seg - seg[0]).max()):.0f}° 갸웃"))
        prev = name
    per_min = rocks / max(run.span, 1.0) * 60.0
    parts = [f"갸웃 흔들 1분에 {per_min:.1f}번"]
    ok = per_min <= ROCK_PER_MIN
    if run.ant is not None:
        # 자세마다 0.8 s 뒤 안테나 (세움 = 오른쪽 +, 왼쪽 −). 기본 자세의 값을 쉬는 자리로 본다
        held: dict[str, list[tuple[float, float]]] = {}
        for i, e in enumerate(postures):
            end = postures[i + 1]["t"] if i + 1 < len(postures) else e["t"] + 3.0
            if end - e["t"] >= 0.9:
                tm = e["t"] + 0.8
                held.setdefault(e.get("posture", ""), []).append((at(run.ant, "right", tm), at(run.ant, "left", tm)))
        med = {k: (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))) for k, vs in held.items()}
        if "neutral" in med:
            r0, l0 = med["neutral"]
            if "listening" in med:
                rr, ll = med["listening"]
                raise_deg = ((rr - r0) + (l0 - ll)) / 2.0
                parts.append(f"듣기 안테나 +{raise_deg:.0f}°")
                if raise_deg < LISTEN_RAISE_DEG:
                    ok = False
                    c.misses.append({"t": None, "what": f"듣기 자세 안테나가 기본보다 {raise_deg:.0f}°만 더 섬", "context": ""})
            if "thinking" in med:
                rr, ll = med["thinking"]
                asym = abs((rr - r0) - (l0 - ll))
                parts.append(f"생각 안테나 좌우 차이 {asym:.0f}°")
                if asym < THINK_ASYM_DEG:
                    ok = False
                    c.misses.append({"t": None, "what": f"생각 자세 안테나 좌우 차이 {asym:.0f}°", "context": ""})
    c.ok = ok
    c.result = ", ".join(parts)
    return c


def _wander_windows(run: Run) -> list[tuple[float, float]]:
    """시선 목표가 둘러보기인 구간 (힐끗보기·감정 모션과 그 뒤 1 s, 둘러보기로 바뀐 뒤 1 s는 뺌)."""
    wins: list[tuple[float, float]] = []
    cur, start = None, None
    for e in run.events:
        k = e["kind"]
        if k == "act" and e.get("gaze"):
            g = e["gaze"]
            if g == "wander" and cur != "wander":
                start = e["t"] + 1.0
            elif g != "wander" and cur == "wander" and start is not None:
                wins.append((start, e["t"]))
                start = None
            cur = g
        elif k in ("robot.motion_started", "robot.glance") and cur == "wander" and start is not None:
            wins.append((start, e["t"]))
            start = e["t"] + float(e.get("duration_s", e.get("hold_s", 2.0))) + 1.0
    if cur == "wander" and start is not None and run.events:
        wins.append((start, run.events[-1]["t"]))
    return [(a, b) for a, b in wins if b - a >= 3.0]


def check_wander(run: Run) -> Check:
    c = Check("wander_smooth", "둘러보기·지루함이 덜덜·멈칫 없이 움직이는가",
              f"둘러보기 명령이 1–10°/s(모터가 멈칫하는 속도)로 기어가는 시간 ≤ {WANDER_CREEP_MAX * 100:.0f}%, "
              f"0.3 s 창에서 실제 머리가 명령의 25%도 못 움직인 비율 ≤ {WANDER_STALL_MAX * 100:.0f}%")
    if run.cmd is None:
        c.result = "측정 없음"
        return c
    wins = _wander_windows(run)
    if not wins:
        c.result = "둘러보기 없음"
        return c
    creep = total = stalls = n = 0
    secs = 0.0
    ct, cy_all = run.cmd["t"][run.cmd["gaze"]], run.cmd["yaw"][run.cmd["gaze"]]
    for a, b in wins:
        grid = np.arange(a, b, 0.02)
        m = (ct >= a - 0.5) & (ct <= b + 0.5)
        if len(grid) < 50 or m.sum() < 20:
            continue
        secs += b - a
        cy = np.interp(grid, ct[m], cy_all[m])
        v = np.abs(np.diff(cy)) / 0.02
        creep += int(np.sum((v > 1.0) & (v < 10.0)))
        total += len(v)
        if run.meas is not None:
            my = np.interp(grid + MEAS_LAG_S, run.meas["t"], run.meas["yaw"])
            for i in range(0, len(grid) - 15, 15):
                dc = cy[i + 15] - cy[i]
                if abs(dc) > 0.3:
                    n += 1
                    if (my[i + 15] - my[i]) * np.sign(dc) < 0.25 * abs(dc):
                        stalls += 1
    if not total:
        c.result = "둘러보기 없음"
        return c
    cr = creep / total
    st = stalls / n if n else 0.0
    judged = n >= WANDER_MIN_WINDOWS
    c.ok = cr <= WANDER_CREEP_MAX and (not judged or st <= WANDER_STALL_MAX)
    c.result = f"둘러보기 {secs:.0f} s, 1–10°/s 명령 {cr * 100:.0f}%" + (
        f", 멈칫 {st * 100:.0f}% ({stalls}/{n}{'' if judged else ', 판단하기엔 적음'})" if n else ", 실측 없음")
    if cr > WANDER_CREEP_MAX:
        c.misses.append({"t": None, "what": f"둘러보기 명령의 {cr * 100:.0f}%가 1–10°/s로 기어감", "context": ""})
    if judged and st > WANDER_STALL_MAX:
        c.misses.append({"t": None, "what": f"실제 머리가 0.3 s 창의 {st * 100:.0f}%에서 멈칫", "context": ""})
    return c


CHECKS = [check_gestures, check_overlap, check_glances, check_thinking, check_postures, check_hunting, check_gain,
          check_emotions, check_response, check_wander, check_interrupt, check_mic]


def audit(folder: Path) -> dict[str, Any]:
    run = load_run(folder)
    checks = [f(run) for f in CHECKS]
    return {"folder": str(folder), "span_s": round(run.span, 1), "measured": run.meas is not None,
            "sessions": len(run.of("session.start")),
            "checks": [{"key": c.key, "title": c.title, "criterion": c.criterion, "result": c.result, "ok": c.ok,
                        "misses": c.misses} for c in checks]}


# ---- 출력 ---------------------------------------------------------------------------------------------
MARK = {True: "통과", False: "불합격", None: "—"}


def to_markdown(r: dict[str, Any]) -> str:
    def no_speech(ctx: str) -> str:
        return ctx.split(" · 손님 ")[0]   # 손님 말은 파일에 남기지 않는다 (git에 올라가는 results/)

    lines = [f"# 모션 검수: `{Path(r['folder']).name}`", "",
             f"기록 {r['span_s']} s, 주문 세션 {r['sessions']}개, 실제 자세 측정 {'있음' if r['measured'] else '없음'}", "",
             "| 항목 | 기준 | 결과 | 판정 |", "|---|---|---|---|"]
    for c in r["checks"]:
        lines.append(f"| {c['title']} | {c['criterion']} | {c['result']} | {MARK[c['ok']]} |")
    misses = [(c["title"], m) for c in r["checks"] for m in c["misses"]]
    if misses:
        lines += ["", "## 불합격 장면 (영상에서 찾아볼 시각)", "", "| 시각 (s) | 항목 | 무엇 | 그때 |", "|---|---|---|---|"]
        for title, m in sorted(misses, key=lambda x: x[1]["t"] if x[1]["t"] is not None else -1):
            t = "—" if m["t"] is None else f"{m['t']:.1f}"
            lines.append(f"| {t} | {title} | {m['what']} | {no_speech(m['context'])} |")
    return "\n".join(lines) + "\n"


def print_report(r: dict[str, Any]) -> None:
    print(f"\n모션 검수: {r['folder']}  ({r['span_s']} s, 세션 {r['sessions']}개, 측정 {'있음' if r['measured'] else '없음'})\n")
    width = max(len(c["title"]) for c in r["checks"])
    for c in r["checks"]:
        print(f"  [{MARK[c['ok']]:^4}] {c['title']:<{width}}  {c['result']}")
    misses = [(c["title"], m) for c in r["checks"] for m in c["misses"]]
    if misses:
        print("\n  불합격 장면 (영상에서 찾아볼 시각):")
        for title, m in sorted(misses, key=lambda x: x[1]["t"] if x[1]["t"] is not None else -1)[:40]:
            t = "    —  " if m["t"] is None else f"{m['t']:7.1f}"
            print(f"  {t} s  {title}: {m['what']}" + (f"  ({m['context']})" if m["context"] else ""))
    print()


def latest_run(logs: Path) -> Path | None:
    runs = sorted((p for p in logs.iterdir() if p.is_dir() and (p / "events.jsonl").is_file()), key=lambda p: p.name)
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", nargs="?", help="세션 폴더 (기본: logs/의 가장 최근)")
    ap.add_argument("--md", help="마크다운 표도 이 파일로 저장")
    args = ap.parse_args()
    folder = Path(args.folder) if args.folder else latest_run(ROOT / "logs")
    if folder is None or not (folder / "events.jsonl").is_file():
        print("events.jsonl이 있는 세션 폴더가 없습니다.")
        return 1
    report = audit(folder)
    print_report(report)
    (folder / "motion_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(to_markdown(report), encoding="utf-8")
        print(f"  마크다운: {args.md}")
    return 0 if all(c["ok"] is not False for c in report["checks"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
