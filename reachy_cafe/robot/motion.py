"""모션 소유자 하나 (IMPLEMENTATION_PLAN.md 5.7절).

`MotionPlayer`는 HW4 `MotionService`를 상속해 그대로 쓰고 세 가지만 더한다.
1. 쉬는 동안의 시선 레이어: 손님 방향(월드 광선)·화면·슬롯·둘러보기를 50 Hz `set_target`으로 스트리밍.
   자세 오프셋(듣기·생각·갸웃 등)과 짧은 제스처(끄덕임·안테나 흔들기)를 그 위에 더한다.
2. 키프레임 라벨 이벤트: YAML head 트랙 라벨(예: Aha!의 `present`)이 시작되는 tick에 "label" 이벤트.
3. 효과음: YAML `sound.at_s`에 맞춰 로봇 스피커(HW4 RobotSpeaker, daemon REST)로 재생.

모든 로봇 명령은 MotionService의 워커 스레드 하나에서만 나간다. 감정 모션이 끝나면 `_last_state`에서 이어서
시선 스트리밍을 하므로, 다음 모션은 HW4의 전이 계획(plan_transition)으로 자연스럽게 이어진다.
`SharedMiniBackend`는 HW4 Backend 프로토콜을 공유 연결 위에서 구현한다 (SdkBackend와 같은 송신·상태 읽기).
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from reachy_mini.vision.look_at import look_at_world_pose
from reachy_motion.backends.base import BackendError, Capabilities, PresentState, check_command
from reachy_motion.backends.sdk import _interpolation_technique, _stamp_state_pushes
from reachy_motion.executor.clock import RealClock
from reachy_motion.library.pose import REST, Pose6, RobotState, pose_from_matrix
from reachy_motion.planner import concat
from reachy_motion.safety.checker import prepare, prepare_timeline
from reachy_motion.service import HandleState, MotionService, Priority, same_state
from reachy_motion.sound import cue_tick, sound_cue

from ..behavior.motion_catalog import GESTURE_S

log = logging.getLogger(__name__)

# 자세: (머리 오프셋, 안테나 오프셋[right, left] rad). 안테나 +right / -left = 세우기 (HW4 antennas_droop의 반대)
POSTURES: dict[str, tuple[Pose6, tuple[float, float]]] = {
    "neutral": (Pose6(), (0.0, 0.0)),
    # 자세의 차이는 안테나로, 고개는 거의 그대로 (11/30 03:16). 예전에는 듣기 = 갸웃 6°·안테나 17°, 생각 = 반대로 갸웃 4°라
    # 차례가 바뀔 때마다(1분에 12번) 고개가 좌우로 흔들흔들했고, 그런데도 듣기와 기본이 구별되지 않았다(측정 차이 6°·17°).
    # 고개 갸웃은 '헷갈려요'(tilt)에만 남긴다
    "listening": (Pose6.from_deg_mm(pitch_deg=-3.0), (0.60, -0.60)),           # 네 차례예요: 안테나 둘 다 34° 세움
    "thinking": (Pose6.from_deg_mm(pitch_deg=-8.0, yaw_deg=6.0), (0.75, 0.15)),  # 생각 중: 위·옆을 보고 안테나 한쪽만 43°, 다른 쪽은 내림
    "perk_up": (Pose6.from_deg_mm(pitch_deg=-4.0, z_mm=5.0), (0.45, -0.45)),
    "tilt": (Pose6.from_deg_mm(roll_deg=12.0), (0.25, 0.05)),
}
# 길이 (s)는 behavior/motion_catalog.py의 GESTURE_S 하나만 쓴다. approve = 메뉴를 고르면 '좋아요' (끄덕임 + 안테나를 잠깐 세움)
GESTURES = GESTURE_S
NOD_PITCH_DEG = 12.0      # 11/30: 8°는 실제 로봇에서 3–4°만 움직였다
# 대기 중 '지루함' 자세 (idle_style = "bored"): 아무도 없이 지루해지면 고개가 조금 숙고 안테나가 처지며, 가끔 천천히 한숨
BORED_PITCH = math.radians(10.0)
BORED_Z = -0.003
BORED_ANT = (-0.45, 0.45)        # 둘 다 처짐 (+right / -left = 세우기의 반대)
# 한숨: 멈춰 있는 동안 고개를 한 번 더 툭 떨궜다(0.5 s) 잠깐 있다가(1.0 s) 든다(0.7 s), 안테나도 더 처짐 (느리면 멈칫)
SIGH_PITCH = math.radians(5.0)
SIGH_Z = -0.004
SIGH_ANT = 0.25
SIGH_DOWN_S, SIGH_HOLD_S, SIGH_UP_S = 0.5, 1.0, 0.7
# 둘러보기 (11/30 20:29): 14 s 사인(최고 5°/s, 지루하면 2.5°/s)으로 천천히 훑었더니 실제 로봇에서 덜덜·멈칫하고 느려 보였다.
# 명령은 매끄러웠고(2차 차분이 한 틱 이동의 1–5%) 저녁의 Wi-Fi 몰림과도 상관이 없었다. 모터가 느린 명령을 못 따라간다:
# 0.3 s 창에서 명령이 1–3°/s면 38%, 3–6°/s면 24%, 6–10°/s면 14%가 멈칫(명령의 25% 미만 움직임), 15°/s 이상이면 1% 이하
# (13개 시연, 지연은 200 ms로 일정) → 사람처럼 '한 곳을 보고 멈춤 → 다음 곳으로 옮김'. 옮길 때는 최소 저크 곡선으로
# 평균 WANDER_SPEED_DPS(최고는 1.875배), 멈춰 있을 때는 모터도 가만히 있다
WANDER_AMP_DEG = 20.0
WANDER_SPEED_DPS = 22.0
WANDER_HOLD_S = (1.2, 2.6)
BORED_WANDER_AMP_DEG = 11.0     # 지루하면 덜 둘러보고 (폭 절반), 오래 멈춰 있는다. 옮기는 속도는 멈칫하지 않게 15°/s 넘게
BORED_WANDER_SPEED_DPS = 16.0
BORED_HOLD_S = (2.8, 4.6)


def min_jerk(k: float) -> float:
    """0–1 → 0–1, 처음과 끝의 속도·가속도가 0 (사람 고개 돌림에 가까운 곡선)."""
    k = min(1.0, max(0.0, k))
    return k * k * k * (10.0 - 15.0 * k + 6.0 * k * k)
APPROVE_PITCH_DEG = 10.0

# 시선 레이어가 보내는 최종 자세의 범위. HW4 safety/policy.py(roll·pitch 40°, 상대 yaw 60°, x -15..25 mm,
# y ±40 mm, z -40..24 mm, 안테나 3.05 rad)보다 안쪽으로 잡았다. 감정 모션은 HW4 checker가 따로 검사한다.
ENVELOPE = {"roll": math.radians(25.0), "pitch": math.radians(35.0), "yaw": math.radians(55.0),
            "x": (-0.010, 0.020), "y": (-0.030, 0.030), "z": (-0.030, 0.015), "antenna": 2.8}


def clamp_state(state: RobotState) -> RobotState:
    h = state.head
    r, p, y = ENVELOPE["roll"], ENVELOPE["pitch"], ENVELOPE["yaw"]
    head = Pose6(x=min(max(h.x, ENVELOPE["x"][0]), ENVELOPE["x"][1]),
                 y=min(max(h.y, ENVELOPE["y"][0]), ENVELOPE["y"][1]),
                 z=min(max(h.z, ENVELOPE["z"][0]), ENVELOPE["z"][1]),
                 roll=min(max(h.roll, -r), r), pitch=min(max(h.pitch, -p), p), yaw=min(max(h.yaw, -y), y))
    a = ENVELOPE["antenna"]
    antennas = (min(max(state.antennas[0], -a), a), min(max(state.antennas[1], -a), a))
    return RobotState(head=head, antennas=antennas, body_yaw=state.body_yaw)


class JointGuard:
    """시선 레이어 목표를 HW4 안전 검사기와 같은 기준으로 관절 공간에서 확인한다.

    각도 범위(ENVELOPE)만으로는 부족하다: 좌우 45° + 아래 25°(카드 슬롯 쪽)에서 Stewart 관절 여유가 10.2°로
    HW4 정책 한계(10°)에 닿고, 여기에 끄덕임·perk_up이 더해지면 넘는다 (tests/test_motion_safety.py).
    그래서 daemon과 같은 IK(AnalyticalKinematics, automatic_body_yaw)와 SDK URDF 한계로 여유를 계산하고,
    부족하면 정면(중립) 쪽으로 줄여 안전한 가장 가까운 자세를 찾는다. IK 1회 약 6 µs.
    """

    def __init__(self, min_margin_deg: float = 14.0, max_auto_body_shift_deg: float = 2.0):
        from reachy_motion.analysis.goto_replay import ik_joints, new_kinematics
        from reachy_motion.analysis.limits import urdf_joint_limits
        from reachy_motion.safety.checker import STEWART_NAMES

        self._ik = ik_joints
        self._kin = new_kinematics()
        limits = urdf_joint_limits()
        self._lo = np.array([limits[n][0] for n in STEWART_NAMES])
        self._hi = np.array([limits[n][1] for n in STEWART_NAMES])
        self.min_margin = math.radians(min_margin_deg)
        self.max_shift = math.radians(max_auto_body_shift_deg)
        self.projections = 0

    def margin_deg(self, state: RobotState) -> float:
        """가장 가까운 Stewart 관절 한계까지 여유 (도). IK 불가면 -inf."""
        joints = self._ik(self._kin, state.head.matrix(), float(state.body_yaw))
        if not np.all(np.isfinite(joints)):
            return -math.inf
        q = joints[1:7]
        return math.degrees(float(np.min(np.minimum(q - self._lo, self._hi - q))))

    def ok(self, state: RobotState) -> bool:
        joints = self._ik(self._kin, state.head.matrix(), float(state.body_yaw))
        if not np.all(np.isfinite(joints)):
            return False
        q = joints[1:7]
        if float(np.min(np.minimum(q - self._lo, self._hi - q))) < self.min_margin:
            return False
        return abs(float(joints[0]) - float(state.body_yaw)) <= self.max_shift  # 자동 몸통 회전이 끼어들지 않게

    def project(self, state: RobotState, anchor: RobotState | None = None) -> RobotState:
        """state가 안전하면 그대로, 아니면 anchor(기본: 정면) 쪽으로 머리 자세를 줄인 가장 먼 안전한 자세."""
        if self.ok(state):
            return state
        self.projections += 1
        base = (anchor.head if anchor is not None else Pose6()).as_array()
        goal = state.head.as_array()
        lo, hi = 0.0, 1.0
        for _ in range(10):  # 이분 탐색: 1/1024 정밀도
            mid = (lo + hi) / 2.0
            cand = RobotState(head=Pose6.from_array(base + mid * (goal - base)), antennas=state.antennas,
                              body_yaw=state.body_yaw)
            if self.ok(cand):
                lo = mid
            else:
                hi = mid
        return RobotState(head=Pose6.from_array(base + lo * (goal - base)), antennas=state.antennas,
                          body_yaw=state.body_yaw)


class SharedMiniBackend:
    """HW4 Backend 프로토콜 (backends/base.py) over 공유 ReachyMini. 연결의 주인은 RobotLink."""

    name = "robot"
    data_kind = "measured"

    def __init__(self, mini: Any, push_timeout_s: float = 2.0):
        self.capabilities = Capabilities(torque_control=False, real_hardware=True)
        self._mini = mini
        self._clock = RealClock()
        self._stamps: Any = None
        self.push_timeout_s = push_timeout_s
        self.recorder: Any = None  # MotionRecorder: 보낸 명령을 기록 (logs/<세션>/motion_cmd.csv)

    def connect(self) -> None:
        # SdkBackend와 같은 방식: daemon 상태 push가 도착한 시각을 기록 (present()의 t_ns)
        self._stamps = _stamp_state_pushes(self._mini.client, self._clock)

    def close(self) -> None:
        self._stamps = None

    def set_target(self, head: np.ndarray, antennas: Sequence[float], body_yaw: float) -> None:
        h, a, b = check_command(head, antennas, body_yaw)
        try:
            self._mini.set_target(head=h, antennas=[a[0], a[1]], body_yaw=float(b))
        except Exception as exc:
            raise BackendError(f"set_target failed: {exc}") from exc
        if self.recorder is not None:
            self.recorder.command("set", h, a, b)

    def goto_target(self, head: np.ndarray, antennas: Sequence[float], body_yaw: float, duration: float,
                    method: str) -> None:
        h, a, b = check_command(head, antennas, body_yaw)
        self._mini.goto_target(head=h, antennas=[a[0], a[1]], duration=float(duration),
                               method=_interpolation_technique(method), body_yaw=float(b))
        if self.recorder is not None:
            self.recorder.command("goto", h, a, b, duration=float(duration))

    def present(self) -> PresentState:
        stamps = self._stamps
        if stamps is None or not stamps.ready.wait(self.push_timeout_s):
            raise BackendError(f"no state push from the daemon within {self.push_timeout_s:g} s")
        try:
            with stamps.lock:
                t_ns = stamps.joints_ns
                head = np.asarray(self._mini.get_current_head_pose(), dtype=np.float64).reshape(4, 4)
                head_joints, antennas = self._mini.get_current_joint_positions()
            joints = np.asarray(head_joints, dtype=np.float64).reshape(7)
        except Exception as exc:
            raise BackendError(f"present state unavailable: {exc}") from exc
        return PresentState(t_ns=int(t_ns), head=head, antennas=(float(antennas[0]), float(antennas[1])),
                            body_yaw=float(joints[0]), joints=joints, data_kind=self.data_kind)


class MotionPlayer(MotionService):
    def __init__(self, backend: Any, library: Any = None, motion_cfg: dict[str, Any] | None = None,
                 screen_point: Sequence[float] = (0.20, 0.22, -0.12), slot_point: Sequence[float] = (0.22, 0.20, -0.28),
                 sound_player: Callable[[str], Any] | None = None):
        cfg = motion_cfg or {}
        # 감정 모션 앞에 붙는 전이(지금 자세 → 모션 시작 자세) 속도 상한. HW4 기본값(회전 60°/s, 최소 0.5 s)으로는
        # 카드 슬롯을 보던 자세에서 Success까지 1.7 s가 걸려 결제 완료 화면이 늦게 떴다 (MuJoCo 점검).
        # 빨라진 전이도 매번 HW4 prepare_timeline이 정책(관절 속도 등)으로 검사한다 (tests/test_motion_safety.py).
        # 몸통 상한(HW4 기본 45°/s)도 올린다: 시선을 따라 28° 돌아간 몸통을 되돌리느라 전이가 1.2 s로 늘었다.
        caps = {"max_rot_dps": float(cfg.get("transition_max_rot_dps", 150.0)),
                "max_antenna_dps": float(cfg.get("transition_max_antenna_dps", 360.0)),
                "max_body_dps": float(cfg.get("transition_max_body_dps", 90.0)),
                "min_s": float(cfg.get("transition_min_s", 0.3))}
        super().__init__(backend, library=library, rate_hz=50.0, transition_caps=caps)
        self.gaze_rate_hz = float(cfg.get("gaze_rate_hz", 50.0))
        self.max_speed = math.radians(float(cfg.get("gaze_max_speed_dps", 120.0)))
        # 대기 중 지루함 (11/30 20:13): HW4 Boredom 클립은 움직이고 멈추기를 되풀이해(동작마다 0.2–0.9 s 멈춤) 뚝뚝 끊겨
        # 보였고, 앞 4 s가 좌우를 둘러보는 동작이라 지루하다기보다 뭔가를 찾는 것 같았다. 사람이 와서 잘리면 고개가 0.2 s 만에
        # 24° 튀었다 → 클립 대신 자세로 천천히: 고개가 조금 숙고 안테나가 처지며 둘러보기가 작아지고, 가끔 한숨. 사람이 오면
        # 부드럽게 풀린다 (그 대비가 '반가워요'로 읽힌다). "clip"이면 예전처럼 HW4 Boredom
        self.idle_style = str(cfg.get("idle_style", "bored"))
        self.bored_in_s = float(cfg.get("bored_in_s", 1.2))
        self.bored_out_s = float(cfg.get("bored_out_s", 0.6))
        self._bored_since: float | None = None
        self._bored_out: tuple[float, float] | None = None  # (풀리기 시작한 시각, 그때의 세기)
        # 감정 모션이 끝나거나 잘린 뒤 시선 레이어가 이어받을 때 처음 resume_ease_s 동안은 천천히 (예전: 120°/s로 휙)
        self.resume_ease_s = float(cfg.get("resume_ease_s", 1.0))
        self._resume_t = -1e9
        self.smoothing = float(cfg.get("gaze_smoothing", 0.25))
        self.yaw_limit = math.radians(float(cfg.get("gaze_yaw_limit_deg", 45.0)))
        self.pitch_limit = math.radians(float(cfg.get("gaze_pitch_limit_deg", 25.0)))
        self.ray_timeout = float(cfg.get("user_ray_timeout_s", 1.0))
        self.keepalive = float(cfg.get("keepalive_s", 0.5))
        # 명령 → 실제 머리 움직임 지연 (HW4 실측 약 0.19 s). 라벨을 이만큼 늦게 내 화면·음성이 '보이는' 동작과 맞게 한다
        self.label_delay = float(cfg.get("label_delay_s", 0.1))
        self.sound_offset_ms = float(cfg.get("sound_offset_ms", 0.0))
        self.sound_player = sound_player
        self.guard = JointGuard(float(cfg.get("gaze_min_joint_margin_deg", 18.0)))
        # 시선이 옆으로 많이 가면 몸통도 같이 돌린다. 몸통을 0°에 두고 머리만 40° 넘게 돌린 채 숙이면(화면·슬롯 보기)
        # 머리 껍데기가 몸통 윗면에 닿는다: SDK MJCF 충돌 형상으로 잰 최소 간격 -0.6 mm (HW4 모션은 정면에서 3.8 mm 이상).
        # 데드밴드보다 큰 시선 yaw의 이 비율만큼 몸통이 돈다 (0이면 예전처럼 머리만). 손님 얼굴의 작은 흔들림에는 몸통이 안 움직인다.
        self.body_follow = float(cfg.get("gaze_body_follow", 0.8))
        self.body_deadband = math.radians(float(cfg.get("gaze_body_deadband_deg", 10.0)))
        # 자세·끄덕임까지 더한 최종 숙임(+pitch) 상한. 숙일수록 턱이 몸통에 가까워진다: 몸통이 따라 돌아도 좌우 45°·갸웃 12°에서
        # 18°면 3.3 mm, 22°면 0.9 mm, 24°면 겹침 (MJCF 충돌 형상). 기본 시선 한계(gaze_pitch_limit_deg)는 올려다볼 때도 쓴다.
        self.pitch_down_max = math.radians(float(cfg.get("gaze_pitch_down_max_deg", 18.0)))
        self.user_deadband = math.radians(float(cfg.get("gaze_user_deadband_deg", 2.5)))
        # 얼굴이 카메라 가운데에서 이 각도 안이면 머리를 다시 겨누지 않는다 (사람끼리도 얼굴의 작은 움직임은 눈으로 따라가지
        # 고개로 따라가지 않는다). 11/29 21:11 모션 기록: 듣기 자세(갸웃 6°)와 말하기 자세를 오갈 때마다 손님 방향 추정이
        # 약 3° 바뀌고, 올려다볼 때 머리가 명령보다 3-4° 덜 가서 추정이 조금씩 밀려, 월드 방향 데드밴드(2.5°)를 넘을 때마다
        # 고개가 좌우로 2-3°씩 살살 흔들렸다. 카메라 안의 위치는 머리 자세 계산(FK) 오차와 상관이 없다.
        self.user_hold = math.radians(float(cfg.get("gaze_user_hold_deg", 6.0)))
        # 자세·제스처를 바꾼 직후에는 그 움직임 때문에 얼굴 위치가 흔들려 보인다: 이 시간 동안은 손님이 크게(refind) 움직인
        # 경우만 다시 겨눈다. 고개를 옆으로 돌리는 자세(생각)를 하는 동안도 같다
        self.posture_settle = float(cfg.get("gaze_posture_settle_s", 1.0))
        self.user_refind = math.radians(float(cfg.get("gaze_user_refind_deg", 12.0)))
        self.glance_fraction = float(cfg.get("gaze_glance_fraction", 1.0))
        # 카드 슬롯 안내도 끝까지 보지 않고 이 비율만큼: 손님을 올려다보던 자세에서 슬롯(아래 18°·왼쪽 42°)까지 0.5 s에
        # 고개와 몸통이 크게 휙 돌아가 '포스기를 쳐다보는' 것처럼 어색했다 (11/29 21:11 시연)
        self.slot_glance_fraction = float(cfg.get("slot_glance_fraction", 0.7))
        # 손님 얼굴을 놓치면 lost_hold 동안 그 자리를 보다가 lost_return에 걸쳐 정면(키오스크 앞)으로 천천히 돌아온다.
        # 11/29 21:11: 손님이 왼쪽으로 걸어 나가자 끝(45°)까지 따라간 뒤, 빈 곳을 28° 올려다본 채 13초 동안 멈춰 있었다
        self.lost_hold = float(cfg.get("gaze_lost_hold_s", 2.0))
        self.lost_return = float(cfg.get("gaze_lost_return_s", 2.5))
        self.glance_min_hold = float(cfg.get("glance_min_hold_s", 1.0))
        self._points = {"screen": pose_from_matrix(look_at_world_pose(*map(float, screen_point))),
                        "slot": pose_from_matrix(look_at_world_pose(*map(float, slot_point)))}
        self._gaze_lock = threading.Lock()
        self._gaze = "wander"
        self._glance: tuple[str, float] | None = None
        self._user_ray: np.ndarray | None = None
        self._user_ray_t = -math.inf
        self._user_cam: tuple[float, float] | None = None  # 그 프레임에서 얼굴이 카메라 가운데에서 벗어난 각도 (rad: 오른쪽·아래 +)
        self._posture = "neutral"
        self._posture_t = -math.inf
        self._gesture: tuple[str, float] | None = None
        self._last_send = -math.inf
        self._cache: dict[int, tuple[Any, Any]] = {}
        self._base: tuple[float, float] | None = None  # 기본 시선 (yaw, pitch), 워커 스레드 전용
        self._glance_from: tuple[float, float] | None = None  # 힐끗보기 직전의 기본 시선 (손님 방향을 모를 때 돌아올 곳)
        self._user_base: tuple[float, float] | None = None  # 마지막으로 얼굴이 보였던 손님 방향, 워커 스레드 전용
        self._lost_since: float | None = None  # 손님 보기 중 얼굴 정보가 끊긴 시각 (힐끗보기 등 다른 목표일 때는 세지 않음)
        self._lost_from: tuple[float, float] | None = None  # 그때의 손님 방향
        self._exit_side = 1.0  # 손님이 마지막으로 사라진 쪽 (+왼쪽): 둘러보기를 그쪽부터
        # 둘러보기의 지금 구간 (도): (시작 시각, 옮기는 시간, 출발 yaw, 출발 pitch, 목표 yaw, 목표 pitch, 멈춤이 끝나는 시각)
        self._wander_seg: tuple[float, float, float, float, float, float, float] | None = None
        self._wander_n = 0
        self._wander_rng = random.Random()
        self._sigh_t: float | None = None  # 지금 한숨의 시작 시각 (지루함 중 멈춰 있을 때 한 번 걸러 한 번)
        self.gaze_steps = 0  # 시선 루프가 돈 횟수 (약 50 Hz)
        self.gaze_sends = 0  # 실제로 보낸 명령 수 (멈춰 있으면 keepalive 간격으로만 보냄)

    # ---- 시선·자세 (어느 스레드에서 불러도 됨) ----------------------------------------
    def set_gaze(self, target: str) -> None:
        with self._gaze_lock:
            self._gaze = target

    def set_point(self, name: str, xyz: Sequence[float]) -> Pose6:
        """화면·슬롯 위치(로봇 기준 m: x 앞, y 왼쪽, z 위)를 바꾼다 (보정: tools/spike_connection.py --aim).
        돌려주는 값은 그 점을 보는 머리 자세 (범위·관절 검사 전)."""
        pose = pose_from_matrix(look_at_world_pose(*map(float, xyz)))
        with self._gaze_lock:
            self._points = {**self._points, name: pose}
        return pose

    def set_user_ray(self, ray: Sequence[float] | None, cam: Sequence[float] | None = None) -> None:
        """ray: 손님 눈높이의 월드 방향. cam: 같은 프레임에서 얼굴이 카메라 가운데에서 벗어난 각도 (가로, 세로 rad)."""
        with self._gaze_lock:
            self._user_ray = None if ray is None else np.asarray(ray, dtype=np.float64)
            self._user_cam = None if ray is None or cam is None else (float(cam[0]), float(cam[1]))
            self._user_ray_t = time.perf_counter()

    def glance(self, target: str, hold_s: float) -> None:
        # 최소 유지 시간: 명령→실제 움직임 지연이 약 450 ms라 0.6 s 힐끗보기는 다 돌기도 전에 돌아오라는 명령이 와서
        # 고개가 까딱하고 끝났다 (11/29 모션 기록: 힐끗보기마다 0.4 s 뒤 명령-실제 차이 40° 이상)
        hold = max(float(hold_s), self.glance_min_hold)
        with self._gaze_lock:
            self._glance = (target, time.perf_counter() + hold)

    def end_glance(self) -> None:
        with self._gaze_lock:
            self._glance = None

    def set_posture(self, name: str) -> None:
        name = name if name in POSTURES else "neutral"
        with self._gaze_lock:
            if name != self._posture:
                self._posture_t = time.perf_counter()
            self._posture = name

    def gesture(self, name: str) -> None:
        if name in GESTURES:
            with self._gaze_lock:
                self._gesture = (name, time.perf_counter())

    def cancel_idle_motion(self) -> None:
        """사람이 나타나면 지루함을 멈춘다: 자세면 부드럽게 풀고, 클립(IDLE 우선순위)이면 멈춘다."""
        with self._cond:
            self._idle = None
            if self._current is not None and self._current.priority == Priority.IDLE:
                self._current._cancel.set()
        self._end_bored()

    # ---- 대기 중 지루함 자세 -----------------------------------------------------------------
    def _notify(self, kind: str) -> None:
        """모션 핸들 없는 알림 (기록용): robot.motion_<kind>."""
        event = {"kind": kind, "key": "bored", "id": -1, "t": time.perf_counter()}
        with self._cond:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:  # noqa: BLE001
                log.exception("motion event listener failed")

    def _start_bored(self) -> None:
        if self._bored_since is None:
            self._bored_since = time.perf_counter()
            self._bored_out = None
            self._sigh_t = None
            self._notify("bored_start")

    def _end_bored(self) -> None:
        if self._bored_since is not None:
            now = time.perf_counter()
            self._bored_out = (now, self._bored_weight(now))
            self._bored_since = None
            self._notify("bored_end")

    def _bored_weight(self, now: float) -> float:
        """지루함 자세의 세기 0–1: bored_in_s에 걸쳐 천천히 들어가고, 풀릴 때는 bored_out_s 만에."""
        if self._bored_since is not None:
            k = min(1.0, max(0.0, (now - self._bored_since) / max(self.bored_in_s, 1e-3)))
            return k * k * (3.0 - 2.0 * k)
        if self._bored_out is not None:
            t0, w0 = self._bored_out
            k = min(1.0, max(0.0, (now - t0) / max(self.bored_out_s, 1e-3)))
            if k >= 1.0:
                self._bored_out = None
                return 0.0
            return w0 * (1.0 - k * k * (3.0 - 2.0 * k))
        return 0.0

    def _sigh(self, now: float) -> float:
        """한숨의 깊이 0–1: 툭 떨구고(SIGH_DOWN_S) → 잠깐(SIGH_HOLD_S) → 천천히 듦(SIGH_UP_S)."""
        if self._sigh_t is None:
            return 0.0
        t = now - self._sigh_t
        if t < 0.0:
            return 0.0
        if t < SIGH_DOWN_S:
            return min_jerk(t / SIGH_DOWN_S)
        t -= SIGH_DOWN_S
        if t < SIGH_HOLD_S:
            return 1.0
        t -= SIGH_HOLD_S
        return 1.0 - min_jerk(t / SIGH_UP_S) if t < SIGH_UP_S else 0.0

    # ---- 둘러보기: 보고 → 멈추고 → 옮기기 ---------------------------------------------------------------
    def _wander_target(self, now: float) -> tuple[float, float]:
        """둘러보기의 기본 시선 (yaw, pitch 도). 손님이 사라진 쪽부터 좌우를 번갈아, 가끔 가운데 근처를 본다
        (예전: 시각에 따라 아무 쪽이나. 11/29 21:11에는 왼쪽으로 나간 손님을 오른쪽부터 찾았다)."""
        seg = self._wander_seg
        if seg is None or now >= seg[6]:
            if seg is not None:
                y0, p0 = seg[4], seg[5]
            elif self._base is not None:  # 지금 보던 곳에서 출발 (휙 돌지 않게)
                y0, p0 = math.degrees(self._base[0]), math.degrees(self._base[1])
            else:
                y0, p0 = 0.0, -2.0
            bored = self._bored_since is not None
            amp = BORED_WANDER_AMP_DEG if bored else WANDER_AMP_DEG
            speed = BORED_WANDER_SPEED_DPS if bored else WANDER_SPEED_DPS
            hold = BORED_HOLD_S if bored else WANDER_HOLD_S
            rng, n = self._wander_rng, self._wander_n
            self._wander_n += 1
            side = self._exit_side if n % 2 == 0 else -self._exit_side
            frac = rng.uniform(0.0, 0.25) if n > 0 and rng.random() < 0.25 else rng.uniform(0.6, 1.0)
            y1 = side * amp * frac
            p1 = rng.uniform(-1.0, 1.0) if bored else rng.uniform(-4.0, 0.0)  # 지루하면 고개를 덜 든다 (숙임은 자세가)
            move = max(0.6, abs(y1 - y0) / speed)
            end = now + move + rng.uniform(*hold)
            seg = self._wander_seg = (now, move, y0, p0, y1, p1, end)
            if bored and n % 2 == 1:
                self._sigh_t = now + move + 0.3  # 다 옮기고 멈춘 다음에 한숨 (한 번 걸러 한 번)
        t0, move, y0, p0, y1, p1, _ = seg
        k = min_jerk((now - t0) / move)
        return y0 + k * (y1 - y0), p0 + k * (p1 - p0)

    def park(self) -> Any:
        """끝낼 때: 모션을 멈추고 REST로 (HW4 검사를 거친 전이), 그 뒤에도 시선 레이어가 REST를 유지한다.

        stop(blend_to_rest=True)만 하면 전이가 끝난 뒤 시선 레이어가 다시 화면·손님 쪽으로 머리를 끌어간다
        (MuJoCo 시뮬 점검에서 발견, tools/sim_check.py rest 단계).
        """
        self.clear_idle()
        self._end_bored()
        self.set_posture("neutral")
        self.set_gaze("rest")
        return self.stop(blend_to_rest=True)

    def preload(self, names: Sequence[str], variants: Sequence[str] = ("expressive",)) -> None:
        """부팅 때 모든 모션을 미리 prepare (매번 64–206 ms 절약)."""
        library = self._library()
        for name in names:
            for variant in variants:
                try:
                    spec = library.get(name, variant)
                    self._cache[id(spec)] = (spec, prepare(spec, self.policy))
                except Exception as exc:  # noqa: BLE001
                    log.warning("preload %s:%s failed: %s", name, variant, exc)

    # ---- MotionService 확장 --------------------------------------------------------
    def _prepared_for(self, spec: Any) -> Any:
        hit = self._cache.get(id(spec))
        if hit is not None and hit[0] is spec:
            return hit[1]
        return prepare(spec, self.policy)

    def _prepare_loop(self) -> None:  # 기반 클래스와 같고, 캐시만 쓴다
        while True:
            with self._cond:
                while not self._prep_queue and not self._closing:
                    self._cond.wait()
                if self._closing:
                    return
                h = self._prep_queue.pop(0)
            try:
                prepared = self._prepared_for(h.spec)
            except Exception as exc:  # noqa: BLE001
                self._reject(h, f"{type(exc).__name__}: {exc}", [])
                continue
            h.report = prepared.report
            if not prepared.runnable:
                codes = [v.code for v in prepared.report.violations]
                self._reject(h, "outside the initial policy: " + ", ".join(codes), codes)
                continue
            h.prepared = prepared
            with self._cond:
                if h.done or self._closing:
                    continue
                self._run_queue.append(h)
                self._run_queue.sort(key=lambda x: -int(x.priority))
                cur = self._current
                if cur is not None and (h.priority > cur.priority or (h.interrupt and h.priority >= cur.priority)):
                    cur._preempted = True
                    cur._cancel.set()
                self._cond.notify_all()

    def _work_loop(self) -> None:
        """기반 클래스의 워커 + 쉬는 동안 시선 스트리밍.

        주기는 절대 시각으로 맞춘다. Windows에서 시간 제한이 있는 Condition.wait는 15.6 ms 단위로 깨어나
        (HW4 executor/clock.py) 50 Hz가 24 Hz로 떨어지므로, 고해상도인 time.sleep(Python 3.11+)을 쓴다.
        새 모션은 다음 틱(최대 20 ms)에 시작된다.
        """
        period = 1.0 / self.gaze_rate_hz
        next_t = time.perf_counter()
        while True:
            h = None
            idle_play: tuple[Any, str] | None = None
            with self._cond:
                if self._closing:
                    return
                if self._run_queue:
                    h = self._run_queue.pop(0)
                    if h.done:
                        continue
                    self._current = h
                    self._lost_since = None  # 감정 모션 동안은 시선 레이어가 쉰다: 그 시간을 '얼굴을 놓친 시간'으로 세지 않음
                elif (self._idle is not None and not self._prep_queue
                      and time.monotonic() - self._last_activity >= self._idle[2]):
                    if self.idle_style == "bored":
                        self._start_bored()  # 클립 대신 자세 (한 번 시작하면 사람이 올 때까지 유지)
                    else:
                        idle_play = (self._idle[0], self._idle[1])
                        self._last_activity = time.monotonic()
            if h is None:
                if idle_play is not None:
                    self.play(idle_play[0], idle_play[1], priority=Priority.IDLE)
                try:
                    self._gaze_step()
                except Exception as exc:  # noqa: BLE001 - 시선 오류가 모션 스레드를 죽이지 않게
                    log.warning("gaze step failed: %s", exc)
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()  # 늦었으면 몰아서 보내지 않고 지금부터 다시
                continue
            next_t = time.perf_counter()
            try:
                self._run(h)
            except Exception as exc:  # noqa: BLE001
                log.exception("motion run failed")
                self._finish(h, HandleState.FAILED, f"{type(exc).__name__}: {exc}")
            finally:
                with self._cond:
                    self._current = None
                    self._last_activity = time.monotonic()
                    self._cond.notify_all()

    def _run(self, h: Any) -> None:
        """기반 클래스 `_run`과 같고, executor에 on_tick(라벨·효과음)을 넘긴다."""
        start = self._start_state()
        offset = 0.0
        if h.spec is None:
            if same_state(start, REST):
                h.state = HandleState.RUNNING
                self._finish(h, HandleState.DONE, "already at rest")
                return
            job = self._transition(start, REST)
        elif same_state(start, h.spec.start):
            job = h.prepared
        else:
            transition = self._transition(start, h.spec.start)
            offset = float(transition.timeline.t[-1])
            job = prepare_timeline(concat(transition.timeline, h.prepared.timeline, name=h.key), self.policy)
            h.reason = "started with a transition from the last commanded pose"
        if not job.runnable:
            codes = [v.code for v in job.report.violations]
            self._reject(h, "transition outside the initial policy: " + ", ".join(codes), codes)
            return
        if h._cancel.is_set():
            self._finish(h, HandleState.PREEMPTED if h._preempted else HandleState.CANCELLED)
            return
        h.state = HandleState.RUNNING
        self._emit("started", h, duration_s=float(job.timeline.t[-1]), offset_s=round(offset, 3))
        recorder = getattr(self.backend, "recorder", None)
        if recorder is not None:
            recorder.source = h.key if h.spec is not None else "rest"  # 기록의 출처 열: 이 모션 동안 보낸 명령
        try:
            result = self.executor.run(job, cancel=h._cancel, on_tick=self._ticker(h, offset),
                                       record_present=self.record_present)
        finally:
            if recorder is not None:
                recorder.source = "gaze"
            self._resume_t = time.perf_counter()  # 이제 시선 레이어가 이어받는다: 처음엔 천천히
        h.result = result
        self.last_result = result
        if result.last_sample is not None:
            head, antennas, body = result.last_sample
            self._last_state = RobotState(head=pose_from_matrix(head), antennas=tuple(antennas), body_yaw=float(body))
        if result.completed:
            self._finish(h, HandleState.DONE)
        elif result.error:
            self._finish(h, HandleState.FAILED, result.error)
        elif h._preempted:
            self._finish(h, HandleState.PREEMPTED, "preempted by a higher-priority or interrupting motion")
        else:
            self._finish(h, HandleState.CANCELLED, "cancelled")

    def _ticker(self, h: Any, offset: float) -> Callable[[int, Any], None]:
        rate = self.executor.rate_hz
        labels: list[tuple[float, str]] = []
        if h.spec is not None:
            eff = h.spec.effective()
            for (t_depart, _arrive, _release), key in zip(eff.key_times("head"), eff.track("head")):
                if key.label:
                    labels.append((offset + t_depart + self.label_delay, key.label))
            labels.sort()
        cue = sound_cue(h.spec) if (h.spec is not None and self.sound_player is not None) else None
        k_cue = cue_tick(offset, cue.at_s, self.sound_offset_ms, rate) if cue is not None else None
        state = {"next": 0, "sound": False}

        def on_tick(k: int, _rec: Any = None) -> None:
            t = k / rate
            while state["next"] < len(labels) and labels[state["next"]][0] <= t + 1e-9:
                at, label = labels[state["next"]]
                state["next"] += 1
                self._emit("label", h, label=label, at_s=round(at, 3))
            if k_cue is not None and not state["sound"] and k >= k_cue:
                state["sound"] = True
                threading.Thread(target=self._play_sound, args=(cue.file,), name="motion-sound", daemon=True).start()

        return on_tick

    def _play_sound(self, filename: str) -> None:
        try:
            if self.sound_player is not None:
                self.sound_player(filename)
        except Exception as exc:  # noqa: BLE001 - 소리가 안 나도 모션은 계속
            log.warning("motion sound %s failed: %s", filename, exc)

    # ---- 시선 레이어 -----------------------------------------------------------
    def _gaze_step(self) -> None:
        now = time.perf_counter()  # 시선 레이어 시각: Windows monotonic은 15.6 ms 단위
        self.gaze_steps += 1
        current = self._last_state
        if current is None:
            try:
                p = self.backend.present()
                current = RobotState(head=pose_from_matrix(p.head), antennas=tuple(p.antennas),
                                     body_yaw=float(p.body_yaw))
            except Exception:  # noqa: BLE001
                current = REST
        dt = 1.0 / self.gaze_rate_hz
        # 목표는 각도 범위로 자르고, 관절 여유가 부족하면 정면 쪽으로 줄인다 (JointGuard = HW4 검사기 기준)
        target = self.guard.project(clamp_state(self._target_state(now, current)))
        # 지금 자세는 자르지 않는다. 감정 모션이 범위 밖에서 끝났어도 거기서부터 천천히 들어오게 (순간 점프 없음)
        new = self._approach(current, target, dt)
        if not self.guard.ok(new):
            if self.guard.ok(current):  # 한 틱 직선 이동이 위험 영역을 스침: 지금 자세 쪽으로 줄인다
                new = self.guard.project(new, anchor=current)
            elif self.guard.margin_deg(new) < self.guard.margin_deg(current):
                # 이미 여유가 부족한 자리(모션 끝·시작 자세)에서는 여유가 줄어드는 쪽으로 가지 않고 정면 쪽으로
                new = self._approach(current, RobotState(head=Pose6(), antennas=target.antennas), dt)
        moved = (float(np.max(np.abs(new.head.as_array() - current.head.as_array()))) > 1e-4
                 or max(abs(a - b) for a, b in zip(new.antennas, current.antennas)) > 1e-4)
        if moved or now - self._last_send >= self.keepalive:
            self.backend.set_target(new.head.matrix(), new.antennas, new.body_yaw)
            self._last_send = now
            self.gaze_sends += 1
        self._last_state = new

    def _target_state(self, now: float, current: RobotState) -> RobotState:
        with self._gaze_lock:
            glance = self._glance if self._glance and now < self._glance[1] else None
            target = glance[0] if glance else self._gaze
            ray, ray_t, cam = self._user_ray, self._user_ray_t, self._user_cam
            posture = POSTURES.get(self._posture, POSTURES["neutral"])
            posture_t = self._posture_t
            gesture = self._gesture
        if target == "rest":  # park(): 기본 자세 그대로 (자세·제스처 오프셋 없음)
            self._base = (0.0, 0.0)
            return REST
        head: Pose6 | None = None
        if target == "user" and ray is not None and now - ray_t <= self.ray_timeout:
            head = pose_from_matrix(look_at_world_pose(float(ray[0]), float(ray[1]), float(ray[2])))
            if self._user_base is not None and self._hold_user(now, head, cam, posture, posture_t, gesture):
                # 얼굴 검출의 작은 흔들림·자기 자세 변화로 머리를 계속 움직이지 않는다 (머리가 움직이는 동안 안테나도 떨렸다)
                head = Pose6.from_deg_mm(yaw_deg=math.degrees(self._user_base[0]),
                                         pitch_deg=math.degrees(self._user_base[1]))
            self._user_base = (head.yaw, head.pitch)
        elif target in self._points:
            if glance and self._glance_from is None:  # 잠깐 보는 것만 (set_gaze("screen")처럼 계속 보는 것은 아님)
                self._glance_from = self._base if self._base is not None else (current.head.yaw, current.head.pitch)
            head = self._points[target]
            f = {"screen": self.glance_fraction, "slot": self.slot_glance_fraction}.get(target, 1.0)
            ref = self._user_base if self._user_base is not None else (self._glance_from if glance else None)
            if ref is not None and f < 1.0:
                # 화면·슬롯 쪽으로 일부만 돌린다: 끝까지(좌 45°·아래 18°) 보면 손님 얼굴이 카메라 화각 밖으로 나가 얼굴을
                # 놓쳤고, 슬롯까지 휙 돌아가는 고개가 어색했다. 손님 쪽(모르면 힐끗보기 전에 보던 곳)에서 그쪽으로 이 비율만큼
                uy, up = ref
                head = Pose6.from_deg_mm(yaw_deg=math.degrees(uy + f * (head.yaw - uy)),
                                         pitch_deg=math.degrees(up + f * (head.pitch - up)))
        elif target == "wander":
            yaw_deg, pitch_deg = self._wander_target(now)
            head = Pose6.from_deg_mm(yaw_deg=yaw_deg, pitch_deg=pitch_deg)
        if target != "wander":
            self._wander_seg = None
            self._sigh_t = None
        if target == "user" and head is not None:
            self._lost_since = None
        elif target == "user" and self._user_base is not None:
            # 손님 방향 정보가 끊김: 마지막으로 얼굴을 본 쪽으로 돌아간다. 예전에는 마지막 '기본 시선'을 유지해서,
            # 화면을 힐끗 보는 동안 얼굴이 카메라 밖으로 나가 1초 넘게 끊기면 힐끗보기가 끝나도 화면 쪽에 머물러
            # 얼굴을 다시 찾지 못했다 (11/29 실제 로봇). 오래 끊기면 정면으로 천천히 돌아온다 (손님은 키오스크 앞으로 돌아온다)
            if self._lost_since is None:
                self._lost_since, self._lost_from = now, self._user_base
                if abs(self._user_base[0]) > math.radians(5.0):
                    self._exit_side = math.copysign(1.0, self._user_base[0])
            k = (now - self._lost_since - self.lost_hold) / max(self.lost_return, 1e-3)
            if k > 0.0 and self._lost_from is not None:
                k = min(1.0, k)
                k = k * k * (3.0 - 2.0 * k)  # 천천히 출발해 천천히 멈춤
                fy, fp = self._lost_from
                # 손님 방향 자체를 옮긴다: 정면에서 얼굴이 다시 보이면 옛 방향(45°)으로 돌아가지 않고 거기서부터 겨눈다
                self._user_base = (fy * (1.0 - k), fp)
            base = self._user_base
        else:
            self._lost_since = None
        if target not in self._points and self._glance_from is not None:
            back, self._glance_from = self._glance_from, None
            if head is None and not (target == "user" and self._user_base is not None):
                # 힐끗보기가 끝났는데 손님 방향을 모름: 힐끗보기 전에 보던 곳으로 돌아온다. 예전에는 화면 쪽(좌 45°·아래 18°)에
                # 남아, 그 방향에서는 얼굴이 카메라에 안 잡혀 22초 동안 바닥 쪽을 보고 있었다 (11/30 02:31: 인사 직후
                # 아직 손님 방향을 못 잡은 채 메뉴 안내 힐끗보기). 숙임 상한에 걸려 끄덕임도 0°였다
                self._base = back
        if head is not None:
            base = (head.yaw, head.pitch)
        elif target == "user" and self._user_base is not None:
            base = self._user_base
        elif self._base is not None:  # still, 또는 손님 방향 정보가 끊김: 마지막 '기본 시선'을 유지
            base = self._base
        else:  # 처음: 지금 머리 방향에서 시작
            base = (current.head.yaw, current.head.pitch)
        # 기본 시선(자세·제스처 오프셋을 더하기 전)을 따로 기억한다. 현재 머리 자세를 그대로 유지 목표로 쓰면
        # 매 틱 자세 오프셋이 다시 더해져 머리가 한쪽으로 흘러간다.
        yaw = max(-self.yaw_limit, min(self.yaw_limit, base[0]))
        pitch = max(-self.pitch_limit, min(self.pitch_limit, base[1]))
        self._base = (yaw, pitch)
        offset, ant_offset = posture
        wb = self._bored_weight(now)
        if wb > 0.0:
            sigh = self._sigh(now)
            offset = Pose6(x=offset.x, y=offset.y, z=offset.z + wb * (BORED_Z + SIGH_Z * sigh), roll=offset.roll,
                           pitch=offset.pitch + wb * (BORED_PITCH + SIGH_PITCH * sigh), yaw=offset.yaw)
            ant_offset = (ant_offset[0] + wb * (BORED_ANT[0] - SIGH_ANT * sigh),
                          ant_offset[1] + wb * (BORED_ANT[1] + SIGH_ANT * sigh))
        g_head = Pose6()
        g_ant = (0.0, 0.0)
        if gesture is not None:
            name, t0 = gesture
            dt = now - t0
            length = GESTURES.get(name, 0.0)
            if dt <= length:
                if name == "nod":
                    g_head = Pose6.from_deg_mm(pitch_deg=NOD_PITCH_DEG * math.sin(math.pi * dt / length))
                elif name == "antenna_wiggle":
                    w = 0.35 * math.sin(2 * math.pi * 2.0 * dt / length)
                    g_ant = (w, w)
                elif name == "approve":
                    s = math.sin(math.pi * dt / length)
                    g_head = Pose6.from_deg_mm(pitch_deg=APPROVE_PITCH_DEG * s)
                    g_ant = (0.4 * s, -0.4 * s)  # 둘 다 세웠다가 돌아옴 (+right / -left = 세우기)
        head = Pose6(x=offset.x + g_head.x, y=offset.y + g_head.y, z=offset.z + g_head.z,
                     roll=offset.roll + g_head.roll,
                     pitch=min(pitch + offset.pitch + g_head.pitch, self.pitch_down_max),
                     yaw=yaw + offset.yaw + g_head.yaw)
        antennas = (REST.antennas[0] + ant_offset[0] + g_ant[0], REST.antennas[1] + ant_offset[1] + g_ant[1])
        return RobotState(head=head, antennas=antennas, body_yaw=self._body_for(head.yaw))

    def _hold_user(self, now: float, head: Pose6, cam: tuple[float, float] | None,
                   posture: tuple[Pose6, tuple[float, float]], posture_t: float,
                   gesture: tuple[str, float] | None) -> bool:
        """손님 방향(_user_base)을 그대로 둘까. 새 추정(head)으로 다시 겨누는 건 얼굴이 분명히 벗어났을 때만."""
        base_yaw, base_pitch = self._user_base  # type: ignore[misc]
        moving_self = (now - posture_t < self.posture_settle or abs(posture[0].yaw) > 1e-6
                       or (gesture is not None and now - gesture[1] < GESTURES.get(gesture[0], 0.0) + self.posture_settle))
        if moving_self and (cam is None or abs(cam[0]) < self.user_refind):
            return True
        if cam is not None:
            # 이미 끝까지 올려다보거나 숙였는데 얼굴이 그보다 더 위·아래면 세로로는 더 할 게 없다
            clamped = (base_pitch <= -self.pitch_limit and cam[1] < 0) or (base_pitch >= self.pitch_limit and cam[1] > 0)
            return abs(cam[0]) < self.user_hold and (abs(cam[1]) < self.user_hold or clamped)
        # 카메라 정보가 없으면(시뮬·옛 호출) 월드 방향 데드밴드
        return abs(head.yaw - base_yaw) < self.user_deadband and abs(head.pitch - base_pitch) < self.user_deadband

    def _body_for(self, head_yaw: float) -> float:
        """머리 yaw에 맞춘 몸통 yaw: 데드밴드를 넘는 부분의 body_follow 비율."""
        return math.copysign(self.body_follow * max(0.0, abs(head_yaw) - self.body_deadband), head_yaw)

    def _approach(self, cur: RobotState, tgt: RobotState, dt: float) -> RobotState:
        c, g = cur.head.as_array(), tgt.head.as_array()
        step = self.smoothing * (g - c)
        # 감정 모션이 끝나거나 잘린 직후: 30% 속도에서 resume_ease_s에 걸쳐 원래 속도로 (11/30: 잘린 지루함 뒤 0.2 s에 24° 튐)
        ease = min(1.0, (time.perf_counter() - self._resume_t) / max(self.resume_ease_s, 1e-3))
        scale = 0.3 + 0.7 * ease
        max_ang, max_lin = self.max_speed * scale * dt, 0.05 * scale * dt
        step[3:] = np.clip(step[3:], -max_ang, max_ang)
        step[:3] = np.clip(step[:3], -max_lin, max_lin)
        head = Pose6.from_array(c + step)
        max_ant = 3.0 * scale * dt
        antennas = tuple(a + max(-max_ant, min(max_ant, self.smoothing * 2.0 * (b - a)))
                         for a, b in zip(cur.antennas, tgt.antennas))
        if self.body_follow > 0.0:
            # 몸통은 목표가 아니라 '이번 틱의 머리'를 따라간다. 따로 다가가면 머리가 좌→우로 넘어갈 때 몸통이 먼저 돌아
            # 머리-몸통 상대 yaw가 순간적으로 커진다 (MuJoCo 재생: 간격 0.8 mm, 몸통 268°/s > HW4 정책 243°/s).
            # 속도는 머리와 같은 상한: 감정 모션이 끝난 자리에서 이어받을 때도 튀지 않는다.
            body_step = float(np.clip(self._body_for(head.yaw) - cur.body_yaw, -max_ang, max_ang))
        else:
            body_step = 0.1 * (tgt.body_yaw - cur.body_yaw)  # 예전 방식 (몸통 목표 0)
        return RobotState(head=head, antennas=antennas, body_yaw=cur.body_yaw + body_step)
