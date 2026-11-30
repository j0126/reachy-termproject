"""머리-몸통 간격 (SDK MJCF 충돌 형상). HW4 안전 검사기에는 충돌 모델이 없다 (vendor/hw4/reachy_motion/safety/policy.py:7-8).

11/29 실제 로봇에서 화면·슬롯을 볼 때 머리와 몸통이 간섭했다. MJCF의 머리(xl_330)·몸통 윗부분(body_down_3dprint) 충돌
메시(볼록 껍질) 사이 최소 거리를 MuJoCo로 재면, 머리만 40° 넘게 돌린 채 숙이고 갸웃하면 -0.6 mm(겹침)이고, HW4 모션을
정면에서 시작했을 때는 3.8 mm 이상이다. 시선 레이어가 몸통을 같이 돌리고(gaze_body_follow) 최종 숙임을 막으면
(gaze_pitch_down_max_deg) 같은 자세가 HW4 모션 수준으로 돌아온다. 볼록 껍질이라 실제 간격보다 작게 나온다 (상대 비교용).
"""

from __future__ import annotations

import os
import time

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("reachy_motion")
reachy_mini = pytest.importorskip("reachy_mini")

import numpy as np  # noqa: E402
from reachy_motion.analysis.goto_replay import ik_joints, new_kinematics  # noqa: E402
from reachy_motion.backends.mock import MockBackend  # noqa: E402
from reachy_motion.library.pose import REST, RobotState  # noqa: E402

from reachy_cafe.config import load_config  # noqa: E402
from reachy_cafe.robot.motion import MotionPlayer, clamp_state  # noqa: E402

SCENE = os.path.join(os.path.dirname(reachy_mini.__file__), "descriptions", "reachy_mini", "mjcf", "scene.xml")
HW4_MOTION_FLOOR_MM = 3.0  # HW4 모션(정면 시작)의 최소 간격 3.8 mm, 카페 greeting 3.1 mm

# 예전 설정에서 가장 가까웠던 시선들: (시선, 자세, 손님 방향, 끄덕임)
CASES = [("screen", "tilt", None, False), ("slot", "tilt", None, True), ("slot", "listening", None, True),
         ("user", "tilt", [0.3, 0.6, -0.5], False), ("user", "listening", [0.3, -0.9, -0.5], True),
         ("user", "neutral", [0.3, -0.2, -0.5], True)]


class Sim:
    def __init__(self) -> None:
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        head = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "xl_330")
        body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "body_down_3dprint")
        self.hg = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == head and self.m.geom_contype[g]]
        self.bg = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == body and self.m.geom_contype[g]]
        self.kin = new_kinematics()
        self.sub = int(round(0.02 / self.m.opt.timestep))

    def _joints(self, state: RobotState) -> np.ndarray:
        return np.asarray(ik_joints(self.kin, state.head.matrix(), float(state.body_yaw)), dtype=np.float64)

    def clearance_mm(self, state: RobotState) -> float:
        """REST에서 state로 0.5 s 동안 옮기고 0.6 s 머문 뒤 머리-몸통 최소 거리 (mm, 음수 = 겹침)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.ctrl[:7] = self._joints(REST)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        q0, q1 = d.ctrl[:7].copy(), self._joints(state)
        assert np.all(np.isfinite(q1))
        for i in range(1, 26):
            d.ctrl[:7] = q0 + (q1 - q0) * i / 25
            for _ in range(self.sub):
                mujoco.mj_step(m, d)
        for _ in range(int(0.6 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        return 1000.0 * min(mujoco.mj_geomDistance(m, d, a, b, 0.05, None) for a in self.hg for b in self.bg)


@pytest.fixture(scope="module")
def sim() -> Sim:
    return Sim()


def targets(motion_cfg: dict) -> list[tuple[str, RobotState]]:
    rob = load_config(env={})["robot"]
    player = MotionPlayer(MockBackend(structure="robot"), motion_cfg=motion_cfg,
                          screen_point=rob["screen_point"], slot_point=rob["slot_point"])
    out = []
    for gaze, posture, ray, nod in CASES:
        player.set_posture(posture)
        if ray is not None:
            player.set_user_ray(ray)
        player.set_gaze(gaze)
        now = time.perf_counter()
        player._gesture = ("nod", now - 0.25) if nod else None
        out.append((f"{gaze}/{posture}{'+nod' if nod else ''}",
                    player.guard.project(clamp_state(player._target_state(now, REST)))))
    return out


def test_rest_has_room(sim):
    assert sim.clearance_mm(REST) > 15.0  # 실측 21.7 mm


def test_head_only_gaze_reaches_the_body(sim):
    """왜 바꿨는지: 예전 방식(머리만, 관절 여유 14°, 숙임 상한 없음)은 화면·슬롯 쪽에서 충돌 형상이 겹친다."""
    motion = load_config(env={})["motion"]
    old = {**motion, "gaze_body_follow": 0.0, "gaze_min_joint_margin_deg": 14.0, "gaze_pitch_down_max_deg": 35.0}
    worst = min(sim.clearance_mm(s) for _, s in targets(old))
    assert worst < 1.0, worst


def test_default_gaze_keeps_hw4_motion_clearance(sim):
    motion = load_config(env={})["motion"]
    results = [(sim.clearance_mm(s), name) for name, s in targets(motion)]
    worst = min(results)
    assert worst[0] >= HW4_MOTION_FLOOR_MM, results


def test_look_around_and_bored_posture_keep_clearance(sim):
    """둘러보기 양 끝(평소 ±20°, 지루함 ±11°)에서 고개를 가장 들거나 숙일 때, 지루함은 한숨이 가장 깊을 때 잰다."""
    from reachy_cafe.robot.motion import (BORED_WANDER_AMP_DEG, SIGH_DOWN_S, WANDER_AMP_DEG)

    rob = load_config(env={})["robot"]
    motion = load_config(env={})["motion"]
    player = MotionPlayer(MockBackend(structure="robot"), motion_cfg=motion,
                          screen_point=rob["screen_point"], slot_point=rob["slot_point"])
    player.set_gaze("wander")
    results = []
    for bored, amp, pitches in ((False, WANDER_AMP_DEG, (-4.0, 0.0)), (True, BORED_WANDER_AMP_DEG, (-1.0, 1.0))):
        for side in (1.0, -1.0):
            for pitch in pitches:
                now = time.perf_counter()
                player._wander_seg = (now - 10.0, 1.0, side * amp, pitch, side * amp, pitch, now + 100.0)
                player._bored_since = (now - 5.0) if bored else None
                player._sigh_t = (now - SIGH_DOWN_S - 0.2) if bored else None
                state = player.guard.project(clamp_state(player._target_state(now, REST)))
                results.append((sim.clearance_mm(state), bored, side * amp, pitch))
    assert min(results)[0] >= HW4_MOTION_FLOOR_MM, results
