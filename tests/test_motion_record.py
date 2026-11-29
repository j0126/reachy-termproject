"""모션 기록(reachy_cafe/robot/motion_record.py)과 분석(tools/motion_replay.py)."""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("reachy_motion")
pytest.importorskip("reachy_mini")

from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg  # noqa: E402
from reachy_motion.library.pose import REST, Pose6  # noqa: E402

from reachy_cafe.robot.motion import SharedMiniBackend  # noqa: E402
from reachy_cafe.robot.motion_record import MotionRecorder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("motion_replay", ROOT / "tools" / "motion_replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)  # type: ignore[union-attr]


class FakeClient:
    def __init__(self) -> None:
        self.seen: list[object] = []

    def _dispatch(self, msg: object) -> None:
        self.seen.append(msg)


class FakeMini:
    def __init__(self) -> None:
        self.client = FakeClient()
        self.targets: list[dict] = []

    def set_target(self, **kw) -> None:
        self.targets.append(kw)

    def goto_target(self, **kw) -> None:
        self.targets.append(kw)


def test_recorder_writes_commands_and_measured_state_without_breaking_the_client(tmp_path: Path) -> None:
    mini = FakeMini()
    rec = MotionRecorder(tmp_path, t0=time.monotonic(), flush_s=0.05)
    rec.attach(mini.client)
    backend = SharedMiniBackend(mini)
    backend.recorder = rec
    head = Pose6.from_deg_mm(yaw_deg=20, pitch_deg=10).matrix()
    backend.set_target(head, (0.1, -0.1), 0.2)
    rec.source = "success:expressive"
    backend.goto_target(REST.head.matrix(), (0.0, 0.0), 0.0, 1.0, "minjerk")
    joints = JointPositionsMsg(head_joint_positions=[0.2, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5], antennas_joint_positions=[0.1, -0.1])
    mini.client._dispatch(joints)
    mini.client._dispatch(HeadPoseMsg(head_pose=head.tolist()))
    assert len(mini.client.seen) == 2 and len(mini.targets) == 2  # 원래 처리·전송은 그대로
    rec.close()
    cmd = (tmp_path / "motion_cmd.csv").read_text(encoding="utf-8").splitlines()
    meas = (tmp_path / "motion_meas.csv").read_text(encoding="utf-8").splitlines()
    assert cmd[0].startswith("t,kind,source") and len(cmd) == 3
    first, second = cmd[1].split(","), cmd[2].split(",")
    assert first[1:3] == ["set", "gaze"] and math.isclose(float(first[8]), math.radians(20), abs_tol=1e-4)
    assert second[1:3] == ["goto", "success:expressive"] and second[12] == "1.000"
    assert [line.split(",")[1] for line in meas[1:]] == ["j", "h"]
    assert rec.counts == {"cmd": 2, "joints": 1, "head": 1}


def _write_synthetic(folder: Path) -> None:
    """50 Hz 명령(좌우로 천천히 고개 돌리기) + 150 ms 늦게 따라가는 실제 값. 끼워 넣은 문제:
    10.0–10.3 s 상태 끊김, 14.0–15.0 s 머리가 막힘(실제가 -20°에서 멈춤), 18.0 s 관절 튐."""
    t = np.arange(0.0, 20.0, 0.02)
    yaw = np.radians(30.0) * np.sin(2 * math.pi * t / 8.0)
    with (folder / "motion_cmd.csv").open("w", encoding="utf-8") as f:
        f.write("t,kind,source,x,y,z,roll,pitch,yaw,ant_r,ant_l,body_yaw,duration\n")
        for ti, yi in zip(t, yaw):
            src = "greeting:expressive" if 13.5 <= ti <= 15.5 else "gaze"
            f.write(f"{ti:.4f},set,{src},0,0,0,0,0,{yi:.5f},0,0,0,\n")
    q_rest = np.zeros(9)
    with (folder / "motion_meas.csv").open("w", encoding="utf-8") as f:
        f.write("t,type,v0,v1,v2,v3,v4,v5,v6,v7,v8\n")
        for ti in t + 0.005:
            if 10.0 <= ti <= 10.3:
                continue  # 끊김
            y = np.radians(30.0) * math.sin(2 * math.pi * (ti - 0.15) / 8.0)
            if 14.0 <= ti <= 15.0:
                y = max(y, math.radians(-20.0))  # 막힘: 명령은 -30° 근처인데 실제는 -20°에서 멈춤
            q = q_rest.copy()
            if abs(ti - 18.0) < 0.011:
                q[3] = math.radians(15.0)  # 한 샘플 튐 (15° / 20 ms = 750°/s)
            f.write(f"{ti:.4f},j," + ",".join(f"{v:.5f}" for v in q) + "\n")
            f.write(f"{ti:.4f},h,0,0,0,0,0,{y:.5f}\n")
    events = [{"t": 0.0, "kind": "fsm.state", "state": "GREET"}, {"t": 13.4, "kind": "say", "text": "안녕하세요! 주문 도와드릴까요?"}]
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8")


def test_analysis_finds_lag_stall_blocked_head_and_jump(tmp_path: Path) -> None:
    _write_synthetic(tmp_path)
    r = replay.analyze(tmp_path, sim=False)
    assert r["commands"]["sources"]["greeting:expressive"] > 0
    assert r["stall_count"] == 1 and 9.9 < r["stalls"][0]["at"] < 10.1 and r["stalls"][0]["gap_ms"] >= 300
    assert abs(r["tracking"]["lag_ms"] - 150) <= 20                     # 통신 지연은 빼고 비교
    worst = r["tracking"]["episodes"][0]
    assert 14.0 <= worst["at"] <= 15.0 and worst["peak"] > 6.0           # 막힌 구간
    assert "출처=greeting:expressive" in worst["context"] and "안녕하세요" in worst["context"]
    assert r["jump_count"] >= 1 and abs(r["jumps"][0]["at"] - 18.0) < 0.05


def test_mujoco_replay_runs_on_a_short_recording(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    _write_synthetic(tmp_path)
    for name in ("motion_cmd.csv", "motion_meas.csv"):  # 앞 2초만 (빠르게)
        lines = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        keep = [lines[0]] + [ln for ln in lines[1:] if float(ln.split(",")[0]) < 2.0]
        (tmp_path / name).write_text("\n".join(keep) + "\n", encoding="utf-8")
    r = replay.analyze(tmp_path, sim=True)
    assert "sim_error" not in r
    assert r["clearance_cmd"]["min_mm"] > 5.0  # 정면 근처 좌우 고개 돌리기: 몸통과 멀다


def test_real_robot_starts_the_recorder_on_the_shared_connection(tmp_path: Path) -> None:
    from reachy_cafe.bus import EventBus, EventLog
    from reachy_cafe.config import load_config
    from reachy_cafe.robot.real import RealRobot

    cfg = load_config(env={})
    log = EventLog(None)
    robot = RealRobot(cfg, EventBus(log), log_dir=tmp_path)
    robot.link.mini = FakeMini()
    robot._start_recorder()
    assert robot.recorder is not None and robot.recorder.t0 == log.t0  # events.jsonl과 같은 시각 기준
    robot.link.mini.client._dispatch(JointPositionsMsg(head_joint_positions=[0.0] * 7, antennas_joint_positions=[0.0, 0.0]))
    robot.recorder.close()
    assert (tmp_path / "motion_meas.csv").read_text(encoding="utf-8").count("\n") == 2

    off = RealRobot({**cfg, "logging": {**cfg["logging"], "record_motion": False}}, EventBus(log), log_dir=tmp_path)
    off.link.mini = FakeMini()
    off._start_recorder()
    assert off.recorder is None
