"""실행 중 로봇에 보낸 명령과 로봇이 보고한 실제 자세를 기록한다 (간섭·부자연스러운 움직임 원인 찾기).

    logs/<세션>/motion_cmd.csv    보낸 목표: 시각, 종류(set|goto), 출처(gaze | 모션 이름), 머리 자세 6개, 안테나 2개, 몸통
    logs/<세션>/motion_meas.csv   daemon이 50 Hz로 보내는 실제 값: 관절 7개(몸통+Stewart 6) + 안테나 2개, 또는 머리 자세 6개

시각은 events.jsonl과 같은 기준(EventLog.t0부터 초)이라 "그때 무슨 말·모션 중이었나"를 바로 맞춰 볼 수 있다.
분석: tools/motion_replay.py <세션 폴더> (추종 오차·끊김·튐 + MuJoCo 머리-몸통 간격)

모션 스레드(명령)와 SDK 수신 스레드(실제 값)는 버퍼에 넣기만 하고, 파일 쓰기는 별도 스레드가 0.5 s마다 한다
(50 Hz 루프를 디스크 쓰기로 늦추지 않게).
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

CMD_HEADER = "t,kind,source,x,y,z,roll,pitch,yaw,ant_r,ant_l,body_yaw,duration\n"
MEAS_HEADER = "t,type,v0,v1,v2,v3,v4,v5,v6,v7,v8\n"  # type j: 관절 7 + 안테나 2 / type h: 머리 x,y,z,roll,pitch,yaw


def _pose6(head: Any) -> tuple[float, ...]:
    from reachy_motion.library.pose import pose_from_matrix

    p = pose_from_matrix(np.asarray(head, dtype=np.float64).reshape(4, 4))
    return (p.x, p.y, p.z, p.roll, p.pitch, p.yaw)


class MotionRecorder:
    def __init__(self, folder: Path, t0: float, flush_s: float = 0.5):
        self.t0 = t0
        self.source = "gaze"  # MotionPlayer가 감정 모션을 재생하는 동안 모션 이름으로 바꾼다
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._cmd: collections.deque[tuple[Any, ...]] = collections.deque()
        self._meas: collections.deque[tuple[Any, ...]] = collections.deque()
        self._cmd_fh = (self.folder / "motion_cmd.csv").open("w", encoding="utf-8", newline="")
        self._meas_fh = (self.folder / "motion_meas.csv").open("w", encoding="utf-8", newline="")
        self._cmd_fh.write(CMD_HEADER)
        self._meas_fh.write(MEAS_HEADER)
        self.counts = {"cmd": 0, "joints": 0, "head": 0}
        self._flush_s = flush_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._writer, name="motion-record", daemon=True)
        self._thread.start()

    def now(self) -> float:
        return time.monotonic() - self.t0

    # ---- 버퍼에 넣기 (어느 스레드에서나, 빠르게) -------------------------------------------
    def command(self, kind: str, head: Any, antennas: Any, body_yaw: float, duration: float | None = None) -> None:
        self._cmd.append((self.now(), kind, self.source, np.array(head, dtype=np.float64),
                          float(antennas[0]), float(antennas[1]), float(body_yaw), duration))

    def measured_joints(self, joints: Any, antennas: Any) -> None:
        self._meas.append((self.now(), "j", tuple(float(v) for v in joints) + tuple(float(v) for v in antennas)))

    def measured_head(self, head: Any) -> None:
        self._meas.append((self.now(), "h", np.array(head, dtype=np.float64)))

    def attach(self, client: Any) -> None:
        """SDK 클라이언트의 상태 메시지(JointPositionsMsg·HeadPoseMsg, 50 Hz)를 받아 기록한다.

        HW4 backends/sdk.py _stamp_state_pushes와 같은 방법: 수신 스레드가 부르는 client._dispatch를 감싼다.
        먼저 감싼 쪽(HW4 도착 시각 기록)도 그대로 불린다. 아무것도 보내지 않는다."""
        from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg

        original = getattr(client, "_dispatch", None)
        if not callable(original):
            raise RuntimeError("SDK client has no _dispatch: measured state cannot be recorded")

        def dispatch(msg: Any) -> None:
            original(msg)
            try:
                if isinstance(msg, JointPositionsMsg):
                    self.measured_joints(msg.head_joint_positions, msg.antennas_joint_positions)
                elif isinstance(msg, HeadPoseMsg):
                    self.measured_head(msg.head_pose)
            except Exception:  # noqa: BLE001 - 기록 오류가 수신 스레드를 죽이지 않게
                pass

        client._dispatch = dispatch

    # ---- 파일 쓰기 (전용 스레드) -------------------------------------------------------
    def _drain(self) -> None:
        lines = []
        while self._cmd:
            t, kind, source, head, a0, a1, body, duration = self._cmd.popleft()
            p = _pose6(head)
            lines.append(f"{t:.4f},{kind},{source},{p[0]:.5f},{p[1]:.5f},{p[2]:.5f},{p[3]:.5f},{p[4]:.5f},"
                         f"{p[5]:.5f},{a0:.4f},{a1:.4f},{body:.5f},{'' if duration is None else f'{duration:.3f}'}\n")
            self.counts["cmd"] += 1
        if lines:
            self._cmd_fh.write("".join(lines))
            self._cmd_fh.flush()
        lines = []
        while self._meas:
            t, typ, value = self._meas.popleft()
            if typ == "h":
                vals = _pose6(value)
                self.counts["head"] += 1
            else:
                vals = value
                self.counts["joints"] += 1
            lines.append(f"{t:.4f},{typ}," + ",".join(f"{v:.5f}" for v in vals) + "\n")
        if lines:
            self._meas_fh.write("".join(lines))
            self._meas_fh.flush()

    def _writer(self) -> None:
        while not self._stop.wait(self._flush_s):
            try:
                self._drain()
            except Exception as exc:  # noqa: BLE001
                log.warning("motion record write failed: %s", exc)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._drain()
        finally:
            self._cmd_fh.close()
            self._meas_fh.close()
