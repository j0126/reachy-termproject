"""모션 기록 분석: 키오스크가 보낸 명령(motion_cmd.csv)과 로봇이 보고한 실제 자세(motion_meas.csv)를 맞춰 본다.

    .venv\\Scripts\\python.exe tools\\motion_replay.py logs\\20261129_170927          # 마지막 세션이면 폴더 생략 가능
    .venv\\Scripts\\python.exe tools\\motion_replay.py logs\\... --no-sim             # MuJoCo 없이 (빠름)

찾는 것 (각 순간마다 그때의 모션·FSM 상태·마지막 말·힐끗보기를 같이 보여 준다):
1. 추종 오차: 명령한 머리 자세와 실제 머리 자세가 크게 벌어진 순간. 머리가 몸통·막대에 막혀 못 가면 오차가 커진다
   (위치 제어라 막히지 않으면 따라간다). 통신 지연은 시간 차(lag)로 빼고 비교한다
2. 상태 끊김: daemon의 50 Hz 상태 메시지가 0.1 s 넘게 안 온 순간 (Wi-Fi 정체 → 명령도 몰려서 도착해 머리가 튐)
3. 튐: 실제 Stewart 관절 속도가 비정상으로 큰 순간 (밀린 명령을 한 번에 따라잡음)
4. MuJoCo 머리-몸통 간격 (SDK MJCF 충돌 형상, 볼록 껍질이라 실제보다 작게 나옴): 명령 경로와 실제 관절 경로를 각각 재생.
   막대·안테나는 충돌 형상이 없어 여기 잡히지 않는다
결과: 화면 출력 + <세션 폴더>/motion_report.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reachy_cafe.config import load_config  # noqa: E402
from reachy_cafe.robot.hwpaths import ensure_hw_paths  # noqa: E402

ensure_hw_paths(load_config(env={}))

from reachy_motion.library.pose import Pose6  # noqa: E402

TRACK_DEG = 6.0        # 이보다 크게 벌어지면 보고 (지연을 뺀 뒤)
TRACK_MM = 8.0
STALL_S = 0.10         # 상태 메시지 간격이 이보다 길면 끊김
JUMP_DPS = 400.0       # Stewart 관절 실제 속도가 이보다 크면 튐 (XL330 무부하 618°/s의 약 2/3)
CLEAR_MM = 2.0         # MuJoCo 간격이 이보다 작으면 보고


# ---- 읽기 -----------------------------------------------------------------------------
def load_cmd(path: Path) -> dict[str, Any]:
    t, kind, src, pose, ant, body = [], [], [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split(",")
        if len(f) < 12:
            continue
        t.append(float(f[0]))
        kind.append(f[1])
        src.append(f[2])
        pose.append([float(v) for v in f[3:9]])
        ant.append([float(f[9]), float(f[10])])
        body.append(float(f[11]))
    return {"t": np.array(t), "kind": kind, "source": src, "pose": np.array(pose).reshape(-1, 6),
            "ant": np.array(ant).reshape(-1, 2), "body": np.array(body)}


def load_meas(path: Path) -> dict[str, Any]:
    tj, q, th, ph = [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split(",")
        if len(f) < 3:
            continue
        if f[1] == "j" and len(f) >= 11:
            tj.append(float(f[0]))
            q.append([float(v) for v in f[2:11]])
        elif f[1] == "h" and len(f) >= 8:
            th.append(float(f[0]))
            ph.append([float(v) for v in f[2:8]])
    return {"tj": np.array(tj), "q": np.array(q).reshape(-1, 9), "th": np.array(th), "ph": np.array(ph).reshape(-1, 6)}


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---- 자세 계산 ---------------------------------------------------------------------------
def rotations(poses: np.ndarray) -> np.ndarray:
    return np.array([Pose6(*p).matrix()[:3, :3] for p in poses]).reshape(-1, 3, 3)


def angle_deg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """두 회전 사이 각도 (도), 배열 단위."""
    tr = np.einsum("nij,nij->n", ra, rb)  # trace(ra^T rb)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def interp_cmd(cmd: dict[str, Any], t: np.ndarray) -> np.ndarray:
    """시각 t의 명령 자세 (앞뒤 명령 사이 선형 보간, 6자유도 그대로)."""
    out = np.empty((len(t), 6))
    for k in range(6):
        out[:, k] = np.interp(t, cmd["t"], cmd["pose"][:, k])
    return out


def tracking(cmd: dict[str, Any], meas: dict[str, Any]) -> dict[str, Any] | None:
    """실제 머리 자세 vs (지연만큼 앞선) 명령 자세. 지연은 0–500 ms에서 오차 중앙값이 가장 작은 값."""
    th, ph = meas["th"], meas["ph"]
    keep = (th >= cmd["t"][0]) & (th <= cmd["t"][-1] + 0.5)
    th, ph = th[keep], ph[keep]
    if len(th) < 20:
        return None
    rm = rotations(ph)
    step = max(1, len(th) // 3000)  # 지연 찾기는 표본으로
    best = (math.inf, 0.0)
    for lag in np.arange(0.0, 0.501, 0.01):
        rc = rotations(interp_cmd(cmd, th[::step] - lag))
        med = float(np.median(angle_deg(rc, rm[::step])))
        if med < best[0]:
            best = (med, float(lag))
    lag = best[1]
    pc = interp_cmd(cmd, th - lag)
    err_deg = angle_deg(rotations(pc), rm)
    err_mm = np.linalg.norm((pc[:, :3] - ph[:, :3]) * 1000.0, axis=1)
    return {"t": th, "lag_s": lag, "deg": err_deg, "mm": err_mm}


def episodes(t: np.ndarray, flag: np.ndarray, value: np.ndarray, gap_s: float = 0.3) -> list[dict[str, float]]:
    """flag가 참인 구간들 (gap_s 안에 이어지면 하나로). 구간마다 시작·끝·최대값과 그 시각."""
    out: list[dict[str, float]] = []
    idx = np.flatnonzero(flag)
    for i in idx:
        if out and t[i] - out[-1]["end"] <= gap_s:
            ep = out[-1]
            ep["end"] = float(t[i])
            if value[i] > ep["peak"]:
                ep["peak"], ep["at"] = float(value[i]), float(t[i])
        else:
            out.append({"start": float(t[i]), "end": float(t[i]), "peak": float(value[i]), "at": float(t[i])})
    return out


# ---- 그때의 상황 ---------------------------------------------------------------------------
class Context:
    def __init__(self, events: list[dict[str, Any]], cmd: dict[str, Any]):
        self.cmd = cmd
        self.by_kind: dict[str, list[dict[str, Any]]] = {}
        for e in events:
            self.by_kind.setdefault(e["kind"], []).append(e)
        self.times = {k: [e["t"] for e in v] for k, v in self.by_kind.items()}

    def last(self, kind: str, t: float, within: float = math.inf) -> dict[str, Any] | None:
        times = self.times.get(kind, [])
        i = bisect.bisect_right(times, t) - 1
        if i < 0 or t - times[i] > within:
            return None
        return self.by_kind[kind][i]

    def describe(self, t: float) -> str:
        parts = []
        i = max(0, bisect.bisect_right(self.cmd["t"].tolist(), t) - 1)
        if len(self.cmd["t"]):
            parts.append(f"출처={self.cmd['source'][i]}")
        st = self.last("fsm.state", t)
        if st:
            parts.append(f"상태={st.get('state')}")
        gl = self.last("robot.glance", t, within=2.5)
        if gl:
            parts.append(f"힐끗보기={gl.get('target')}({t - gl['t']:.1f}s 전)")
        po = self.last("robot.posture", t, within=5.0)
        if po:
            parts.append(f"자세={po.get('posture')}")
        say = self.last("say", t, within=6.0)
        if say:
            parts.append(f"말=\"{str(say.get('text', ''))[:24]}\"")
        return " ".join(parts)


# ---- MuJoCo -----------------------------------------------------------------------------
class Sim:
    def __init__(self) -> None:
        import mujoco
        import reachy_mini
        from reachy_motion.analysis.goto_replay import ik_joints, new_kinematics

        scene = Path(reachy_mini.__file__).parent / "descriptions" / "reachy_mini" / "mjcf" / "scene.xml"
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(scene))
        self.d = mujoco.MjData(self.m)
        head = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "xl_330")
        body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "body_down_3dprint")
        self.hg = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == head and self.m.geom_contype[g]]
        self.bg = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == body and self.m.geom_contype[g]]
        self._ik, self._kin = ik_joints, new_kinematics()

    def clearance_mm(self) -> float:
        return 1000.0 * min(self.mj.mj_geomDistance(self.m, self.d, a, b, 0.05, None) for a in self.hg for b in self.bg)

    def ik(self, pose: np.ndarray, body: float) -> np.ndarray:
        return np.asarray(self._ik(self._kin, Pose6(*pose).matrix(), float(body)), dtype=np.float64)

    def replay(self, t: np.ndarray, targets: np.ndarray, every_s: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """관절 목표(7개: 몸통+Stewart)를 기록 시각 그대로 물리 시뮬에 넣고 every_s마다 머리-몸통 간격."""
        mj, m, d = self.mj, self.m, self.d
        mj.mj_resetData(m, d)
        d.ctrl[:7] = targets[0]
        for _ in range(1000):
            mj.mj_step(m, d)
        dt = m.opt.timestep
        sim_t, k, next_sample = float(t[0]), 0, float(t[0])
        out_t, out_c = [], []
        while k < len(t):
            while k < len(t) and t[k] <= sim_t + 1e-9:
                if np.all(np.isfinite(targets[k])):
                    d.ctrl[:7] = targets[k]
                k += 1
            if k < len(t) and t[k] - sim_t > 1.0:  # 기록이 오래 비면 건너뛴다 (가만히 있는 구간)
                sim_t = float(t[k]) - dt
            mj.mj_step(m, d)
            sim_t += dt
            if sim_t >= next_sample:
                out_t.append(sim_t)
                out_c.append(self.clearance_mm())
                next_sample = sim_t + every_s
        return np.array(out_t), np.array(out_c)


# ---- 보고 --------------------------------------------------------------------------------
def analyze(folder: Path, sim: bool = True, top: int = 8) -> dict[str, Any]:
    cmd = load_cmd(folder / "motion_cmd.csv")
    meas = load_meas(folder / "motion_meas.csv")
    ctx = Context(load_events(folder / "events.jsonl"), cmd)
    report: dict[str, Any] = {"folder": str(folder)}
    if len(cmd["t"]) == 0 or len(meas["tj"]) == 0:
        report["error"] = "기록이 비어 있음"
        return report
    span = float(cmd["t"][-1] - cmd["t"][0])
    report["commands"] = {"n": int(len(cmd["t"])), "span_s": round(span, 1), "hz": round(len(cmd["t"]) / max(span, 1e-6), 1),
                          "sources": {s: cmd["source"].count(s) for s in sorted(set(cmd["source"]))}}
    report["measured"] = {"joints": int(len(meas["tj"])), "head": int(len(meas["th"]))}

    gaps = np.diff(meas["tj"])
    stall_idx = np.flatnonzero(gaps > STALL_S)
    report["stalls"] = [{"at": round(float(meas["tj"][i]), 2), "gap_ms": round(float(gaps[i]) * 1000), "context": ctx.describe(float(meas["tj"][i]))}
                        for i in stall_idx[np.argsort(-gaps[stall_idx])][:top]]
    report["stall_count"] = int(len(stall_idx))
    report["stall_ms_p99"] = round(float(np.percentile(gaps, 99)) * 1000, 1) if len(gaps) else None

    q = np.degrees(meas["q"][:, 1:7])
    dtj = np.diff(meas["tj"])
    ok = dtj > 0.005
    speed = np.zeros(len(meas["tj"]))
    speed[1:][ok] = np.max(np.abs(np.diff(q, axis=0))[ok] / dtj[ok, None], axis=1)
    eps = episodes(meas["tj"], speed > JUMP_DPS, speed)
    report["jumps"] = [{**{k: round(v, 2) for k, v in e.items()}, "context": ctx.describe(e["at"])}
                       for e in sorted(eps, key=lambda e: -e["peak"])[:top]]
    report["jump_count"] = len(eps)

    # 안테나 떨림: 안테나 명령이 그대로인 0.5 s 구간에서 실제 안테나가 얼마나 움직이나 (머리가 가만할 때 vs 움직일 때)
    ant = np.degrees(meas["q"][:, 7:9])
    still, moving = [], []
    for s in np.arange(meas["tj"][0], meas["tj"][-1] - 0.5, 0.5):
        mi = (meas["tj"] >= s) & (meas["tj"] < s + 0.5)
        ci = (cmd["t"] >= s) & (cmd["t"] < s + 0.5)
        if mi.sum() < 15 or ci.sum() < 5 or np.ptp(np.degrees(cmd["ant"][ci]), axis=0).max() > 0.05:
            continue
        jitter = float(np.abs(np.diff(ant[mi], axis=0)).mean())
        head = float(np.abs(np.diff(q[mi], axis=0)).mean() + np.abs(np.diff(np.degrees(meas["q"][mi, 0]))).mean())
        (still if head < 0.02 else moving).append(jitter)
    report["antenna_jitter"] = {"windows": len(still) + len(moving),
                                "head_still_deg_per_sample": round(float(np.mean(still)), 3) if still else None,
                                "head_moving_deg_per_sample": round(float(np.mean(moving)), 3) if moving else None,
                                "head_moving_share": round(len(moving) / max(1, len(still) + len(moving)), 2)}

    tr = tracking(cmd, meas)
    if tr is not None:
        flag = (tr["deg"] > TRACK_DEG) | (tr["mm"] > TRACK_MM)
        eps = episodes(tr["t"], flag, tr["deg"])
        report["tracking"] = {"lag_ms": round(tr["lag_s"] * 1000), "deg_median": round(float(np.median(tr["deg"])), 2),
                              "deg_p95": round(float(np.percentile(tr["deg"], 95)), 2), "deg_max": round(float(tr["deg"].max()), 2),
                              "mm_p95": round(float(np.percentile(tr["mm"], 95)), 2),
                              "episodes": [{**{k: round(v, 2) for k, v in e.items()}, "context": ctx.describe(e["at"])}
                                           for e in sorted(eps, key=lambda e: -e["peak"])[:top]],
                              "episode_count": len(eps)}

    if sim:
        try:
            s = Sim()
        except Exception as exc:  # noqa: BLE001 - mujoco 없음
            report["sim_error"] = f"{type(exc).__name__}: {exc}"
        else:
            targets = np.array([s.ik(p, b) for p, b in zip(cmd["pose"], cmd["body"])])
            ct, cc = s.replay(cmd["t"], targets)
            mt, mc = s.replay(meas["tj"], meas["q"][:, :7])
            for name, (tt, cl) in (("clearance_cmd", (ct, cc)), ("clearance_meas", (mt, mc))):
                eps = [{**e, "peak": -e["peak"]} for e in episodes(tt, cl < CLEAR_MM, -cl)]
                report[name] = {"min_mm": round(float(cl.min()), 2), "p01_mm": round(float(np.percentile(cl, 1)), 2),
                                "episodes": [{**{k: round(v, 2) for k, v in e.items()}, "context": ctx.describe(e["at"])}
                                             for e in sorted(eps, key=lambda e: e["peak"])[:top]],
                                "episode_count": len(eps)}
    return report


def print_report(r: dict[str, Any]) -> None:
    print(f"== {r['folder']}")
    if "error" in r:
        print("  " + r["error"])
        return
    c = r["commands"]
    print(f"  명령 {c['n']}개, {c['span_s']} s, {c['hz']} Hz, 출처별 {c['sources']} | 실제 값: 관절 {r['measured']['joints']}, 머리 {r['measured']['head']}")
    print(f"\n[상태 끊김 > {STALL_S * 1000:.0f} ms] {r['stall_count']}번, 간격 99백분위 {r['stall_ms_p99']} ms")
    for s in r["stalls"]:
        print(f"  {s['at']:8.2f}s  {s['gap_ms']:5d} ms  {s['context']}")
    print(f"\n[튐: Stewart 관절 > {JUMP_DPS:.0f}°/s] {r['jump_count']}번")
    for e in r["jumps"]:
        print(f"  {e['at']:8.2f}s  {e['peak']:6.0f}°/s  {e['context']}")
    a = r.get("antenna_jitter")
    if a:
        print(f"\n[안테나 떨림: 안테나 명령이 그대로인 0.5 s 구간 {a['windows']}개] 머리 가만할 때 {a['head_still_deg_per_sample']}°/샘플, "
              f"움직일 때 {a['head_moving_deg_per_sample']}°/샘플, 머리가 움직인 비율 {a['head_moving_share']}")
    if "tracking" in r:
        t = r["tracking"]
        print(f"\n[추종 오차] 지연 {t['lag_ms']} ms 보정 뒤 각도 중앙값 {t['deg_median']}°, 95% {t['deg_p95']}°, 최대 {t['deg_max']}°, "
              f"위치 95% {t['mm_p95']} mm | {TRACK_DEG}° 또는 {TRACK_MM} mm 넘는 구간 {t['episode_count']}개")
        for e in t["episodes"]:
            print(f"  {e['at']:8.2f}s  {e['peak']:5.1f}°  ({e['end'] - e['start']:.1f} s)  {e['context']}")
    for name, label in (("clearance_cmd", "명령 경로"), ("clearance_meas", "실제 관절 경로")):
        if name in r:
            c = r[name]
            print(f"\n[MuJoCo 머리-몸통 간격: {label}] 최소 {c['min_mm']} mm, 1백분위 {c['p01_mm']} mm | {CLEAR_MM} mm 미만 구간 {c['episode_count']}개")
            for e in c["episodes"]:
                print(f"  {e['at']:8.2f}s  {e['peak']:5.1f} mm  {e['context']}")
    if "sim_error" in r:
        print(f"\n[MuJoCo 생략] {r['sim_error']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="모션 기록 분석 (추종 오차·끊김·튐·머리-몸통 간격)")
    parser.add_argument("folder", nargs="?", help="logs/<세션> (생략하면 기록이 있는 마지막 세션)")
    parser.add_argument("--no-sim", action="store_true", help="MuJoCo 재생 생략")
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    if args.folder:
        folder = Path(args.folder)
    else:
        found = sorted(p.parent for p in (ROOT / "logs").glob("*/motion_cmd.csv"))
        if not found:
            print("모션 기록이 있는 세션이 없습니다 (config [logging] record_motion = true 로 키오스크를 실행)")
            return 1
        folder = found[-1]
    report = analyze(folder, sim=not args.no_sim, top=args.top)
    print_report(report)
    (folder / "motion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n결과: {folder / 'motion_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
