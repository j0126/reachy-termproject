"""설정 로딩: config/default.toml 위에 이 PC 전용 config/local.toml과 덮어쓰기 파일을 차례로 합치고, 환경 변수를 적용한다."""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DEFAULT_CONFIG = CONFIG_DIR / "default.toml"


def deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def load_config(*overlays: str | Path, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """기본 설정 → config/local.toml(있으면) → 덮어쓰기 파일들 → REACHY_HOST 환경 변수 (뒤가 앞을 덮는다)."""
    env = os.environ if env is None else env
    with DEFAULT_CONFIG.open("rb") as f:
        cfg: dict[str, Any] = tomllib.load(f)
    local = [LOCAL_CONFIG] if LOCAL_CONFIG.is_file() else []
    for path in [*local, *(_resolve(o) for o in overlays)]:
        with path.open("rb") as f:
            try:
                cfg = deep_merge(cfg, tomllib.load(f))
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"{path}: 설정 파일 형식 오류 ({exc}). 고치거나 지우세요") from exc
    host = env.get("REACHY_HOST")
    if host:
        cfg["robot"]["host"] = host
    return cfg


# 이 PC에서만 쓰는 값: 로봇 IP(시작 메뉴 'IP 설정', tools/ip_setup.py)와 배치 보정(tools/spike_connection.py).
# load_config가 기본 설정 위에 자동으로 읽는다. git에는 올리지 않는다 (.gitignore)
LOCAL_CONFIG = CONFIG_DIR / "local.toml"
CALIBRATION_FILE = LOCAL_CONFIG  # 예전 이름 (보정 값도 같은 파일에)
_LOCAL_HEADER = ("# 이 PC에서만 쓰는 설정 (git에 올리지 않음). 시작 메뉴 'IP 설정'과 tools/spike_connection.py가 쓴다.\n"
                 "# 키오스크·사전 점검이 config/default.toml 위에 자동으로 읽는다. 손으로 고쳐도 되고, 지우면 기본값으로 돌아간다.\n")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(round(float(value), 4)) if isinstance(value, float) else str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    raise TypeError(f"unsupported TOML value: {value!r}")


def write_overlay(updates: Mapping[str, Mapping[str, Any]], path: str | Path | None = None) -> Path:
    """덮어쓰기 TOML([섹션] 키 = 값, 한 단계만)에 updates를 합쳐 쓴다. 기존 값은 유지하고 같은 키만 바꾼다.

    path를 주지 않으면 이 PC 전용 config/local.toml.
    """
    target = Path(path) if path is not None else LOCAL_CONFIG
    current: dict[str, Any] = {}
    if target.is_file():
        with target.open("rb") as f:
            current = tomllib.load(f)
    merged = deep_merge(current, {k: dict(v) for k, v in updates.items()})
    lines = [_LOCAL_HEADER.rstrip("\n")]
    for section, values in merged.items():
        if not isinstance(values, Mapping):
            raise TypeError(f"top-level key {section!r} must be a section")
        lines.append(f"\n[{section}]")
        for key, value in values.items():
            lines.append(f"{key} = {_toml_value(value)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
