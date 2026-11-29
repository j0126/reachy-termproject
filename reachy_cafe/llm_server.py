"""로컬 LLM 서버 (llama.cpp llama-server + Gemma 4 E4B, HW3 A0 구성) 실행.

    start_windows.bat llm        # 따로 띄우기 (Ctrl+C로 끔)
    키오스크는 [llm] autostart = true면 서버가 없을 때 같이 띄우고, 끝날 때 끈다

실행 파일은 llama.cpp 공식 Windows 빌드(b11680, CUDA 13.4: RTX 50 시리즈용), 모델은 Hugging Face 캐시의 GGUF(HW3와 같은
고정 revision)를 쓴다. 둘 다 없으면 None을 돌려주고 키오스크는 규칙 NLU만으로 돈다.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def server_exe(cfg: dict[str, Any]) -> Path:
    return Path(os.path.expandvars(str(cfg["llm_server"]["exe"])))


def model_path(cfg: dict[str, Any]) -> Path | None:
    s = cfg["llm_server"]
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(s["model_repo"], s["model_file"], revision=s.get("model_revision") or None,
                                    local_files_only=True))
    except Exception:  # noqa: BLE001 - 아직 안 받음
        return None


def server_command(cfg: dict[str, Any]) -> list[str] | None:
    """llama-server 명령. 실행 파일이나 모델이 없으면 None."""
    s = cfg["llm_server"]
    exe, model = server_exe(cfg), model_path(cfg)
    if not exe.is_file() or model is None:
        return None
    return [str(exe), "--model", str(model), "--alias", str(s["alias"]), "--host", str(s["host"]),
            "--port", str(s["port"]), "--ctx-size", str(s["ctx_size"]), "--n-gpu-layers", str(s["n_gpu_layers"]),
            "--parallel", str(s["parallel"]), *map(str, s.get("extra_args", []))]


def start_server(cfg: dict[str, Any], log_path: Path | None) -> subprocess.Popen[bytes] | None:
    """백그라운드로 띄운다 (창 없이, 출력은 log_path). 띄울 수 없으면 None."""
    cmd = server_command(cfg)
    if cmd is None:
        return None
    out = open(log_path, "ab") if log_path is not None else subprocess.DEVNULL  # noqa: SIM115 - 프로세스가 쓴다
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, creationflags=flags)


def main() -> int:
    import argparse

    from .config import load_config

    parser = argparse.ArgumentParser(description="로컬 LLM 서버 (llama-server + Gemma 4 E4B)")
    parser.add_argument("--config", action="append", default=[], help="덮어쓸 TOML")
    parser.add_argument("--dry-run", action="store_true", help="명령만 출력")
    args = parser.parse_args()
    cfg = load_config(*args.config) if args.config else load_config()
    cmd = server_command(cfg)
    if cmd is None:
        print(f"llama-server 또는 모델이 없습니다.\n  실행 파일: {server_exe(cfg)}\n  모델: {cfg['llm_server']['model_repo']}/"
              f"{cfg['llm_server']['model_file']} (Hugging Face 캐시)")
        return 1
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    print(f"OpenAI 호환 API: http://{cfg['llm_server']['host']}:{cfg['llm_server']['port']}/v1  (Ctrl+C로 끔)")
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
