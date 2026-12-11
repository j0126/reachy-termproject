"""IP 설정: 로봇(Reachy Mini) IP를 찾거나 바꾸고, 이 PC(두뇌 PC)의 주소를 보여 준다.

시작 메뉴의 '4) IP 설정'이 이 파일을 실행한다. 명령으로도 쓸 수 있다:

  python tools/ip_setup.py                  대화형: 지금 설정을 확인하고 새 IP 입력 또는 자동으로 찾기(s)
  python tools/ip_setup.py 192.168.0.23     로봇 IP를 바로 저장
  python tools/ip_setup.py --scan           이 PC와 같은 네트워크에서 로봇을 찾아 저장
  python tools/ip_setup.py --show           보기만

로봇 IP는 config/local.toml(이 PC 전용, git에 올리지 않음)의 [robot] host에 저장되고, 키오스크·사전 점검이 자동으로 읽는다.
어느 값이 쓰이나: --robot-host 인자 > REACHY_HOST 환경 변수 > config/local.toml > config/default.toml(192.168.0.15).
라즈베리파이는 같은 공유기 안의 두뇌 PC를 스스로 찾으므로 보통 Pi 쪽은 바꿀 것이 없다.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ipaddress
import json
import os
import re
import socket
import sys
import tomllib
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reachy_cafe import config  # noqa: E402

# 프록시 환경 변수가 있어도 공유기 안의 기기에는 바로 붙는다
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*$")
YES, NO = ("y", "yes", "ㅛ"), ("n", "no", "ㅜ")  # 한글 자판 상태에서 눌러도


# ---- 확인·찾기 -------------------------------------------------------------------------------
def probe(host: str, port: int = 8000, timeout: float = 1.5) -> dict[str, Any] | None:
    """host가 Reachy Mini daemon이면 상태(JSON)를, 아니면 None.

    이 PC의 키오스크 서버도 8000 포트를 쓰지만 /api/daemon/status가 없어(404) 걸러진다.
    """
    try:
        with _OPENER.open(f"http://{host}:{port}/api/daemon/status", timeout=timeout) as resp:
            data = json.loads(resp.read(65536).decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - 응답 없음, 다른 기기, JSON 아님
        return None
    if isinstance(data, dict) and (data.get("type") == "daemon_status" or "robot_name" in data):
        return data
    return None


def describe(status: Mapping[str, Any]) -> str:
    parts = [str(status.get("robot_name") or "Reachy Mini")]
    if status.get("version"):
        parts.append(f"daemon {status['version']}")
    if status.get("state"):
        parts.append(f"상태 {status['state']}")
    return ", ".join(parts)


def is_ipv4(text: str) -> bool:
    try:
        ipaddress.IPv4Address(text)
    except ValueError:
        return False
    return True


def valid_host(text: str) -> bool:
    """IPv4 주소(192.168.0.15) 또는 이름(reachy-mini.local). 덜 쓴 IP(192.168.0)는 아니다."""
    text = text.strip()
    if is_ipv4(text):
        return True
    if re.fullmatch(r"[\d.]+", text):
        return False
    return len(text) <= 253 and bool(_HOSTNAME_RE.match(text))


def same_network(a: str, b: str) -> bool:
    """같은 공유기(/24) 안인지. 이름(reachy-mini.local)이면 모른다(False)."""
    return is_ipv4(a) and is_ipv4(b) and a.split(".")[:3] == b.split(".")[:3]


def route_ip(target: str = "192.168.0.1") -> str | None:
    """target으로 갈 때 쓰는 이 PC의 주소 (UDP 소켓을 연결만 하고 패킷은 보내지 않는다)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((target, 80))
            return str(s.getsockname()[0])
    except OSError:
        return None


def local_ipv4s() -> list[str]:
    """이 PC의 IPv4 주소. 루프백·자동 주소(169.254)는 뺀다. 유선·무선이 모두 연결돼 있으면 둘 다 나온다."""
    found: list[str] = []
    route = route_ip()
    if route:
        found.append(route)
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        infos = []
    for info in infos:
        ip = str(info[4][0])
        if ip not in found:
            found.append(ip)
    return [ip for ip in found
            if not ipaddress.IPv4Address(ip).is_loopback and not ipaddress.IPv4Address(ip).is_link_local]


def subnets(ips: list[str], limit: int = 4) -> list[ipaddress.IPv4Network]:
    """이 PC 주소들이 속한 /24 대역 (사설 주소만, 겹치면 하나로)."""
    nets: list[ipaddress.IPv4Network] = []
    for ip in ips:
        if not is_ipv4(ip) or not ipaddress.IPv4Address(ip).is_private or ipaddress.IPv4Address(ip).is_loopback:
            continue
        net = ipaddress.IPv4Network(f"{ip}/24", strict=False)
        if net not in nets:
            nets.append(net)
    return nets[:limit]


def scan(port: int = 8000, ips: list[str] | None = None, timeout: float = 0.8,
         workers: int = 64) -> list[tuple[str, dict[str, Any]]]:
    """이 PC와 같은 /24 대역에서 로봇 daemon을 찾는다. 대역 하나에 약 3초."""
    mine = local_ipv4s() if ips is None else ips
    targets = [str(h) for net in subnets(mine) for h in net.hosts() if str(h) not in mine]
    found: list[tuple[str, dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for host, status in zip(targets, pool.map(lambda h: probe(h, port, timeout), targets)):
            if status is not None:
                found.append((host, status))
    return found


# ---- 저장 ------------------------------------------------------------------------------------
def local_robot_host(path: Path | None = None) -> str | None:
    """config/local.toml에 저장된 로봇 IP (없으면 None)."""
    path = path or config.LOCAL_CONFIG
    if not path.is_file():
        return None
    with path.open("rb") as f:
        host = tomllib.load(f).get("robot", {}).get("host")
    return str(host) if host else None


def save_robot_host(host: str, path: Path | None = None) -> Path:
    return config.write_overlay({"robot": {"host": host.strip()}}, path or config.LOCAL_CONFIG)


def source_of(env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    if env.get("REACHY_HOST"):
        return "REACHY_HOST 환경 변수"
    if local_robot_host() is not None:
        return "config/local.toml, 이 PC 설정"
    return "config/default.toml 기본값"


# ---- 화면 ------------------------------------------------------------------------------------
def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def report(cfg: Mapping[str, Any]) -> None:
    host = str(cfg["robot"]["host"])
    robot_port, kiosk_port = int(cfg["robot"].get("port", 8000)), int(cfg["server"]["port"])
    print("== Reachy Café IP 설정 ==")
    print(f"\n[로봇] {host}  ({source_of()})")
    status = probe(host, robot_port)
    if status:
        print(f"  연결됨: {describe(status)}")
    else:
        print("  응답 없음: 로봇 전원, 이 PC와 같은 공유기인지 확인. IP가 바뀌었으면 아래에서 s (자동으로 찾기)")

    mine = local_ipv4s()
    print("\n[이 PC] 키오스크 화면 주소 (라즈베리파이나 다른 기기의 브라우저에서 열기)")
    if not mine:
        print("  네트워크 주소가 없습니다: 공유기(Wi-Fi 또는 유선)에 연결하세요")
    for ip in mine:
        tag = "   ← 로봇과 같은 네트워크" if same_network(ip, host) else ""
        print(f"  http://{ip}:{kiosk_port}/kiosk{tag}")
    print(f"  이 PC에서: http://localhost:{kiosk_port}/operator (오퍼레이터 패널)")

    near = [ip for ip in mine if same_network(ip, host)] or [ip for ip in mine if ipaddress.IPv4Address(ip).is_private]
    print("\n[라즈베리파이] 같은 공유기 안의 이 PC를 스스로 찾습니다 (따로 설정하지 않아도 됨).")
    if near:
        print(f"  더 빨리 붙게 하려면 Pi의 pi_agent/kiosk.env에:  BRAIN_HOST={','.join(near)}")
    if near and is_ipv4(host) and not same_network(near[0], host):
        print(f"\n주의: 이 PC({', '.join(near)})와 로봇({host})이 다른 네트워크입니다. 같은 공유기에 연결하세요.")


def save(host: str) -> None:
    path = save_robot_host(host)
    print(f"  저장했습니다: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} → [robot] host = \"{host}\"")
    if os.environ.get("REACHY_HOST"):
        print("  주의: REACHY_HOST 환경 변수가 있어 그 값이 먼저 쓰입니다 (환경 변수를 지우세요)")
    print("  다음: 메뉴 2) 사전 점검 → 3) 키오스크 실행")


def set_host(host: str, port: int, interactive: bool) -> int:
    host = host.strip()
    if not valid_host(host):
        print(f"  '{host}'는 IP 형식이 아닙니다 (예: 192.168.0.15)")
        return 2
    status = probe(host, port)
    if status:
        print(f"  {host}: 연결됨 ({describe(status)})")
    else:
        print(f"  {host}: 응답 없음 (로봇 전원, 같은 공유기인지 확인)")
        if interactive and ask("  그래도 저장할까요? [y/N] ").lower() not in YES:
            print("  저장하지 않았습니다.")
            return 1
    save(host)
    return 0


def scan_and_save(port: int, interactive: bool) -> int:
    mine = local_ipv4s()
    nets = subnets(mine)
    if not nets:
        print("이 PC가 공유기(사설 네트워크)에 연결돼 있지 않아 찾을 수 없습니다.")
        return 1
    print(f"\n같은 네트워크({', '.join(str(n) for n in nets)})에서 로봇을 찾는 중... (대역마다 약 3초)")
    found = scan(port, mine)
    if not found:
        print("  로봇을 찾지 못했습니다. 로봇 전원과 Wi-Fi(이 PC와 같은 공유기)를 확인하세요.")
        print("  로봇 IP를 알면 직접 입력하세요 (공유기 관리 페이지의 연결된 기기 목록에서도 볼 수 있음).")
        return 1
    for k, (host, status) in enumerate(found, 1):
        print(f"  {k}) {host}  {describe(status)}")
    if len(found) == 1:
        host = found[0][0]
        if interactive and ask(f"  {host}로 저장할까요? [Y/n] ").lower() in NO:
            print("  저장하지 않았습니다.")
            return 1
    elif not interactive:
        print("  로봇이 여러 대입니다. 쓸 IP를 골라 다시 실행하세요: python tools/ip_setup.py <IP>")
        return 1
    else:
        pick = ask("  쓸 로봇 번호 (Enter = 취소): ")
        if not pick.isdigit() or not 1 <= int(pick) <= len(found):
            print("  저장하지 않았습니다.")
            return 1
        host = found[int(pick) - 1][0]
    save(host)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(prog="ip_setup", description="로봇 IP 찾기·바꾸기, 이 PC 주소 보기")
    ap.add_argument("host", nargs="?", help="저장할 로봇 IP (예: 192.168.0.23)")
    ap.add_argument("--scan", action="store_true", help="같은 네트워크에서 로봇을 찾아 저장")
    ap.add_argument("--show", action="store_true", help="보기만 (저장하지 않음)")
    args = ap.parse_args(argv)
    cfg = config.load_config()
    port = int(cfg["robot"].get("port", 8000))
    if args.host:
        return set_host(args.host, port, interactive=False)
    report(cfg)
    interactive = sys.stdin.isatty()
    if args.show:
        return 0
    if args.scan:
        return scan_and_save(port, interactive)
    if not interactive:
        return 0
    while True:
        ans = ask("\n로봇 IP 바꾸기: 새 IP 입력 / s = 자동으로 찾기 / Enter = 그대로 두고 끝\n> ")
        if not ans:
            print("바꾸지 않았습니다.")
            return 0
        if ans.lower() in ("s", "scan", "ㄴ"):
            return scan_and_save(port, interactive=True)
        if valid_host(ans):
            return set_host(ans, port, interactive=True)
        print(f"  '{ans}'는 IP 형식이 아닙니다 (예: 192.168.0.15)")


if __name__ == "__main__":
    raise SystemExit(main())
