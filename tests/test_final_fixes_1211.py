"""12/11 제출 전 점검에서 고친 것의 회귀 테스트.

1. NLU: 정규식의 \\b가 백스페이스 문자(0x08)로 깨져 있었고, 여러 메뉴 뒤의 "둘 다"를 두 잔으로 읽었다
2. FSM: 카드 슬롯 에이전트가 끊긴 사이 카드를 빼면 결제 뒤에 멈췄다, 담긴 주문만 되풀이하면 IndexError,
   LLM 결과가 같은 손님 것인지 id(session)으로 봤다
3. 서버: 에이전트가 다시 붙은 뒤 옛 연결이 늦게 닫히면 카드 슬롯을 끊긴 것으로 봤다
4. 앱: 카메라가 되는데 오퍼레이터가 얼굴 프리셋을 고르면 두 값이 섞였다
5. 행동: 줄 선 말 두 개가 합성 속도에 따라 순서가 바뀔 수 있었다
6. 이 PC 전용 설정(config/local.toml)과 IP 설정 도구(tools/ip_setup.py), 시작 스크립트
"""

from __future__ import annotations

import asyncio
import http.server
import json
import re
import socket
import threading
import tomllib
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness
from fastapi.testclient import TestClient

import reachy_cafe.config as config
from reachy_cafe.app import App
from reachy_cafe.behavior.acts import Act
from reachy_cafe.bus import Event, EventBus, EventLog
from reachy_cafe.dialogue import nlu as nlu_module
from reachy_cafe.dialogue.menu import Menu
from reachy_cafe.dialogue.nlu import NLU
from reachy_cafe.kiosk_server.hub import Hub
from reachy_cafe.kiosk_server.server import create_app
from tools import ip_setup

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "kiosk_ui"


# ---- 1. NLU ------------------------------------------------------------------------------------------
def test_sources_have_no_control_characters() -> None:
    """패치 스크립트를 거치며 "\\b"가 백스페이스 문자가 된 적이 있다 (nlu.py의 "both hot" 정규식)."""
    bad = []
    for path in [*ROOT.joinpath("reachy_cafe").rglob("*.py"), *ROOT.joinpath("tools").glob("*.py"),
                 *ROOT.joinpath("kiosk_ui").glob("*.js"), *ROOT.joinpath("pi_agent").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        bad += [f"{path.name}:{text[:i].count(chr(10)) + 1}" for i, ch in enumerate(text)
                if ord(ch) < 32 and ch not in "\t\n\r"]
    assert bad == []


def test_english_shared_option_needs_a_whole_word() -> None:
    assert nlu_module._SHARED_OPT_RE.search("a mocha and a latte both hot")
    assert nlu_module._SHARED_OPT_RE.search("two lattes and a mocha, all iced")
    assert not nlu_module._SHARED_OPT_RE.search("a mocha and a latte, overall hot")


@pytest.mark.parametrize("text, expected", [
    ("아메리카노랑 라떼 둘 다 아이스", [("americano", None, "ice"), ("latte", None, "ice")]),  # 예전: 라떼 2잔
    ("카페라떼랑 바닐라라떼 둘다 따뜻하게 주세요", [("latte", None, "hot"), ("vanilla_latte", None, "hot")]),
    # 앞 메뉴에 수량을 말했으면 '라떼 두 잔'일 수도 있어 예전대로 둔다
    ("아메리카노 하나랑 라떼 둘 다 아이스로", [("americano", 1, "ice"), ("latte", 2, "ice")]),
    ("자몽 허니티 하나랑 히비스커스 하나 둘 다 차갑게 해 주세요",
     [("honey_grapefruit_tea", 1, "ice"), ("hibiscus_tea", 1, "ice")]),
    ("바닐라라떼 하나 녹차라떼 둘", [("vanilla_latte", 1, None), ("green_tea_latte", 2, None)]),
])
def test_both_after_several_drinks_is_not_a_quantity(nlu: NLU, text: str, expected: list[tuple]) -> None:
    intent = nlu.parse(text)
    assert intent.name == "order_item"
    assert [(e["item"], e["qty"], e["temp"]) for e in intent.items] == expected


# ---- 2. FSM ------------------------------------------------------------------------------------------
def to_payment(h: Harness) -> None:
    h.human("ENGAGED")
    h.say("따뜻한 라떼 레귤러 하나 주세요")
    h.say("네")
    assert h.state == "PAY_WAIT_CARD"


def test_card_taken_out_while_the_slot_agent_was_offline_finishes_the_order(h: Harness) -> None:
    h.fsm.on_device("connected", h.now)
    h.fsm.on_device("hello", h.now, card="out")
    to_payment(h)
    h.card("in")
    h.advance(2.1)
    assert h.state == "PAY_REMOVE_CARD"
    h.fsm.on_device("disconnected", h.now)               # Wi-Fi가 잠깐 끊긴 사이 손님이 카드를 뺐다
    h.advance(1.0)
    h.fsm.on_device("connected", h.now)
    h.fsm.on_device("hello", h.now, card="out")          # 다시 붙은 에이전트는 지금 상태만 알린다
    assert h.state == "DONE" and not h.fsm.card_in       # 예전: '카드를 빼 주세요'에 머물러 다음 손님도 막혔다


def test_hello_with_the_same_card_state_changes_nothing(h: Harness) -> None:
    to_payment(h)
    h.fsm.on_device("hello", h.now, card="out")
    assert h.state == "PAY_WAIT_CARD"
    h.fsm.on_device("hello", h.now, card="in")           # 끊긴 사이 카드를 넣음 → 결제 시작
    assert h.state == "PAY_PROCESSING"
    h.card("in")                                         # 에이전트가 hello 뒤에 보내는 card in은 그대로 무시된다
    assert h.state == "PAY_PROCESSING"


def test_repeating_drinks_already_in_the_cart_during_an_option_question_asks_again(h: Harness) -> None:
    order = "카페라떼 아이스 레귤러 2잔이랑 바닐라 라떼 따뜻한 라지 1잔 주세요"
    h.human("ENGAGED")
    h.advance(1.0)
    h.say(order)
    assert h.state == "CART"
    h.advance(2.0)
    h.touch("add_more")                                  # 장바구니에서 '더 주문하기'
    h.advance(1.0)
    h.say("라떼 하나")                                    # 온도를 묻는다
    h.advance(1.0)
    assert h.state == "OPTIONS"
    before = [(ln.item_id, ln.qty, ln.temp, ln.size) for ln in h.fsm.session.cart.lines]
    h.say(order)                                         # 예전: IndexError로 대답이 없었다
    assert h.state == "OPTIONS"
    assert h.fsm.session.pending is not None and h.fsm.session.pending.item_id == "latte"
    assert [(ln.item_id, ln.qty, ln.temp, ln.size) for ln in h.fsm.session.cart.lines] == before
    assert h.out.last_say().name == "options"


def test_llm_result_is_matched_to_the_session_number(h: Harness) -> None:
    h.human("ENGAGED")
    h.touch("start")
    request = h.fsm.llm_request("아메리카노 4잔 따뜻한거 작은거 라떼 시원한거 작은거 3잔")
    assert request is not None and request["session"] == h.fsm.session.id
    assert h.fsm.llm_request_current(request)
    h.fsm.reset(h.now)                                   # 그사이 손님이 바뀜
    assert not h.fsm.llm_request_current(request)


# ---- 3. 서버 -----------------------------------------------------------------------------------------
def test_a_late_close_of_the_old_device_socket_is_not_a_disconnect() -> None:
    log = EventLog(None)
    records: list[dict[str, Any]] = []
    log.add_listener(records.append)
    client = TestClient(create_app(Hub(), EventBus(log), UI_DIR))

    def device_states() -> list[str]:
        return [r.get("state") for r in records if r["kind"] == "device"]

    with client.websocket_connect("/ws/device") as old:
        old.send_json({"type": "hello", "agent": "card_slot", "card": "out"})
        with client.websocket_connect("/ws/device") as new:   # 에이전트가 다시 붙음 (옛 연결은 서버에 아직 남음)
            new.send_json({"type": "hello", "agent": "card_slot", "card": "out"})
            old.close()
            new.send_json({"type": "card", "state": "in"})    # 새 연결이 살아 있는지 확인 겸
            for _ in range(50):
                if any(r["kind"] == "card" for r in records):
                    break
                threading.Event().wait(0.02)
            assert "disconnected" not in device_states()      # 예전: 여기서 '카드 슬롯 끊김'
    for _ in range(50):
        if "disconnected" in device_states():
            break
        threading.Event().wait(0.02)
    assert device_states().count("disconnected") == 1         # 마지막 연결이 닫혀야 끊김


# ---- 4. 앱 -------------------------------------------------------------------------------------------
def test_operator_face_preset_replaces_the_camera(cfg: dict[str, Any]) -> None:
    async def run() -> None:
        app = App(cfg, log_to_file=False)
        app.use_sim_faces = False                            # 카메라가 되는 실제 로봇처럼
        seen: list[int] = []
        app.estimator.update_faces = lambda faces, now: seen.append(len(faces))  # type: ignore[method-assign]
        face = {"id": 1, "cx": 0.5, "cy": 0.5, "h": 0.3, "yaw": 0.0, "pitch": 0.0}
        app.route(Event("vision.faces", {"faces": [face]}), 1.0)
        assert seen == [1]
        app.route(Event("operator", {"action": "faces", "preset": "none"}), 2.0)
        assert app.use_sim_faces
        app.route(Event("vision.faces", {"faces": [face]}), 3.0)
        assert seen == [1]                                   # 프리셋을 고른 동안 카메라 얼굴은 쓰지 않는다
    asyncio.run(run())


def test_device_hello_passes_the_card_state_to_the_fsm(cfg: dict[str, Any]) -> None:
    async def run() -> None:
        app = App(cfg, log_to_file=False)
        calls: list[tuple[Any, Any]] = []
        app.fsm.on_device = lambda state, now, card=None: calls.append((state, card))  # type: ignore[method-assign]
        app.route(Event("device", {"state": "hello", "agent": "card_slot", "card": "out"}), 1.0)
        assert calls == [("hello", "out")]
    asyncio.run(run())


# ---- 5. 행동: 줄 선 말은 들어온 차례대로 ------------------------------------------------------------------
def test_queued_lines_are_spoken_in_order(cfg: dict[str, Any], menu: Menu) -> None:
    from test_behavior import make

    async def run() -> None:
        behavior, robot, _hub, records = make(cfg, menu)
        delays = {"no_food": 0.05, "greet_menu": 0.0}        # 앞 문장이 합성에 더 오래 걸림

        async def speak(text: str, lang: str) -> None:
            key = next((k for k in delays if behavior.nlg.text(k, lang) == text), "")
            await asyncio.sleep(delays.get(key, 0.0))
            records.append({"kind": "spoken", "key": key})
            await asyncio.sleep(0.01)

        robot.speak = speak  # type: ignore[method-assign]
        behavior.perform(Act("menu", say="greet_menu", screen="menu"))
        behavior.perform(Act("no_food", say="no_food", interrupt=False, clear_overlay=False))
        behavior.perform(Act("again", say="greet_menu", interrupt=False, clear_overlay=False))
        await asyncio.sleep(0.5)
        spoken = [r["key"] for r in records if r["kind"] == "spoken"]
        assert spoken == ["greet_menu", "no_food", "greet_menu"]   # 예전: no_food가 늦게 합성되면 뒤로 밀렸다
    asyncio.run(run())


# ---- 6. 이 PC 전용 설정과 IP 설정 ------------------------------------------------------------------------
@pytest.fixture
def local_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "local.toml"
    monkeypatch.setattr(config, "LOCAL_CONFIG", path)
    monkeypatch.delenv("REACHY_HOST", raising=False)
    return path


def test_local_config_sits_between_the_default_and_explicit_overlays(local_toml: Path) -> None:
    assert config.load_config(env={})["robot"]["host"] == "192.168.0.15"
    config.write_overlay({"robot": {"host": "192.168.0.23"}})           # 기본 경로 = config/local.toml
    assert local_toml.is_file()
    assert config.load_config(env={})["robot"]["host"] == "192.168.0.23"
    assert config.load_config("config/sim.toml", env={})["robot"]["host"] == "127.0.0.1"   # 시뮬 설정이 이긴다
    assert config.load_config(env={"REACHY_HOST": "10.0.0.9"})["robot"]["host"] == "10.0.0.9"
    mock = config.load_config("config/dev_laptop.toml", env={})
    assert mock["robot"]["mode"] == "mock" and mock["robot"]["host"] == "192.168.0.23"
    config.write_overlay({"robot": {"screen_point": [0.2, 0.25, -0.1]}})  # 배치 보정도 같은 파일에, IP는 그대로
    with local_toml.open("rb") as f:
        assert tomllib.load(f)["robot"] == {"host": "192.168.0.23", "screen_point": [0.2, 0.25, -0.1]}


def test_broken_local_config_names_the_file(local_toml: Path) -> None:
    local_toml.write_text("[robot\nhost = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="local.toml"):
        config.load_config(env={})


def test_valid_host() -> None:
    for good in ("192.168.0.15", " 10.0.0.7 ", "reachy-mini.local", "robot1"):
        assert ip_setup.valid_host(good), good
    for bad in ("", "192.168.0", "192.168.0.256", "http://192.168.0.15", "a b", "-x.local", "192.168.0.15:8000"):
        assert not ip_setup.valid_host(bad), bad


def _serve(routes: dict[str, Any]) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = routes.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_probe_tells_the_robot_daemon_from_other_servers() -> None:
    robot = _serve({"/api/daemon/status": {"type": "daemon_status", "robot_name": "reachy_mini", "state": "running",
                                           "version": "1.11.0"}})
    kiosk = _serve({"/healthz": {"ok": True}})                    # 이 PC의 키오스크 서버처럼 daemon이 아닌 것
    other = _serve({"/api/daemon/status": {"hello": "world"}})
    try:
        status = ip_setup.probe("127.0.0.1", robot.server_address[1])
        assert status is not None and ip_setup.describe(status) == "reachy_mini, daemon 1.11.0, 상태 running"
        assert ip_setup.probe("127.0.0.1", kiosk.server_address[1]) is None
        assert ip_setup.probe("127.0.0.1", other.server_address[1]) is None
    finally:
        for server in (robot, kiosk, other):
            server.shutdown()
            server.server_close()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    assert ip_setup.probe("127.0.0.1", closed_port, timeout=0.5) is None


def test_subnets_are_private_24s_without_duplicates() -> None:
    nets = ip_setup.subnets(["192.168.0.16", "192.168.0.17", "10.8.134.165", "8.8.8.8", "127.0.0.1"])
    assert [str(n) for n in nets] == ["192.168.0.0/24", "10.8.134.0/24"]


def fake_robots(*hosts: str):
    def probe(host: str, port: int = 8000, timeout: float = 1.5) -> dict[str, Any] | None:
        return {"type": "daemon_status", "robot_name": "reachy_mini"} if host in hosts else None
    return probe


def test_scan_checks_the_whole_24_but_not_this_pc(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    found_probe = fake_robots("192.168.7.15")

    def probe(host: str, port: int = 8000, timeout: float = 1.5) -> dict[str, Any] | None:
        seen.append(host)
        return found_probe(host)

    monkeypatch.setattr(ip_setup, "probe", probe)
    found = ip_setup.scan(8000, ["192.168.7.20", "8.8.8.8"])
    assert [host for host, _ in found] == ["192.168.7.15"]
    assert len(seen) == 253 and "192.168.7.20" not in seen      # 공인 주소의 대역은 훑지 않는다


def test_scan_saves_the_only_robot(local_toml: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(ip_setup, "local_ipv4s", lambda: ["192.168.7.20"])
    monkeypatch.setattr(ip_setup, "probe", fake_robots("192.168.7.15"))
    assert ip_setup.main(["--scan"]) == 0
    assert config.load_config(env={})["robot"]["host"] == "192.168.7.15"
    assert "저장했습니다" in capsys.readouterr().out


def test_two_robots_are_not_saved_without_a_choice(local_toml: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ip_setup, "local_ipv4s", lambda: ["192.168.7.20"])
    monkeypatch.setattr(ip_setup, "probe", fake_robots("192.168.7.15", "192.168.7.16"))
    assert ip_setup.scan_and_save(8000, interactive=False) == 1
    assert not local_toml.exists()


def test_ip_given_on_the_command_line_is_saved(local_toml: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ip_setup, "probe", fake_robots())
    assert ip_setup.main(["192.168.0.23"]) == 0                    # 로봇이 꺼져 있어도 직접 준 IP는 저장
    assert ip_setup.local_robot_host() == "192.168.0.23"
    assert ip_setup.main(["192.168.0"]) == 2
    assert ip_setup.local_robot_host() == "192.168.0.23"


def test_show_prints_the_robot_this_pc_and_the_pi_line(local_toml: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(ip_setup, "local_ipv4s", lambda: ["192.168.0.16", "172.20.0.1"])
    monkeypatch.setattr(ip_setup, "probe", fake_robots())
    assert ip_setup.main(["--show"]) == 0
    out = capsys.readouterr().out
    assert "[로봇] 192.168.0.15  (config/default.toml 기본값)" in out and "응답 없음" in out
    assert "http://192.168.0.16:8000/kiosk   ← 로봇과 같은 네트워크" in out
    assert "BRAIN_HOST=192.168.0.16\n" in out                     # 로봇과 같은 네트워크의 주소만
    assert not local_toml.exists()


# ---- 시작 스크립트 -----------------------------------------------------------------------------------
@pytest.mark.parametrize("script", ["start_windows.bat", "start_mac.command", "start_linux.sh"])
def test_start_scripts_share_the_menu_and_point_at_real_files(script: str) -> None:
    text = (ROOT / script).read_text(encoding="utf-8")
    for ref in re.findall(r"tools[\\/](\w+\.py)", text):
        assert (ROOT / "tools" / ref).is_file(), ref
    for number, label in [("1", "설치"), ("2", "사전 점검"), ("3", "키오스크 실행"), ("4", "IP 설정"), ("5", "로봇 없이 실행")]:
        assert re.search(rf"{number}\) {label}", text), (number, label)
    for command in ("setup", "preflight", "kiosk", "ip", "mock", "test"):
        assert re.search(rf"\b{command}\b", text), command
    assert "make_bundle" not in text and "calibration.toml" not in text
