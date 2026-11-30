"""Pi 카드 슬롯 에이전트(pi_agent/card_agent.py)가 Pi를 켠 직후 가짜 '카드 넣음'을 보내지 않는지.

스위치(GPIO17 ↔ GND)에 채터링 방지 커패시터 2.2 µF를 병렬로 달았다. Pi가 켜질 때 커패시터는 비어 있고,
에이전트가 내부 풀업을 켜면 충전되는 동안 핀이 LOW = "카드 넣음"으로 읽힌다 (11/29 팀 Pi 실측 59 ms).
에이전트가 그 사이에 두뇌 PC에 붙으면 card in → out을 보내 두뇌가 빈자리에 인사할 수 있다.
GPIO 대신 '충전 중인 핀' 흉내(ChargingIO)를 넣고, 진짜 웹소켓 서버로 에이전트가 보내는 메시지를 받아 본다.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")

ROOT = Path(__file__).resolve().parents[1]


def load_agent():
    spec = importlib.util.spec_from_file_location("card_agent_under_test", ROOT / "pi_agent" / "card_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ChargingIO:
    """켜진 직후의 GpioIO 흉내: 처음 charge_s 동안은 LOW(카드 넣음)였다가 HIGH(빠짐)로 올라가며 out 엣지를 낸다."""

    charge_s = 0.15
    settle_s = 0.0

    def __init__(self, card_pin, led_pin, loop, queue):
        self.loop, self.t0 = loop, loop.time()
        loop.call_later(self.charge_s, queue.put_nowait, "out")

    def card_state(self) -> str:
        return "in" if self.loop.time() - self.t0 < self.charge_s else "out"

    def set_led(self, mode: str) -> None:
        pass


def messages_after_boot(settle_s: float, listen_s: float = 0.5) -> list[dict]:
    """에이전트를 ChargingIO로 띄워, 첫 접속(hello)부터 listen_s 동안 두뇌가 받은 메시지를 돌려준다."""
    agent = load_agent()
    agent.GpioIO = type("BootIO", (ChargingIO,), {"settle_s": settle_s})

    async def scenario() -> list[dict]:
        received: list[dict] = []
        hello = asyncio.Event()

        async def brain(ws, *_):
            async for raw in ws:
                message = json.loads(raw)
                received.append(message)
                if message.get("type") == "hello":
                    hello.set()

        server = await websockets.serve(brain, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        args = argparse.Namespace(host="127.0.0.1", port=port, card_gpio=17, led_gpio=27, keyboard=False)
        task = asyncio.create_task(agent.run(args))
        try:
            await asyncio.wait_for(hello.wait(), settle_s + 5.0)
            await asyncio.sleep(listen_s)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            server.close()
            await server.wait_closed()
        return received

    return asyncio.run(scenario())


def test_without_settle_a_charging_capacitor_reads_as_card_in():
    # 고치기 전 동작 재현: 바로 붙으면 hello가 '넣음'이고, 곧이어 가짜 in → out이 간다
    sent = messages_after_boot(settle_s=0.0)
    assert sent[0] == {"type": "hello", "agent": "card_slot", "card": "in"}
    assert [m["state"] for m in sent if m["type"] == "card"] == ["in", "out"]


def test_gpio_waits_for_the_capacitor_before_first_report():
    sent = messages_after_boot(settle_s=load_agent().GpioIO.settle_s)
    assert sent == [{"type": "hello", "agent": "card_slot", "card": "out"}]


def test_settle_time_covers_the_rc_time_constant():
    # 내부 풀업은 대략 50–65 kΩ: 2.2 µF와 합친 시정수의 5배(99 % 충전)보다 오래 기다려야 한다
    agent = load_agent()
    assert agent.GpioIO.settle_s >= 5 * 65e3 * 2.2e-6
    assert agent.KeyboardIO.settle_s == 0.0  # 키보드 시험 모드는 기다릴 이유가 없다


def test_agent_reconnects_quickly_after_the_brain_closes_normally():
    """11/30 21:57: 키오스크를 정상 종료하면(연결을 정상적으로 닫음) 에이전트가 끊긴 줄 모르고 다음 카드 이벤트까지 기다렸다.
    키오스크를 다시 켜고 78 s 뒤, 손님이 카드를 꽂고 나서야 다시 붙었다."""
    agent = load_agent()
    agent.GpioIO = type("ReadyIO", (ChargingIO,), {"charge_s": 0.0})

    async def scenario() -> int:
        hellos = 0
        second = asyncio.Event()

        async def brain(ws, *_):
            nonlocal hellos
            async for raw in ws:
                if json.loads(raw).get("type") == "hello":
                    hellos += 1
                    if hellos == 1:
                        await ws.close()          # 키오스크 종료처럼 정상적으로 닫는다
                        return
                    second.set()

        server = await websockets.serve(brain, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        args = argparse.Namespace(host="127.0.0.1", port=port, card_gpio=17, led_gpio=27, keyboard=False)
        task = asyncio.create_task(agent.run(args))
        try:
            await asyncio.wait_for(second.wait(), 5.0)  # 예전: 카드 이벤트가 없으면 영영 다시 붙지 않음
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            server.close()
            await server.wait_closed()
        return hellos

    assert asyncio.run(scenario()) == 2


def test_agent_keeps_retrying_every_few_seconds_until_the_brain_is_up():
    agent = load_agent()
    assert agent.RETRY_MAX_S <= 3.0           # 예전: websockets 기본값으로 최대 90 s


# ---- 두뇌 PC IP가 여러 개일 때 (12/1: 노트북 무선 .17, 유선 .16·.8 → Pi가 두뇌를 못 찾음) ----
def test_brain_host_accepts_several_ips():
    agent = load_agent()
    assert agent.parse_hosts("192.168.0.17,192.168.0.16") == ["192.168.0.17", "192.168.0.16"]
    assert agent.parse_hosts(" 192.168.0.17, 192.168.0.16 192.168.0.17 ") == ["192.168.0.17", "192.168.0.16"]
    assert agent.parse_hosts("192.168.0.10") == ["192.168.0.10"]
    assert agent.parse_hosts("") == []


def test_connect_first_takes_whichever_address_answers_first():
    # 없는 IP는 응답 없이 몇 초씩 걸린다: 차례로 시도하면 살아 있는 IP에 그만큼 늦게 붙는다
    agent = load_agent()
    closed: list[str] = []

    class Conn:
        def __init__(self, name: str):
            self.name = name

        async def close(self) -> None:
            closed.append(self.name)

    async def open_one(target: str):
        if target == "silent":
            await asyncio.sleep(10)
        if target == "refused":
            raise OSError("refused")
        return Conn(target)

    async def scenario():
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        conn, target = await agent.connect_first(["silent", "refused", "alive"], open_one)
        took = loop.time() - t0
        with pytest.raises(OSError):
            await agent.connect_first(["refused"], open_one)
        with pytest.raises(OSError):
            await agent.connect_first([], open_one)
        return conn, target, took

    conn, target, took = asyncio.run(scenario())
    assert (conn.name, target) == ("alive", "alive")
    assert took < 1.0
    assert closed == []


def run_agent_until_hello(agent, host: str, last_file: Path) -> list[dict]:
    agent.GpioIO = type("ReadyIO", (ChargingIO,), {"charge_s": 0.0})

    async def scenario() -> list[dict]:
        received: list[dict] = []
        hello = asyncio.Event()

        async def brain(ws, *_):
            async for raw in ws:
                received.append(json.loads(raw))
                hello.set()

        server = await websockets.serve(brain, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        args = argparse.Namespace(host=host, port=port, card_gpio=17, led_gpio=27, keyboard=False, last_file=last_file)
        task = asyncio.create_task(agent.run(args))
        try:
            await asyncio.wait_for(hello.wait(), 8.0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            server.close()
            await server.wait_closed()
        return received

    return asyncio.run(scenario())


def test_agent_finds_the_brain_among_several_ips_and_remembers_it(tmp_path):
    agent = load_agent()
    last = tmp_path / "brain_host.last"
    sent = run_agent_until_hello(agent, "127.0.0.2,127.0.0.1", last)  # 127.0.0.2에는 서버가 없음
    assert sent[0]["type"] == "hello"
    assert last.read_text(encoding="utf-8").strip() == "127.0.0.1"


def test_agent_uses_the_remembered_ip_when_brain_host_is_stale(tmp_path):
    # 노트북 IP가 목록에 없는 값으로 바뀌면 start_kiosk.sh가 대역을 훑어 찾은 IP를 brain_host.last에 적는다
    agent = load_agent()
    last = tmp_path / "brain_host.last"
    last.write_text("127.0.0.1\n", encoding="utf-8")
    sent = run_agent_until_hello(agent, "127.0.0.2", last)
    assert sent[0]["type"] == "hello"


def test_kiosk_launcher_tries_several_ips_and_scans_as_a_fallback():
    script = (ROOT / "pi_agent" / "start_kiosk.sh").read_text(encoding="utf-8")
    assert "brain_host.last" in script and "brain_host.last" in (ROOT / "pi_agent" / "card_agent.py").read_text(encoding="utf-8")
    assert "IFS=', ' read -r -a HOSTS" in script      # 쉼표·공백으로 여러 IP
    assert "scan_brain" in script and "BRAIN_SCAN" in script
    assert "\r" not in script                          # Pi의 bash는 CRLF를 못 읽는다
