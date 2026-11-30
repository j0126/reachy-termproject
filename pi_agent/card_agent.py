#!/usr/bin/env python3
"""Reachy Café 카드 슬롯 에이전트 (Raspberry Pi 4에서 실행).

- 마이크로스위치(GPIO17 ↔ GND, 내부 풀업, 채터링 방지 2.2 µF 병렬)로 카드 in/out을 감지해 두뇌 PC(/ws/device)로 보낸다.
- 두뇌가 보내는 LED 명령(on/off/blink)을 슬롯 LED(GPIO27)에 반영한다.
- 연결이 끊기면 자동으로 다시 붙는다 (두뇌 PC를 나중에 켜도 됨).
- GPIO가 없는 PC에서는 --keyboard로 테스트: i + Enter = 카드 넣기, o + Enter = 카드 빼기.

설정은 pi_agent/kiosk.env(환경 변수)나 명령행 인자로 준다:
    BRAIN_HOST=192.168.0.10  BRAIN_PORT=8000  CARD_GPIO=17  LED_GPIO=27

두뇌 PC(노트북)는 유선·무선 IP가 다르다. BRAIN_HOST에 쉼표로 여러 개를 적으면 동시에 붙어 보고 먼저 붙은 쪽을 쓴다.
마지막으로 붙은 IP는 brain_host.last에 남기고 다음에도 같이 시도한다. 목록에 없는 IP로 바뀌면 start_kiosk.sh가
같은 대역을 훑어 찾아 이 파일에 적어 주므로, 에이전트는 몇 초 안에 그 IP로 붙는다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    import websockets
except ImportError:  # pragma: no cover
    print("websockets가 없습니다: sudo apt install python3-websockets", file=sys.stderr)
    raise


RETRY_MIN_S, RETRY_MAX_S = 1.0, 3.0   # 두뇌 PC에 다시 붙는 간격 (run 설명)
LAST_HOST_FILE = Path(__file__).with_name("brain_host.last")  # 마지막으로 붙은 두뇌 IP (start_kiosk.sh와 같이 씀)


def parse_hosts(value: str | None) -> list[str]:
    """BRAIN_HOST: IP 여러 개를 쉼표·공백으로 (예: 192.168.0.17,192.168.0.16). 순서를 지키고 겹치는 것은 뺀다."""
    hosts: list[str] = []
    for part in re.split(r"[,\s]+", value or ""):
        if part and part not in hosts:
            hosts.append(part)
    return hosts


def read_last_host(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8").strip().split()[0]
    except (OSError, IndexError):
        return ""


def remember_host(path: Path | None, host: str) -> None:
    if path is None or read_last_host(path) == host:
        return
    try:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(host + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass  # 기억은 편의일 뿐: 못 써도 연결에는 지장 없음


async def connect_first(targets: list[str], open_one: Callable[[str], Awaitable[Any]]) -> tuple[Any, str]:
    """여러 두뇌 주소에 동시에 붙어 보고 먼저 붙은 연결과 그 주소를 돌려준다.

    없는 IP는 응답 없이 몇 초씩 걸리므로 차례로 하면 그만큼 늦게 붙는다. 모두 실패하면 마지막 예외를 낸다.
    """
    tasks = {asyncio.ensure_future(open_one(target)): target for target in targets}
    pending = set(tasks)
    error: BaseException | None = None
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            winners = []
            for task in done:
                if task.cancelled():
                    continue
                if task.exception() is not None:
                    error = task.exception()
                else:
                    winners.append(task)
            if winners:
                for extra in winners[1:]:
                    await extra.result().close()
                return winners[0].result(), tasks[winners[0]]
    finally:
        for task in pending:
            task.cancel()
        for result in await asyncio.gather(*pending, return_exceptions=True):
            if not isinstance(result, BaseException):  # 취소하는 사이에 붙어 버린 연결
                await result.close()
    raise error if error is not None else OSError("두뇌 PC 주소가 없습니다 (BRAIN_HOST)")


class GpioIO:
    # 스위치에 병렬로 단 커패시터(2.2 µF)는 Pi가 켜질 때 비어 있다 (GPIO17 기본값이 풀다운).
    # 에이전트가 내부 풀업(약 50 kΩ)을 켜면 시정수 약 0.1 s로 충전되는데, 그동안 핀은 LOW = "카드 넣음"으로 읽힌다.
    # 그 사이에 두뇌 PC에 붙으면 가짜 card in → out을 보내고, 두뇌는 카드 입력을 '사람 있음'으로 쳐서
    # 빈자리에 인사할 수 있다. 그래서 처음 한 번은 충분히(5τ ≈ 0.6 s보다 길게) 기다린 뒤 상태를 읽는다.
    # 커패시터를 키우면 이 값도 늘린다 (대략 5 × 50 kΩ × C).
    settle_s = 1.0

    def __init__(self, card_pin: int, led_pin: int, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[str]):
        from gpiozero import LED, Button

        self.card = Button(card_pin, pull_up=True, bounce_time=0.05)
        self.led = LED(led_pin)
        self.card.when_pressed = lambda: loop.call_soon_threadsafe(queue.put_nowait, "in")
        self.card.when_released = lambda: loop.call_soon_threadsafe(queue.put_nowait, "out")

    def card_state(self) -> str:
        return "in" if self.card.is_pressed else "out"

    def set_led(self, mode: str) -> None:
        if mode == "on":
            self.led.on()
        elif mode == "blink":
            self.led.blink(on_time=0.3, off_time=0.3)
        else:
            self.led.off()


class KeyboardIO:
    """GPIO 없이 테스트할 때. 표준 입력에서 i/o를 읽는다."""

    settle_s = 0.0

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[str]):
        self.state = "out"
        threading.Thread(target=self._read, args=(loop, queue), daemon=True).start()
        print("키보드 모드: i + Enter = 카드 넣기, o + Enter = 카드 빼기")

    def _read(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[str]) -> None:
        for line in sys.stdin:
            command = line.strip().lower()
            if command in ("i", "in"):
                self.state = "in"
            elif command in ("o", "out"):
                self.state = "out"
            else:
                continue
            loop.call_soon_threadsafe(queue.put_nowait, self.state)

    def card_state(self) -> str:
        return self.state

    def set_led(self, mode: str) -> None:
        print(f"[LED] {mode}")


def parse_args() -> argparse.Namespace:
    env = os.environ
    parser = argparse.ArgumentParser(description="Reachy Café 카드 슬롯 에이전트")
    parser.add_argument("--host", default=env.get("BRAIN_HOST", "192.168.0.10"),
                        help="두뇌 PC IP. 여러 개면 쉼표로 (유선·무선 IP가 다를 때)")
    parser.add_argument("--last-file", type=Path, default=Path(env.get("BRAIN_LAST_FILE", str(LAST_HOST_FILE))),
                        help="마지막으로 붙은 두뇌 IP를 기억하는 파일 (start_kiosk.sh와 같이 씀)")
    parser.add_argument("--port", type=int, default=int(env.get("BRAIN_PORT", "8000")))
    parser.add_argument("--card-gpio", type=int, default=int(env.get("CARD_GPIO", "17")))
    parser.add_argument("--led-gpio", type=int, default=int(env.get("LED_GPIO", "27")))
    parser.add_argument("--keyboard", action="store_true", help="GPIO 대신 키보드로 카드 입력 흉내")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue()
    io = KeyboardIO(loop, queue) if args.keyboard else GpioIO(args.card_gpio, args.led_gpio, loop, queue)
    await asyncio.sleep(io.settle_s)  # 입력이 자리 잡기 전에는 상태를 읽지 않는다 (GpioIO.settle_s 설명)
    hosts = parse_hosts(args.host)
    last_file: Path | None = getattr(args, "last_file", None)
    print(f"카드 슬롯 에이전트 → {', '.join(hosts)} (포트 {args.port}, /ws/device)", flush=True)

    async def open_one(host: str) -> Any:
        return await websockets.connect(f"ws://{host}:{args.port}/ws/device",
                                        open_timeout=5, ping_interval=10, ping_timeout=10)

    # 다시 붙는 간격: websockets의 기본 재시도는 실패할 때마다 늘어 최대 90 s까지 기다린다. 두뇌 PC를 몇 분 껐다 켜면
    # 키오스크가 켜지고도 1분 넘게 카드를 못 받았다 (11/30 21:57: 켜고 78 s 뒤에 연결, 손님은 카드를 꽂다가 화면 결제로).
    # 같은 공유기 안이라 짧게 자주 시도해도 부담이 없다
    delay = RETRY_MIN_S
    while True:
        # 마지막으로 붙은 IP(또는 start_kiosk.sh가 훑어서 찾은 IP)와 BRAIN_HOST 목록을 매번 다시 읽어 같이 시도한다
        targets = parse_hosts(",".join([read_last_host(last_file), *hosts]))
        try:
            ws, host = await connect_first(targets, open_one)
        except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
            io.set_led("off")
            print(f"두뇌 PC에 연결 안 됨 ({', '.join(targets)}: {type(exc).__name__}). {delay:.0f} s 뒤 다시…", flush=True)
            await asyncio.sleep(delay)
            delay = min(RETRY_MAX_S, delay * 1.5)
            continue
        delay = RETRY_MIN_S
        remember_host(last_file, host)
        try:
            while not queue.empty():  # 끊겨 있던 동안 쌓인 이벤트는 버리고 현재 상태만 알린다
                queue.get_nowait()
            state = io.card_state()
            await ws.send(json.dumps({"type": "hello", "agent": "card_slot", "card": state}))
            if state == "in":
                await ws.send(json.dumps({"type": "card", "state": "in"}))
            print(f"두뇌 PC에 연결됨 ({host})", flush=True)

            async def receive() -> None:
                async for raw in ws:
                    try:
                        message = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if message.get("type") == "led":
                        io.set_led(str(message.get("mode", "off")))

            async def transmit() -> None:
                while True:
                    card = await queue.get()
                    await ws.send(json.dumps({"type": "card", "state": card}))
                    print(f"카드 {card}", flush=True)

            # 두뇌가 연결을 정상적으로 닫으면(키오스크 종료) receive가 예외 없이 끝난다. 예전에는 gather로 transmit을 계속
            # 기다려, 다음 카드 이벤트가 올 때까지 끊긴 줄 몰랐다 (11/30 21:57: 손님이 카드를 꽂고 나서야 다시 붙음)
            tasks = [asyncio.create_task(receive()), asyncio.create_task(transmit())]
            try:
                done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            for task in done:
                if not task.cancelled() and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]
            io.set_led("off")
            print("두뇌 PC가 연결을 닫았습니다. 다시 연결합니다…", flush=True)
        except websockets.ConnectionClosed:
            io.set_led("off")
            print("연결이 끊겼습니다. 다시 연결합니다…", flush=True)
        finally:
            await ws.close()
        await asyncio.sleep(RETRY_MIN_S)


def main() -> None:
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
