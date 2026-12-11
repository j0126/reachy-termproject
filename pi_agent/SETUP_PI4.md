# Raspberry Pi 4 + Touch Display 2 키오스크 설치

Pi 4는 화면 표시(Chromium 키오스크)와 카드 슬롯(GPIO)만 맡습니다. 인식·대화·FSM은 전부 두뇌 PC(데스크톱)에서 돕니다.

## 1. 준비물

| 항목 | 비고 |
|---|---|
| Raspberry Pi 4 | RAM 2 GB 이상 권장 |
| 공식 15.3 W(5.1 V 3 A) USB-C 전원 | 디스플레이도 Pi의 5 V 핀에서 전원을 받으므로 정품 권장 |
| microSD 16 GB 이상 | Raspberry Pi OS (64-bit) with desktop |
| 공식 Touch Display 2 (7") | 동봉된 15핀↔15핀 FFC 케이블, GPIO 전원 케이블 사용 |
| 레버형 마이크로스위치, 점퍼선 | 모의 카드 슬롯 (채터링 방지 2.2 µF 커패시터는 선택) |

## 2. OS 설치

1. Raspberry Pi Imager → **Raspberry Pi OS (64-bit)** (데스크톱 포함) 선택.
2. 고급 설정에서 사용자 이름·비밀번호, 공유기 Wi-Fi, SSH 사용을 미리 넣는다.
3. 발표 직전에 핫스팟을 쓸 수도 있으면, 첫 부팅 후 그 핫스팟 Wi-Fi도 미리 한 번 연결해 저장해 둔다.

## 3. 디스플레이 연결 (전원을 끈 상태에서)

1. **영상·터치**: FFC 케이블을 디스플레이와 Pi 4의 `DISPLAY` 커넥터에 연결. 금속 접점은 디스플레이 쪽에서는 위(디스플레이 반대쪽), Pi 쪽에서는 이더넷·USB 포트 쪽을 향하게. 터치 신호도 이 케이블로 간다.
2. **전원**: GPIO 전원 케이블을 디스플레이 `J1`에 꽂고, 반대쪽은 Pi **핀 2(5 V, 빨강)**, **핀 6(GND, 검정)**에 꽂는다. 잘못 꽂으면 디스플레이가 손상될 수 있으니 두 번 확인한다.
3. 7"는 Pi 4에서 자동 인식된다. 화면이 안 나오면 `/boot/firmware/config.txt`에 `dtoverlay=vc4-kms-dsi-ili9881-7inch`를 추가한다.
4. 기본 방향이 세로(720×1280)라 그대로 쓴다. 돌려야 하면 Control Centre → Screens → `DSI-1` → Orientation.
5. **터치는 마우스 클릭으로 들어온다** (11/27 팀 Pi에서 확인, Raspberry Pi OS 기본값 labwc `mouseEmulation="yes"`). 탭은 클릭이 되지만 손가락으로 밀어도 스크롤되지 않는다. 그래서 키오스크 화면은 720×1280에서 스크롤 없이 들어가게 만들었고, 누른 자리에 남는 커서는 키오스크 주소(`/kiosk?device=pi`)에서 숨긴다.

## 4. 카드 슬롯 배선

| 부품 | Pi 핀 (BCM) |
|---|---|
| 마이크로스위치 NO 단자 | 핀 11 (GPIO17) |
| 마이크로스위치 COM 단자 | 핀 9 (GND) |
| (선택) 채터링 방지 2.2 µF 커패시터 | 스위치와 병렬: 핀 11 ↔ 핀 9. 전해 커패시터면 띠(−) 쪽을 핀 9 |

디스플레이 전원 핀(2, 6)과 겹치지 않습니다. 스위치에는 저항이 필요 없습니다(Pi 내부 풀업). NC 단자는 비워 두고, 핀 1·2·4(3.3 V·5 V)에는 연결하지 않습니다. 카드를 넣으면 레버가 눌려 스위치가 닫히도록 슬롯에 고정하세요.

커패시터를 달면 카드를 뺄 때 약 0.1초 늦게 잡힙니다. 11/29 팀 Pi 실측으로, 비어 있는 커패시터에 내부 풀업을 켜면 GPIO17이 59 ms 동안 LOW였다가 HIGH로 깨끗하게 한 번 바뀌었고, 여기에 소프트웨어 디바운스 0.05초가 더해집니다. 같은 이유로 Pi가 켜진 직후 커패시터가 충전되는 약 60 ms 동안은 '카드 넣음'으로 읽힙니다. 그래서 에이전트가 처음 한 번 1초 기다린 뒤 상태를 읽습니다(`card_agent.py`의 `GpioIO.settle_s`, 커패시터를 키우면 이 값도 늘린다). 11/29 팀 Pi에서 이 배선(스위치 + 2.2 µF)으로 주문부터 결제 완료까지 확인했습니다.

## 5. 코드 복사와 설치

프로젝트의 `pi_agent` 폴더를 Pi의 `~/reachy-cafe/pi_agent`로 복사한다 (git clone 또는 scp). Windows에서는 프로젝트 폴더에서:

```powershell
ssh <사용자>@<Pi IP> "mkdir -p ~/reachy-cafe"
scp -r pi_agent <사용자>@<Pi IP>:~/reachy-cafe/
```

**Pi IP 찾기**: Pi 화면에서 터미널을 열고 `hostname -I`를 치면 맨 앞에 나오는 주소 (예: `192.168.0.21`). Imager에서 정한 호스트 이름으로 `<호스트 이름>.local`을 써도 대개 된다 (예: `ssh <사용자>@<호스트 이름>.local`). 공유기 관리 페이지의 연결된 기기 목록에도 나온다.

그다음 Pi에서 (SSH로 접속해도 됨):

```bash
bash ~/reachy-cafe/pi_agent/install_pi.sh
sudo reboot
```

**두뇌 PC IP는 적지 않아도 됩니다.** Pi가 켜지면 같은 공유기 안(Pi와 같은 대역, 예: `192.168.0.1`–`254`)에서 두뇌 PC의 키오스크 서버를 스스로 찾아 10초 안팎에 붙고, 찾은 IP를 `brain_host.last`에 기억해 다음부터 먼저 시도합니다. 카드 슬롯 에이전트도 이 파일을 읽어 같은 PC에 붙습니다.

더 빨리 붙게 하고 싶을 때만 `kiosk.env`에 두뇌 PC IP를 적습니다. 적을 값은 두뇌 PC의 시작 메뉴 **4) IP 설정** 화면에 `BRAIN_HOST=...` 한 줄로 나옵니다 (유선·무선 IP가 다르면 쉼표로 여러 개).

```bash
nano ~/reachy-cafe/pi_agent/kiosk.env      # BRAIN_HOST=192.168.0.16 처럼 고치고 Ctrl+O, Enter, Ctrl+X
sudo reboot
```

11/27 팀 Pi(`irl-rpi`)에 이 순서로 설치했다. 약 7분 걸렸고, 대부분은 패키지 설치와 글꼴 캐시 생성이다. SSH 비밀번호는 접속 후 2분 안에 넣어야 한다(넘기면 `Connection reset`).

설치 스크립트가 하는 일:
- `python3-websockets`, `python3-gpiozero`, 한글 폰트(`fonts-noto-cjk`), 이모지 폰트(`fonts-noto-color-emoji`) 설치
- 카드 슬롯 에이전트를 systemd 서비스(`reachy-card-agent`)로 등록 → 부팅하면 자동 실행
- 데스크톱 로그인 시 `start_kiosk.sh` 자동 실행 → 두뇌 PC 서버가 뜰 때까지 기다렸다가 Chromium 키오스크로 `/kiosk?device=pi`를 연다. 페이지가 60초 안에 두뇌 PC에 붙지 않으면(두뇌 PC `/healthz`의 `pi_kiosk`가 0, 흰 화면) Chromium을 다시 띄우고, Chromium이 꺼져도 다시 띄운다. 기록은 `/run/user/$(id -u)/reachy-kiosk.log`
- 화면 보호기 끄기

추가로 Control Centre → Display에서 **화상 키보드(On-screen keyboard)를 Disabled**로 바꾼다 (키오스크에는 입력창이 없음).

## 6. 동작 확인

먼저 두뇌 PC에서 키오스크를 켭니다 (시작 메뉴 3, 로봇 없이 시험하면 5). 그다음 Pi에서:

```bash
cat /run/user/$(id -u)/reachy-kiosk.log         # "두뇌 PC 찾음: 192.168.0.16" ← 어느 PC에 붙었는지
curl http://<두뇌 PC IP>:8000/healthz           # {"ok": true, ..., "pi_kiosk": 1} ← 1이면 Pi 화면이 붙은 것
journalctl -u reachy-card-agent -f              # "두뇌 PC에 연결됨", 카드를 넣으면 "카드 in"
```

두뇌 PC의 오퍼레이터 패널(`http://localhost:8000/operator`) 상단에 **화면 1 · 카드 슬롯 1**이 보이면 연결 완료입니다. 카드를 넣었다 빼면 이벤트 로그에 `card` 이벤트가 찍힙니다.

GPIO 없이 에이전트만 시험하려면 (PC에서도 가능):

```bash
python3 card_agent.py --keyboard --host <두뇌 PC IP>   # i + Enter = 넣기, o + Enter = 빼기
```

## 7. 문제 해결

| 증상 | 확인할 것 |
|---|---|
| 화면이 안 켜짐 | FFC 방향, 전원 핀 2·6, `config.txt`의 dtoverlay |
| 터치가 반응 없음 | `grep -i goodix /proc/bus/input/devices`에 `10-005d Goodix Capacitive TouchScreen`이 나오는지. 나오면 `sudo apt install evtest` 후 `sudo evtest`로 누를 때 이벤트가 찍히는지 본다. 안 나오면 `sudo apt update && sudo apt full-upgrade` 후 재부팅, FFC 양쪽 재장착 |
| 두뇌 PC에서 화면(app.js·style.css)을 고쳤는데 Pi는 그대로 | 화면은 페이지를 다시 열어야 바뀐다 → Pi 재부팅(`sudo reboot`). 서버가 `no-cache`를 보내므로 다시 열면 새 파일을 받는다 |
| 화면 아래쪽이 잘림 | 화면은 720×1280 기준으로 맞췄다. 노트북에서 볼 때는 창을 9:16 비율로 맞춰서 확인 |
| 화면이 하얗게 멈춤 (11/27 설치 직후 첫 부팅에서 겪음) | Chromium이 첫 페이지를 못 연 상태. `start_kiosk.sh`가 60–120초 안에 다시 띄운다. 계속되면 `cat /run/user/$(id -u)/reachy-kiosk.log`와 `tail ~/.xsession-errors`를 보고, 두뇌 PC `/healthz`의 `pi_kiosk`가 1이 되는지 확인 |
| 화면에 "연결 중…"만 보임 | 두뇌 PC에서 키오스크(시작 메뉴 3 또는 5)가 켜져 있는지, Pi와 두뇌 PC가 같은 공유기인지 (두뇌 PC 시작 메뉴 4의 주소와 Pi의 `hostname -I` 앞 세 자리가 같아야 함), 두뇌 PC 방화벽에서 TCP 8000 허용 (Windows는 처음 실행 때 뜨는 방화벽 창에서 허용, 네트워크 프로필이 '공용'이면 '개인'으로). `cat /run/user/$(id -u)/reachy-kiosk.log`에 어디를 시도했는지 나온다 |
| 노트북을 유선↔무선으로 바꾸니 Pi가 두뇌 PC를 못 찾음 (12/1) | 두뇌 PC IP가 바뀐 것. 같은 공유기면 `start_kiosk.sh`가 30초마다 대역을 다시 훑어 찾는다 (로그에 "두뇌 PC 찾음"). 기다리기 싫으면 두뇌 PC 시작 메뉴 4에 나온 `BRAIN_HOST=...`를 `kiosk.env`에 적고 `sudo reboot` |
| 한글이 네모로 보임 | `sudo apt install fonts-noto-cjk` 후 재부팅 |
| 메뉴 그림(이모지)이 안 보임 | `sudo apt install fonts-noto-color-emoji` |
| 번개 모양 저전압 경고, 화면 깜빡임 | 정품 15.3 W 전원 사용 |
| 카드 이벤트가 두 번씩 찍힘 | 스위치 고정 상태, 2.2 µF 커패시터를 스위치에 병렬로, `bounce_time`(기본 0.05초)을 늘려 보기 |
| 카드를 넣으면 '빠짐', 빼면 '넣음'으로 나옴 | 스위치 선이 NC 단자에 꽂힘 → NO 단자로 옮기기 |
| 카드를 넣고 1초도 안 돼 '빠짐'이 찍힘 | 카드가 레버를 끝까지 누르지 못함 → 스위치 위치·각도 조정 |
| GPIO17 값을 직접 보고 싶음 | `pinctrl get 17` → 레버를 안 누르면 `hi`, 누르면 `lo` (에이전트가 돌고 있어도 읽힘) |

## 8. 발표 직전 핫스팟으로 바꿀 때

1. Pi와 로봇이 그 핫스팟에 미리 연결돼 있는지 확인한다 (Wi-Fi 설정은 IP와 별개).
2. 두뇌 PC를 핫스팟에 연결하고 시작 메뉴 **4) IP 설정** → `s`(자동으로 찾기)로 로봇의 새 IP를 찾아 저장한다 (IP를 알면 직접 입력). `config/local.toml`에 저장되고 키오스크·사전 점검이 자동으로 읽는다.
3. Pi는 고칠 것이 없다. 재부팅하면 같은 핫스팟 안의 두뇌 PC를 스스로 찾는다 (`kiosk.env`에 옛 IP가 있어도 응답이 없으면 훑는다).
