# Reachy Café: 표현적인 멀티모달 로봇 키오스크

HRI 텀프로젝트 3조. Reachy Mini가 손님을 먼저 알아채고, 음성·시선·모션·터치스크린(Raspberry Pi 4 + Touch Display 2)·모의 카드 슬롯으로 카페 주문을 인사부터 주문번호까지 안내합니다.

> **English summary.** Reachy Café is a robotic café kiosk. A Reachy Mini Wireless, a Raspberry Pi touchscreen, and a mock card slot guide a customer from greeting to order number. A rule-based order state machine controls the transaction (items, prices, stock, payment steps); a local LLM (Gemma 4 E4B via llama.cpp) only interprets utterances the rules cannot. This repository contains the source code, run instructions, and the evaluation data behind the numbers in the final report.
>
> **Quick start.** Run the start script for your OS (`start_windows.bat`, `bash start_mac.command`, `bash start_linux.sh`). Choose **1** (install, once) and then **5** (run without the robot), and open http://localhost:8000/operator. With the robot, use **1 → 4** (robot IP) **→ 2** (preflight) **→ 3** (kiosk).

## 한눈에 보기

시작 스크립트를 실행하면 번호 메뉴가 뜹니다. 번호를 넣고 Enter를 누르면 됩니다.

```
 Reachy Cafe (Windows)
   1) 설치 (처음 한 번)
   2) 사전 점검 (로봇은 움직이지 않음)
   3) 키오스크 실행 (실제 로봇)
   4) IP 설정 (로봇 IP 찾기, 이 PC 주소 보기)
   5) 로봇 없이 실행 (화면과 대화만 체험)
   Enter) 끝
번호:
```

| 하고 싶은 것 | 메뉴 순서 |
|---|---|
| 로봇 없이 화면과 대화만 체험 | **1 → 5** ([4절](#4-로봇-없이-체험하기)) |
| 실제 로봇으로 실행 | **1 → 4 → 2 → 3** ([5절](#5-실제-로봇으로-실행하기)). 로봇 IP가 기본값 `192.168.0.15`이면 4는 건너뛰어도 됨 |

| OS | 메뉴 여는 법 |
|---|---|
| Windows 10/11 | 프로젝트 폴더의 `start_windows.bat` 더블클릭 |
| macOS (Apple Silicon) | 터미널에서 `bash start_mac.command` |
| Linux (Ubuntu 24.04) | 터미널에서 `bash start_linux.sh` |

처음이면 [1. 준비물](#1-준비물)부터 차례로 따라 하세요.

## 구성

```
 Reachy Mini Wireless (192.168.0.15)          두뇌 PC (NVIDIA 노트북)                               Raspberry Pi 4
 카메라·마이크·스피커·모션  ◀── SDK ──▶  인식 → 사람 상태 → 주문 FSM → 행동  ◀── WebSocket ──▶  Touch Display 2 (Chromium)
                                       규칙 NLU (+ 못 알아들은 말만 로컬 LLM :8091)              카드 슬롯 스위치 (GPIO17)
                                       FastAPI 서버 :8000 (/kiosk, /operator, /stage)
```

- **두뇌 PC** 한 프로세스가 얼굴 인식(HW2 MediaPipe FaceLandmarker), 음성(HW3 VAD·Whisper large-v3-turbo·Supertonic TTS), 사람 상태 추정, 주문 FSM, 행동 타이밍(HW4 모션 + 50 Hz 시선 레이어), 화면 서버를 돌립니다. 로컬 LLM만 별도 프로세스(llama.cpp `llama-server`)입니다.
- **대화**: 주문 흐름(FSM)·가격·재고는 규칙이 정합니다. 규칙이 못 알아들은 말, 여러 메뉴를 하나만 잡은 주문, 긴 말 속 단어 하나로 정한 결과만 LLM이 다시 보고, 결과는 메뉴로 검증된 의도(JSON)일 때만 씁니다. LLM이 없거나 꺼져 있어도 규칙만으로 돕니다 (`[llm] enabled`).
- **Raspberry Pi 4**: 키오스크 화면(Chromium 키오스크 모드)과 카드 슬롯 마이크로스위치(GPIO17)만 맡습니다.
- 로봇이 없어도 **mock 로봇**과 **오퍼레이터 패널(시뮬레이터)**로 전체 주문 흐름이 끝까지 돕니다.

## 1. 준비물

| | Windows | macOS | Linux |
|---|---|---|---|
| OS | Windows 10/11 64비트 | Apple Silicon(M1 이상) + macOS 14 이상 | Ubuntu 24.04 x86_64 권장 (22.04도 가능, [Linux](#linux) 참고) |
| 음성 인식(Whisper) | NVIDIA GPU면 GPU, 없으면 CPU (자동) | CPU | NVIDIA GPU면 GPU, 없으면 CPU (자동) |
| 로봇 카메라·마이크용 GStreamer | 설치(메뉴 1)에 포함 | 설치(메뉴 1)에 포함 | 따로 설치 ([Linux](#linux)) |

- **Python은 따로 설치하지 않아도 됩니다.** 설치 도구 uv가 Python 3.12를 알아서 받습니다.
- **인터넷**: 처음 설치(메뉴 1)와 첫 사전 점검(메뉴 2)에서 패키지와 음성 모델(약 1.6 GB)을 받습니다. 디스크 여유 공간은 10 GB쯤 잡으세요.
- **실제 로봇으로 할 때**: Reachy Mini Wireless와 공유기. 로봇과 두뇌 PC(이 프로그램을 돌리는 PC)를 같은 공유기에 연결합니다.
- **라즈베리파이 키오스크와 카드 슬롯은 없어도 됩니다.** 없으면 오퍼레이터 패널의 키오스크 미리보기와 카드 버튼으로 대신합니다.

## 2. 내려받기와 uv 설치

**내려받기** (둘 중 하나)

- git으로:

  ```
  git clone https://github.com/j0126/reachy-termproject.git
  ```

- zip으로: GitHub 저장소 페이지에서 **Code → Download ZIP**을 누르고, 받은 파일의 압축을 풉니다.

Windows에서는 OneDrive로 동기화되는 폴더(바탕 화면·문서가 OneDrive인 경우가 많음)와 한글·공백이 들어간 경로를 피하세요. 예: `C:\reachy-termproject`

**uv 설치** (처음 한 번). uv는 Python과 패키지를 설치하는 도구입니다.

- Windows: 시작 메뉴에서 PowerShell을 열고 붙여 넣기

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

- macOS·Linux: 터미널에서

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

설치한 뒤에는 열려 있던 터미널(또는 시작 메뉴 창)을 닫고 새로 엽니다. uv 없이 메뉴 1) 설치를 고르면 이 명령을 다시 알려 줍니다.

## 3. 시작 메뉴

| OS | 여는 법 |
|---|---|
| Windows | 탐색기에서 `start_windows.bat` 더블클릭. 보안 경고가 뜨면 **실행** (또는 **추가 정보 → 실행**) |
| macOS | 터미널을 열고 `cd `(cd와 공백 한 칸)를 친 뒤, Finder에서 프로젝트 폴더를 터미널 창으로 끌어다 놓고 Enter. 그다음 `bash start_mac.command` |
| Linux | 프로젝트 폴더에서 터미널을 열고 `bash start_linux.sh` |

| 번호 | 메뉴 | 하는 일 | 명령 |
|---|---|---|---|
| 1 | 설치 | 프로젝트 폴더 안에 `.venv`를 만들고 필요한 패키지를 모두 설치. NVIDIA GPU가 있으면 GPU 음성 인식도 함께. 처음 한 번 | `setup` |
| 2 | 사전 점검 | 로봇을 움직이지 않고 확인: OS, 패키지, 음성·얼굴 모델 실제 실행, 로봇 연결(daemon·카메라·마이크), 네트워크. 끝에 `결과: FAIL 0`이 나오면 통과 | `preflight` |
| 3 | 키오스크 실행 | 실제 로봇으로 키오스크 시작. 로봇에 연결되지 않으면 mock 로봇으로 계속 | `kiosk` |
| 4 | IP 설정 | 로봇 IP 확인·자동으로 찾기·저장, 이 PC의 키오스크 화면 주소 보기 ([6절](#6-ip-설정)) | `ip` |
| 5 | 로봇 없이 실행 | mock 로봇과 오퍼레이터 패널(시뮬레이터)로 주문 흐름 전체 체험 ([4절](#4-로봇-없이-체험하기)) | `mock` |

- 고른 일이 끝나면 키를 눌러 메뉴로 돌아옵니다. 메뉴에서 번호 없이 Enter를 누르면 끝납니다.
- 실행 중인 키오스크(3, 5)는 그 창에서 **Ctrl+C**로 끝냅니다. Windows에서 `일괄 작업을 끝내시겠습니까 (Y/N)?`가 나오면 **N**은 메뉴로, **Y**는 창 닫기입니다.
- 메뉴 없이 명령으로도 실행할 수 있고, 명령 뒤에 옵션을 붙일 수 있습니다:

  ```powershell
  .\start_windows.bat preflight --robot-host 192.168.0.23
  ```

  ```bash
  bash start_mac.command mock
  bash start_linux.sh kiosk --port 8010
  ```

## 4. 로봇 없이 체험하기

메뉴 **1 → 5**. 로봇·마이크·라즈베리파이 없이 노트북 한 대로 주문 흐름 전체를 볼 수 있습니다.

1. 메뉴 **1) 설치** (처음 한 번).
2. 메뉴 **5) 로봇 없이 실행**. 창에 `Reachy Café 실행 중 (로봇: mock …)`과 주소가 뜹니다.
3. 브라우저에서 **http://localhost:8000/operator** (오퍼레이터 패널)를 엽니다. 키오스크 화면 미리보기가 같이 보입니다.
4. 오퍼레이터 패널에서:
   1. **얼굴 시뮬레이션 → 가까이·로봇 봄**: 손님이 로봇 앞에 선 것으로 보고 로봇이 인사합니다.
   2. **발화 주입**: 손님이 한 말을 입력하고 Enter (예: `따뜻한 라떼 하나 주세요`). 아래의 **S1 전체 주문 (한국어)** 문장 버튼을 왼쪽부터 차례로 눌러도 됩니다. 이 모드에서는 마이크 대신 입력한 글을 손님 말로 씁니다.
   3. 로봇이 장바구니를 읽어 주면 `네` → **카드 넣기** → 결제가 끝나면 **카드 빼기** → 주문번호.
   4. 실패 상황도 버튼으로 재현합니다: 얼굴 **없음**(자리 비움)·**2명**·**프레임 끊김**, 문장 묶음 **실패·기타**·**직원 안내 (규칙 밖)**, **재고** 체크 해제(품절).
   5. **조건 (with / without)**: **A: Voice + Screen**(모션·시선·상태 스트립 끔)과 **B: Reachy Café 전체**를 비교합니다.
5. 다른 화면: 키오스크 화면 http://localhost:8000/kiosk, 청중 화면("Reachy의 생각") http://localhost:8000/stage
6. 끝낼 때는 실행 창에서 **Ctrl+C**.

> 설치 시간을 줄이려면 (화면 흐름만 볼 때): 메뉴 1 대신 프로젝트 폴더에서 `uv venv --python 3.12 .venv`와 `uv pip install -e ".[dev]"`를 실행한 뒤 메뉴 5를 고릅니다. 로봇·음성 패키지 없이 mock 모드만 됩니다.

## 5. 실제 로봇으로 실행하기

메뉴 **1 → 4 → 2 → 3**.

1. **로봇 켜기**: Reachy Mini Wireless를 켜고, 로봇과 이 PC를 같은 공유기(Wi-Fi 또는 유선)에 연결합니다.
2. 메뉴 **1) 설치** (처음 한 번).
3. 메뉴 **4) IP 설정**: `[로봇]` 아래에 `연결됨`이 나오면 Enter로 넘어갑니다. `응답 없음`이면 `s`를 넣어 같은 네트워크에서 로봇을 찾아 저장합니다 ([6절](#6-ip-설정)).
4. 메뉴 **2) 사전 점검**: 로봇을 움직이지 않고 확인합니다. 처음에는 음성 모델을 받느라 몇 분 걸립니다. 끝에 `결과: FAIL 0`과 `준비 완료`가 나오면 다음으로, FAIL이 있으면 그 줄에 나온 해결 방법대로 고친 뒤 다시 합니다.
5. 메뉴 **3) 키오스크 실행**: 오퍼레이터 패널(http://localhost:8000/operator)의 **상태 → 채널**에 모션 ✓ · 음성 ✓ · 카메라 ✓가 보이면 준비 완료입니다. 손님이 로봇 앞에 서면 인사부터 시작합니다. Windows에서 방화벽 창이 뜨면 **개인 네트워크**를 허용합니다 (라즈베리파이가 이 PC에 접속하는 데 필요).
6. 끝낼 때는 실행 창에서 **Ctrl+C** (로봇이 기본 자세로 돌아간 뒤 연결을 닫습니다).

- **배치**: 손님 기준 로봇이 화면 왼쪽, 화면 가운데가 로봇 정면에서 40° 안쪽. 로봇이 화면·카드 슬롯을 정확히 보게 하려면 [고급 명령](#10-고급-명령)의 `calibrate`.
- **일부만 안 될 때**: 로봇 연결이 안 되면 mock 로봇으로 바뀌고, 카메라·음성·모션은 따로 실패합니다. 카메라가 안 되면 오퍼레이터 얼굴 프리셋, 음성이 안 되면 화면과 텍스트 입력, 모션이 안 되면 음성·화면만으로 계속합니다.
- **인터넷 없는 공유기**: 인터넷 되는 곳에서 사전 점검을 한 번 해 모델을 받아 둔 뒤, 오프라인 모드로 실행합니다:

  ```powershell
  $env:HF_HUB_OFFLINE = '1'; .\start_windows.bat kiosk
  ```

  ```bash
  HF_HUB_OFFLINE=1 bash start_mac.command kiosk
  ```

## 6. IP 설정

로봇·두뇌 PC·라즈베리파이가 같은 공유기에 있어야 합니다. 직접 정할 것은 사실상 **로봇 IP 하나**입니다.

| 기기 | 할 일 | 방법 |
|---|---|---|
| 로봇 (Reachy Mini) | 두뇌 PC가 로봇 IP를 알아야 함 | 기본값 `192.168.0.15`. 다르면 메뉴 4에서 `s`(자동으로 찾기)나 IP 직접 입력 |
| 두뇌 PC (이 PC) | 없음 | 메뉴 4에 이 PC의 주소(키오스크 화면 주소)가 나옴 |
| 라즈베리파이 | 없음 | 같은 공유기 안의 두뇌 PC를 스스로 찾음 (10초 안팎). 더 빨리 붙게 하려면 메뉴 4에 나온 `BRAIN_HOST=...`를 Pi의 `kiosk.env`에 |

**메뉴 4) IP 설정 화면** (예시)

```
== Reachy Café IP 설정 ==

[로봇] 192.168.0.15  (config/default.toml 기본값)
  응답 없음: 로봇 전원, 이 PC와 같은 공유기인지 확인. IP가 바뀌었으면 아래에서 s (자동으로 찾기)

[이 PC] 키오스크 화면 주소 (라즈베리파이나 다른 기기의 브라우저에서 열기)
  http://192.168.0.16:8000/kiosk   ← 로봇과 같은 네트워크
  이 PC에서: http://localhost:8000/operator (오퍼레이터 패널)

[라즈베리파이] 같은 공유기 안의 이 PC를 스스로 찾습니다 (따로 설정하지 않아도 됨).
  더 빨리 붙게 하려면 Pi의 pi_agent/kiosk.env에:  BRAIN_HOST=192.168.0.16

로봇 IP 바꾸기: 새 IP 입력 / s = 자동으로 찾기 / Enter = 그대로 두고 끝
> s

같은 네트워크(192.168.0.0/24)에서 로봇을 찾는 중... (대역마다 약 3초)
  1) 192.168.0.23  reachy_mini, 상태 running
  192.168.0.23로 저장할까요? [Y/n]
  저장했습니다: config/local.toml → [robot] host = "192.168.0.23"
  다음: 메뉴 2) 사전 점검 → 3) 키오스크 실행
```

- **저장 위치**: `config/local.toml` (이 PC 전용, git에 올리지 않음). 키오스크·사전 점검이 자동으로 읽습니다. 지우면 기본값으로 돌아갑니다.
- **명령으로**: `ip 192.168.0.23`(바로 저장), `ip --scan`(찾아서 저장), `ip --show`(보기만). 예: `.\start_windows.bat ip --show`
- **어느 값이 쓰이나** (뒤가 앞을 덮음): `config/default.toml` → `config/local.toml` → `--config`로 준 파일 → 환경 변수 `REACHY_HOST` → `--robot-host` 옵션
- `s`로 못 찾으면: 로봇 전원과 Wi-Fi를 확인하고, 공유기 관리 페이지의 연결된 기기 목록에서 로봇 IP를 보고 직접 입력합니다. 공유기에서 DHCP 예약(고정 IP)을 해 두면 IP가 바뀌지 않습니다.
- 라즈베리파이 IP는 Pi 화면의 터미널에서 `hostname -I` (SSH 접속에만 필요).

### 방화벽

라즈베리파이나 다른 기기가 두뇌 PC의 TCP 8000 포트로 접속합니다.

- Windows: 키오스크를 처음 실행할 때 뜨는 방화벽 창에서 **개인 네트워크** 허용. 네트워크 프로필이 '공용'이면 설정 → 네트워크 및 인터넷 → (Wi-Fi 또는 이더넷) → 네트워크 프로필 유형 → **개인 네트워크**.
- macOS: 방화벽을 켜 두었다면 들어오는 연결을 묻는 창에서 **허용**.
- Linux: ufw를 쓰면 `sudo ufw allow 8000/tcp`.

## 7. 라즈베리파이 키오스크

- 설치와 배선: [pi_agent/SETUP_PI4.md](pi_agent/SETUP_PI4.md) (OS 설치 → 디스플레이·카드 슬롯 배선 → `install_pi.sh` → 재부팅).
- Pi는 부팅하면 같은 공유기 안의 두뇌 PC를 스스로 찾아 키오스크 화면(`/kiosk?device=pi`)을 Chromium 전체 화면으로 열고, 카드 슬롯 에이전트가 스위치(GPIO17) 상태를 두뇌 PC로 보냅니다. 두뇌 PC를 나중에 켜도 됩니다.
- 연결되면 오퍼레이터 패널 위쪽에 **화면 1 · 카드 슬롯 1**이 보입니다.
- Pi가 없으면: 태블릿·노트북 브라우저에서 메뉴 4에 나온 `http://<두뇌 PC IP>:8000/kiosk`를 열거나, 오퍼레이터 패널의 키오스크 미리보기와 **카드 넣기 / 카드 빼기** 버튼을 씁니다.

## 8. OS별 참고

### Windows

- NVIDIA GPU는 그래픽 드라이버만 있으면 됩니다 (`nvidia-smi`가 실행되면 됨). 메뉴 1이 GPU를 찾으면 cuBLAS·cuDNN을 pip으로 함께 받습니다.
- PowerShell에서 명령으로 실행할 때는 `.\start_windows.bat <명령>`.
- zip으로 받으면 더블클릭할 때 보안 경고가 뜰 수 있습니다: **실행** (또는 **추가 정보 → 실행**). git으로 받으면 뜨지 않습니다.

### macOS

- Apple Silicon(M1 이상) + macOS 14 이상에서만 됩니다 (mediapipe·onnxruntime이 Intel 맥·macOS 13 이하용 패키지를 내지 않음). Rosetta로 열린 터미널이면 메뉴 1이 알려 줍니다.
- `bash start_mac.command`로 실행하면 실행 권한이나 Gatekeeper 경고와 상관없이 됩니다. Finder에서 더블클릭해도 되지만, zip으로 받았으면 확인되지 않은 개발자 경고가 뜰 수 있습니다 (Control-클릭 → 열기).
- 처음 로봇에 연결할 때 **로컬 네트워크** 접근을 물으면 허용합니다. 거부했다면 시스템 설정 → 개인정보 보호 및 보안 → 로컬 네트워크에서 터미널을 켭니다.
- 음성 인식은 CPU에서 돕니다. 사전 점검이 인식 시간을 재 줍니다. 느리면 아래 [NVIDIA GPU가 없는 PC](#nvidia-gpu가-없는-pc).
- LLM 서버 설정은 Windows용만 들어 있어, 맥에서는 규칙 NLU만으로 돕니다 (자동).

### Linux

- Ubuntu 24.04 x86_64 권장. 메뉴 1이 부족한 시스템 패키지를 찾으면 설치 명령(`sudo apt-get install ...`)을 보여 줍니다. 그대로 실행한 뒤 메뉴 1을 다시 고릅니다.
- 로봇 카메라·마이크(WebRTC)에는 GStreamer 1.22 이상과 Rust webrtc 플러그인(`webrtcsrc`)이 필요합니다. 도우미 스크립트가 단계마다 물어보며 진행합니다 (apt → Rust → gst-plugins-rs 빌드 → `/opt/gst-plugins-rs`, 10분 안팎, [Seeed Studio 안내](https://wiki.seeedstudio.com/reachymini_sdk_gstreamer-installation/)와 같은 순서):

  ```bash
  bash scripts/linux_gstreamer_webrtc.sh
  ```

- Ubuntu 22.04는 `sudo add-apt-repository ppa:savoury1/multimedia` 뒤 설치합니다 (스크립트가 안내).
- `start_linux.sh`가 `GST_PLUGIN_PATH`와 `LD_LIBRARY_PATH`를 스스로 잡습니다. 플러그인 상태만 보려면 `bash start_linux.sh webrtc`.
- 플러그인이 없어도 로봇 없이 실행(메뉴 5)·시뮬·테스트는 됩니다.
- LLM 서버 설정은 Windows용만 들어 있어, 리눅스에서는 규칙 NLU만으로 돕니다 (자동).

### NVIDIA GPU가 없는 PC

음성 인식(Whisper large-v3-turbo)이 CPU에서는 느릴 수 있습니다. `config/local.toml`(없으면 새로 만듦)에 둘 중 하나를 적습니다.

- 작은 모델:

  ```toml
  [speech]
  asr_model = "small"
  ```

- GPU가 있는 다른 PC에 맡기기: 그 PC에서 `.venv\Scripts\python -m reachy_cafe.asr_server`(포트 8001)를 띄우고, 실행 PC에

  ```toml
  [speech]
  asr = "remote"
  asr_url = "http://<GPU PC IP>:8001"
  ```

  GPU PC가 응답하지 않으면 CPU의 `small` 모델로 넘어갑니다.

### LLM 보조 해석 (선택, Windows + NVIDIA)

llama.cpp Windows CUDA 빌드를 `config/default.toml`의 `[llm_server] exe` 경로에 풀고, 모델 `ggml-org/gemma-4-E4B-it-GGUF`의 `gemma-4-E4B-it-Q4_0.gguf`(4.3 GB)를 Hugging Face 캐시에 받아 둡니다. 키오스크가 시작할 때 서버(포트 8091)를 같이 띄우고, 실행 파일·모델이 없으면 규칙 NLU만으로 실행합니다. 서버만 띄우려면 `.\start_windows.bat llm`. GPU 메모리는 Whisper large-v3-turbo와 합쳐 8 GB 안에 들어갑니다.

## 9. 문제 해결

| 증상 | 확인·해결 |
|---|---|
| 메뉴에서 "아직 설치하지 않았습니다" | 메뉴 1) 설치를 먼저 |
| 메뉴 1에서 "uv가 없습니다" | [uv 설치](#2-내려받기와-uv-설치) 후 창을 닫고 다시 실행 |
| (Windows) 설치 실패 | 인터넷 연결, 프로젝트 폴더가 OneDrive 안이거나 경로에 한글·공백이 있는지 |
| (Linux) 설치 실패: PyGObject·pycairo 빌드 오류 | 메뉴 1이 보여 준 apt 명령 실행 |
| 사전 점검에서 로봇 FAIL ("daemon에 연결할 수 없음") | 로봇 전원, 같은 공유기인지, 메뉴 4에서 `s` |
| 사전 점검에서 "카메라·오디오 해제됨" | `preflight --fix-media` (예: `.\start_windows.bat preflight --fix-media`) |
| 키오스크가 mock 로봇으로 실행됨 | 로봇에 연결하지 못한 것: 메뉴 4) IP 설정 → 메뉴 2) 사전 점검 |
| 실행하자마자 `error while attempting to bind` 오류로 꺼짐 | 포트 8000을 다른 프로그램이 쓰는 중: 다른 키오스크 창(메뉴 3·5)을 끄거나 `kiosk --port 8010` |
| Pi 화면이 "연결 중…"에서 안 넘어감 | 두뇌 PC에서 키오스크가 켜져 있는지, 같은 공유기인지, [방화벽](#방화벽). 자세히는 [SETUP_PI4.md 7절](pi_agent/SETUP_PI4.md#7-문제-해결) |
| 카메라 fps가 10 미만, 마이크 소리 끊김 | Wi-Fi 혼잡: 두뇌 PC를 공유기에 유선으로, 공유기를 가까이 |
| 가만히 있는 손님 앞에서 고개가 좌우로 흔들림 | `[vision] camera_focal_scale`(기본 2.0) 확인 |
| 짧은 대답("네")을 못 알아들음 | `[speech] vad_min_speech_ms`·`min_utterance_s` 확인, 마이크 쪽을 보고 또렷하게 |
| (맥) 로봇에 연결이 안 됨 (No route to host) | 시스템 설정 → 개인정보 보호 및 보안 → 로컬 네트워크에서 터미널 허용 |
| (리눅스) 카메라 ✗, "webrtcsrc" 오류 | [Linux](#linux)의 플러그인 설치 |

설정을 이 PC에서만 바꾸려면 `config/default.toml`을 고치지 말고 같은 이름의 항목을 `config/local.toml`에 적습니다 (예: 위 표의 `[speech]`·`[vision]` 값).

## 10. 고급 명령

메뉴에는 없지만 명령으로 실행할 수 있습니다 (`.\start_windows.bat <명령>`, `bash start_mac.command <명령>`, `bash start_linux.sh <명령>`).

| 명령 | 하는 일 |
|---|---|
| `test` | 자동 테스트 (로봇 없이 1–2분) |
| `spike` | 로봇 연결 점검 (**로봇이 움직임**): 카메라 fps, 얼굴, 마이크·TTS, "아메리카노 주세요" 인식, 시선 + Aha! + 효과음 + 동시 TTS |
| `calibrate` | 배치 보정 (**로봇이 움직임**): 화면·카드 슬롯 위치를 로봇 시선으로 맞추고 고개 방향을 재서 `config/local.toml`에 저장 |
| `sim` | MuJoCo 시뮬로 키오스크의 실제 SDK 모션 경로 확인 (로봇 없이) |
| `llm` (Windows) | LLM 서버만 띄우기 |
| `webrtc` (Linux) | GStreamer webrtc 플러그인 확인 |

키오스크 앱 전체를 MuJoCo 시뮬 로봇에 붙이려면, 한 창에서 daemon만 띄우고 다른 창에서 앱을 시뮬 설정으로 실행합니다:

```powershell
.\start_windows.bat sim --daemon-only
```

```powershell
.\start_windows.bat kiosk --config config/sim.toml
```

## 폴더

| 경로 | 내용 |
|---|---|
| `start_windows.bat`, `start_mac.command`, `start_linux.sh` | OS별 시작 메뉴 ([3절](#3-시작-메뉴)) |
| `reachy_cafe/dialogue/` | 메뉴·장바구니(`menu.py`), 규칙 NLU(`nlu.py`), LLM 보조 해석(`llm_nlu.py`), 추천(`recommender.py`), 문장 템플릿(`nlg.py`), 주문 FSM(`fsm.py`) |
| `reachy_cafe/perception/` | 사람 상태 추정(`human_state.py`), 시뮬레이션 얼굴(`sim.py`) |
| `reachy_cafe/behavior/` | 행동 지시(Act), 채널별 타이밍(`manager.py`), 모션 시간표, mock 로봇, 로봇 인터페이스 |
| `reachy_cafe/robot/` | 실제 로봇: 공유 연결(`connection.py`), 모션·시선(`motion.py`), 모션 라이브러리, 음성(`speech.py`), 카메라(`vision.py`), 모션 기록 |
| `reachy_cafe/kiosk_server/` | FastAPI + WebSocket (`/ws/ui`, `/ws/device`, `/ws/operator`) |
| `reachy_cafe/app.py` | 이벤트 처리와 LLM 비동기 해석을 묶는 앱 본체 |
| `kiosk_ui/` | 키오스크 화면(`index.html`), 오퍼레이터 패널(`operator.html`), 청중 화면(`stage.html`) |
| `pi_agent/` | Pi 4 카드 슬롯 에이전트, 키오스크 자동 실행, 설치 스크립트, 설치 안내([SETUP_PI4.md](pi_agent/SETUP_PI4.md)) |
| `config/` | `default.toml`(실제 로봇), `dev_laptop.toml`(로봇 없이), `sim.toml`(MuJoCo 시뮬), `menu.json`(메뉴 11종), `local.toml`(이 PC 전용, IP 설정과 배치 보정이 만듦, git에 올리지 않음) |
| `motions/` | 카페에서 더한 인사 모션 (HW4 YAML 형식) |
| `vendor/`, `models/` | HW3·HW4 코드 복사본, HW2 얼굴 모델 (`tools/vendor_hw.py`로 원본에서 복사) |
| `tools/` | IP 설정(`ip_setup.py`), 사전 점검(`preflight.py`), 연결 점검·배치 보정(`spike_connection.py`), 시뮬 확인(`sim_check.py`), 평가 도구(`nlu_bench.py`, `llm_eval.py`, `analyze_logs.py`, `eval_figures.py`, `motion_audit.py`, `motion_replay.py`) |
| `scripts/` | Linux GStreamer webrtc 플러그인 설치 도우미 |
| `tests/` | 자동 테스트 648개 (NLU, FSM 시나리오·실패 처리, 행동 타이밍, 모션 안전, Pi 에이전트, IP 설정, 평가 도구 등) |
| `results/` | 보고서 수치의 근거: `eval/`(E1 문장 세트·결과, E2 채점·그림), `1129/`·`1130/`·`1201/`(모션 지표·검수·반응 시간), `gui/`(화면 캡처), `videos/`(인사 모션 영상) |
| `docs/quantitative_eval.md` | 정량 평가 설계(E1–E6)와 결과(11절) |

## 테스트

```powershell
.\start_windows.bat test
```

(맥·리눅스는 `bash start_mac.command test`, `bash start_linux.sh test`)

자동 테스트 648개가 로봇 없이 돕니다. 실제 로봇 모듈 테스트는 HW4 MockBackend·HW3 MockAudioBackend·가짜 ASR/TTS/VAD로 실제 시간에 돌고, `.[robot]` 의존성이나 HW 폴더가 없으면 건너뜁니다. 모션 안전 테스트는 시선 레이어가 보낼 수 있는 자세를 HW4 안전 검사기(IK·관절 여유·관절 속도)와 MuJoCo 충돌 형상으로 확인합니다.

## 평가 재현 (최종 보고서의 표)

평가 설계와 결과는 [docs/quantitative_eval.md](docs/quantitative_eval.md) 11절에 있습니다. 실행 로그(`logs/`, 손님 발화가 들어 있음)는 저장소에 넣지 않고, 보고서 수치를 만든 결과 파일만 `results/`에 둡니다.

| 보고서 | 결과 파일 | 다시 만드는 명령 |
|---|---|---|
| Table II 실제 로봇 과제 성공 (E2) | `results/eval/e2_sessions.csv`, 정답 `e2_goals.json`, 시행자가 실제로 말한 주문 `e2_spoken.json`, 그림 `fig_e2_tasks.png` | `analyze_logs.py` (아래) |
| Table III 언어 이해 (E1, 처음 보는 문장 100개) | 문장 `results/eval/e1_heldout2.jsonl`, 결과 `e1_heldout2_after_*.csv`·`*_summary.json` | `nlu_bench.py` (아래) |
| Table IV 모션 추종 | `results/1129/README.md`, `motion_report_*.json` | `motion_replay.py` |
| 반응 시간 0.38 s (12/1 E2 실행) | `results/1201/motion_audit_20261201_012725.md` | `motion_audit.py` |
| 모션 검수 (11/30 시연) | `results/1130/motion_audit_*.md` | `motion_audit.py` |

E1 (규칙+LLM은 LLM 서버가 떠 있어야 함, `--no-llm`이면 규칙만):

```powershell
.venv\Scripts\python -X utf8 tools\nlu_bench.py results\eval\e1_heldout2.jsonl --label rerun
```

E2 (실행 로그 폴더를 넣어 채점, 과제는 오퍼레이터 패널의 "평가 기록"으로 붙음):

```powershell
.venv\Scripts\python -X utf8 tools\analyze_logs.py logs\<실행 시각> --only-trials --goals results\eval\e2_goals.json --spoken results\eval\e2_spoken.json --out results\eval\e2_sessions.csv
```

```powershell
.venv\Scripts\python -X utf8 tools\eval_figures.py --e2 results\eval\e2_sessions.csv --no-motion
```

모션 (실제 로봇 실행마다 `logs/<실행 시각>/motion_cmd.csv`·`motion_meas.csv`가 남음):

```powershell
.venv\Scripts\python -X utf8 tools\motion_replay.py logs\<실행 시각>
```

```powershell
.venv\Scripts\python -X utf8 tools\motion_audit.py logs\<실행 시각>
```

## 개발 기록

설계 문서(`IMPLEMENTATION_PLAN.md`), 날짜별 개발 기록, 데모·발표 준비 문서, 평가 절차와 과제 카드는 제출용으로 정리하기 전 상태 그대로 [보관 태그 `archive/dev-2026-12-09`](https://github.com/j0126/reachy-termproject/tree/archive/dev-2026-12-09)에 있습니다.

- 얼굴 이미지는 저장하지 않습니다. 카메라 썸네일은 화면에 보여 주기만 하고, 로그에는 텍스트와 이벤트만 남깁니다.
