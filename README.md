# Reachy Café: 표현적인 멀티모달 로봇 키오스크

HRI 텀프로젝트 3조. Reachy Mini가 손님을 먼저 알아채고, 음성·시선·모션·터치스크린(Raspberry Pi 4 + Touch Display 2)·모의 카드 슬롯으로 카페 주문을 인사부터 주문번호까지 안내합니다.

> **English summary.** Reachy Café is a robotic café kiosk. A Reachy Mini Wireless, a Raspberry Pi touchscreen, and a mock card slot guide a customer from greeting to order number. A rule-based order state machine controls the transaction (items, prices, stock, payment steps); a local LLM (Gemma 4 E4B via llama.cpp) only interprets utterances the rules cannot. This repository contains the source code, run instructions, and the evaluation data behind the numbers in the final report.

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

## 폴더

| 경로 | 내용 |
|---|---|
| `reachy_cafe/dialogue/` | 메뉴·장바구니(`menu.py`), 규칙 NLU(`nlu.py`), LLM 보조 해석(`llm_nlu.py`), 추천(`recommender.py`), 문장 템플릿(`nlg.py`), 주문 FSM(`fsm.py`) |
| `reachy_cafe/perception/` | 사람 상태 추정(`human_state.py`), 시뮬레이션 얼굴(`sim.py`) |
| `reachy_cafe/behavior/` | 행동 지시(Act), 채널별 타이밍(`manager.py`), 모션 시간표, mock 로봇, 로봇 인터페이스 |
| `reachy_cafe/robot/` | 실제 로봇: 공유 연결(`connection.py`), 모션·시선(`motion.py`), 모션 라이브러리, 음성(`speech.py`), 카메라(`vision.py`), 모션 기록 |
| `reachy_cafe/kiosk_server/` | FastAPI + WebSocket (`/ws/ui`, `/ws/device`, `/ws/operator`) |
| `reachy_cafe/app.py` | 이벤트 처리와 LLM 비동기 해석을 묶는 앱 본체 |
| `kiosk_ui/` | 키오스크 화면(`index.html`), 오퍼레이터 패널(`operator.html`), 청중 화면(`stage.html`) |
| `pi_agent/` | Pi 4 카드 슬롯 에이전트, 키오스크 자동 실행, 설치 스크립트, 설치 안내([SETUP_PI4.md](pi_agent/SETUP_PI4.md)) |
| `config/` | `default.toml`(실제 로봇), `dev_laptop.toml`(mock), `sim.toml`(MuJoCo 시뮬), `menu.json`(메뉴 11종) |
| `motions/` | 카페에서 더한 인사 모션 (HW4 YAML 형식) |
| `vendor/`, `models/` | HW3·HW4 코드 복사본, HW2 얼굴 모델 (`tools/vendor_hw.py`로 원본에서 복사) |
| `tools/` | 사전 점검·연결 점검·배치 보정, 평가 도구(`nlu_bench.py`, `analyze_logs.py`, `eval_figures.py`, `motion_audit.py`, `motion_replay.py`) |
| `tests/` | 자동 테스트 620개 (NLU, FSM 시나리오·실패 처리, 행동 타이밍, 모션 안전, Pi 에이전트, 평가 도구 등) |
| `results/` | 보고서 수치의 근거: `eval/`(E1 문장 세트·결과, E2 채점·그림), `1129/`·`1130/`·`1201/`(모션 지표·검수·반응 시간), `gui/`(화면 캡처), `videos/` |
| `docs/quantitative_eval.md` | 정량 평가 설계(E1–E6)와 결과(11절) |
| `start_windows.bat`, `start_mac.command`, `start_linux.sh` | OS별 시작 스크립트 (메뉴 또는 명령: setup preflight spike calibrate kiosk mock sim test llm) |

## 빠른 시작 (로봇 없이)

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요합니다. 시작 스크립트를 인자 없이 실행(더블클릭)하면 번호 메뉴가 뜹니다 (1 설치 → 6 mock).

| OS | 설치 | 로봇 없이 실행 |
|---|---|---|
| Windows 10/11 | `.\start_windows.bat setup` | `.\start_windows.bat mock` |
| macOS (Apple Silicon, 14 이상) | `./start_mac.command setup` | `./start_mac.command mock` |
| Linux (Ubuntu 24.04) | `./start_linux.sh setup` | `./start_linux.sh mock` |

화면 흐름만 볼 거라면 가볍게 설치할 수도 있습니다:

```powershell
uv venv --python 3.12 .venv
```

```powershell
uv pip install -e ".[dev]"
```

```powershell
.venv\Scripts\python -m reachy_cafe --config config/dev_laptop.toml
```

(맥·리눅스는 `.venv/bin/python -m reachy_cafe --config config/dev_laptop.toml`)

- 오퍼레이터 패널: http://localhost:8000/operator (키오스크 미리보기가 같이 뜸)
- 키오스크 화면: http://localhost:8000/kiosk
- 청중 화면("Reachy의 생각"): http://localhost:8000/stage

오퍼레이터 패널에서 데모 시나리오를 그대로 흉내 낼 수 있습니다.
1. 얼굴 시뮬레이션 → **1명 가까이** (로봇이 인사)
2. 발화 주입의 **S1/S2/S3** 버튼을 차례로 누르거나 직접 입력
3. **카드 넣기 / 빼기**로 결제
4. 자리 비움, 두 명, 프레임 끊김, 오인식 같은 실패 상황도 버튼으로 재현
5. **조건 A/B**로 with/without 비교 (A = 모션·시선·상태 스트립 끔)

## 실제 로봇으로 실행

### 준비물과 OS 조건

| | Windows | macOS | Linux |
|---|---|---|---|
| 지원 | Windows 10/11 64비트 | Apple Silicon(M1 이상) + macOS 14 이상 | Ubuntu 24.04 x86_64 권장 (22.04는 GStreamer PPA 필요) |
| 음성 인식(Whisper) | NVIDIA GPU면 GPU, 없으면 CPU | CPU | NVIDIA GPU면 GPU, 없으면 CPU |
| GStreamer (로봇 카메라·마이크) | pip에 포함 | pip에 포함 | 직접 설치 (아래 'Linux 추가 준비') |

- Reachy Mini Wireless, 공유기(로봇 기본 IP `192.168.0.15`, PC도 같은 공유기), 받는 위치는 OneDrive 동기화 폴더를 피합니다.
- NVIDIA PC는 그래픽 드라이버만 있으면 됩니다 (`nvidia-smi`가 실행되면 됨). `setup`이 GPU를 찾으면 cuBLAS·cuDNN을 pip으로 함께 받습니다.
- 처음 실행 때 Whisper·Supertonic 모델(약 1.6 GB)을 내려받으니 인터넷이 되는 곳에서 `setup`과 첫 `preflight`를 먼저 합니다.
- 배치: 손님 기준 로봇이 화면 왼쪽, 화면 가운데가 로봇 정면에서 40° 안쪽.

### 순서

| 단계 | 명령 (메뉴 번호) | 하는 일 |
|---|---|---|
| 1. 설치 | `setup` (1) | `.venv` + 로봇·음성·시뮬 패키지 (NVIDIA GPU면 GPU 음성 인식 포함) |
| 2. 사전 점검 | `preflight` (2) | 로봇은 읽기만: OS 조건, 패키지, GStreamer WebRTC, 모델 실제 실행, daemon·미디어·네트워크. FAIL 0개면 다음으로 |
| 3. 연결 점검 | `spike` (3) | 로봇이 움직임: 카메라 fps, 얼굴, 마이크·TTS, "아메리카노 주세요" 인식, 시선 + Aha! + 효과음 + 동시 TTS |
| 4. 배치 보정 | `calibrate` (4) | 화면·카드 슬롯 위치를 로봇 시선으로 맞추고 고개 방향 측정 → `config/calibration.toml` |
| 5. 실행 | `kiosk` (5) | 실제 로봇으로 키오스크 (`calibration.toml`이 있으면 함께 적용, LLM 서버가 없으면 같이 띄움) |

Windows PowerShell에서는 `.\start_windows.bat <명령>`, 맥은 `./start_mac.command <명령>`, 리눅스는 `./start_linux.sh <명령>`입니다.

- 오퍼레이터 패널 **상태 → 채널**에 모션 ✓ · 음성 ✓ · 카메라 ✓가 보이면 준비 완료입니다. 끝낼 때는 실행 창에서 **Ctrl+C** (로봇이 기본 자세로 돌아간 뒤 연결을 닫음).
- 로봇 IP는 `config/default.toml`의 `[robot] host`, 또는 `--robot-host`, `REACHY_HOST`.
- 로봇 연결이 안 되면 mock 로봇으로 바뀌고, 카메라·음성·모션은 따로 실패합니다: 카메라가 안 되면 오퍼레이터 얼굴 프리셋, 음성이 안 되면 화면과 텍스트 입력, 모션이 안 되면 음성·화면만으로 계속합니다.
- 인터넷 없는 공유기에서 모델 확인으로 멈칫하면 오프라인 모드로 실행합니다 (모델은 미리 받아 둔 상태):

```powershell
$env:HF_HUB_OFFLINE = '1'; .\start_windows.bat kiosk
```

### LLM 보조 해석 준비 (두뇌 PC에서 한 번)

llama.cpp Windows CUDA 빌드를 `config/default.toml`의 `[llm_server] exe` 경로에 풀고, 모델 `ggml-org/gemma-4-E4B-it-GGUF`의 `gemma-4-E4B-it-Q4_0.gguf`를 Hugging Face 캐시에 받아 둡니다. 키오스크가 시작할 때 서버(포트 8091)를 같이 띄우고, 실행 파일·모델이 없으면 규칙 NLU만으로 실행합니다. 서버만 띄우려면 `llm` (9). GPU 메모리는 Whisper large-v3-turbo와 합쳐 8 GB 안에 들어갑니다.

### NVIDIA GPU가 없는 PC

음성 인식만 GPU가 있는 PC에 맡길 수 있습니다. GPU PC에서 `.venv\Scripts\python -m reachy_cafe.asr_server`(포트 8001)를 띄우고, 실행 PC의 설정에 `[speech] asr = "remote"`, `asr_url = "http://<GPU PC IP>:8001"`을 둡니다. 응답이 없으면 CPU의 `small` 모델로 넘어갑니다. CPU만 쓸 때 느리면 `[speech] asr_model = "small"`.

### Linux 추가 준비 (한 번)

리눅스에서는 로봇 카메라·마이크(WebRTC)에 GStreamer 1.22 이상과 Rust webrtc 플러그인(`webrtcsrc`)이 필요합니다. 도우미 스크립트가 단계마다 물어보며 진행합니다 (apt → Rust → gst-plugins-rs 빌드 → `/opt/gst-plugins-rs`, [Seeed Studio 안내](https://wiki.seeedstudio.com/reachymini_sdk_gstreamer-installation/)와 같은 순서):

```bash
./scripts/linux_gstreamer_webrtc.sh
```

- Ubuntu 22.04는 `sudo add-apt-repository ppa:savoury1/multimedia` 뒤 설치 (스크립트가 안내)
- `start_linux.sh`가 `GST_PLUGIN_PATH`와 `LD_LIBRARY_PATH`를 스스로 잡습니다. `./start_linux.sh webrtc`로 플러그인 상태만 확인할 수 있습니다.
- 플러그인 없이도 mock·시뮬·테스트는 됩니다.

### Raspberry Pi 4 키오스크와 카드 슬롯

설치와 배선은 [pi_agent/SETUP_PI4.md](pi_agent/SETUP_PI4.md). Pi는 부팅하면 두뇌 PC의 `/kiosk?device=pi`를 Chromium 키오스크로 열고, 카드 슬롯 에이전트가 스위치(GPIO17) 상태를 `/ws/device`로 보냅니다.

- `pi_agent/kiosk.env`의 `BRAIN_HOST`에 두뇌 PC IP를 적습니다. 유선·무선 IP가 다르면 쉼표로 여러 개를 적고, 모두 응답이 없으면 같은 대역을 훑어 스스로 찾습니다.
- Pi가 두뇌 PC의 8000 포트로 접속하므로 방화벽에서 허용합니다 (Windows는 처음 실행 때 **개인 네트워크 허용**, 네트워크 프로필이 공용이면 개인으로).
- Pi와 카드 슬롯이 없으면 오퍼레이터 패널의 화면·카드 버튼으로 대신합니다.

### 로봇 없이 MuJoCo 시뮬로 모션 경로 확인

```powershell
.venv\Scripts\python -X utf8 tools\sim_check.py
```

키오스크 앱 전체를 시뮬 로봇에 붙이려면 daemon만 띄워 두고 앱을 시뮬 설정으로 실행합니다:

```powershell
.venv\Scripts\python -X utf8 tools\sim_check.py --daemon-only
```

```powershell
.venv\Scripts\python -X utf8 -m reachy_cafe --config config/sim.toml
```

### 문제 해결

| 증상 | 확인·해결 |
|---|---|
| 로봇 daemon에 연결할 수 없음 | 로봇 전원, 같은 공유기인지, 로봇 IP (`preflight --robot-host <IP>`) |
| 카메라·오디오 해제됨 | `preflight --fix-media` |
| Pi 화면이 "연결 중…"에서 안 넘어감 | `kiosk.env`의 `BRAIN_HOST`, 네트워크 프로필 개인, 방화벽 8000 허용 |
| 카메라 fps가 10 미만, 마이크 소리 끊김 | Wi-Fi 혼잡: 두뇌 PC를 공유기에 유선으로, 공유기를 가까이 |
| 가만히 있는 손님 앞에서 고개가 좌우로 흔들림 | `[vision] camera_focal_scale`(기본 2.0) 확인 |
| 짧은 대답("네")을 못 알아들음 | `[speech] vad_min_speech_ms`·`min_utterance_s` 확인, 마이크 쪽을 보고 또렷하게 |
| (맥) 로봇에 연결이 안 됨 (No route to host) | 시스템 설정 > 개인정보 보호 및 보안 > 로컬 네트워크에서 터미널 허용 |
| (리눅스) 카메라 ✗, "webrtcsrc" 오류 | 'Linux 추가 준비'의 플러그인 빌드 |

## 테스트

```powershell
.venv\Scripts\python -m pytest -q
```

자동 테스트 620개가 로봇 없이 돕니다. 실제 로봇 모듈 테스트는 HW4 MockBackend·HW3 MockAudioBackend·가짜 ASR/TTS/VAD로 실제 시간에 돌고, `.[robot]` 의존성이나 HW 폴더가 없으면 건너뜁니다. 모션 안전 테스트는 시선 레이어가 보낼 수 있는 자세를 HW4 안전 검사기(IK·관절 여유·관절 속도)와 MuJoCo 충돌 형상으로 확인합니다.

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
