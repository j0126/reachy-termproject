#!/usr/bin/env bash
# Reachy Café - Linux 시작 스크립트 (Ubuntu 24.04 권장, x86_64). 터미널에서 `./start_linux.sh`하면 메뉴가 뜬다.
# 명령으로도 실행: ./start_linux.sh 명령 [인자...]
#   setup preflight kiosk ip mock    = 메뉴 1-5
#   test spike calibrate sim webrtc  = 개발용 (README '고급 명령')
# Linux는 GStreamer를 직접 설치해야 한다 (Windows·맥은 pip 패키지에 들어 있음): README.md 'Linux 추가 준비',
# 로봇 카메라·마이크(WebRTC)에는 Rust webrtc 플러그인이 필요하다: scripts/linux_gstreamer_webrtc.sh
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=.venv/bin/python
APT_PACKAGES="build-essential pkg-config git curl libffi-dev libssl-dev libglib2.0-dev libcairo2-dev \
libgirepository1.0-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-alsa gstreamer1.0-nice libnice10 libportaudio2 \
python3-gi python3-gi-cairo libgl1"

say() { echo "[reachy-cafe] $*"; }

find_uv() {
  for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    if [ -x "$d/uv" ]; then PATH="$d:$PATH"; fi
  done
  if ! command -v uv >/dev/null 2>&1; then
    say "uv(파이썬 설치 도구)가 없습니다. 아래 한 줄로 설치하고, 터미널을 새로 열어 다시 실행하세요:"
    echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
    return 1
  fi
}

gst_env() {
  # Rust webrtc 플러그인을 /opt/gst-plugins-rs에 설치했으면 (~/.bashrc에 없어도) 여기서 GST_PLUGIN_PATH를 잡는다
  local dir
  dir="/opt/gst-plugins-rs/lib/$(uname -m)-linux-gnu"
  if [ -d "$dir" ]; then
    case ":${GST_PLUGIN_PATH:-}:" in
      *":$dir:"*) ;;
      *) export GST_PLUGIN_PATH="$dir${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}" ;;
    esac
  fi
}

cuda_env() {
  # pip로 설치한 CUDA 라이브러리(nvidia-cublas-cu12, nvidia-cudnn-cu12)를 CTranslate2(Whisper)가 찾게 한다
  [ -x "$PY" ] || return 0
  local libs
  libs=$("$PY" -c 'import importlib.util as u, os
dirs = []
for pkg in ("nvidia.cublas", "nvidia.cudnn"):
    s = u.find_spec(pkg)
    if s and s.submodule_search_locations:
        d = os.path.join(list(s.submodule_search_locations)[0], "lib")
        if os.path.isdir(d):
            dirs.append(d)
print(":".join(dirs))' 2>/dev/null)
  if [ -n "$libs" ]; then export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
  return 0
}

check_system() {
  local missing=0
  command -v cc >/dev/null 2>&1 || missing=1
  command -v pkg-config >/dev/null 2>&1 || missing=1
  if [ "$missing" -eq 0 ]; then
    pkg-config --exists cairo gobject-introspection-1.0 libffi gstreamer-1.0 || missing=1
  fi
  if [ "$missing" -eq 1 ]; then
    say "시스템 패키지가 부족합니다 (C 컴파일러, pkg-config, cairo·gobject-introspection·libffi·GStreamer 헤더)."
    say "reachy-mini가 리눅스에서는 PyGObject를 소스에서 빌드하고 시스템 GStreamer를 씁니다. Ubuntu/Debian:"
    echo "    sudo apt-get update && sudo apt-get install -y $APT_PACKAGES"
    return 1
  fi
  local gv
  gv=$(pkg-config --modversion gstreamer-1.0 2>/dev/null || echo 0)
  if ! printf '%s\n%s\n' "1.22" "$gv" | sort -V -C; then
    say "GStreamer $gv: 1.22 이상이 필요합니다 (Ubuntu 24.04 권장, 22.04는 README.md의 PPA 안내)."
    return 1
  fi
  return 0
}

check_webrtc() {
  gst_env
  if command -v gst-inspect-1.0 >/dev/null 2>&1 && gst-inspect-1.0 webrtcsrc >/dev/null 2>&1; then
    say "GStreamer webrtcsrc 있음 → 로봇 카메라·마이크(WebRTC) 사용 가능"
    return 0
  fi
  say "주의: GStreamer Rust webrtc 플러그인(webrtcsrc)이 없습니다. 로봇 카메라·마이크를 쓸 수 없습니다 (로봇 없이 실행은 됨)."
  say "설치: ./scripts/linux_gstreamer_webrtc.sh  (Rust로 gst-plugins-rs 0.14.1 빌드, 10분 안팎)"
  return 1
}

need_venv() {
  if [ ! -x "$PY" ]; then say "아직 설치하지 않았습니다. 먼저 메뉴 1) 설치 (./start_linux.sh setup)"; return 1; fi
}

run_py() {
  need_venv || return 1
  gst_env
  cuda_env
  "$PY" -X utf8 "$@"
}

do_setup() {
  find_uv || return 1
  check_system || return 1
  local extras="dev,robot,speech,sim"
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    extras="$extras,cuda"
    say "NVIDIA GPU 발견 → GPU 음성 인식(cuda) 포함"
  else
    say "NVIDIA GPU 없음 → 음성 인식은 CPU에서 (자동 전환)"
  fi
  if [ ! -x "$PY" ]; then uv venv --python 3.12 .venv || { say "실패: .venv를 만들지 못했습니다"; return 1; }; fi
  uv pip install --python "$PY" -e ".[$extras]" \
    || { say "실패: 위 메시지를 보세요 (PyGObject·pycairo 빌드 오류면 apt 패키지가 부족한 것)"; return 1; }
  chmod +x start_linux.sh scripts/*.sh 2>/dev/null
  check_webrtc
  say "설치 끝. 다음: 2) 사전 점검. 로봇 IP가 192.168.0.15가 아니면 먼저 4) IP 설정"
}

dispatch() {
  local cmd="$1"
  shift
  case "$cmd" in
    setup) do_setup ;;
    preflight) run_py tools/preflight.py --load-models "$@" ;;
    kiosk) run_py -m reachy_cafe "$@" ;;
    ip) run_py tools/ip_setup.py "$@" ;;
    mock) run_py -m reachy_cafe --config config/dev_laptop.toml "$@" ;;
    test) run_py -m pytest -q "$@" ;;
    spike) run_py tools/spike_connection.py "$@" ;;
    calibrate) run_py tools/spike_connection.py --skip audio --skip asr --skip motion --aim --calibrate "$@" ;;
    sim) run_py tools/sim_check.py "$@" ;;
    webrtc) check_webrtc ;;
    *) say "모르는 명령: $cmd  (setup preflight kiosk ip mock, 개발용: test spike calibrate sim webrtc)"; return 2 ;;
  esac
}

menu() {
  local n
  while true; do
    echo
    echo " Reachy Café (Linux)"
    echo "   1) 설치 (처음 한 번)"
    echo "   2) 사전 점검 (로봇은 움직이지 않음)"
    echo "   3) 키오스크 실행 (실제 로봇)"
    echo "   4) IP 설정 (로봇 IP 찾기, 이 PC 주소 보기)"
    echo "   5) 로봇 없이 실행 (화면과 대화만 체험)"
    echo "   Enter) 끝"
    read -r -p "번호: " n || return 0
    case "$n" in
      "") return 0 ;;
      1) dispatch setup ;;
      2) dispatch preflight ;;
      3) dispatch kiosk ;;
      4) dispatch ip ;;
      5) dispatch mock ;;
      *) say "1-5 중에서 고르세요"; continue ;;
    esac
    echo
    read -r -p "[reachy-cafe] Enter를 누르면 메뉴로 돌아갑니다" _ || return 0
  done
}

if [ $# -eq 0 ]; then
  menu
  exit 0
fi
dispatch "$@"
