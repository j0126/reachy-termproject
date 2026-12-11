#!/usr/bin/env bash
# 두뇌 PC 서버가 뜰 때까지 기다렸다가 Chromium을 키오스크 모드로 띄운다 (labwc autostart에서 호출).
#
# 키오스크 페이지가 두뇌 PC에 실제로 붙었는지 /healthz의 pi_kiosk로 확인하고, 제한 시간 안에 안 붙으면
# Chromium을 다시 띄운다. 11/27 첫 부팅 때 Chromium 내부 네트워크 프로세스가 시작 직후 죽으면서
# 첫 페이지를 못 열고 흰 화면으로 멈췄다(부팅 직후 업데이트 확인으로 SD 카드가 바쁠 때).
# 페이지가 한 번 붙으면 이후 연결은 app.js가 스스로 다시 붙이고, Chromium이 꺼지면 다시 띄운다.
#
# 두뇌 PC(노트북)는 유선·무선 IP가 다르고, 공유기가 IP를 바꿔 줄 때도 있다 (12/1: 무선 .17, 유선 .16·.8).
# - BRAIN_HOST에 쉼표로 여러 IP를 적으면 응답하는 쪽을 쓴다.
# - 마지막으로 붙은 IP를 brain_host.last에 기억해 먼저 시도한다 (card_agent.py도 이 파일을 읽는다).
# - 모두 응답이 없으면 Pi와 같은 /24 대역을 훑어 Reachy Café 서버(/healthz에 pi_kiosk)를 찾는다 (30초에 한 번, 10초 안팎).
#   끄려면 kiosk.env에 BRAIN_SCAN=0
# - 붙어 있던 IP가 10초 넘게 응답이 없고 다른 IP가 응답하면 그쪽으로 Chromium을 다시 띄운다.
# 기록: $XDG_RUNTIME_DIR/reachy-kiosk.log (재부팅하면 지워짐)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
set -a
# shellcheck disable=SC1091
source "$DIR/kiosk.env"
set +a
PORT="${BRAIN_PORT:-8000}"
LAST="$DIR/brain_host.last"
IFS=', ' read -r -a HOSTS <<<"${BRAIN_HOST:-}"
BROWSER="$(command -v chromium || command -v chromium-browser)"
LOG="${XDG_RUNTIME_DIR:-/tmp}/reachy-kiosk.log"
SCAN_EVERY=30
last_scan=-$SCAN_EVERY
BASE=""

log() { echo "$(date '+%F %T') $*" >>"$LOG"; }
is_brain() { curl -fsS --connect-timeout 1 --max-time 2 "http://$1:$PORT/healthz" 2>/dev/null | grep -q '"pi_kiosk"'; }
use_brain() {
  BASE="http://$1:$PORT"
  [ "$(head -n1 "$LAST" 2>/dev/null)" = "$1" ] || { echo "$1" >"$LAST.tmp" && mv -f "$LAST.tmp" "$LAST"; }
}
scan_brain() {  # Pi와 같은 /24 대역에서 두뇌 PC를 찾아 IP를 출력한다
  local me net
  me="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -m1 -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$')"
  [ -n "$me" ] || return 1
  net="${me%.*}"
  log "두뇌 IP 목록이 응답하지 않음 → $net.1–254 훑기"
  seq 1 254 | xargs -P 48 -I{} sh -c \
    'curl -fsS --connect-timeout 1 --max-time 2 "http://$0.$2:$1/healthz" 2>/dev/null | grep -q "\"pi_kiosk\"" && echo "$0.$2"' \
    "$net" "$PORT" {} | head -n1 | grep .
}
pick_brain() {  # 마지막으로 붙은 IP → BRAIN_HOST 목록 → (모두 없으면) 대역 훑기. 찾으면 BASE를 정한다
  local h last
  last="$(head -n1 "$LAST" 2>/dev/null | tr -d '[:space:]')"
  for h in $last "${HOSTS[@]}"; do
    [ -n "$h" ] || continue
    if is_brain "$h"; then use_brain "$h"; return 0; fi
  done
  [ "${BRAIN_SCAN:-1}" = 0 ] && return 1
  [ $((SECONDS - last_scan)) -ge "$SCAN_EVERY" ] || return 1
  last_scan=$SECONDS
  h="$(scan_brain)" || return 1
  log "두뇌 PC 찾음: $h (kiosk.env의 BRAIN_HOST에 넣어 두면 다음부터 바로 붙음)"
  use_brain "$h"
}
page_up() {
  local health
  health="$(curl -fsS --max-time 2 "$BASE/healthz" 2>/dev/null)" || return 1
  case "$health" in
    *'"pi_kiosk"'*) echo "$health" | grep -q '"pi_kiosk": *[1-9]' ;;
    *) return 0 ;;  # pi_kiosk를 모르는 옛 서버: 확인할 수 없으니 다시 띄우지 않는다
  esac
}

first="${KIOSK_PAGE_TIMEOUT:-60}"  # 첫 실행은 프로필을 만드느라 느리니 넉넉히. 안 붙을 때마다 두 배로, 최대 두 배까지
limit="$first"
while true; do
  until pick_brain; do sleep 2; done
  # ?device=pi: 커서를 숨기고(Pi는 터치를 마우스로 보내서 누른 자리에 커서가 남음), 서버가 이 페이지를 pi_kiosk로 센다
  URL="$BASE/kiosk?device=pi"
  pkill -x chromium 2>/dev/null && sleep 1
  log "Chromium 실행: $URL (${limit}초 안에 페이지 연결 확인)"
  "$BROWSER" --kiosk --noerrdialogs --disable-infobars --no-first-run \
    --disable-session-crashed-bubble --disable-translate --overscroll-history-navigation=0 \
    --password-store=basic --check-for-update-interval=31536000 "$URL" &
  pid=$!
  ok=0
  for _ in $(seq "$limit"); do
    sleep 1
    if page_up; then ok=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
  done
  if [ "$ok" = 1 ]; then
    log "키오스크 페이지 연결됨"
    limit="$first"
    # 페이지는 처음 연 IP로만 다시 붙는다. 그 IP가 10초 넘게 응답이 없고 다른 IP가 응답하면 그쪽으로 다시 띄운다
    fails=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep 3
      if curl -fsS -o /dev/null --connect-timeout 1 --max-time 2 "$BASE/healthz"; then fails=0; continue; fi
      fails=$((fails + 1))
      [ "$fails" -ge 3 ] || continue
      old="$BASE"
      if pick_brain && [ "$BASE" != "$old" ]; then
        log "두뇌 IP가 바뀜: $old → $BASE → 다시 띄움"
        kill "$pid" 2>/dev/null
        break
      fi
      BASE="$old"
    done
    wait "$pid" 2>/dev/null
    log "Chromium이 꺼짐 → 다시 띄움"
  else
    log "페이지가 연결되지 않음 (흰 화면이거나 Chromium이 꺼짐) → 다시 띄움"
    kill "$pid" 2>/dev/null
    limit=$(( limit * 2 > first * 2 ? first * 2 : limit * 2 ))
  fi
  sleep 3
done
