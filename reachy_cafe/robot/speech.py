"""음성 입출력 (IMPLEMENTATION_PLAN.md 5.4·5.5절): HW3 A1 파이프라인에서 LLM을 빼고 키오스크에 맞게 줄였다.

입력: 로봇 마이크(XVF3800, 16 kHz) → HW3 AudioManager → Silero VAD(VadWorker) → faster-whisper(WhisperASR)
      → 버스 이벤트 speech.start / speech.utterance (규칙 기반 NLU는 FSM이 처리)
출력: 문장 → TTS 캐시(디스크) 또는 Supertonic 합성 → AudioManager.play → 로봇 스피커

바지인: 로봇이 말하는 동안 시작된 발화는 HW3 BargeInDetector(확률 0.6 이상이 400 ms)가 확인해야 speech.start를
보낸다. XVF3800이 로봇 자신의 소리를 마이크에서 지우지만(HW3 확인) 짧은 잡음 때문에 말을 끊지 않기 위해서다.
확인되지 않은 발화는 버리되, 로봇 말이 끝나기 직전(end_overlap_s 이내)에 시작한 대답은 받아들인다 (HW3 A1과 같음).

실패: TTS나 스피커가 안 되면 말 대신 예상 시간만큼 기다린다. 화면 문구는 그대로이므로 화면만으로 주문을 이어 간다.
ASR이 안 되면 발화를 버리고 로그를 남긴다 (오퍼레이터 패널의 텍스트 입력으로 계속 진행 가능).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import queue
import re
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..behavior.mock_robot import MockRobot
from ..config import ROOT
from .hwpaths import resolve_hw3_file

log = logging.getLogger(__name__)

_SINO_DIGITS = "영일이삼사오육칠팔구"
# "주문번호는 5번" → "주문번호는 오번". HW3 숫자 읽기(ko_tts_text)는 '번'을 횟수로 보고 "다섯 번"으로 읽는다 (11/29 21:11 시연).
# 번호는 한자어로 읽는다. 화면·자막은 숫자 그대로 두고 소리로 낼 글자만 바꾼다
_ORDER_NUMBER = re.compile(r"(주문\s*번호\s*[는은이가]?\s*)(\d{1,4})(\s*번)")


def sino_ko(n: int) -> str:
    """0-9999를 한자어 수로 (12 → 십이, 105 → 백오). 1은 자리 앞에서 생략 (십, 백, 천)."""
    if n == 0:
        return "영"
    out = ""
    for value, unit in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        d, n = divmod(n, value)
        if d:
            out += ("" if d == 1 and unit else _SINO_DIGITS[d]) + unit
    return out


def spoken_ko(text: str) -> str:
    """한국어 TTS에 넘기기 전에 숫자 읽기를 바로잡는다 (지금은 주문번호만)."""
    return _ORDER_NUMBER.sub(lambda m: m.group(1) + sino_ko(int(m.group(2))) + m.group(3), text)

# Whisper가 잡음·무음에서 자주 지어내는 문장 (공백·문장부호를 지운 소문자로 비교)
HALLUCINATIONS = frozenset({
    "시청해주셔서감사합니다", "시청해주셔서고맙습니다", "구독과좋아요부탁드립니다", "구독과좋아요", "좋아요와구독부탁드립니다",
    "다음영상에서만나요", "mbc뉴스", "mbc뉴스이덕영입니다", "자막제공", "한글자막", "thankyouforwatching",
    "thanksforwatching", "pleasesubscribe", "you", "bye",
    "thankyou",  # 0.16 s 소리가 "Thank you."로 (11/30 21:49, 사이즈 질문에 되묻기). 감사 인사는 무시해도 할 일이 없다
})


# 앞부분만 같아도 지어낸 말 ("한글자막 by 한효정", 11/30 21:46: 되묻기가 나왔다)
HALLUCINATION_PREFIXES = ("한글자막", "자막제공", "시청해주셔서", "구독과좋아요", "mbc뉴스")


def _squash(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def is_hallucination(text: str) -> bool:
    s = _squash(text)
    return s in HALLUCINATIONS or s.startswith(HALLUCINATION_PREFIXES)


# 한국어·영어 손님 말에는 나오지 않는 문자 (그리스·키릴·일본 가나·한자·깨진 문자 �)
_ODD_SCRIPT = re.compile(r"[\u0370-\u03ff\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\ufffd]")


def garbled(text: str, speech_s: float | None) -> bool:
    """Whisper가 짧은 소리에 지어낸 깨진 결과. 11/30 21:57: 0.19 s 소리가 "ρεί트.떴 뎔 비트.떄ел의 … � mommy …
    떄.떄.떄…"(약 120자, 신뢰도 0.36)로 받아 적혀 장바구니 확인 중에 되묻기가 나왔다.
    다른 문자 체계가 섞였거나, 소리 길이에 비해 글자가 너무 많으면(12자 + 1초에 20자보다 많음) 버린다."""
    if _ODD_SCRIPT.search(text):
        return True
    return speech_s is not None and len(_squash(text)) > 12 + 20.0 * float(speech_s)


def repeat_loop(text: str) -> bool:
    """Whisper가 같은 낱말을 세 번 넘게 되풀이한 결과 (세 글자 이상인 낱말만: "네, 네, 네"는 해당하지 않음).

    11/30 21:46·21:49 실제 로봇: 주변 대화·인사말 위에서 "카페모카, 카페모카, 카페모카, 카페모카"(신뢰도 0.61)와
    "카페모카, 아인슈페모카, 아인슈페모카, 아인슈페모카"(0.63, 8.9 s)가 나와 아무도 주문하지 않았는데 주문이 시작됐다.
    둘 다 메뉴 이름만 나열한 낮은 신뢰도 거르기(0.6)를 비껴갔다."""
    parts = [_squash(p) for p in re.split(r"[,，.、!?\s]+", text)]
    parts = [p for p in parts if len(p) >= 3]
    if len(parts) < 3:
        return False
    return max(parts.count(p) for p in set(parts)) >= 3


# 옵션(온도·사이즈)을 물을 때의 Whisper initial_prompt. 메뉴 이름 프롬프트에는 '라떼'가 다섯 번 들어 있어서 "레귤러"·"라지"가
# "라떼."로 받아 적혔고, 그 말이 메뉴 주문으로 해석돼 음료가 카페라떼로 바뀌었다 (11/29 실제 로봇, 신뢰도 0.59·0.70)
# 취향을 물을 때의 Whisper initial_prompt. 메뉴 이름 프롬프트("카페라떼, 카페모카…")에 끌려 "카페인 없는 거"가 "카페문고."·
# "카페 입은 거."로 두 번 받아 적혔다 (11/30 22:03)
PREF_PROMPTS = {"ko": "취향: 커피 말고, 카페인 없는 거, 덜 단 거, 달달한 거, 상큼한 거, 부드러운 거, 따뜻한 거, 시원한 거.",
                "en": "Preferences: no coffee, caffeine-free, not too sweet, something sweet, refreshing, creamy, hot, iced."}
# 예/아니오를 기다릴 때(추천 뒤·장바구니 확인)의 힌트. 메뉴 이름 힌트를 쓰면 짧은 대답("네", 0.26 s)이 "바닐라 라떼."로
# 받아 적혀(신뢰도 0.43) 추천하지 않은 메뉴가 담겼다 (11/30 23:25)
YESNO_PROMPTS = {"ko": "대답: 네, 아니요, 좋아요, 그걸로 할게요, 다른 거요.",
                 "en": "Answer: yes, no, sure, okay, something else."}
OPTION_PROMPTS = {"ko": "사이즈: 레귤러, 라지. 작은 거, 큰 거. 온도: 따뜻하게, 아이스.",
                  "en": "Size: regular or large. Hot or iced."}


def menu_names_only(text: str, prompt: str) -> int:
    """결과가 메뉴 이름만으로 이루어져 있으면 그 개수 (순서 무관), 다른 말이 섞였으면 0."""
    names = {_squash(n) for n in prompt.split(":", 1)[-1].split(",")} - {""}
    s = _squash(text)
    count: list[int | None] = [None] * (len(s) + 1)
    count[0] = 0
    for i in range(len(s)):
        if count[i] is None:
            continue
        for name in names:
            if s.startswith(name, i):
                j = i + len(name)
                count[j] = max(count[j] or 0, count[i] + 1)  # type: ignore[operator]
    return count[len(s)] or 0


def option_echo(text: str, prompt: str) -> bool:
    """옵션 힌트의 한 문장("Hot or iced.", "Size: regular or large.", "따뜻하게, 아이스.")을 그대로 베꼈는가.

    11/30 실제 로봇: 손님이 사이즈를 대답하기 전 0.2~0.6 s짜리 소리가 두 번 "Hot or iced."로 받아 적혀 아이스로 잡혔다.
    두 가지 이상을 나열한 문장만 비교하므로 "Iced."·"라지." 같은 한 단어 대답은 해당하지 않는다.
    """
    s = _squash(text)
    if not s:
        return False
    for sentence in prompt.split("."):
        for part in (sentence, sentence.split(":", 1)[-1]):
            if len(re.split(r",|\bor\b", part)) >= 2 and _squash(part) == s:
                return True
    return False


def prompt_echo(text: str, prompt: str) -> bool:
    """Whisper가 잘 안 들리는 말을 initial_prompt의 메뉴 나열로 채워 넣었는가.

    11/29 실제 로봇: 옆 사람과의 대화·"다른 메뉴 주문하고 싶어" 같은 말이 두 번이나 정확히 "카페모카, 아인슈페너"
    (프롬프트에서 나란히 붙은 두 이름, 신뢰도 0.47)로 받아 적혀 두 잔 주문이 됐다. 결과가 프롬프트 메뉴 목록에서
    이어진 이름 두 개 이상만으로 이루어져 있으면(주문 말·조사 없이) 프롬프트를 베낀 것으로 본다.
    "카페모카 주세요", "카페모카랑 아인슈페너요"처럼 다른 말이 붙으면 해당하지 않는다.
    """
    body = prompt.split(":", 1)[-1]
    names = [_squash(n) for n in body.split(",")]
    names = [n for n in names if n]
    s = _squash(text)
    if len(names) < 2 or not s:
        return False
    for i in range(len(names)):
        run = names[i]
        for j in range(i + 1, len(names)):
            run += names[j]
            if run == s:
                return True
            if len(run) > len(s):
                break
    return False


def load_hw3_config(cfg: dict[str, Any]) -> Any:
    """HW3에서 검증한 설정(config/default.toml + [speech] hw3_configs)에 키오스크 값만 덮어쓴다."""
    from reachy_s2s.config import load_config

    speech = cfg["speech"]
    paths = [resolve_hw3_file(cfg, p) for p in speech.get("hw3_configs", [])]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        log.warning("HW3 config files not found (using HW3 defaults instead): %s", missing)
    overrides = {
        "robot": {"host": cfg["robot"]["host"]},
        "asr": {"model": speech.get("asr_model") or None, "device": speech.get("asr_device") or None,
                "compute_type": speech.get("asr_compute_type") or None},
        # 짧은 대답("네"·"응"·"그래"·"좋아")을 살린다: HW3 기본 250 ms면 11/29 시연에서 알아들은 짧은 말이 0.26–0.35 s로
        # 겨우 넘었고, "그래·좋아" 같은 대답은 그 밑이라 로그도 없이 버려졌다 (21:49 시연: 18–53 s 동안 대답이 하나도 안 잡힘)
        "vad": {"silence_timeout_ms": float(speech.get("silence_timeout_ms", 800)),
                "min_speech_ms": float(speech.get("vad_min_speech_ms", 150))},
    }
    hw3 = load_config([p for p in paths if p.is_file()], overrides)
    if hw3.tts.provider != "supertonic":  # 설정 파일이 없으면 HW3 기본값(Gemini)이 들어오므로 로컬 Supertonic으로 고정
        hw3 = replace(hw3, tts=replace(hw3.tts, provider="supertonic", model="supertonic-3", voice="M1",
                                       gain_db=6.0, threads=2))
    if hw3.asr.device == "cuda" and not speech.get("asr_device") and cuda_device_count() == 0:
        # GPU가 없는 PC(맥, NVIDIA 없는 리눅스·윈도우): CPU int8로. 설정에서 asr_device를 직접 정했으면 그대로 둔다
        log.warning("no CUDA GPU: Whisper %s runs on the CPU (int8)", hw3.asr.model)
        hw3 = replace(hw3, asr=cpu_asr(hw3.asr))
    return hw3


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - ctranslate2가 없거나 CUDA 드라이버 문제
        return 0


def cpu_asr(asr_cfg: Any) -> Any:
    return replace(asr_cfg, device="cpu", compute_type="int8")


def prepare_cuda_libraries() -> list[str]:
    """pip로 설치한 CUDA 라이브러리(nvidia-cublas-cu12, nvidia-cudnn-cu12)를 CTranslate2가 찾게 한다.

    Windows는 HW3 WhisperASR.load가 DLL 경로를 넣는다 (ensure_cuda_dlls). Linux는 실행 중에 LD_LIBRARY_PATH를 바꿔도
    동적 로더가 다시 읽지 않으므로, 같은 이름(SONAME)의 라이브러리를 미리 메모리에 올려 둔다 (나중의 dlopen이 그것을 씀).
    시작 스크립트(start_linux.sh)는 LD_LIBRARY_PATH도 설정한다. macOS에는 CUDA가 없다.
    """
    import sys

    if not sys.platform.startswith("linux"):
        return []
    import ctypes
    import importlib.util

    loaded: list[str] = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        lib_dir = Path(list(spec.submodule_search_locations)[0]) / "lib"
        # 의존 순서: cublasLt → cublas, cudnn 본체 → 나머지 (이미 올라간 SONAME으로 서로 찾는다)
        names = sorted(lib_dir.glob("lib*.so*"), key=lambda p: (0 if "Lt" in p.name else 1,
                                                                0 if p.name.startswith("libcudnn.so") else 1, p.name))
        for lib in names:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                loaded.append(lib.name)
            except OSError as exc:
                log.debug("preload %s failed: %s", lib.name, exc)
    return loaded


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0, rate


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm.tobytes())
    tmp.replace(path)


def menu_prompt(menu: Any, lang: str) -> str:
    """Whisper initial_prompt: 메뉴 이름을 미리 알려 주면 '아인슈페너', '히비스커스' 같은 단어를 더 잘 받아 적는다."""
    names = [item.name.get(lang) or item.name.get("ko", "") for item in getattr(menu, "items", [])]
    names = [n for n in names if n]
    if not names:
        return ""
    head = "카페 주문: " if lang == "ko" else "Cafe order: "
    return head + ", ".join(names) + "."


class KioskSpeech:
    def __init__(self, cfg: dict[str, Any], bus: Any, backend: Any, *, hw3: Any = None, asr: Any = None,
                 tts: dict[str, Any] | None = None, vad_model: Any = None, prompts: dict[str, str] | None = None,
                 cache_dir: str | Path | None = None, events_path: str | Path | None = None):
        from reachy_s2s.engines.vad import BargeInDetector, VadWorker
        from reachy_s2s.evaluation.event_logger import EventLogger
        from reachy_s2s.robot.audio_manager import AudioManager

        sp = cfg["speech"]
        self.cfg = cfg
        self.bus = bus
        self.hw3 = hw3 if hw3 is not None else load_hw3_config(cfg)
        self.events = EventLogger(events_path)  # HW3 형식의 상세 오디오 로그 (재생·VAD 타이밍)
        self.audio = AudioManager(backend, self.hw3.audio, self.events)
        self.vad = VadWorker(self.audio, self.hw3.vad, self.events, self._on_utterance, model=vad_model,
                             on_frame=self._on_frame, on_speech_start=self._on_speech_start)
        cc = self.hw3.cascaded
        self.detector = BargeInDetector(cc.bargein_threshold, self.hw3.vad.neg_threshold, cc.bargein_min_speech_ms,
                                        cc.bargein_reset_silence_ms)
        self.asr = asr
        self._tts: dict[str, Any] = dict(tts or {})
        self.prompts = dict(prompts or {})
        self.lang = cfg["session"]["default_lang"]
        self.silence_ms = {"open": float(sp.get("silence_timeout_ms", 800)),
                           "options": float(sp.get("silence_timeout_ms", 800)),
                           "prefs": float(sp.get("silence_timeout_ms", 800)),
                           "yesno": float(sp.get("yesno_silence_timeout_ms", 500))}
        self.context = "open"
        self.prompt_mode = "menu"  # menu: 메뉴 이름 | options: 온도·사이즈 (OPTION_PROMPTS) | prefs: 취향 (PREF_PROMPTS)
        # 손님 말소리를 WAV로 남긴다 ([speech] save_audio, 참가자 동의가 있을 때만): 같은 소리로 채널·모델·프롬프트를 비교하려고
        self.save_dir = (Path(events_path).parent / "audio") if sp.get("save_audio") and events_path else None
        self._saved = 0
        self.menu_low_conf = float(sp.get("menu_list_min_conf", 0.6))
        self.min_utt_s = float(sp.get("min_utterance_s", 0.25))
        self.max_no_speech = float(sp.get("max_no_speech_prob", 0.7))
        # 말이 끝나고 이보다 오래 지나 나온 인식 결과는 버린다: 시작할 때 음성 인식 모델을 읽는 동안 쌓인 말(옆 사람과의
        # 대화)이 8 s 늦게 한꺼번에 처리돼, 막 시작한 메뉴 안내를 끊고 "다시 말씀해 주시겠어요?"라고 했다 (11/30 02:31)
        self.max_latency = float(sp.get("max_latency_s", 4.0))
        self.overlap_s = float(sp.get("end_overlap_s", 1.0))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else ROOT / sp.get("tts_cache_dir", "assets/tts_cache")
        self.ready = {"audio": False, "asr": False, "tts": False}
        self._cache: dict[str, tuple[np.ndarray, int]] = {}
        self._cache_lock = threading.Lock()
        self._tts_lock = threading.Lock()  # Supertonic 엔진 하나로 한 번에 한 문장만 합성
        self._speaking = False
        self._speak_id = 0
        self._speech_end_t = -math.inf
        self._reset_detector = False
        self._run: dict[str, Any] | None = None  # VAD 스레드 전용: 지금 진행 중인 발화 구간
        self._last_bargein: int | None = None
        self._asr_queue: queue.Queue[Any] = queue.Queue()
        self._pending_synth: list[tuple[str, str]] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---- 시작·종료 -------------------------------------------------------------
    def start(self, listen: bool = True) -> dict[str, Any]:
        """마이크가 들어올 때까지 막힌다 (HW3 first_input_timeout_s). 모델 로딩은 백그라운드 스레드에서.

        listen=False: 말하기만 한다 ([speech] asr = "text", 발화는 오퍼레이터 패널에서 텍스트로 넣는다).
        """
        self._stop.clear()
        self.audio.start()
        self.ready["audio"] = True
        workers: list[tuple[str, Any]] = [("speech-tts", self._tts_loader)]
        if listen:
            self.vad.start()
            self.listen_context(self.context)
            workers.append(("speech-asr", self._asr_loop))
        for name, target in workers:
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        return {"audio": self.audio.backend.describe(), "listen": listen}

    def close(self) -> None:
        self._stop.set()
        try:
            self.vad.stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("VAD stop failed: %s", exc)
        try:
            self.audio.stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("audio stop failed: %s", exc)
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        close = getattr(self.events, "close", None)
        if callable(close):
            close()

    # ---- 설정 ----------------------------------------------------------------
    def set_lang(self, lang: str) -> None:
        self.lang = lang

    def listen_context(self, context: str) -> None:
        """예/아니요를 기다릴 때는 끝점을 짧게 (500 ms), 그 밖에는 800 ms (HW3 T3 실험 값)."""
        from reachy_s2s.engines.vad import SAMPLE_RATE

        self.context = context if context in self.silence_ms else "open"
        self.prompt_mode = self.context if self.context in ("options", "prefs", "yesno") else "menu"
        # VadSegmenter는 끝점 시간을 샘플 수로 들고 있다 (engines/vad.py VadSegmenter.__init__)
        self.vad.segmenter._silence_timeout = self.silence_ms[self.context] * SAMPLE_RATE / 1000.0

    # ---- 말하기 ---------------------------------------------------------------
    def is_speaking(self) -> bool:
        return self._speaking

    async def speak(self, text: str, lang: str) -> None:
        self._speak_id += 1
        my_id = self._speak_id
        self._speaking = True
        self._reset_detector = True  # 이번 문장부터 바지인 시간을 센다 (HW3: 새 대답이 시작될 때 reset)
        t0 = time.perf_counter()
        try:
            audio, rate, cached = await asyncio.to_thread(self._audio_for, text, lang)
            synth_ms = (time.perf_counter() - t0) * 1000.0
            if not self.ready["audio"]:
                raise RuntimeError("robot audio is not running")
            handle = self.audio.play(audio, rate, label="tts", meta={"text": text, "lang": lang})
            duration = audio.shape[0] / float(rate)
            self.bus.log_threadsafe("speech.tts", cached=cached, synth_ms=round(synth_ms), duration_s=round(duration, 2),
                                    lang=lang, playback_id=handle.id)
            await asyncio.to_thread(handle.wait, duration + 5.0, True)
        except asyncio.CancelledError:
            self._stop_playback("cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - 음성 채널이 죽어도 화면으로 계속
            self.bus.log_threadsafe("error", where="tts", error=f"{type(exc).__name__}: {exc}", text=text)
            await asyncio.sleep(MockRobot.estimate_duration(text, lang))
        finally:
            if my_id == self._speak_id:  # 그사이 새 문장이 시작됐으면 그 문장의 상태를 건드리지 않는다
                self._speaking = False
                self._speech_end_t = time.monotonic()
                run = self._run
                if (run is not None and run["during"] and not run["announced"]
                        and self._speech_end_t - run["t"] <= self.overlap_s):
                    # 로봇 말 끝 무렵 시작한 대답이 아직 이어지는 중 (_on_utterance가 받아들일 발화와 같은 조건)
                    run["announced"] = True
                    self.bus.publish_threadsafe("speech.start", source="vad", overlap=True)

    def stop_speech(self) -> None:
        self._stop_playback("bargein")

    def _stop_playback(self, reason: str) -> None:
        try:
            self.audio.stop_playback(reason)
        except Exception as exc:  # noqa: BLE001
            log.warning("stop_playback failed: %s", exc)

    def presynthesize(self, items: list[tuple[str, str]]) -> None:
        """고정 문장을 미리 합성해 디스크 캐시에 둔다 (TTS가 준비되면 백그라운드에서)."""
        self._pending_synth.extend(items)

    def prepare(self, items: list[tuple[str, str]]) -> None:
        """곧 할 말을 지금 백그라운드에서 합성한다 (주문번호처럼 매번 바뀌어 시작할 때 만들어 둘 수 없는 문장).
        TTS가 아직 준비 중이면 시작 때의 미리 합성 목록에 더한다. 합성은 _tts_lock으로 말하기와 겹치지 않는다."""
        if not self.ready.get("tts"):
            self._pending_synth.extend(items)
            return

        def run() -> None:
            for text, lang in items:
                try:
                    self._audio_for(text, lang)
                except Exception as exc:  # noqa: BLE001
                    log.warning("prepare failed for %r: %s", text, exc)

        threading.Thread(target=run, name="tts-prepare", daemon=True).start()

    # ---- TTS -----------------------------------------------------------------
    def _tts_for(self, lang: str) -> Any:
        tts = self._tts.get(lang)
        if tts is not None:
            return tts
        from reachy_s2s.engines.tts_supertonic import SupertonicTTS

        base = self._tts.get("ko") if lang != "ko" else None
        # 숫자 읽기 변환(16명 → 열여섯 명)은 한국어 전용이라 영어에서는 끈다
        tcfg = replace(self.hw3.tts, lang=lang, normalize_numbers=bool(self.hw3.tts.normalize_numbers and lang == "ko"))
        tts = SupertonicTTS(tcfg, engine=None if base is None else base.engine)  # ONNX 엔진은 언어끼리 공유
        self._tts[lang] = tts
        return tts

    def _cache_key(self, text: str, lang: str) -> str:
        t = self.hw3.tts
        raw = f"{t.model}|{t.voice}|{lang}|{t.speed}|{t.total_steps}|{t.gain_db}|{text}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]

    def _audio_for(self, text: str, lang: str) -> tuple[np.ndarray, int, bool]:
        if lang == "ko":
            text = spoken_ko(text)
        key = self._cache_key(text, lang)
        with self._cache_lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit[0], hit[1], True
        path = self.cache_dir / f"{key}.wav"
        if path.is_file():
            try:
                audio, rate = read_wav(path)
                with self._cache_lock:
                    self._cache[key] = (audio, rate)
                return audio, rate, True
            except Exception as exc:  # noqa: BLE001 - 깨진 캐시 파일은 다시 합성
                log.warning("bad TTS cache file %s: %s", path, exc)
        with self._tts_lock:
            result = self._tts_for(lang).synthesize(text)
        audio, rate = np.asarray(result.audio, dtype=np.float32).reshape(-1), int(result.sample_rate)
        with self._cache_lock:
            self._cache[key] = (audio, rate)
        try:
            write_wav(path, audio, rate)
        except Exception as exc:  # noqa: BLE001
            log.warning("cannot write TTS cache %s: %s", path, exc)
        return audio, rate, False

    def _tts_loader(self) -> None:
        t0 = time.perf_counter()
        try:
            tts = self._tts_for("ko")
            info = tts.load() if hasattr(tts, "load") else {}
            self.ready["tts"] = True
            self.bus.log_threadsafe("speech.tts_ready", load_s=round(time.perf_counter() - t0, 1),
                                    **{k: v for k, v in (info or {}).items() if k in ("model", "sample_rate")})
        except Exception as exc:  # noqa: BLE001
            self.bus.log_threadsafe("error", where="tts_load", error=f"{type(exc).__name__}: {exc}")
            return
        done = 0
        t1 = time.perf_counter()
        while self._pending_synth and not self._stop.is_set():
            text, lang = self._pending_synth.pop(0)
            try:
                _audio, _rate, cached = self._audio_for(text, lang)
                done += 0 if cached else 1
            except Exception as exc:  # noqa: BLE001
                log.warning("presynthesis failed for %r: %s", text, exc)
        self.bus.log_threadsafe("speech.presynthesized", new=done, seconds=round(time.perf_counter() - t1, 1))

    # ---- 듣기 (VAD 스레드) -------------------------------------------------------
    def _on_speech_start(self, index: int, _t_ns: int) -> None:
        during = self._speaking
        self._run = {"index": index, "t": time.monotonic(), "during": during, "bargein": False,
                     "announced": not during}
        if not during:
            self.bus.publish_threadsafe("speech.start", source="vad")

    def _on_frame(self, prob: float, index: int, _t_ns: int) -> None:
        if not self._speaking:
            return
        if self._reset_detector:
            self._reset_detector = False
            self.detector.reset()
        if self.detector.push(prob, index):
            self._last_bargein = self.detector.start_index if self.detector.start_index is not None else index
            run = self._run
            if run is not None:
                run["bargein"] = True
                run["announced"] = True
            self.bus.publish_threadsafe("speech.start", source="vad", bargein=True,
                                        active_ms=round(self.detector.active_ms))

    def _on_utterance(self, utt: Any) -> None:
        run, self._run = self._run, None
        if utt.speech_duration_s < self.min_utt_s:
            self.bus.log_threadsafe("speech.ignored", reason="too_short", speech_s=round(utt.speech_duration_s, 2))
            return
        why = "listening"
        if run is not None and run["during"]:
            barge = run["bargein"] or (self._last_bargein is not None
                                       and utt.speech_start_index <= self._last_bargein <= utt.speech_end_index)
            if barge:
                why = "bargein"
            elif self._speech_end_t >= run["t"] and self._speech_end_t - run["t"] <= self.overlap_s:
                why = "end_overlap"
            else:
                self.bus.log_threadsafe("speech.ignored", reason="robot_speaking",
                                        speech_s=round(utt.speech_duration_s, 2))
                return
        # 손님 말이 끝남(끝점): 인식·해석하는 동안 로봇이 '생각 중' 자세를 보인다 (계획 4.x: 침묵을 덜 어색하게)
        self.bus.publish_threadsafe("speech.end", why=why, speech_s=round(utt.speech_duration_s, 2))
        self._asr_queue.put((utt, self.lang, why))

    # ---- ASR (전용 스레드) -------------------------------------------------------
    def _make_asr(self) -> Any:
        from reachy_s2s.engines.asr import WhisperASR

        sp = self.cfg["speech"]
        if sp.get("asr") == "remote":
            # 현장 PC에 GPU가 없을 때: 인식은 데스크톱 GPU(reachy_cafe.asr_server)에, 안 되면 이 PC CPU의 작은 모델로
            from .remote_asr import RemoteASR

            fallback_model = sp.get("asr_fallback", "small")
            fallback = WhisperASR(replace(cpu_asr(self.hw3.asr), model=fallback_model)) if fallback_model else None
            return RemoteASR(replace(self.hw3.asr, device="remote"), str(sp.get("asr_url", "")),
                             timeout_s=float(sp.get("asr_timeout_s", 3.0)), retry_s=float(sp.get("asr_retry_s", 20.0)),
                             fallback=fallback)
        return WhisperASR(self.hw3.asr)

    def _load_asr(self) -> dict[str, Any]:
        """ASR 로딩. GPU(CUDA)에서 실패하면(드라이버·cuDNN 문제) CPU int8로 한 번 더 시도한다 — 음성 인식이
        통째로 죽는 대신 느려지는 쪽으로 (데모 중 실패 처리)."""
        if not hasattr(self.asr, "load"):
            return {}
        acfg = getattr(self.asr, "cfg", None)
        if acfg is not None and acfg.device == "cuda":
            prepare_cuda_libraries()
        try:
            return self.asr.load() or {}
        except Exception as exc:  # noqa: BLE001
            if acfg is None or acfg.device != "cuda":
                raise
            self.bus.log_threadsafe("error", where="asr_load_cuda", error=f"{type(exc).__name__}: {exc}",
                                    fallback="cpu int8")
            self.asr.cfg = cpu_asr(acfg)
            self.asr.model = None
            return self.asr.load() or {}

    def _asr_loop(self) -> None:
        t0 = time.perf_counter()
        try:
            if self.asr is None:
                self.asr = self._make_asr()
            info = self._load_asr()
            self.ready["asr"] = True
            self.bus.log_threadsafe("speech.asr_ready", load_s=round(time.perf_counter() - t0, 1),
                                    **{k: v for k, v in (info or {}).items()
                                       if k in ("model", "device", "compute_type", "fallback")})
        except Exception as exc:  # noqa: BLE001
            self.bus.log_threadsafe("error", where="asr_load", error=f"{type(exc).__name__}: {exc}")
        while not self._stop.is_set():
            try:
                utt, lang, why = self._asr_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self.ready["asr"]:
                self.bus.publish_threadsafe("speech.ignored", reason="asr_unavailable")
                continue
            self._transcribe(utt, lang, why)

    def _configure_asr(self, lang: str) -> None:
        acfg = getattr(self.asr, "cfg", None)
        if acfg is None:
            return
        if self.prompt_mode == "options":
            prompt = OPTION_PROMPTS.get(lang, OPTION_PROMPTS["ko"])
        elif self.prompt_mode == "prefs":
            prompt = PREF_PROMPTS.get(lang, PREF_PROMPTS["ko"])
        elif self.prompt_mode == "yesno":
            prompt = YESNO_PROMPTS.get(lang, YESNO_PROMPTS["ko"])
        else:
            prompt = self.prompts.get(lang, acfg.initial_prompt)
        if acfg.language != lang or acfg.initial_prompt != prompt:
            self.asr.cfg = replace(acfg, language=lang, initial_prompt=prompt)

    def audio_health(self) -> dict[str, Any]:
        """마이크 소리가 (Wi-Fi로) 얼마나 빠졌나: 켠 뒤 지난 시간과 실제로 받은 소리 길이의 차이, 끊김(80 ms 넘게 빔) 수.
        11/30 저녁 21:46에는 155 s 중 9 s가 빠졌다 (03:16은 0)."""
        a = self.audio
        t0 = getattr(a, "t_first_input_ns", None)
        rate = float(getattr(a, "input_rate", 0) or 0)
        if not t0 or not rate:
            return {}
        wall = (time.perf_counter_ns() - int(t0)) / 1e9
        got = float(getattr(a, "_next_index", 0)) / rate
        return {"mic_gaps": int(getattr(a, "gaps", 0)), "mic_wall_s": round(wall, 1), "mic_audio_s": round(got, 1),
                "mic_lost_s": round(max(0.0, wall - got - 0.1), 2)}

    def _save_audio(self, utt: Any, text: str, reason: str | None, result: Any, detail: dict[str, Any]) -> None:
        """인식에 넣은 소리(모노 16 kHz, 앞뒤 여유 포함)와 결과를 logs/<실행>/audio/에 남긴다."""
        try:
            assert self.save_dir is not None
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self._saved += 1
            name = f"{self._saved:04d}.wav"
            audio = np.asarray(utt.audio)
            if audio.dtype != np.int16:
                audio = (np.clip(audio.astype(np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(str(self.save_dir / name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(int(utt.sample_rate))
                w.writeframes(audio.tobytes())
            conf = None if result.avg_logprob is None else round(float(math.exp(min(0.0, result.avg_logprob))), 3)
            row = {"file": name, "text": text, "reason": reason, "conf": conf, "context": self.context,
                   "prompt": getattr(getattr(self.asr, "cfg", None), "initial_prompt", ""), **detail}
            import json
            with (self.save_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 녹음 실패가 인식을 막지 않게
            log.exception("utterance audio save failed")

    def _transcribe(self, utt: Any, lang: str, why: str) -> None:
        self._configure_asr(lang)
        t0 = time.perf_counter()
        try:
            result = self.asr.transcribe(utt.audio, utt.sample_rate)
        except Exception as exc:  # noqa: BLE001
            self.bus.log_threadsafe("error", where="asr", error=f"{type(exc).__name__}: {exc}")
            return
        asr_ms = (time.perf_counter() - t0) * 1000.0
        text = (result.text or "").strip()
        nsp = result.no_speech_prob
        detail = {"speech_s": round(utt.speech_duration_s, 2), "asr_ms": round(asr_ms),
                  "no_speech_prob": None if nsp is None else round(float(nsp), 3), "lang": lang}
        source = getattr(self.asr, "last_source", None)  # 원격 인식: "remote" | "fallback"(데스크톱이 안 돼 이 PC CPU로)
        if source:
            detail["asr"] = source
        remote_error = getattr(self.asr, "last_error", None)
        if remote_error:
            self.bus.log_threadsafe("error", where="asr_remote", error=remote_error, fallback=source)
        reason = None
        if not text:
            reason = "empty"
        elif is_hallucination(text):
            reason = "hallucination"
        elif repeat_loop(text):
            reason = "repeat_loop"
        elif garbled(text, utt.speech_duration_s):
            reason = "garbled"
        elif nsp is not None and nsp > self.max_no_speech:
            reason = "no_speech"
        elif (prompt_echo(text, prompt := getattr(getattr(self.asr, "cfg", None), "initial_prompt", "") or "")
              or option_echo(text, prompt)):
            reason = "prompt_echo"  # 메뉴·옵션 힌트를 그대로 베낀 결과: 손님이 실제로 한 말이 아니다
        elif (result.avg_logprob is not None and math.exp(min(0.0, result.avg_logprob)) < self.menu_low_conf
              and menu_names_only(text, self.prompts.get(lang, "")) >= 2):
            # 순서가 바뀐 메뉴 나열도 신뢰도가 낮으면 힌트를 채워 넣은 것 ("카페모카, 아메리카노" 0.43, 11/29)
            reason = "menu_list_low_conf"
        if getattr(self, "save_dir", None) is not None:
            self._save_audio(utt, text, reason, result, detail)
        if reason:
            # 이벤트로 낸다 (로그에도 남음): 끝점에서 시작한 '생각' 자세를 바로 거두게 (behavior.on_speech_ignored)
            self.bus.publish_threadsafe("speech.ignored", reason=reason, text=text, **detail)
            return
        conf = None if result.avg_logprob is None else round(float(math.exp(min(0.0, result.avg_logprob))), 3)
        latency = (time.perf_counter_ns() - int(utt.t_endpoint_ns)) / 1e9 if getattr(utt, "t_endpoint_ns", None) else None
        if latency is not None and latency > self.max_latency:
            self.bus.publish_threadsafe("speech.ignored", reason="stale", text=text, latency_s=round(latency, 2), **detail)
            return
        self.bus.publish_threadsafe("speech.utterance", text=text, conf=conf, source="asr", why=why,
                                    latency_s=None if latency is None else round(latency, 3), **detail)
