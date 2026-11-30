"""BehaviorManager: Act를 채널별 출력으로 바꾸고 타이밍을 맞춘다.

타이밍 규칙 (IMPLEMENTATION_PLAN.md 5.7):
- 감정 모션이 있으면 YAML 키프레임 라벨(예: Aha!의 present)이 시작될 때 화면과 음성을 띄운다 (Paper 1의 forethought).
  인사(greeting)는 고개를 숙이기 시작하는 bow 라벨에서 인사말을 시작한다. screen_first인 액트(터치 직후 인사)는
  화면을 바로 바꾸고 음성만 라벨을 기다린다.
- 글랜스가 있으면 시선이 0.3초 먼저 화면·슬롯으로 가고 그다음 말한다 ("저기 보세요"로 읽히게).
- 새 음성·모션 액트는 이전 액트를 끊는다. 음성이 있는 비선점 액트는 현재 액트가 끝난 뒤 말한다.
- 기능 플래그(motion·gaze·slot_led·status_strip)를 끄면 해당 채널만 빠진다 → with/without 비교.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..bus import EventLog
from ..dialogue.nlg import NLG
from ..kiosk_server.hub import Hub
from .acts import Act
from .motion_catalog import GESTURE_S, timeline
from .robot_api import RobotOutputs

# 화면 쪽 힐끗보기는 화면을 가리키는 말에만 한다 (가리킴 = 의미가 있을 때만). 예전에는 단계마다 말을 시작하기 직전에
# 화면을 봐서(9분에 59번) 질문하는 순간 손님에게서 눈을 돌렸고, 너무 잦아 아무 뜻도 전하지 못했다 (11/29 분석).
# 옵션 질문("따뜻하게 드릴까요?")은 손님을 보고 묻는다. 터치·손님 따라보기 힐끗은 그대로 (손님 행동에 대한 반응)
SCREEN_LINES = frozenset({
    "greet_menu", "menu_prompt", "menu_again", "menu_lead", "greet_again", "explain_item", "recommend",
    "recommend_again", "sold_out", "sold_out_resume", "sold_out_reprompt", "no_recommendation", "rec_giveup",
    "confirm_cart", "confirm_again", "ask_change", "repair_candidates", "repair_touch", "one_at_a_time", "ask_preference",
})

STEP_OF_SCREEN = {"attract": -1, "welcome": -1, "menu": 0, "recommend": 0, "sold_out": 0,
                  "options": 1, "cart": 2, "payment": 3, "done": 4}


class BehaviorManager:
    def __init__(self, cfg: dict[str, Any], robot: RobotOutputs, hub: Hub, nlg: NLG, log: EventLog,
                 robot_label: str = "mock", features: dict[str, bool] | None = None):
        self.robot = robot
        self.hub = hub
        self.nlg = nlg
        self.log = log
        # FSM과 같은 사전을 공유한다 (오퍼레이터 패널에서 켜고 끄면 양쪽에 바로 반영)
        self.features = features if features is not None else {k: bool(v) for k, v in cfg["features"].items()}
        self.follow_cooldown = float(cfg["timing"].get("follow_glance_cooldown_s", 6.0))
        self._last_follow = -1e9
        # 화면 힐끗보기 사이 최소 간격 (터치·단계 변경·따라 보기 모두). 11/29 실제 로봇: 4분에 24번 힐끗 보느라
        # 고개가 산만했고, 머리 카메라가 손님에게서 벗어나 얼굴을 놓쳤다. 카드 슬롯 쪽 안내는 예외
        self.glance_cooldown = float(cfg["timing"].get("glance_cooldown_s", 5.0))
        self._last_glance = -1e9
        # '여기 보세요' 힐끗보기 (11/30 19:19 분석): 60%만 돌아 눈높이에서 멈춰 화면이 아니라 옆 허공을 보는 것 같았고, 1 s 남짓에
        # 장바구니 확인마다 되풀이돼(1분에 3번) 뜻이 흐려졌다 → 화면 끝까지(motion gaze_glance_fraction) 1.5 s,
        # 화면에 새 내용이 뜰 때만, 그 순간 키오스크 화면도 그 부분을 반짝인다. 손님을 따라 보기·터치 때 보기는 끈다
        # (손님은 이미 화면을 보고 있어 보이지 않고, 옆에서는 이유 없이 고개를 돌리는 것처럼 보였다)
        self.screen_glance_hold = float(cfg["timing"].get("screen_glance_hold_s", 1.5))
        self.follow_glance = bool(cfg["timing"].get("follow_glance", False))
        self.touch_glance = bool(cfg["timing"].get("touch_glance", False))
        self._cue_n = 0
        self._attention = "none"  # 사람 단서의 주의 방향 (robot | screen | away | none)
        self._thinking = False  # 손님 말이 끝난 뒤 대답 전까지 '생각 중' 자세
        self._thinking_token: object | None = None
        self.thinking_max_s = float(cfg["timing"].get("thinking_max_s", 4.0))
        # 대답이 이보다 빨리 오면 '생각' 자세를 보이지 않는다. 규칙 해석은 음성 인식(약 0.35 s) 뒤 바로 대답해서, 생각 자세
        # (옆으로 8°·갸웃 반대쪽)가 0.35 s 만에 거둬지며 고개가 좌우로 움찔했다 (11/29 21:49 시연: 대답할 때마다).
        # 정말 기다리게 되는 경우(LLM 해석 약 1-2 s)에만 보인다
        self.thinking_delay_s = float(cfg["timing"].get("thinking_delay_s", 0.7))
        # 생각 자세를 보였으면 이만큼은 유지한다. LLM 대답이 생각 자세 0.4 s 만에 와서 생각 → 갸웃으로 휙 바뀌며 움찔했다 (11/30)
        self.thinking_min_s = float(cfg["timing"].get("thinking_min_s", 0.8))
        # 감정 모션이 끝난 뒤 시선이 손님 쪽으로 돌아가는 동안(resume_ease 1 s) 끄덕이면 그 움직임에 묻힌다 (11/30 21:46:
        # Success 뒤 고개가 0° → 위 20°로 돌아가는 중의 주문번호 '좋아요'가 명령에서도 0°)
        self.gesture_after_motion_s = float(cfg["timing"].get("gesture_after_motion_s", 1.0))
        self._thinking_shown_t = -1e9
        self._gesture_until = 0.0  # 지금 하는 끄덕임이 끝나는 시각: 힐끗보기는 그 뒤에
        self._motion_until = 0.0   # 감정 모션이 끝나는 시각: 그동안 온 제스처는 끝난 뒤에
        self._glance_until = 0.0   # 힐끗보기에서 돌아오는 시각: 그동안 온 제스처는 돌아온 뒤에
        # 손님이 말하는 중 (app이 VAD speech.start/end로 바꾼다). 이때는 힐끗보기를 새로 하지 않는다: 머리가 손님 반대쪽으로
        # 돌고 모터 소리가 섞여 음성 인식 신뢰도가 0.69 → 0.56으로 떨어졌다 (11/30 시연 403개 분석)
        self.user_speaking = False
        self.spoken_acts = 0       # 말이 있는 액트 수 (손님 말에 로봇이 대답했는지 앱이 본다)
        self.speech_end_t = 0.0  # 로봇이 마지막으로 말을 끝낸 시각 (무반응 시간은 여기서부터 센다)
        motion_cfg = cfg.get("motion", {})
        self.variant = motion_cfg.get("variant", "expressive")
        self.sync_labels = dict(motion_cfg.get("sync_labels", {}))
        self.sync_timeout = float(motion_cfg.get("sync_label_timeout_s", 2.5))
        self.boredom_after = float(cfg["timing"]["boredom_after_s"])
        self.lang = cfg["session"]["default_lang"]
        self._task: asyncio.Task[Any] | None = None
        self._side: set[asyncio.Task[Any]] = set()
        self._side_speech: set[asyncio.Task[Any]] = set()
        self._gaze_off_until = 0.0
        self._idle_enabled = False
        self._plan: tuple[str, dict[str, Any]] | None = None  # 마지막 계획 (언어를 바꾸면 다시 씀)
        self._pending_screen: Act | None = None  # 모션 키프레임을 기다리는 중인 화면 (끊기면 바로 띄운다)
        # FSM이 마지막으로 요청한 자세·시선·LED. 기능을 껐다 켜면 이 값으로 되돌린다
        self._posture_target = "neutral"
        self._gaze_target = "wander"
        self._led_target = "off"
        self.view: dict[str, Any] = {"screen": "attract", "data": {}, "overlay": None, "lang": self.lang,
                                     "step": -1, "features": dict(self.features), "notice": None}
        self.status_fields: dict[str, Any] = {"activity": "idle", "heard": "", "said": "", "plan": "",
                                              "human": "ABSENT", "faces": 0, "score": 0.0, "led": "off",
                                              "robot": robot_label}

    # ---- FSM이 부르는 API -----------------------------------------------------
    def perform(self, act: Act) -> None:
        self.log.log("act", **act.describe())
        # 화면에 새 내용이 뜨는 액트인가 (다른 화면으로 바뀌거나 창이 뜸): 화면 힐끗보기는 이때만
        screen_new = bool(act.screen and act.screen != self.view.get("screen")) or bool(act.overlay)
        if act.clear_overlay and self.view.get("overlay") is not None:
            self.view["overlay"] = None
            self._push_view()
        if act.notice is not None:  # 직원 호출 알림 띠는 모션을 기다리지 않고 바로 (none = 지움)
            self.view["notice"] = None if act.notice == "none" else {"name": act.notice, "data": act.notice_data or {}}
            self._push_view()
        if act.reset_captions:
            self.status(heard="", said="")
        if act.plan:
            self._plan = (act.plan, dict(act.plan_slots))
            self.status(plan=self.nlg.plan(act.plan, self.lang, **act.plan_slots))
        if act.led:
            self._led_target = act.led
            self._set_led(act.led)
        if act.say:
            # 차례 주고받기: 손님 말이 끝나면 생각 → 로봇이 말하는 동안은 기본 자세(또는 그 말의 자세) → 질문을 마치면 듣기.
            # '듣기'는 차례를 넘기는 신호라 말을 다 한 뒤에(_run). 예전에는 '생각'을 거둘 때 직전 자세(갸웃·듣기)로
            # 되돌려서 로봇이 말하는 동안에도 갸웃·듣기 자세가 남았다 (11/29 20:26 시연)
            self._thinking = False
            self.spoken_acts += 1
            speaking = act.posture if act.posture and act.posture != "listening" else "neutral"
            self._set_posture(speaking)  # 조건 A(모션 끔)에서는 고개 자세도 움직이지 않는다
        elif act.posture:
            self._thinking = False
            self._set_posture(act.posture)
        if act.gesture and self.features["motion"]:
            self._gesture(act.gesture)
        if act.prepare:
            self._prepare_lines(act)
        if act.gaze:
            self._gaze_target = act.gaze
            if self.features["gaze"]:
                self.robot.gaze(act.gaze)
        if act.listen:
            self.robot.listen_context(act.listen)

        use_motion = bool(act.motion) and self.features["motion"]
        interrupts = act.interrupts()
        if interrupts:
            # 키프레임을 기다리던 이전 화면이 있으면 먼저 띄운다 (새 액트가 화면을 바꾸면 생략)
            self._cancel_current(flush_screen=not act.screen)
        if not use_motion or act.screen_first:
            self._apply_screen(act)  # 모션을 기다릴 필요가 없으면 화면은 바로 바꾼다

        if interrupts:
            self._task = asyncio.create_task(self._run(act, use_motion, screen_new=screen_new))
            return
        previous = self._task if act.say else None
        task = asyncio.create_task(self._run(act, use_motion, previous, screen_new=screen_new))
        self._side.add(task)
        task.add_done_callback(self._side.discard)
        if act.say:
            self._side_speech.add(task)
            task.add_done_callback(self._side_speech.discard)

    def set_idle(self, enabled: bool) -> None:
        self._idle_enabled = enabled
        name = "boredom" if enabled and self.features["motion"] else None
        self.robot.set_idle_motion(name, self.boredom_after)

    def set_lang(self, lang: str) -> None:
        if self.lang != lang or self.view.get("lang") != lang:
            self.lang = lang
            self.view["lang"] = lang
            self._push_view()
            if self._plan is not None:  # 상태 스트립의 계획 줄도 새 언어로 (메뉴 화면에서 English를 눌렀을 때)
                self.status(plan=self.nlg.plan(self._plan[0], lang, **self._plan[1]))
        set_robot_lang = getattr(self.robot, "set_lang", None)  # 실제 로봇: 음성 인식 언어도 바꾼다
        if callable(set_robot_lang):
            set_robot_lang(lang)

    # ---- 앱이 부르는 API -----------------------------------------------------
    def on_user_speech_start(self) -> bool:
        """손님이 말을 시작함. 로봇이 말하는 중이면 바지인: 음성을 끊고 모션을 중립으로.
        조용히 듣던 중이면 백채널(작은 끄덕임 + 듣는 자세)."""
        self.status(activity="listening")
        if time.monotonic() < self._glance_until:
            # 화면·슬롯을 보던 중에 손님이 말을 시작함: 바로 손님 쪽으로 (마이크가 손님을 향하게, 듣고 있다는 신호)
            self.robot.end_glance()
            self._glance_until = 0.0
        if self.robot.is_speaking():
            self.log.log("bargein")
            self._cancel_current()
            self.robot.stop_motion(blend_to_rest=True)
            self._motion_until = 0.0
            return True
        # 손님이 말을 꺼내면 '듣기' 자세만 (계획 5.x). 끄덕임은 내용을 알아들은 뒤에 FSM이 대답 직전에 한다:
        # 말을 꺼내는 순간의 끄덕임은 내용을 듣기도 전이라 반사 동작으로 보였다 (11/29 시연: 26번 모두 말 시작 후 0.0 s).
        # 다른 곳(옆 사람)을 보며 하는 말에는 자세도 바꾸지 않는다
        if (self.features.get("backchannel") and self.features["motion"] and not self.gaze_off_user
                and self._attention != "away"):
            self._posture_target = "listening"
            self._apply_posture("listening")  # 손님이 다시 말하면 생각 자세 최소 유지 시간을 기다리지 않는다
        return False

    def on_user_speech_end(self) -> None:
        """손님 말이 끝남(끝점): 대답할 때까지 '생각 중' 자세 (계획: 끝점 즉시 생각 자세로 인식 시간의 침묵을 가린다).
        대답 액트가 오면 거두고, 대답이 없으면(잡담으로 무시 등) 잠시 뒤 원래 자세로 돌아간다."""
        if not (self.features.get("backchannel") and self.features["motion"]) or self._attention == "away":
            return
        self._thinking = True
        token = object()
        self._thinking_token = token

        def show() -> None:
            if self._thinking and self._thinking_token is token:
                self._apply_posture("thinking")

        def restore() -> None:
            if self._thinking and self._thinking_token is token:
                self._thinking = False
                self._set_posture(self._posture_target)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 이벤트 루프 밖(테스트): 바로 보이고 되돌리기 예약 없이
            show()
            return
        if self.thinking_delay_s > 0:
            loop.call_later(self.thinking_delay_s, show)
        else:
            show()
        loop.call_later(max(self.thinking_max_s, self.thinking_delay_s), restore)

    def on_speech_ignored(self) -> None:
        """손님 말에 대답하지 않기로 함(잡담·옵션 힌트 베끼기·결제 중 말 등): 생각 자세를 바로 거둔다. 예전에는 대답할 것처럼
        생각 자세를 1–3 s 보이다가 말없이 돌아가, 생각만 하고 대답은 안 하는 것으로 보였다 (11/30: 네 번)."""
        if not self._thinking:
            return
        self._thinking = False
        self._thinking_token = None
        self._set_posture(self._posture_target)

    def on_touch(self) -> None:
        """화면을 터치하면 로봇도 화면 쪽을 힐끗 본다 (터치를 로봇이 '본다'는 느낌). 기본은 끔 (touch_glance)."""
        if (self.touch_glance and self.features.get("backchannel") and self.features["gaze"] and not self.gaze_off_user
                and not self.robot.is_speaking()):
            self._spawn_glance("screen", 0.6)

    def on_cues(self, cues: dict[str, Any]) -> None:
        """사람 단서(거리·접근·주의)가 바뀜: 상태 스트립에 보이고, 손님이 화면을 보면 로봇도 잠깐 따라 본다."""
        self.status(zone=cues.get("zone"), approaching=cues.get("approaching"), attention=cues.get("attention"))
        if cues.get("attention"):
            self._attention = str(cues["attention"])
        now = time.monotonic()
        if (self.follow_glance and cues.get("attention") == "screen" and self.features.get("attention")
                and self.features["gaze"]
                and not self.robot.is_speaking() and not self.gaze_off_user
                and now - self._last_follow >= self.follow_cooldown):
            self._last_follow = now
            self.log.log("joint_attention", target="screen")
            self._spawn_glance("screen", 0.8)

    def set_feature(self, key: str, value: bool) -> bool:
        if key not in self.features:
            return False
        self.features[key] = bool(value)
        self.view["features"] = dict(self.features)
        self._push_view()
        if key == "motion":
            if not value:
                self.robot.stop_motion(blend_to_rest=True)
            # 끄면 자세 오프셋도 없앤다 (조건 A), 다시 켜면 FSM이 마지막으로 요청한 자세로
            self.robot.posture(self._posture_target if value else "neutral")
            self.set_idle(self._idle_enabled)
        elif key == "gaze":
            # 끄면 정면(기본 자세)에 멈춘다. 예전 "still"은 마지막으로 보던 곳을 향한 채 멈춰 조건 A와 맞지 않았다
            self.robot.gaze(self._gaze_target if value else "rest")
        elif key == "slot_led":
            self._set_led(self._led_target if value else "off")
        self.log.log("feature", key=key, value=bool(value))
        return True

    def status(self, **fields: Any) -> None:
        changed = False
        for key, value in fields.items():
            if self.status_fields.get(key) != value:
                self.status_fields[key] = value
                changed = True
        if changed:
            self.hub.set_status(dict(self.status_fields))

    @property
    def gaze_off_user(self) -> bool:
        return time.monotonic() < self._gaze_off_until

    # ---- 내부 ---------------------------------------------------------------
    async def _run(self, act: Act, use_motion: bool, previous: asyncio.Task[Any] | None = None,
                   screen_new: bool = True) -> None:
        try:
            if previous is not None and not previous.done():
                await asyncio.wait({previous})
            if use_motion:
                deferred = not act.screen_first and bool(act.screen or act.overlay)
                if deferred:
                    self._pending_screen = act  # 키프레임 전에 끊기면 _cancel_current가 바로 띄운다
                handle = self.robot.play_motion(act.motion or "", self.variant)
                duration, _labels = timeline(act.motion or "", self.variant)
                self._gaze_off(duration)
                # 실제 로봇은 지금 자세에서 모션 첫 자세로 가는 0.3 s를 앞에 더한다 (motion_started의 offset_s): 그만큼 여유.
                # 11/30 02:31: 인사 모션이 끝나기 0.3 s 전에 '좋아요'가 나와 묻혔다
                self._motion_until = time.monotonic() + duration + 0.4 + self.gesture_after_motion_s
                label = act.sync_label or self.sync_labels.get(act.motion or "")
                if label:
                    await handle.wait_label(label, self.sync_timeout)
                if deferred and self._pending_screen is act:
                    self._pending_screen = None
                    self._apply_screen(act)
            if (act.glance and self.features["gaze"]
                    and (act.glance != "screen" or (act.say in SCREEN_LINES and screen_new))
                    and self._glance_allowed(act.glance)):
                # 끄덕임 중이면 끝난 뒤에 본다: 같은 순간이면 25–40° 힐끗보기에 끄덕임이 묻힌다 (11/30: 끄덕임 24번 중 약 10번).
                # 말은 기다리지 않는다 (대답이 늦어지지 않게, 끄덕이며 말을 시작하고 말하는 중에 본다)
                nodding = self._gesture_until - time.monotonic()
                hold = max(act.glance_hold_s, self.screen_glance_hold) if act.glance == "screen" else act.glance_hold_s
                self._start_glance(act.glance, hold, max(0.0, nodding))
                if nodding <= 0:
                    await asyncio.sleep(0.3)
            if act.say:
                lang = act.lang or self.lang
                text = self.nlg.text(act.say, lang, **act.slots)
                self.status(activity="speaking", said=text)
                self.log.log("say", key=act.say, lang=lang, text=text)
                try:
                    await self.robot.speak(text, lang)
                finally:
                    self.speech_end_t = time.monotonic()
                self.status(activity="listening" if act.listen else "idle")
                if act.listen and self.features["motion"] and self.features.get("backchannel", True):
                    # 질문을 마치면 '듣기' 자세(고개 살짝 기울이고 안테나 앞으로) = 손님 차례라는 신호
                    self._set_posture("listening")
            elif act.listen:
                self.status(activity="listening")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 한 액트의 오류가 키오스크 전체를 멈추지 않게
            self.log.log("error", where="behavior", act=act.name, error=repr(exc))

    def _apply_screen(self, act: Act) -> None:
        changed = False
        if act.screen:
            self.view["screen"] = act.screen
            self.view["data"] = act.data or {}
            self.view["step"] = STEP_OF_SCREEN.get(act.screen, -1)
            changed = True
        if act.overlay:
            self.view["overlay"] = {"name": act.overlay, "data": act.overlay_data or {}}
            changed = True
        if changed:
            self._push_view()

    def _cancel_current(self, flush_screen: bool = True) -> None:
        pending, self._pending_screen = self._pending_screen, None
        if pending is not None and flush_screen:
            # 모션 키프레임 전에 끊긴 액트의 화면: FSM은 이미 그 상태이므로 바로 띄운다.
            # (예전에는 Aha! 도중 되묻기가 끼면 FSM은 추천 중인데 화면은 메뉴인 채로 남았다)
            self._apply_screen(pending)
        if self._task is not None and not self._task.done():
            self._task.cancel()
        for task in list(self._side_speech):
            task.cancel()
        if self.robot.is_speaking():
            self.robot.stop_speech()

    def _glance_allowed(self, target: str) -> bool:
        """힐끗보기 간격 제한. 카드 슬롯 쪽은 결제 안내라 항상 본다. 허용하면 시각을 기록한다."""
        now = time.monotonic()
        if target != "slot" and now - self._last_glance < self.glance_cooldown:
            self.log.log("robot.glance_skipped", target=target)
            return False
        if getattr(self, "user_speaking", False):  # (테스트의 맨 관리자 객체에는 없음)
            self.log.log("robot.glance_skipped", target=target, reason="user_speaking")
            return False
        self._last_glance = now
        return True

    def _spawn_glance(self, target: str, hold_s: float) -> None:
        if not self._glance_allowed(target):
            return
        self._start_glance(target, hold_s, max(0.0, self._gesture_until - time.monotonic()))

    def _start_glance(self, target: str, hold_s: float, delay: float = 0.0) -> None:
        self._gaze_off(delay + hold_s + 0.6)
        # 실제 로봇은 최소 1 s 머물고(glance_min_hold_s) 약 0.5 s에 걸쳐 돌아온다
        self._glance_until = max(self._glance_until, time.monotonic() + delay + max(hold_s, 1.0) + 0.5)
        task = asyncio.create_task(self._glance_after(delay, target, hold_s))
        self._side.add(task)
        task.add_done_callback(self._side.discard)

    async def _glance_after(self, delay: float, target: str, hold_s: float) -> None:
        if delay > 0:
            await asyncio.sleep(delay)
        if target == "screen":
            # 로봇이 화면을 보는 순간 키오스크도 그 부분(추천 카드·장바구니·옵션 등)을 반짝인다: "로봇이 저기를 본다 + 저기가
            # 반짝인다"가 같이 보여야 '여기 보세요'로 읽힌다 (kiosk_ui/app.js applyCue)
            self._cue_n += 1
            self.view["cue"] = {"n": self._cue_n, "hold": round(hold_s, 2)}
            self._push_view()
        await self.robot.glance(target, hold_s)

    # ---- 자세·제스처 -------------------------------------------------------------
    def _set_posture(self, name: str) -> None:
        """FSM·차례 주고받기가 정한 자세. 생각 자세를 보인 지 thinking_min_s가 안 됐으면 그만큼 뒤에 바꾼다."""
        self._posture_target = name
        if not self.features["motion"]:
            return
        wait = self._thinking_shown_t + self.thinking_min_s - time.monotonic()
        if wait > 0 and name != "thinking":
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:  # 이벤트 루프 밖(테스트): 바로
                loop = None
            if loop is not None:
                def later() -> None:
                    if self._posture_target == name and not self._thinking and self.features["motion"]:
                        self._apply_posture(name)
                loop.call_later(wait, later)
                return
        self._apply_posture(name)

    def _apply_posture(self, name: str) -> None:
        self._thinking_shown_t = time.monotonic() if name == "thinking" else -1e9
        self.robot.posture(name)

    def _gesture(self, name: str) -> None:
        """짧은 제스처. 감정 모션이 도는 중이면 끝난 뒤에 한다: 카드를 빨리 빼자 주문번호 끄덕임이 Success 모션에 묻혀
        보이지 않았다 (11/30)."""
        now = time.monotonic()
        # 힐끗보기 중이면 돌아온 뒤에: 화면 쪽을 보는 중이나 돌아오는 25–40° 움직임에 끄덕임이 묻힌다 (11/30 02:31:
        # 장바구니 확인 힐끗보기에서 돌아오는 중에 끄덕여 0.2°)
        start = max(now, self._motion_until, self._glance_until)
        self._gesture_until = start + GESTURE_S.get(name, 0.0)
        if start - now <= 0.05:
            self.robot.gesture(name)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.robot.gesture(name)
            return
        loop.call_later(start - now, lambda: self.robot.gesture(name) if self.features["motion"] else None)

    def _prepare_lines(self, act: Act) -> None:
        """곧 할 말을 미리 합성해 둔다 (주문번호처럼 매번 바뀌는 문장). 11/30: 카드를 뺀 뒤 주문번호 문장을 그 자리에서
        합성하느라 1.4–1.8 s 조용했고, 끄덕임이 말보다 그만큼 먼저 끝났다."""
        prepare = getattr(self.robot, "prepare_speech", None)
        if not callable(prepare):
            return
        lang = act.lang or self.lang
        prepare([(self.nlg.text(key, lang, **slots), lang) for key, slots in act.prepare])

    def _set_led(self, mode: str) -> None:
        if mode != "off" and not self.features["slot_led"]:
            mode = "off"
        self.status(led=mode)
        self.hub.set_led(mode)

    def _gaze_off(self, seconds: float) -> None:
        self._gaze_off_until = max(self._gaze_off_until, time.monotonic() + seconds)

    def _push_view(self) -> None:
        self.hub.set_view(dict(self.view))
