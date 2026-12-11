"use strict";
// 청중용 "Reachy의 생각" 화면 (프로젝터). /ws/operator의 스냅숏·상태·로그를 읽기만 한다.
(() => {
  const HUMAN = { ABSENT: "아무도 없음", PRESENT: "손님 발견", ENGAGED: "주문 중", NO_RESPONSE: "반응 없음",
                  AMBIGUOUS: "여러 명", DETECTION_UNCERTAIN: "카메라 불확실" };
  const REASON = { hesitation: "망설이는 중", seek_help: "로봇을 쳐다봄 → 도움 요청" };
  const ZONE = { none: "-", far: "멀리", social: "사회적 거리 (~2.5 m)", personal: "개인 거리 (~1 m)" };
  const ATTN = { none: "-", robot: "로봇을 봄", screen: "화면을 봄", away: "딴 곳을 봄" };
  const ACTIVITY = { idle: "대기 중", listening: "듣는 중", thinking: "생각 중", speaking: "말하는 중" };
  const GAZE = { user: "손님", screen: "화면", slot: "카드 슬롯", wander: "둘러보기", still: "고정" };
  const STEP_OF = {
    "speech.start": "sense", "speech.utterance": "sense", touch: "sense", card: "sense", "human.cues": "sense",
    nlu: "interp", "human.state": "interp",
    "fsm.state": "decide", "rec.suggest": "decide", "rec.reject": "decide", "order.item": "decide", "cart.add": "decide",
    act: "act", say: "act", "robot.motion": "act", "robot.motion_started": "act", "robot.gesture": "act",
    "robot.glance": "act",
  };
  // 모션 기록: mock 로봇은 robot.motion·motion_done (motion 필드), 실제 로봇은 robot.motion_started·finished… (key = "이름:변형").
  // 예전에는 mock 형식만 읽어 실제 로봇에서는 "undefined · 라벨"이 뜨고 (끝)이 나오지 않았다
  const MOTION_END = new Set(["robot.motion_done", "robot.motion_cancel", "robot.motion_finished", "robot.motion_cancelled",
                              "robot.motion_preempted", "robot.motion_rejected", "robot.motion_failed"]);
  const motionName = (rec) => rec.motion || String(rec.key || "").split(":")[0] || "-";

  const $ = (id) => document.getElementById(id);
  let ws = null, retry = 0, faces = [], primary = null, observeTimer = null;

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/operator`);
    ws.onopen = () => { retry = 0; $("conn").style.display = "none"; };
    ws.onclose = () => { $("conn").style.display = "block"; setTimeout(connect, Math.min(5000, 500 * 2 ** retry++)); };
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "snapshot") snapshot(msg);
      else if (msg.type === "status") status(msg);
      else if (msg.type === "log") record(msg.record);
    };
  }

  function light(step) {
    document.querySelectorAll(".step").forEach((el) => el.classList.toggle("on", el.dataset.step === step));
    clearTimeout(observeTimer);
    if (step === "act") observeTimer = setTimeout(() => light("observe"), 2500);
  }

  function pulse(id) {
    const el = $(id);
    el.classList.remove("pulse");
    void el.offsetWidth;
    el.classList.add("pulse");
  }

  function snapshot(s) {
    $("state").textContent = s.state || "-";
    $("overlay").textContent = s.overlay && s.overlay !== "NONE" ? `오버레이 ${s.overlay}` : "";
    $("overlay").style.display = $("overlay").textContent ? "" : "none";
    $("lang").textContent = s.lang === "en" ? "English" : "한국어";
    const f = s.features || {};
    const condB = f.motion && f.gaze && f.status_strip;
    $("condition").textContent = condB ? "조건 B · Reachy Café" : "조건 A · Voice + Screen";
    const tr = s.trial || {};
    $("trial").textContent = tr.participant ? `${tr.participant} · ${tr.task}` : "";
    $("trial").style.display = tr.participant ? "" : "none";
    const p = s.perception || {};
    faces = p.faces || [];
    primary = p.primary;
    $("human").textContent = HUMAN[s.human] || s.human || "-";
    $("humanSub").textContent = s.human === "NO_RESPONSE" ? (REASON[s.human_reason] || "") : `${faces.length}명 감지`;
    const cues = s.cues || {};
    $("zone").textContent = `${ZONE[cues.zone] || "-"}${cues.approaching ? " · 다가오는 중 ↗" : ""}`;
    $("attention").textContent = ATTN[cues.attention] || "-";
    $("score").textContent = p.score ?? "-";
    const sess = s.session;
    if (sess) {
      const lines = (sess.cart.lines || []).map((l) => `${l.emoji}${l.name.ko} ×${l.qty}`);
      $("cart").textContent = lines.length ? `${lines.join(", ")} · ${sess.cart.total.toLocaleString()}원` : "(비어 있음)";
      const pr = sess.prefs || {};
      const names = { caffeine_free: "카페인 없음", less_sweet: "덜 달게", refreshing: "상큼", milky: "부드럽게", hot: "따뜻", ice: "시원" };
      const on = Object.keys(names).filter((k) => pr[k]).map((k) => names[k]);
      $("prefs").textContent = `${on.join(" + ") || "-"}${pr.updated_by === "too_sweet" ? " (↻ '너무 달아요' 반영)" : ""}`;
      $("session").textContent = `#${sess.id} · ${sess.elapsed_s ?? "-"}초`;
    } else {
      $("cart").textContent = "-"; $("prefs").textContent = "-"; $("session").textContent = "(손님 없음)";
    }
    const r = s.robot || {};
    if (r.gaze) $("gaze").textContent = GAZE[r.gaze] || r.gaze;
    draw();
  }

  function status(st) {
    $("heard").textContent = st.heard || "";
    $("said").textContent = st.said || "";
    $("plan").textContent = st.plan || "-";
    $("activity").textContent = ACTIVITY[st.activity] || st.activity || "-";
    if (st.activity === "listening") light("observe");
  }

  function record(rec) {
    const step = STEP_OF[rec.kind];
    if (step) light(step);
    if (rec.kind === "nlu") {
      const slots = ["item", "qty", "temp", "size", "reason"].filter((k) => rec[k] != null).map((k) => `${k}=${rec[k]}`);
      if (rec.prefs) slots.push(`prefs=${JSON.stringify(rec.prefs)}`);
      $("intent").textContent = `의도: ${rec.intent}(${slots.join(", ")})`;
      pulse("cardTalk");
    } else if (rec.kind === "fsm.state") {
      pulse("cardDecide");
    } else if (rec.kind === "robot.motion" || rec.kind === "robot.motion_started") {
      $("motion").textContent = motionName(rec);
      pulse("cardAct");
    } else if (rec.kind === "robot.motion_label") {
      $("motion").textContent = `${motionName(rec)} · ${rec.label}`;
    } else if (MOTION_END.has(rec.kind)) {
      $("motion").textContent = `${motionName(rec)} (끝)`;
    } else if (rec.kind === "robot.gesture") {
      $("gesture").textContent = rec.gesture;
      pulse("cardAct");
    } else if (rec.kind === "robot.glance") {
      $("gaze").textContent = `${GAZE[rec.target] || rec.target} 힐끗 → 손님`;
    } else if (rec.kind === "robot.gaze") {
      $("gaze").textContent = GAZE[rec.target] || rec.target;
    } else if (rec.kind === "human.state" || rec.kind === "human.cues") {
      pulse("cardSee");
    }
  }

  function draw() {
    const cv = $("cv");
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.fillStyle = "#0b0806";
    ctx.fillRect(0, 0, W, H);
    if (camImg.complete && camImg.naturalWidth) {
      ctx.globalAlpha = 0.55;  // 청중 화면: 흐린 카메라 화면 위에 얼굴 박스 (실제 영상은 ?raw=1)
      ctx.drawImage(camImg, 0, 0, W, H);
      ctx.globalAlpha = 1;
    }
    for (const f of faces) {
      const size = Math.max(12, f.h * H * 1.15);
      const x = f.cx * W - size * 0.4, y = f.cy * H - size / 2;
      ctx.strokeStyle = f.id === primary ? "#e8772e" : "#8b7d70";
      ctx.lineWidth = f.id === primary ? 5 : 3;
      ctx.strokeRect(x, y, size * 0.8, size);
      if (f.yaw != null) {  // 고개 방향 화살표
        ctx.beginPath();
        ctx.moveTo(f.cx * W, f.cy * H);
        ctx.lineTo(f.cx * W + Math.sin(f.yaw * Math.PI / 180) * size * 0.7, f.cy * H + (f.pitch || 0) * 0.6);
        ctx.stroke();
      }
    }
  }

  // 카메라 썸네일: 청중 화면은 기본으로 흐리게 (프로젝터에 손님 얼굴이 크게 나가지 않게), ?raw=1이면 원본
  const camImg = new Image();
  const camBlur = new URLSearchParams(location.search).get("raw") === "1" ? 0 : 1;
  function pollCamera() {
    fetch(`/camera.jpg?blur=${camBlur}&t=${Date.now()}`, { cache: "no-store" }).then((r) => {
      if (r.status !== 200) throw new Error("no camera");
      return r.blob();
    }).then((blob) => {
      const old = camImg.src;
      camImg.onload = () => { draw(); if (old.startsWith("blob:")) URL.revokeObjectURL(old); };
      camImg.src = URL.createObjectURL(blob);
      setTimeout(pollCamera, 300);
    }).catch(() => setTimeout(pollCamera, 2000));
  }

  light("observe");
  connect();
  pollCamera();
})();
