"""카메라 → 얼굴 (IMPLEMENTATION_PLAN.md 5.2절). HW2의 MediaPipe FaceLandmarker(VIDEO 모드, 변환 행렬로 yaw)를
여러 명으로 넓히고 pitch·크기·추적 id를 더했다.

- 프레임: 공유 ReachyMini의 media.get_frame() (BGR). 카메라는 30 fps, 처리는 [vision] fps (기본 15)
- 얼굴마다: 크기 h(거리 단서), 중심(cx, cy), yaw·pitch(주의 방향 단서), 프레임 사이 IoU로 같은 id 유지
- vision.faces 이벤트를 버스로 → HumanStateEstimator (프레임마다 보내므로 얼굴이 없어도 '프레임은 살아 있음'을 안다)
- 주 손님(추정기의 primary, 없으면 가장 큰 얼굴)의 눈높이 픽셀을 '프레임을 찍은 순간의 머리 자세'로 월드 방향
  벡터로 바꿔 MotionPlayer 시선 목표로 넘긴다. 머리가 움직이는 중에도 목표가 흔들리지 않는다.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..perception.human_state import Face
from .connection import pixel_normalized, pixel_ray_world, with_focal_scale

log = logging.getLogger(__name__)

EYE_LEVEL = 0.42  # 얼굴 상자 위에서부터 눈까지 비율 (시선은 눈을 향해야 '쳐다본다'로 읽힌다)


def head_angles_deg(matrix: Any) -> tuple[float, float]:
    """MediaPipe facial transformation matrix → (yaw, pitch) 도. yaw는 HW2와 같은 식 atan2(R02, R22).

    부호(어느 쪽이 화면 쪽인지, 숙이면 +인지)는 배치마다 [vision] screen_yaw_sign / screen_pitch_sign으로 보정한다.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.size == 16:
        m = m.reshape(4, 4)
    r = m[:3, :3]
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
    return yaw, pitch


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = w * h
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 1e-12 else 0.0


def make_thumbnails(rgb: np.ndarray, boxes: list[tuple[float, float, float, float]], ids: list[int],
                    primary: int | None, width: int = 240) -> dict[str, bytes]:
    """카메라 프레임(RGB) → 폭 width의 JPEG 두 장: raw(원본 + 얼굴 박스), blur(흐리게 + 얼굴 박스, 청중 화면용).
    박스는 정규화 좌표. 주 손님은 주황 굵게, 나머지는 회색. 이미지는 메모리에만 있고 저장하지 않는다."""
    import io

    from PIL import Image, ImageDraw, ImageFilter

    img = Image.fromarray(rgb)
    height = max(1, round(img.height * width / img.width))
    small = img.resize((width, height), Image.BILINEAR)
    out: dict[str, bytes] = {}
    for name, base in (("raw", small), ("blur", small.filter(ImageFilter.GaussianBlur(radius=6)))):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            main = i == primary
            draw.rectangle((x0 * width, y0 * height, x1 * width, y1 * height),
                           outline=(232, 119, 46) if main else (190, 180, 170), width=3 if main else 2)
            draw.text((x0 * width + 3, y0 * height + 2), str(ids[i]) if i < len(ids) else "", fill=(255, 255, 255))
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=70)
        out[name] = buf.getvalue()
    return out


class FaceTracker:
    """프레임 사이 얼굴 상자를 IoU로 이어 같은 사람에게 같은 id를 준다 (잠깐 놓쳐도 max_missing 프레임까지 유지)."""

    def __init__(self, iou_min: float = 0.2, max_missing: int = 8):
        self.iou_min = iou_min
        self.max_missing = max_missing
        self.tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        self._next = 1

    def assign(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        pairs = sorted(((iou(box, tbox), i, tid) for i, box in enumerate(boxes)
                        for tid, (tbox, _miss) in self.tracks.items()), reverse=True)
        ids: list[int | None] = [None] * len(boxes)
        used: set[int] = set()
        for score, i, tid in pairs:
            if score < self.iou_min:
                break
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i, box in enumerate(boxes):
            if ids[i] is None:
                ids[i] = self._next
                self._next += 1
        new_tracks = {tid: (boxes[i], 0) for i, tid in enumerate(ids)}
        for tid, (tbox, miss) in self.tracks.items():
            if tid not in new_tracks and miss + 1 <= self.max_missing:
                new_tracks[tid] = (tbox, miss + 1)
        self.tracks = new_tracks
        return [int(t) for t in ids]


class FacePerception:
    def __init__(self, cfg: dict[str, Any], mini: Any, bus: Any, model_path: str | None,
                 camera_model: Callable[[], dict[str, Any] | None] | None = None,
                 on_user_ray: Callable[[np.ndarray | None, tuple[float, float] | None], None] | None = None,
                 primary_id: Callable[[], int | None] | None = None, landmarker: Any = None):
        vision = cfg["vision"]
        self.mini = mini
        self.bus = bus
        self.model_path = model_path
        self.fps = float(vision.get("fps", 15.0))
        self.num_faces = int(vision.get("num_faces", 3))
        self.camera_model = camera_model
        self.on_user_ray = on_user_ray
        self.primary_id = primary_id
        self.landmarker = landmarker
        self.tracker = FaceTracker()
        self._last_ts_ms = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._model: dict[str, Any] | None = None
        # 머리가 빨리 도는 동안은 손님 방향을 갱신하지 않는다. 영상은 WebRTC로 늦게 오는데 머리 자세는 지금 값이라,
        # 움직이는 중에는 둘이 어긋나 방향이 틀린다 → 머리가 틀린 쪽으로 튀었다 돌아옴 (11/29 모션 기록: 힐끗보기 뒤
        # 2–3 s 동안 −3.9 → −19.5 → −7.6°, 한 번은 −39.7°까지). 천천히 따라가는 정도는 그대로 갱신한다
        self.ray_window_s = float(vision.get("ray_still_window_s", 1.2))
        self.ray_max_motion = math.radians(float(vision.get("ray_max_motion_deg", 6.0)))
        # SDK의 720p 카메라 행렬(K)은 센서 전체(3840×2592)를 1280×720으로 줄였다고 보고 초점거리를 잡지만, 실제 영상은 가운데를
        # 잘라 쓴 것이라 초점거리가 약 2배다. 그대로 쓰면 얼굴이 가운데에서 벗어난 각도를 2배로 계산해, 다시 겨눌 때마다 손님을
        # 지나쳐 반대편 같은 거리에 멈춘다 → 가만히 있는 손님 앞에서 좌우로 살랑살랑 (11/30 재분석: 기록 네 번에서 지나침 배율
        # 좌우 1.9–2.0, 위아래 1.8–2.0. 11/29의 '영상 약 1 s 지연'도 이것을 잘못 본 것)
        self.focal_scale = float(vision.get("camera_focal_scale", 2.0))
        self._pose_hist: list[tuple[float, np.ndarray]] = []
        self.rays_skipped = 0
        # 카메라 썸네일 (계획 5.2: 240 px JPEG, 5 fps, 얼굴 박스, 블러 옵션). 오퍼레이터·청중 화면에 보여 주기만 하고
        # 저장하지 않는다. 얼굴 인식이 실제로 무엇을 잡는지 눈으로 확인하는 용도 (/camera.jpg)
        self.thumb_on = bool(vision.get("thumbnail", True))
        self.thumb_width = int(vision.get("thumbnail_width", 240))
        self.thumb_period = 1.0 / max(0.5, float(vision.get("thumbnail_fps", 5.0)))
        self._thumb_t = -math.inf
        self.thumbs: dict[str, bytes] = {}  # {"raw": JPEG, "blur": JPEG} — 통째로 바꿔 끼워 다른 스레드가 읽어도 안전
        self.frames = 0
        self.no_frame = 0
        self.proc_ms = 0.0
        self.fps_measured = 0.0
        self._stats_t = time.monotonic()
        self._stats_frames = 0

    # ---- 시작·종료 -------------------------------------------------------------
    def start(self) -> None:
        if self.landmarker is None:
            self.landmarker = self._create_landmarker()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="vision", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        close = getattr(self.landmarker, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass

    def _create_landmarker(self) -> Any:
        import mediapipe as mp

        if not self.model_path:
            raise FileNotFoundError("face_landmarker.task not found (config [hw] face_model)")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=self.num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    # ---- 루프 ----------------------------------------------------------------
    def _loop(self) -> None:
        period = 1.0 / self.fps
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = self.mini.media.get_frame()
                head_pose = np.asarray(self.mini.get_current_head_pose(), dtype=np.float64).reshape(4, 4)
            except Exception as exc:  # noqa: BLE001 - 카메라 오류가 스레드를 죽이지 않게 (추정기가 끊김을 감지)
                log.warning("camera read failed: %s", exc)
                frame, head_pose = None, None
            if frame is None:
                self.no_frame += 1
                time.sleep(0.02)
                continue
            try:
                self.process(frame, head_pose)
            except Exception as exc:  # noqa: BLE001
                log.warning("face processing failed: %s", exc)
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_t = time.monotonic()  # 늦으면 따라잡으려 몰아서 처리하지 않는다

    def _timestamp_ms(self) -> int:
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:  # MediaPipe VIDEO 모드는 시각이 계속 늘어야 한다 (HW2)
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def process(self, frame: np.ndarray, head_pose: np.ndarray | None) -> list[Face]:
        """프레임 하나 → 얼굴 목록 (버스로 보내고 시선 목표도 갱신)."""
        t0 = time.perf_counter()
        height, width = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[:, :, ::-1])  # BGR → RGB (OpenCV 없이)
        result = self.landmarker.detect_for_video(self._mp_image(rgb), self._timestamp_ms())
        boxes: list[tuple[float, float, float, float]] = []
        angles: list[tuple[float | None, float | None]] = []
        matrices = list(getattr(result, "facial_transformation_matrixes", None) or [])
        for i, landmarks in enumerate(getattr(result, "face_landmarks", None) or []):
            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            boxes.append((max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys))))
            angles.append(head_angles_deg(matrices[i]) if i < len(matrices) else (None, None))
        ids = self.tracker.assign(boxes)
        faces = [Face(id=fid, h=box[3] - box[1], cx=(box[0] + box[2]) / 2.0, cy=(box[1] + box[3]) / 2.0,
                      yaw=None if ang[0] is None else round(ang[0], 1),
                      pitch=None if ang[1] is None else round(ang[1], 1))
                 for fid, box, ang in zip(ids, boxes, angles)]
        self.bus.publish_threadsafe("vision.faces", faces=[f.to_dict() for f in faces], source="camera")
        # 머리 움직임은 얼굴이 없는 프레임에서도 기록한다. 예전에는 얼굴이 보일 때만 기록해서, 얼굴이 화면 밖으로 나가는
        # 힐끗보기 동안의 자세가 빠졌다 → 돌아온 직후 '머리가 안 움직였다'고 보고 돌아오는 중에 찍힌 늦은 프레임(얼굴이 영상
        # 가장자리)으로 방향을 계산해, 손님 쪽으로 돌아온 0.3 s 뒤 오른쪽 위로 15–28° 더 돌았다 (11/30. 카메라 배율 오류로 2배)
        moving = self._head_moving(head_pose) if head_pose is not None else False
        self._update_gaze(faces, boxes, head_pose, width, height, moving)
        if self.thumb_on and time.monotonic() - self._thumb_t >= self.thumb_period:
            self._thumb_t = time.monotonic()
            try:
                self.thumbs = make_thumbnails(rgb, boxes, ids, self._primary_index(faces), self.thumb_width)
            except Exception as exc:  # noqa: BLE001 - 썸네일이 안 돼도 인식은 계속
                log.warning("thumbnail failed: %s", exc)
        self.proc_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1
        self._stats(len(faces))
        return faces

    @staticmethod
    def _mp_image(rgb: np.ndarray) -> Any:
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    def _update_gaze(self, faces: list[Face], boxes: list[tuple[float, float, float, float]],
                     head_pose: np.ndarray | None, width: int, height: int, moving: bool = False) -> None:
        if self.on_user_ray is None or head_pose is None or not faces:
            return
        model = self._model
        if model is None:
            raw = self.camera_model() if self.camera_model else None
            if raw is None:
                return
            model = with_focal_scale(raw, self.focal_scale)
        self._model = model
        if moving:
            self.rays_skipped += 1
            return
        index = self._primary_index(faces)
        x0, y0, x1, y1 = boxes[index]
        cal_w, cal_h = model.get("resolution", (width, height))
        u = (x0 + x1) / 2.0 * cal_w  # K는 캘리브레이션 해상도 기준 → 정규화 좌표에서 바로 그 해상도로
        v = (y0 + EYE_LEVEL * (y1 - y0)) * cal_h
        x_n, y_n = pixel_normalized(u, v, model)
        # 카메라 안의 위치도 같이 넘긴다: 얼굴이 가운데 근처면 시선 레이어가 고개를 다시 겨누지 않는다 (motion.py _hold_user)
        self.on_user_ray(pixel_ray_world(u, v, model, head_pose), (math.atan(x_n), math.atan(y_n)))

    def _primary_index(self, faces: list[Face]) -> int | None:
        """주 손님 얼굴의 번호 (추정기가 고정한 id, 없으면 가장 큰 얼굴)."""
        if not faces:
            return None
        want = self.primary_id() if self.primary_id is not None else None
        index = next((i for i, f in enumerate(faces) if f.id == want), None)
        return index if index is not None else max(range(len(faces)), key=lambda i: faces[i].h)

    def _head_moving(self, head_pose: np.ndarray, now: float | None = None) -> bool:
        """최근 ray_window_s 안에 머리가 ray_max_motion보다 많이 돌았나 (지금 자세와 그 사이 자세들의 회전 각도)."""
        now = time.monotonic() if now is None else now
        rot = np.asarray(head_pose, dtype=np.float64)[:3, :3]
        self._pose_hist = [(t, r) for t, r in self._pose_hist if now - t <= self.ray_window_s]
        moving = False
        for _t, r in self._pose_hist:
            cos = (np.trace(r.T @ rot) - 1.0) / 2.0
            if math.acos(max(-1.0, min(1.0, cos))) > self.ray_max_motion:
                moving = True
                break
        self._pose_hist.append((now, rot.copy()))
        return moving

    def _stats(self, n_faces: int) -> None:
        self._stats_frames += 1
        now = time.monotonic()
        if now - self._stats_t >= 10.0:
            fps = self._stats_frames / (now - self._stats_t)
            self.fps_measured = fps
            self.bus.log_threadsafe("vision.stats", fps=round(fps, 1), proc_ms=round(self.proc_ms, 1),
                                    faces=n_faces, no_frame=self.no_frame, rays_skipped=self.rays_skipped)
            self._stats_t, self._stats_frames, self.no_frame, self.rays_skipped = now, 0, 0, 0
