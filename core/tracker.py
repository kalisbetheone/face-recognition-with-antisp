"""
Face Tracking & Alignment (Tram 2)
====================================
MediaPipe Face Mesh — nhan frame, tra ve FaceDetection da so che day du.

Loai bo hoan toan YOLOv8. Chi dung MediaPipe (BlazeFace + Face Mesh)
cho TOAN BO tac vu: Detection, Alignment, Pose, va Quality metrics.

Dung MediaPipe Tasks API (FaceLandmarker) — yeu cau file .task model.

Pipeline (moi frame):
    BGR Frame
      -> MediaPipe FaceLandmarker (478 landmarks w/ iris)
      -> BBox tu convex hull cua landmarks
      -> Head Pose (Yaw, Pitch, Roll) tu solvePnP
      -> Blur Score (Variance of Laplacian) tren vung crop
      -> EAR (Eye Aspect Ratio) cho ca 2 mat
      -> 5-point landmarks (mat, mui, mieng) tu mesh indices
      -> Similarity Transform -> aligned_face_fas (256x256)
      -> Similarity Transform -> aligned_face_fr  (112x112)
      -> FaceDetection (day du data cho Tram 3 + Tram 4)

Usage:
    from config.settings import load_config
    from core.tracker import create_tracker

    cfg = load_config()
    tracker = create_tracker(cfg.detector)
    tracker.warmup()

    detections = tracker.detect(bgr_frame)
    for det in detections:
        fas_input  = det.aligned_face_fas   # (256, 256, 3) cho FAS
        fr_input   = det.aligned_face_fr    # (112, 112, 3) cho ArcFace
        blur       = det.blur_score         # float
        yaw, pitch = det.yaw, det.pitch     # do
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config.settings import DetectorConfig, DeviceConfig
from utils.data_models import BBox, FaceDetection
from utils.logger import get_logger
from utils.timer import Timer, LatencyTracker

logger = get_logger(__name__)


# ============================================================================
# Constants
# ============================================================================

# ArcFace standard 5-point template cho 112x112
_ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],   # Left eye
    [73.5318, 51.5014],   # Right eye
    [56.0252, 71.7366],   # Nose tip
    [41.5493, 92.3655],   # Left mouth corner
    [70.7299, 92.2041],   # Right mouth corner
], dtype=np.float32)

# MediaPipe Face Mesh landmark indices -> 5-point ArcFace mapping
_MP_LEFT_EYE_CENTER = 468     # Iris refinement: left eye center
_MP_RIGHT_EYE_CENTER = 473   # Iris refinement: right eye center
_MP_NOSE_TIP = 1
_MP_LEFT_MOUTH = 291
_MP_RIGHT_MOUTH = 61

# Fallback neu khong co iris refinement
_MP_LEFT_EYE_FALLBACK = 263   # Outer corner mat trai
_MP_RIGHT_EYE_FALLBACK = 33   # Outer corner mat phai

# Landmarks chi dung cho bbox FAS crop — core face region
# Loai bo jawline extremes, ears, forehead hairline
# de bbox sat voi RetinaFace detection box
_BBOX_CORE_LANDMARKS = [
    # Eyes (corners)
    33, 133, 263, 362,
    # Eyebrows (inner + outer)
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    # Nose
    1, 4, 5, 195, 197,
    # Mouth
    61, 291, 0, 17,
    # Cheeks (inner)
    123, 352,
    # Chin
    152,
    # Forehead center
    10,
]

# EAR landmark indices (6 diem quanh moi mat)
_LEFT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]

# Head pose: 6 diem dac trung cho solvePnP
_POSE_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]
_MODEL_POINTS_3D = np.array([
    [0.0, 0.0, 0.0],           # Nose tip
    [0.0, -330.0, -65.0],      # Chin
    [-225.0, 170.0, -135.0],   # Left eye corner
    [225.0, 170.0, -135.0],    # Right eye corner
    [-150.0, -150.0, -125.0],  # Left mouth corner
    [150.0, -150.0, -125.0],   # Right mouth corner
], dtype=np.float64)


# ============================================================================
# MediaPipe Face Tracker (Tasks API)
# ============================================================================

class MediaPipeFaceTracker:
    """
    Tram 2: Face Detection + Alignment + Quality Metrics bang MediaPipe.

    Dung MediaPipe Tasks API (FaceLandmarker) thay vi mp.solutions (deprecated).
    Yeu cau file face_landmarker.task (download tu Google Storage).

    Output: List[FaceDetection] voi day du data cho Tram 3 (FAS) va Tram 4 (FR).
    """

    def __init__(
        self,
        config: DetectorConfig,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        self.config = config
        self.latency_tracker = latency_tracker
        self.logger = get_logger(f"{__name__}.MediaPipeFaceTracker")

        self._landmarker = None
        self._use_iris = True  # FaceLandmarker output_face_blendshapes bao gom iris

        # Pre-compute alignment templates
        self._fas_size = config.fas_input_size     # (256, 256)
        self._fr_size = config.fr_input_size       # (112, 112)
        self._fas_template = self._scale_template(self._fas_size)
        self._fr_template = _ARCFACE_TEMPLATE_112.copy()

        # FAS crop strategy: "align" (similarity transform) or "bbox" (tight crop)
        self._fas_crop_mode = getattr(config, "fas_crop_mode", "align")
        self._fas_bbox_scale = getattr(config, "fas_bbox_scale", 1.1)
        self.logger.info(
            "FAS crop mode: %s (bbox_scale=%.2f)",
            self._fas_crop_mode, self._fas_bbox_scale,
        )

        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        """Khoi tao MediaPipe FaceLandmarker (Tasks API)."""
        import mediapipe as mp

        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}\n"
                f"Download from: https://storage.googleapis.com/mediapipe-models/"
                f"face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )

        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(model_path),
        )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=self.config.max_faces,
            min_face_detection_confidence=self.config.confidence_threshold,
            min_face_presence_confidence=self.config.confidence_threshold,
            min_tracking_confidence=self.config.confidence_threshold,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.logger.info(
            "MediaPipe FaceLandmarker (Tasks API) initialized "
            "(max_faces=%d, conf=%.2f, model=%s)",
            self.config.max_faces, self.config.confidence_threshold,
            model_path.name,
        )

    @staticmethod
    def _scale_template(target_size: Tuple[int, int]) -> np.ndarray:
        """Scale ArcFace 112x112 template len target_size."""
        sx = target_size[0] / 112.0
        sy = target_size[1] / 112.0
        t = _ARCFACE_TEMPLATE_112.copy()
        t[:, 0] *= sx
        t[:, 1] *= sy
        return t

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def warmup(self, dummy_frame: Optional[np.ndarray] = None) -> None:
        """
        Warmup MediaPipe bang 1 frame gia.
        FaceLandmarker can 1-2 frame dau de khoi tao TFLite interpreter.
        """
        import mediapipe as mp

        self.logger.info("Warming up MediaPipe tracker...")
        if dummy_frame is None:
            dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(dummy_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        for _ in range(3):
            self._landmarker.detect(mp_image)

        self.logger.info("Warmup complete.")

    # ------------------------------------------------------------------
    # Main API: detect()
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces trong 1 frame, tra ve List[FaceDetection] day du.

        Args:
            frame: BGR (H, W, 3) uint8

        Returns:
            List[FaceDetection] — moi face co:
              aligned_face_fas (256x256), aligned_face_fr (112x112),
              blur_score, yaw, pitch, roll, ear_left, ear_right,
              bbox, landmarks_5pt, landmarks_468
        """
        import mediapipe as mp

        h, w = frame.shape[:2]
        ts = time.monotonic()

        # --- Step 1: MediaPipe FaceLandmarker ---
        with Timer("trk_mediapipe") as t_mp:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            if self.latency_tracker:
                self.latency_tracker.record("trk_mediapipe", t_mp.elapsed_ms)
            return []

        # --- Step 2: Process tung face ---
        detections: List[FaceDetection] = []

        with Timer("trk_process") as t_proc:
            for idx, face_lms in enumerate(result.face_landmarks):
                if idx >= self.config.max_faces:
                    break

                det = self._process_one_face(frame, face_lms, w, h, idx, ts)
                if det is not None:
                    detections.append(det)

        # --- Latency ---
        total_ms = t_mp.elapsed_ms + t_proc.elapsed_ms
        if self.latency_tracker:
            self.latency_tracker.record("trk_mediapipe", t_mp.elapsed_ms)
            self.latency_tracker.record("trk_process", t_proc.elapsed_ms)
            self.latency_tracker.record("trk_total", total_ms)

        self.logger.debug(
            "Tracked %d faces in %.1fms (mp=%.1f proc=%.1f)",
            len(detections), total_ms, t_mp.elapsed_ms, t_proc.elapsed_ms,
        )

        return detections

    # ------------------------------------------------------------------
    # Process 1 face
    # ------------------------------------------------------------------

    def _process_one_face(
        self,
        frame: np.ndarray,
        face_lms: list,
        frame_w: int,
        frame_h: int,
        idx: int,
        timestamp: float,
    ) -> Optional[FaceDetection]:
        """
        Xu ly 1 face tu MediaPipe landmarks -> FaceDetection.

        Args:
            face_lms: List[NormalizedLandmark] — output cua FaceLandmarker
                      Moi landmark co .x, .y, .z (normalized 0-1)
        """

        # --- 2a. Parse landmarks thanh numpy (N, 3) normalized ---
        landmarks_all = np.array(
            [[lm.x, lm.y, lm.z] for lm in face_lms],
            dtype=np.float32,
        )
        # FaceLandmarker tra ve 478 landmarks (468 mesh + 10 iris)
        # Chi lay 468 diem dau cho landmarks_468 (contract voi data_models)
        n_total = len(landmarks_all)
        landmarks_468 = landmarks_all[:468] if n_total >= 468 else landmarks_all

        # --- 2b. BBox tu convex hull cua tat ca landmarks ---
        px = landmarks_all[:, 0] * frame_w  # pixel x
        py = landmarks_all[:, 1] * frame_h  # pixel y
        x1, x2 = float(np.min(px)), float(np.max(px))
        y1, y2 = float(np.min(py)), float(np.max(py))

        # Them margin 10%
        bw, bh = x2 - x1, y2 - y1
        margin = 0.1
        x1 = max(0.0, x1 - bw * margin)
        y1 = max(0.0, y1 - bh * margin)
        x2 = min(float(frame_w), x2 + bw * margin)
        y2 = min(float(frame_h), y2 + bh * margin)

        # Filter min face size
        if (x2 - x1) < self.config.min_face_size or (y2 - y1) < self.config.min_face_size:
            return None

        bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=1.0)

        # --- 2c. 5-point landmarks (pixel coords) ---
        five_pts = self._extract_5pt(landmarks_all, frame_w, frame_h)

        # --- 2d. Head Pose ---
        yaw, pitch, roll = self._estimate_head_pose(landmarks_468, frame_w, frame_h)

        # --- 2e. Alignment: 2 crops ---
        # FAS crop: "bbox" (tight RetinaFace-style) hoac "align" (similarity transform)
        if self._fas_crop_mode == "bbox":
            aligned_fas = self._bbox_crop(
                frame, landmarks_all, frame_w, frame_h,
                self._fas_size, self._fas_bbox_scale,
            )
        else:
            aligned_fas = self._align_face(frame, five_pts, self._fas_size, self._fas_template)

        # FR crop: LUON dung similarity transform (ArcFace yeu cau)
        aligned_fr = self._align_face(frame, five_pts, self._fr_size, self._fr_template)

        # --- 2f. Blur Score (tren FAS crop — la crop chinh) ---
        blur = self._compute_blur(aligned_fas)

        # --- 2g. EAR ---
        ear_l = self._compute_ear(landmarks_468, _LEFT_EYE_EAR_IDX)
        ear_r = self._compute_ear(landmarks_468, _RIGHT_EYE_EAR_IDX)

        return FaceDetection(
            bbox=bbox,
            landmarks_5pt=five_pts,
            landmarks_468=landmarks_468,
            aligned_face_fas=aligned_fas,
            aligned_face_fr=aligned_fr,
            blur_score=blur,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            ear_left=ear_l,
            ear_right=ear_r,
            detection_idx=idx,
            timestamp=timestamp,
        )

    # ------------------------------------------------------------------
    # 5-Point Landmark Extraction
    # ------------------------------------------------------------------

    def _extract_5pt(
        self,
        landmarks: np.ndarray,
        w: int,
        h: int,
    ) -> np.ndarray:
        """
        Lay 5 diem ArcFace-style tu MediaPipe landmarks.

        Order: [left_eye, right_eye, nose, left_mouth, right_mouth]
        Tra ve: (5, 2) pixel coordinates.

        Neu co iris refinement (index 468-477): dung tam mat chinh xac hon.
        Neu khong: dung goc mat ngoai (263, 33).
        """
        n_lm = len(landmarks)

        if n_lm >= 478 and self._use_iris:
            le_idx, re_idx = _MP_LEFT_EYE_CENTER, _MP_RIGHT_EYE_CENTER
        else:
            le_idx, re_idx = _MP_LEFT_EYE_FALLBACK, _MP_RIGHT_EYE_FALLBACK

        indices = [le_idx, re_idx, _MP_NOSE_TIP, _MP_LEFT_MOUTH, _MP_RIGHT_MOUTH]
        pts = np.array(
            [[landmarks[i, 0] * w, landmarks[i, 1] * h] for i in indices],
            dtype=np.float32,
        )
        return pts

    # ------------------------------------------------------------------
    # Face Alignment (Similarity Transform)
    # ------------------------------------------------------------------

    @staticmethod
    def _align_face(
        frame: np.ndarray,
        src_pts: np.ndarray,
        target_size: Tuple[int, int],
        dst_pts: np.ndarray,
    ) -> np.ndarray:
        """
        Similarity Transform (4 DOF): rotation + uniform scale + translation.

        Args:
            frame:       BGR full frame
            src_pts:     (5, 2) detected 5-point landmarks (pixel)
            target_size: (W, H) output crop size
            dst_pts:     (5, 2) template landmarks cho target_size

        Returns:
            Aligned face (H, W, 3) BGR uint8
        """
        M, _ = cv2.estimateAffinePartial2D(
            src_pts.reshape(1, -1, 2),
            dst_pts.reshape(1, -1, 2),
            method=cv2.LMEDS,
        )

        if M is None:
            M = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])

        aligned = cv2.warpAffine(
            frame, M, target_size,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned

    # ------------------------------------------------------------------
    # Bbox Crop (RetinaFace-style, khong rotation correction)
    # ------------------------------------------------------------------

    @staticmethod
    def _bbox_crop(
        frame: np.ndarray,
        landmarks: np.ndarray,
        frame_w: int,
        frame_h: int,
        target_size: Tuple[int, int],
        scale: float = 1.1,
    ) -> np.ndarray:
        """
        RetinaFace-style bbox crop tu MediaPipe landmarks.

        KHONG rotation correction — giu orientation goc giong RetinaFace.
        Dung core landmarks (mat, mui, mieng, tran, cam) de tinh bbox,
        KHONG dung toan bo 478 diem (jawline extreme, ears lam bbox qua lon).

        Khi face sat bien frame: PAD bang border replication de giu square.

        Args:
            frame:       BGR full frame (H, W, 3)
            landmarks:   (N, 3) normalized landmarks 0-1
            frame_w, frame_h: Frame dimensions (pixels)
            target_size: (W, H) output, e.g. (256, 256)
            scale:       Bbox margin (1.0=tight, 1.3=loose)

        Returns:
            (target_H, target_W, 3) BGR uint8
        """
        n_lm = len(landmarks)

        # --- Bbox tu core landmarks (giong RetinaFace detection box) ---
        core_idx = [i for i in _BBOX_CORE_LANDMARKS if i < n_lm]
        if len(core_idx) < 4:
            core_idx = list(range(min(n_lm, 468)))

        core_lm = landmarks[core_idx]
        px = core_lm[:, 0] * frame_w
        py = core_lm[:, 1] * frame_h

        x1, x2 = float(px.min()), float(px.max())
        y1, y2 = float(py.min()), float(py.max())

        # --- Square crop + scale ---
        bw = x2 - x1
        bh = y2 - y1
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        half = max(bw, bh) * scale / 2.0

        crop_x1 = cx - half
        crop_y1 = cy - half
        crop_x2 = cx + half
        crop_y2 = cy + half

        # --- Padding khi sat bien (giu square) ---
        pad_left = max(0, int(-crop_x1))
        pad_top = max(0, int(-crop_y1))
        pad_right = max(0, int(crop_x2 - frame_w))
        pad_bottom = max(0, int(crop_y2 - frame_h))

        ix1 = int(max(0, crop_x1))
        iy1 = int(max(0, crop_y1))
        ix2 = int(min(frame_w, crop_x2))
        iy2 = int(min(frame_h, crop_y2))

        # Safety
        if ix2 - ix1 < 10 or iy2 - iy1 < 10:
            s = min(frame_w, frame_h) // 2
            ix1 = max(0, frame_w // 2 - s)
            iy1 = max(0, frame_h // 2 - s)
            ix2 = min(frame_w, frame_w // 2 + s)
            iy2 = min(frame_h, frame_h // 2 + s)
            pad_left = pad_top = pad_right = pad_bottom = 0

        crop = frame[iy1:iy2, ix1:ix2]

        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            crop = cv2.copyMakeBorder(
                crop,
                pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_REPLICATE,
            )

        # Resize (INTER_AREA cho downscale, INTER_LINEAR cho upscale)
        ch, cw = crop.shape[:2]
        tw, th = target_size
        interp = cv2.INTER_AREA if (cw > tw or ch > th) else cv2.INTER_LINEAR
        resized = cv2.resize(crop, target_size, interpolation=interp)

        return resized

    # ------------------------------------------------------------------
    # Head Pose Estimation (solvePnP)
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_head_pose(
        landmarks: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[float, float, float]:
        """
        Uoc luong Yaw, Pitch, Roll tu 6 landmark dac trung.

        Su dung Perspective-n-Point (PnP) voi camera intrinsic gia dinh.

        Args:
            landmarks: (468+, 3) normalized 0-1
            frame_w, frame_h: kich thuoc frame goc (pixel)

        Returns:
            (yaw, pitch, roll) tinh bang do.
        """
        img_pts = np.array(
            [
                [landmarks[i, 0] * frame_w, landmarks[i, 1] * frame_h]
                for i in _POSE_LANDMARK_IDX
            ],
            dtype=np.float64,
        )

        focal = float(frame_w)
        cx, cy = frame_w / 2.0, frame_h / 2.0
        cam_matrix = np.array(
            [[focal, 0, cx], [0, focal, cy], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            _MODEL_POINTS_3D, img_pts, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)

        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        singular = sy < 1e-6
        if not singular:
            pitch = math.atan2(rmat[2, 1], rmat[2, 2])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = math.atan2(rmat[1, 0], rmat[0, 0])
        else:
            pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = 0.0

        # Đổi ra độ (degrees)
        yaw_deg = math.degrees(yaw)
        pitch_deg = math.degrees(pitch)
        roll_deg = math.degrees(roll)

        # --- CHUẨN HÓA GÓC (Khắc phục lỗi ngược trục Z của OpenCV) ---
        if pitch_deg > 90:
            pitch_deg -= 180
        elif pitch_deg < -90:
            pitch_deg += 180

        if yaw_deg > 90:
            yaw_deg -= 180
        elif yaw_deg < -90:
            yaw_deg += 180

        if roll_deg > 90:
            roll_deg -= 180
        elif roll_deg < -90:
            roll_deg += 180
        # -------------------------------------------------------------

        return yaw_deg, pitch_deg, roll_deg

    # ------------------------------------------------------------------
    # Blur Score
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_blur(image: np.ndarray, ksize: int = 3) -> float:
        """
        Variance of Laplacian — do net anh.

        Cao = anh net (nhieu edge), Thap = anh mo (print/replay attack).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        return float(np.var(lap))

    # ------------------------------------------------------------------
    # Eye Aspect Ratio (EAR)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ear(landmarks: np.ndarray, eye_idx: Sequence[int]) -> float:
        """
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

        Dung de detect blink:
          Mo binh thuong: EAR ~ 0.25-0.35
          Nhap mat:       EAR < 0.20

        Args:
            landmarks: (468, 3) normalized
            eye_idx:   6 indices [p1..p6] quanh mat

        Returns:
            EAR (float)
        """
        pts = landmarks[eye_idx, :2]  # (6, 2) chi dung x, y
        p1, p2, p3, p4, p5, p6 = pts

        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        h = np.linalg.norm(p1 - p4)

        if h < 1e-6:
            return 0.0
        return float((v1 + v2) / (2.0 * h))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Giai phong tai nguyen MediaPipe."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __del__(self):
        self.close()


# ============================================================================
# Factory Function
# ============================================================================

def create_tracker(
    config: DetectorConfig,
    device_config: Optional[DeviceConfig] = None,
    latency_tracker: Optional[LatencyTracker] = None,
) -> MediaPipeFaceTracker:
    """
    Factory — tao face tracker.

    Args:
        config:         DetectorConfig tu pipeline_config.yaml
        device_config:  DeviceConfig (khong dung cho MediaPipe, reserved)
        latency_tracker: Optional shared tracker

    Returns:
        MediaPipeFaceTracker instance
    """
    return MediaPipeFaceTracker(config, latency_tracker)
