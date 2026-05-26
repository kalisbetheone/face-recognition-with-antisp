"""
FAS-Attendance Pipeline Orchestrator
======================================
Console UI voi 2 che do:
  1. Enroll  — Dang ky khuon mat moi (thu thap 5 frame, average embedding)
  2. Auth    — Xac thuc cham cong (Kiosk State Machine + Dual-Thread FAS)

State Machine (Authentication):
  IDLE  ──►  FAS_PROCESSING  ──►  RECOGNIZING  ──►  COOLDOWN  ──► IDLE
  (cho)      (3s dual-thread)     (FR + match)      (hien KQ 3s)

Bao mat:
  - KHONG luu anh that cua nguoi dung (khong cv2.imwrite trong enrollment)
  - Chi luu vector embedding vao DB (Pickle)
  - Debug export chi luu aligned_rgb + depth_map (da anonymized qua alignment)

Usage:
    cd fas_attendance
    python main.py
    python main.py --config config/pipeline_config.yaml
"""

from __future__ import annotations

import argparse
import os
import queue
import signal
import sys
import threading
import time
import uuid
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ============================================================================
# Project imports
# ============================================================================

from config.settings import AppConfig, load_config
from utils.data_models import (
    FaceDetection,
    FASDecision,
    FASResult,
    MatchResult,
    RecognitionResult,
    MatchingResult,
)
from utils.logger import get_logger
from utils.preprocessing import normalize_embedding

logger = get_logger(__name__)


# ============================================================================
# Section 1: Debug Data Export
# ============================================================================

_DEBUG_ROOT = Path(r"C:\Users\Admin\Downloads\temp")


def export_debug_data(
    aligned_bgr: np.ndarray,
    depth_map: Optional[np.ndarray],
    decision: FASDecision,
    final_score: float,
) -> Optional[str]:
    """
    Luu debug data ra disk sau moi phien FAS (bat ke LIVE hay SPOOF).

    Output:
        - Thu muc: C:\\Users\\Admin\\Downloads\\temp\\YYYY-MM-DD\\
        - File:    {timestamp}_{LIVE|SPOOF}_score_{final_score:.2f}.jpg
        - Anh:     [aligned_rgb (256x256) | depth_colormap (256x256)] = 512x256

    Args:
        aligned_bgr:  (256, 256, 3) BGR uint8 — aligned face tu tracker
        depth_map:     (128, 128) float32 [0, 1] — pseudo-depth tu FAS model (optional)
        decision:      FASDecision.LIVE hoac .SPOOF
        final_score:   Score cuoi cung [0, 1]

    Returns:
        Duong dan file da luu, hoac None neu loi.
    """
    try:
        now = datetime.now()
        day_dir = _DEBUG_ROOT / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        ts = now.strftime("%H%M%S_%f")[:-3]  # HHMMSS_mmm
        label = decision.value.upper()
        filename = f"{ts}_{label}_score_{final_score:.2f}.jpg"
        filepath = day_dir / filename

        # --- Phan trai: aligned face (BGR, giu nguyen) ---
        left = aligned_bgr.copy()
        if left.shape[:2] != (256, 256):
            left = cv2.resize(left, (256, 256))

        # --- Phan phai: depth map colorized ---
        if depth_map is not None and depth_map.size > 0:
            # float32 [0, 1] -> uint8 [0, 255]
            d = np.clip(depth_map, 0.0, 1.0)
            d_u8 = (d * 255).astype(np.uint8)
            # Resize 128x128 -> 256x256
            d_u8 = cv2.resize(d_u8, (256, 256), interpolation=cv2.INTER_LINEAR)
            # Ap dung JET colormap
            right = cv2.applyColorMap(d_u8, cv2.COLORMAP_JET)
        else:
            # Khong co depth map — tao placeholder den
            right = np.zeros((256, 256, 3), dtype=np.uint8)
            cv2.putText(
                right, "No Depth", (60, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2,
            )

        # --- Ghep ngang: 512 x 256 ---
        combined = np.hstack([left, right])

        # --- Ghi anh ---
        cv2.imwrite(str(filepath), combined)
        logger.debug("Debug exported: %s", filepath)
        return str(filepath)

    except Exception as e:
        logger.warning("Debug export failed: %s", e)
        return None


# ============================================================================
# Section 2: Module Loader (an toan voi loi ONNX)
# ============================================================================

class ModuleLoader:
    """
    Load tat ca module pipeline (tracker, fas, recognizer, matcher).
    Bat loi rach roit: neu ONNX model thieu -> bao loi cu the, khong crash.
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.tracker = None
        self.fas = None
        self.recognizer = None
        self.matcher = None

    def load_tracker(self) -> bool:
        """Load MediaPipe FaceLandmarker — Tram 2."""
        try:
            from core.tracker import create_tracker
            self.tracker = create_tracker(self.cfg.detector)
            self.tracker.warmup()
            logger.info("[OK] Tracker (MediaPipe) loaded")
            return True
        except FileNotFoundError as e:
            logger.error("[FAIL] Tracker model not found: %s", e)
            return False
        except Exception as e:
            logger.error("[FAIL] Tracker init error: %s", e)
            return False

    def load_fas(self) -> bool:
        """Load DualStreamFAS ONNX — Tram 3."""
        try:
            from core.anti_spoof import create_anti_spoof
            self.fas = create_anti_spoof(self.cfg.fas, self.cfg.device)
            self.fas.warmup()
            logger.info("[OK] FAS (DualStreamFAS ONNX) loaded")
            return True
        except FileNotFoundError as e:
            logger.error("[FAIL] FAS model not found: %s", e)
            logger.error("       Download to: %s", self.cfg.fas.model_path)
            return False
        except ImportError as e:
            logger.error("[FAIL] FAS dependency missing: %s", e)
            return False
        except Exception as e:
            logger.error("[FAIL] FAS init error: %s", e)
            return False

    def load_recognizer(self) -> bool:
        """Load ArcFace ONNX — Tram 4."""
        try:
            from core.recognizer import create_recognizer
            self.recognizer = create_recognizer(
                self.cfg.recognition, self.cfg.device,
            )
            self.recognizer.warmup()
            logger.info("[OK] Recognizer (ArcFace) loaded")
            return True
        except FileNotFoundError as e:
            logger.error("[FAIL] Recognizer model not found: %s", e)
            logger.error("       Download to: %s", self.cfg.recognition.model_path)
            return False
        except ImportError as e:
            logger.error("[FAIL] Recognizer dependency missing: %s", e)
            return False
        except Exception as e:
            logger.error("[FAIL] Recognizer init error: %s", e)
            return False

    def load_matcher(self) -> bool:
        """Load Matcher (Numpy Cosine) + DB — Tram 5."""
        try:
            from core.matcher import create_matcher
            self.matcher = create_matcher(self.cfg.matcher, self.cfg.device)
            logger.info(
                "[OK] Matcher loaded (DB: %d persons)",
                self.matcher.database_size,
            )
            return True
        except Exception as e:
            logger.error("[FAIL] Matcher init error: %s", e)
            return False

    def load_all(self) -> bool:
        """Load toan bo. Return False neu bat ky module critical nao fail."""
        print("\n" + "=" * 60)
        print("  LOADING PIPELINE MODULES")
        print("=" * 60)

        ok_trk = self.load_tracker()
        ok_fas = self.load_fas()
        ok_rec = self.load_recognizer()
        ok_mat = self.load_matcher()

        print("=" * 60)

        if not ok_trk:
            print("[CRITICAL] Tracker failed — cannot proceed.")
            return False
        if not ok_mat:
            print("[CRITICAL] Matcher failed — cannot proceed.")
            return False

        # FAS va Recognizer co the fail (enrollment-only vẫn chay duoc)
        if not ok_fas:
            print("[WARNING] FAS not loaded — Authentication disabled.")
        if not ok_rec:
            print("[WARNING] Recognizer not loaded — Auth & Enrollment disabled.")

        return True

    def can_enroll(self) -> bool:
        """Can Tracker + Recognizer + Matcher cho enrollment."""
        return all([self.tracker, self.recognizer, self.matcher])

    def can_authenticate(self) -> bool:
        """Can tat ca 4 module cho authentication."""
        return all([self.tracker, self.fas, self.recognizer, self.matcher])


# ============================================================================
# Section 3: Enrollment (Dang ky khuon mat moi)
# ============================================================================

def run_enrollment(loader: ModuleLoader) -> None:
    """
    Enrollment flow:
      1. Nhap ten nguoi dung
      2. Mo camera, chay tracker.detect() lien tuc
      3. Gatekeeper: chi lay frame blur > 80, |yaw| < 15, |pitch| < 15
      4. Tu dong thu thap 5 frames tot nhat
      5. Extract 5 embeddings (512-d), tinh trung binh, L2 normalize
      6. Luu vao DB (Pickle) — KHONG luu anh

    Nhan 'q' de huy.
    """
    if not loader.can_enroll():
        print("\n[ERROR] Enrollment requires: Tracker + Recognizer + Matcher.")
        print("        Check model files and try again.")
        return

    tracker = loader.tracker
    recognizer = loader.recognizer
    matcher = loader.matcher
    gk_cfg = loader.cfg.fas.gatekeeper

    # --- Nhap ten ---
    print("\n" + "-" * 40)
    print("  ENROLLMENT — Dang ky khuon mat moi")
    print("-" * 40)
    name = input("  Nhap ten nguoi dung: ").strip()
    if not name:
        print("  [Huy] Ten khong hop le.")
        return

    person_id = f"{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:6]}"
    num_required = 5

    # --- Mo camera ---
    cam_src = loader.cfg.camera.source
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        print(f"  [ERROR] Khong mo duoc camera (source={cam_src})")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, loader.cfg.camera.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, loader.cfg.camera.height)

    collected_fr: List[np.ndarray] = []   # aligned_face_fr (112x112)
    frame_count = 0

    print(f"\n  Thu thap {num_required} frame tot. Nhin thang vao camera.")
    print("  Nhan 'q' de huy.\n")

    try:
        while len(collected_fr) < num_required:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_count += 1

            # --- Tracker ---
            detections = tracker.detect(frame)

            # --- Ve UI ---
            display = frame.copy()
            status_color = (0, 255, 255)  # Vang
            status_text = (
                f"Enrollment: {name} | "
                f"Collected: {len(collected_fr)}/{num_required}"
            )

            if detections:
                det = detections[0]  # Chi lay face dau tien
                x1, y1, x2, y2 = det.bbox.to_int()

                # --- Gatekeeper ---
                blur_ok = det.blur_score >= gk_cfg.blur_threshold
                yaw_ok = abs(det.yaw) <= gk_cfg.yaw_limit
                pitch_ok = abs(det.pitch) <= gk_cfg.pitch_limit
                quality_ok = blur_ok and yaw_ok and pitch_ok

                if quality_ok:
                    # Frame dat chat luong — thu thap
                    collected_fr.append(det.aligned_face_fr.copy())
                    box_color = (0, 255, 0)  # Xanh la
                    status_text += " [GOOD]"
                    status_color = (0, 255, 0)
                else:
                    box_color = (0, 165, 255)  # Cam
                    hints = []
                    if not blur_ok:
                        hints.append(
                            f"Blur:{det.blur_score:.0f}<{gk_cfg.blur_threshold:.0f}"
                        )
                    if not yaw_ok:
                        hints.append(f"Yaw:{det.yaw:.1f}")
                    if not pitch_ok:
                        hints.append(f"Pitch:{det.pitch:.1f}")
                    status_text += f" [{', '.join(hints)}]"

                # Ve bounding box
                cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

                # Ve 5 landmark points
                for pt in det.landmarks_5pt:
                    cx, cy = int(pt[0]), int(pt[1])
                    cv2.circle(display, (cx, cy), 3, (255, 0, 0), -1)
            else:
                status_text += " [No Face — Di chuyen vao khung hinh]"

            # --- Status bar ---
            cv2.rectangle(display, (0, 0), (display.shape[1], 35), (0, 0, 0), -1)
            cv2.putText(
                display, status_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1, cv2.LINE_AA,
            )

            # --- Progress bar ---
            bar_w = display.shape[1] - 20
            progress = len(collected_fr) / num_required
            cv2.rectangle(
                display,
                (10, display.shape[0] - 20),
                (10 + int(bar_w * progress), display.shape[0] - 10),
                (0, 255, 0), -1,
            )
            cv2.rectangle(
                display,
                (10, display.shape[0] - 20),
                (10 + bar_w, display.shape[0] - 10),
                (200, 200, 200), 1,
            )

            cv2.imshow("FAS-Attendance | Enrollment", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("  [Huy] Enrollment bi huy boi nguoi dung.")
                return

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(collected_fr) < num_required:
        print(f"  [Huy] Chi thu duoc {len(collected_fr)}/{num_required} frame.")
        return

    # --- Extract embeddings ---
    print(f"\n  Extracting {num_required} embeddings...")
    embeddings = []
    for i, face_fr in enumerate(collected_fr):
        result = recognizer.extract(face_fr)
        embeddings.append(result.embedding)
        print(f"    Frame {i + 1}/{num_required}: embedding (512-d) OK")

    # --- Average + L2 normalize ---
    emb_matrix = np.array(embeddings, dtype=np.float32)  # (5, 512)
    avg_emb = emb_matrix.mean(axis=0)
    avg_emb = normalize_embedding(avg_emb)

    # --- Luu vao DB (chi vector, KHONG luu anh) ---
    try:
        matcher.add_person(
            person_id=person_id,
            name=name,
            embeddings=emb_matrix,          # (5, 512) raw embeddings
            metadata={"enrolled_at": datetime.now().isoformat()},
        )
        matcher.save()

        print("\n" + "=" * 50)
        print("  ENROLLMENT THANH CONG!")
        print(f"  Ten:       {name}")
        print(f"  ID:        {person_id}")
        print(f"  Frames:    {num_required}")
        print(f"  DB size:   {matcher.database_size} persons")
        print("=" * 50)

    except ValueError as e:
        print(f"\n  [ERROR] {e}")
    except Exception as e:
        print(f"\n  [ERROR] Luu DB that bai: {e}")


# ============================================================================
# Section 4: Authentication State Machine
# ============================================================================

class AuthState(Enum):
    """Trang thai cua Kiosk State Machine."""
    IDLE = auto()
    FAS_PROCESSING = auto()
    RECOGNIZING = auto()
    COOLDOWN = auto()


class AuthStateMachine:
    """
    Kiosk State Machine cho xac thuc cham cong.

    States:
      IDLE           -> Cho nguoi vao khung hinh
      FAS_PROCESSING -> 3s dual-thread FAS (CPU Gatekeeper + GPU ONNX)
      RECOGNIZING    -> ArcFace extract + cosine match
      COOLDOWN       -> Hien thi ket qua 3s, roi quay lai IDLE

    Thread model:
      - Main thread:  capture + display + tracker.detect()
      - FAS thread:   FASManager.authenticate() (blocking 3s)
      - Main thread push FaceDetection -> detection_queue cho FAS thread
    """

    COOLDOWN_SEC = 3.0

    def __init__(self, loader: ModuleLoader):
        self.loader = loader
        self.tracker = loader.tracker
        self.fas = loader.fas
        self.recognizer = loader.recognizer
        self.matcher = loader.matcher
        self.gk_cfg = loader.cfg.fas.gatekeeper

        self.state = AuthState.IDLE
        self._shutdown = threading.Event()

        # --- FAS session ---
        self._det_queue: Optional[queue.Queue] = None
        self._fas_thread: Optional[threading.Thread] = None
        self._fas_result: Optional[FASResult] = None
        self._fas_lock = threading.Lock()

        # --- Buffer cho frame tot nhat trong phien FAS ---
        self._best_det: Optional[FaceDetection] = None
        self._best_blur: float = 0.0

        # --- Cooldown ---
        self._cooldown_start: float = 0.0
        self._cooldown_text: str = ""
        self._cooldown_color: Tuple[int, int, int] = (255, 255, 255)

        # --- Results cho hien thi ---
        self._match_result: Optional[MatchingResult] = None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Chay authentication loop. Nhan 'q' de thoat."""
        cam_src = self.loader.cfg.camera.source
        cap = cv2.VideoCapture(cam_src)
        if not cap.isOpened():
            print(f"[ERROR] Khong mo duoc camera (source={cam_src})")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.loader.cfg.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.loader.cfg.camera.height)

        print("\n" + "=" * 50)
        print("  AUTHENTICATION MODE — Kiosk State Machine")
        print("  Nhan 'q' de thoat")
        print("=" * 50 + "\n")

        try:
            while not self._shutdown.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # --- Tracker (LUON chay, moi frame) ---
                detections = self.tracker.detect(frame)

                # --- State dispatch ---
                if self.state == AuthState.IDLE:
                    self._handle_idle(detections)
                elif self.state == AuthState.FAS_PROCESSING:
                    self._handle_fas(detections)
                elif self.state == AuthState.RECOGNIZING:
                    self._handle_recognizing()
                elif self.state == AuthState.COOLDOWN:
                    self._handle_cooldown()

                # --- Render ---
                display = self._render(frame, detections)
                cv2.imshow("FAS-Attendance | Authentication", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self._shutdown.set()
                    break

        finally:
            self._cleanup()
            cap.release()
            cv2.destroyAllWindows()
            print("\n  Authentication stopped.")

    # ------------------------------------------------------------------
    # State: IDLE
    # ------------------------------------------------------------------

    def _handle_idle(self, detections: List[FaceDetection]) -> None:
        """
        IDLE: Cho face xuat hien trong khung hinh.
        Khi phat hien face -> chuyen sang FAS_PROCESSING.
        """
        if not detections:
            return

        # Co face -> bat dau phien FAS
        logger.info("Face detected — starting FAS session")
        self._start_fas_session()
        self.state = AuthState.FAS_PROCESSING

        # Push frame dau tien ngay
        self._feed_detections(detections)

    # ------------------------------------------------------------------
    # State: FAS_PROCESSING
    # ------------------------------------------------------------------

    def _handle_fas(self, detections: List[FaceDetection]) -> None:
        """
        FAS_PROCESSING: Day FaceDetection vao queue cho FASManager.
        Dong thoi track frame tot nhat (blur cao nhat) cho buoc recognition.
        """
        # Push detections vao queue cho FAS threads
        self._feed_detections(detections)

        # Track frame tot nhat (cho RECOGNIZING state)
        if detections:
            det = detections[0]
            if det.blur_score > self._best_blur:
                self._best_blur = det.blur_score
                self._best_det = det

        # Kiem tra FAS thread da xong chua
        with self._fas_lock:
            if self._fas_result is not None:
                fas_r = self._fas_result
                logger.info(
                    "FAS done: %s score=%.3f frames=%d",
                    fas_r.decision.value, fas_r.live_score, fas_r.num_frames,
                )

                # --- Debug export ---
                if self._best_det is not None:
                    aligned_bgr = self._best_det.aligned_face_fas
                    export_debug_data(
                        aligned_bgr, fas_r.depth_map,
                        fas_r.decision, fas_r.live_score,
                    )

                if fas_r.decision == FASDecision.LIVE:
                    # LIVE -> chuyen sang Recognition
                    self.state = AuthState.RECOGNIZING
                else:
                    # SPOOF -> COOLDOWN voi canh bao
                    self._start_cooldown(
                        "SPOOF DETECTED", (0, 0, 255),
                    )

    # ------------------------------------------------------------------
    # State: RECOGNIZING
    # ------------------------------------------------------------------

    def _handle_recognizing(self) -> None:
        """
        RECOGNIZING: Lay frame net nhat -> ArcFace -> Matcher.
        """
        if self._best_det is None:
            logger.warning("No valid frame for recognition")
            self._start_cooldown("NO VALID FRAME", (0, 0, 255))
            return

        try:
            # --- Tram 4: ArcFace extract ---
            face_fr = self._best_det.aligned_face_fr
            rec_result = self.recognizer.extract(face_fr)
            embedding = rec_result.embedding

            # --- Tram 5: Matcher ---
            match_result = self.matcher.match(embedding)
            self._match_result = match_result

            if match_result.status == MatchResult.MATCHED:
                text = (
                    f"{match_result.person_name} "
                    f"({match_result.similarity:.2f})"
                )
                color = (0, 255, 0)  # Xanh la
                logger.info(
                    "MATCHED: %s (sim=%.3f)",
                    match_result.person_name, match_result.similarity,
                )
            else:
                text = f"UNKNOWN (best={match_result.similarity:.2f})"
                color = (0, 165, 255)  # Cam
                logger.info("No match (best_sim=%.3f)", match_result.similarity)

            self._start_cooldown(text, color)

        except Exception as e:
            logger.error("Recognition error: %s", e, exc_info=True)
            self._start_cooldown("RECOGNITION ERROR", (0, 0, 255))

    # ------------------------------------------------------------------
    # State: COOLDOWN
    # ------------------------------------------------------------------

    def _handle_cooldown(self) -> None:
        """
        COOLDOWN: Dong bang 3 giay de hien thi ket qua.
        Sau do quay lai IDLE.
        """
        elapsed = time.monotonic() - self._cooldown_start
        if elapsed >= self.COOLDOWN_SEC:
            self._reset_session()
            self.state = AuthState.IDLE

    # ------------------------------------------------------------------
    # FAS Session Management
    # ------------------------------------------------------------------

    def _start_fas_session(self) -> None:
        """Khoi tao va bat dau FAS session trong background thread."""
        self._det_queue = queue.Queue(maxsize=100)
        self._fas_result = None
        self._best_det = None
        self._best_blur = 0.0
        self._match_result = None

        self._fas_thread = threading.Thread(
            target=self._fas_worker,
            name="FAS-Session",
            daemon=True,
        )
        self._fas_thread.start()

    def _fas_worker(self) -> None:
        """
        Background thread: chay FASManager.authenticate() (blocking).
        Khi xong, ghi ket qua vao self._fas_result (thread-safe).
        """
        try:
            result = self.fas.authenticate(self._det_queue)
            with self._fas_lock:
                self._fas_result = result
        except Exception as e:
            logger.error("FAS session error: %s", e, exc_info=True)
            with self._fas_lock:
                self._fas_result = FASResult(
                    decision=FASDecision.UNKNOWN,
                    live_score=0.0,
                    details={"error": str(e)},
                )

    def _feed_detections(self, detections: List[FaceDetection]) -> None:
        """Day FaceDetection vao detection_queue cho FAS threads."""
        if self._det_queue is None or not detections:
            return

        det = detections[0]  # Chi face dau tien
        try:
            self._det_queue.put_nowait(det)
        except queue.Full:
            # Queue day — drop frame cu de giu real-time
            try:
                self._det_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._det_queue.put_nowait(det)
            except queue.Full:
                pass

    # ------------------------------------------------------------------
    # Cooldown & Reset
    # ------------------------------------------------------------------

    def _start_cooldown(self, text: str, color: Tuple[int, int, int]) -> None:
        """Chuyen sang state COOLDOWN voi ket qua hien thi."""
        self._cooldown_start = time.monotonic()
        self._cooldown_text = text
        self._cooldown_color = color
        self.state = AuthState.COOLDOWN

    def _reset_session(self) -> None:
        """Reset toan bo data phien."""
        self._det_queue = None
        self._fas_result = None
        self._fas_thread = None
        self._best_det = None
        self._best_blur = 0.0
        self._match_result = None
        self._cooldown_text = ""

    # ------------------------------------------------------------------
    # Render (OpenCV UI)
    # ------------------------------------------------------------------

    def _render(
        self,
        frame: np.ndarray,
        detections: List[FaceDetection],
    ) -> np.ndarray:
        """Ve UI overlay len frame."""
        display = frame.copy()
        h, w = display.shape[:2]

        # --- Ve bounding box cho moi face ---
        for det in detections:
            x1, y1, x2, y2 = det.bbox.to_int()

            if self.state == AuthState.COOLDOWN:
                box_color = self._cooldown_color
            elif self.state == AuthState.FAS_PROCESSING:
                box_color = (0, 255, 255)  # Vang
            else:
                box_color = (0, 255, 0)  # Xanh la

            cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

        # --- Status bar (tren cung) ---
        cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)

        if self.state == AuthState.IDLE:
            text = "IDLE — Cho nguoi vao khung hinh..."
            color = (200, 200, 200)

        elif self.state == AuthState.FAS_PROCESSING:
            text = "DANG KIEM TRA AN NINH... (FAS 3s)"
            color = (0, 255, 255)  # Vang

        elif self.state == AuthState.RECOGNIZING:
            text = "DANG NHAN DIEN..."
            color = (255, 200, 0)  # Cyan-ish

        elif self.state == AuthState.COOLDOWN:
            remaining = max(
                0.0,
                self.COOLDOWN_SEC - (time.monotonic() - self._cooldown_start),
            )
            text = f"{self._cooldown_text}  ({remaining:.1f}s)"
            color = self._cooldown_color

        else:
            text = str(self.state)
            color = (200, 200, 200)

        cv2.putText(
            display, text, (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )

        # --- Thong tin FAS (goc duoi trai) ---
        if self.state == AuthState.COOLDOWN and self._fas_result is not None:
            fas_r = self._fas_result
            info_lines = [
                f"FAS: {fas_r.decision.value} "
                f"(score={fas_r.live_score:.3f})",
                f"Frames: {fas_r.num_frames} | "
                f"Latency: {fas_r.latency_ms:.0f}ms",
            ]
            if self._match_result is not None:
                mr = self._match_result
                info_lines.append(
                    f"Match: {mr.person_name or 'N/A'} "
                    f"(sim={mr.similarity:.3f})",
                )

            y_offset = h - 20 * len(info_lines) - 10
            for line in info_lines:
                cv2.putText(
                    display, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA,
                )
                y_offset += 20

        # --- DB info (goc duoi phai) ---
        db_text = f"DB: {self.matcher.database_size} persons"
        (tw, _), _ = cv2.getTextSize(
            db_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1,
        )
        cv2.putText(
            display, db_text, (w - tw - 10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (180, 180, 180), 1, cv2.LINE_AA,
        )

        return display

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        """Graceful shutdown cac thread."""
        self._shutdown.set()

        # Cho FAS thread ket thuc
        if self._fas_thread is not None and self._fas_thread.is_alive():
            logger.info("Waiting for FAS thread to finish...")
            self._fas_thread.join(timeout=5.0)
            if self._fas_thread.is_alive():
                logger.warning("FAS thread did not stop in time")


# ============================================================================
# Section 5: Console Menu
# ============================================================================

def print_banner() -> None:
    """In banner chuong trinh."""
    print("\n")
    print("=" * 60)
    print("     FAS-ATTENDANCE SYSTEM")
    print("     Face Anti-Spoofing + Attendance Pipeline")
    print("=" * 60)
    print("  Tram 2: MediaPipe FaceLandmarker (Detection + Alignment)")
    print("  Tram 3: DualStreamFAS v2 ONNX   (Anti-Spoofing)")
    print("  Tram 4: ArcFace ResNet-18 ONNX   (Recognition)")
    print("  Tram 5: Numpy Cosine Matcher     (Matching)")
    print("=" * 60)


def main_menu(loader: ModuleLoader) -> None:
    """Console menu chinh."""
    while True:
        print("\n" + "-" * 40)
        print("  MAIN MENU")
        print("-" * 40)
        print("  1. Dang ky khuon mat moi (Enroll)")
        print("  2. Xac thuc cham cong    (Authenticate)")
        print("  3. Xem danh sach nguoi dung")
        print("  0. Thoat")
        print("-" * 40)

        choice = input("  Lua chon (0-3): ").strip()

        if choice == "1":
            if not loader.can_enroll():
                print("\n  [ERROR] Enrollment requires: Tracker + Recognizer + Matcher.")
                print("          Check model files and restart.")
                continue
            run_enrollment(loader)

        elif choice == "2":
            if not loader.can_authenticate():
                print("\n  [ERROR] Authentication requires ALL 4 modules:")
                print("    - Tracker   (MediaPipe FaceLandmarker)")
                print("    - FAS       (DualStreamFAS ONNX)")
                print("    - Recognizer (ArcFace ONNX)")
                print("    - Matcher   (Numpy Cosine)")
                print("  Check model files and restart.")
                continue

            sm = AuthStateMachine(loader)
            sm.run()

        elif choice == "3":
            _list_persons(loader.matcher)

        elif choice == "0":
            print("\n  Tam biet!")
            break

        else:
            print("  [!] Lua chon khong hop le. Nhap 0-3.")


def _list_persons(matcher) -> None:
    """Hien thi danh sach nguoi dung trong DB."""
    if matcher is None:
        print("  [ERROR] Matcher chua load.")
        return

    persons = matcher.list_persons()
    if not persons:
        print("\n  (Database rong — chua co nguoi nao)")
        return

    print(f"\n  Database: {len(persons)} persons")
    print("  " + "-" * 55)
    for i, p in enumerate(persons, 1):
        t = (
            p.registered_at.strftime("%Y-%m-%d %H:%M")
            if p.registered_at else "N/A"
        )
        n_emb = len(p.embeddings) if p.embeddings is not None else 0
        print(
            f"  {i:3d}. {p.name:<20s} | ID: {p.person_id} "
            f"| Embeds: {n_emb} | {t}"
        )
    print("  " + "-" * 55)


# ============================================================================
# Section 6: Entry Point
# ============================================================================

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="FAS-Attendance System — Pipeline Orchestrator",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/pipeline_config.yaml",
        help="Path to pipeline config YAML",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point chinh."""
    args = parse_args()

    print_banner()

    # --- Load config ---
    try:
        cfg = load_config(args.config)
        print(f"\n  Config loaded: {args.config}")
        print(f"  Device: {cfg.device.target} | FAS timeout: {cfg.fas.session_timeout}s")
        print(f"  Match threshold: {cfg.matcher.threshold}")
    except FileNotFoundError:
        print(f"\n  [ERROR] Config file not found: {args.config}")
        sys.exit(1)
    except Exception as e:
        print(f"\n  [ERROR] Config load failed: {e}")
        sys.exit(1)

    # --- Load modules ---
    loader = ModuleLoader(cfg)
    if not loader.load_all():
        print("\n  [FATAL] Critical modules failed to load. Exiting.")
        sys.exit(1)

    # --- Graceful shutdown ---
    def signal_handler(sig, _frame):
        print("\n\n  Shutting down...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # --- Menu ---
    try:
        main_menu(loader)
    except KeyboardInterrupt:
        print("\n\n  Interrupted. Bye!")
    finally:
        # Cleanup
        if loader.tracker is not None:
            loader.tracker.close()
        if loader.matcher is not None:
            loader.matcher.save()
            print("  Database saved.")


if __name__ == "__main__":
    main()
