"""
Face Anti-Spoofing — Asynchronous Dual-Thread Pipeline (Tram 3)
================================================================
Defense-in-Depth architecture voi 2 luong bat dong bo:

  LUONG CPU: Gatekeeper (loc frame) + Active Defense (blink/head turn)
  LUONG GPU: ONNX Inference + Fast-Reject + Meta-Classifier

Coordinator (FASManager) dieu phoi phien xac thuc 3 giay,
thuc hien Quality-Aware Fusion de ra quyet dinh cuoi cung.

QUAN TRONG: Module nay KHONG tu detect face!
  - Nhan FaceDetection tu Tram 2 (tracker.py) qua queue
  - FaceDetection da co san: aligned_face_fas, blur_score, yaw, pitch, ear
  - CPU thread chi doc cac chi so nay de Gatekeeper + Active Defense
  - GPU thread nhan aligned_face_fas de chay ONNX inference

Black-box ONNX Model: DualStreamFAS v2 (CDC-RepVGG + MobileViT-XS)
  Input:  (1, 3, 256, 256) RGB float32 ImageNet normalized
  Output: logits (1,2), depth_pred (1,1,128,128), projections (1,128)

Usage:
    from core.anti_spoof import create_anti_spoof

    fas = create_anti_spoof(cfg.fas, cfg.device)
    fas.warmup()

    # Full session: nhan stream FaceDetection tu Tram 2
    result = fas.authenticate(detection_queue, timeout=3.0)
    # -> FASResult(decision=LIVE, live_score=0.87, ...)

    # Single-frame (legacy, khong co Active Defense):
    result = fas.predict(aligned_face_256)
"""

from __future__ import annotations

import math
import queue
import random
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.settings import (
    ActiveDefenseConfig,
    DeviceConfig,
    FASConfig,
    FastRejectConfig,
    GatekeeperConfig,
)
from utils.data_models import (
    ActiveChallengeType,
    FaceDetection,
    FASDecision,
    FASResult,
)
from utils.logger import get_logger
from utils.onnx_runtime import create_session
from utils.preprocessing import normalize_for_model
from utils.timer import Timer

logger = get_logger(__name__)


# ============================================================================
# Section 1: Internal Data Structures
# ============================================================================

class _PassiveFrameScore:
    """Ket qua passive cua 1 frame tu GPU thread (internal)."""
    __slots__ = ("s_passive", "blur_score", "p_live", "depth_var", "cosine_sim")

    def __init__(
        self,
        s_passive: float,
        blur_score: float,
        p_live: float,
        depth_var: float,
        cosine_sim: float,
    ) -> None:
        self.s_passive = s_passive
        self.blur_score = blur_score
        self.p_live = p_live
        self.depth_var = depth_var
        self.cosine_sim = cosine_sim


# ============================================================================
# Section 2: Math Utilities
# ============================================================================

class _FASMath:
    """Static math helpers cho pipeline FAS."""

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        x = logits - np.max(logits)
        e = np.exp(x)
        return e / (np.sum(e) + 1e-8)

    @staticmethod
    def depth_variance(depth_map: np.ndarray) -> float:
        """Phuong sai depth map. Thap = phang = nghi spoof."""
        return float(np.var(depth_map))

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity giua 2 vector."""
        d = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / d) if d > 1e-8 else 0.0

    # Default meta-classifier parameters
    _DEFAULT_META_WEIGHTS = np.array([2.0, 50.0, 1.5], dtype=np.float32)
    _DEFAULT_META_BIAS = -1.5

    @staticmethod
    def meta_classifier(
        p_live: float,
        depth_var: float,
        cosine_sim: float,
        weights: Optional[np.ndarray] = None,
        bias: Optional[float] = None,
    ) -> float:
        """
        Logistic regression sieu nhe: sigmoid(w^T x + b).

        Default weights thiet ke de:
          p_live (0-1) chiem dominant,
          depth_var (0.001-0.01) duoc scale x50,
          cosine_sim (-1 den 1) la phu.
        """
        if weights is None:
            weights = _FASMath._DEFAULT_META_WEIGHTS
        if bias is None:
            bias = _FASMath._DEFAULT_META_BIAS
        z = float(np.dot(weights, [p_live, depth_var, cosine_sim]) + bias)
        z = np.clip(z, -20.0, 20.0)
        return float(1.0 / (1.0 + math.exp(-z)))


# ============================================================================
# Section 3: ONNX Model Wrapper (shared giua GPUWorker va single-frame)
# ============================================================================

class _ONNXModel:
    """
    Encapsulate ONNX session loading, output mapping, va inference.
    Dung chung cho ca GPUWorker (session-based) va single-frame predict.
    """

    _LIVE_INDEX = 1  # logits[0]=spoof, logits[1]=live

    def __init__(
        self,
        fas_config: FASConfig,
        device_config: DeviceConfig,
    ) -> None:
        self.fas_config = fas_config
        self.device_config = device_config
        self._logger = get_logger(f"{__name__}._ONNXModel")

        self.session: Optional[object] = None
        self.input_name: str = ""
        self.output_names: List[str] = []
        self._logits_idx: int = 0
        self._depth_idx: Optional[int] = None
        self._proj_idx: Optional[int] = None

    @property
    def is_loaded(self) -> bool:
        return self.session is not None

    def load(self) -> None:
        """Load ONNX model va map outputs."""
        self.session = create_session(
            model_path=self.fas_config.model_path,
            target=self.device_config.target,
            gpu_id=self.device_config.gpu_id,
            num_threads=self.device_config.num_threads,
            cache=True,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._map_outputs()
        self._logger.info(
            "ONNX loaded: %s, outputs=%s",
            self.fas_config.model_path, self.output_names,
        )

    def _map_outputs(self) -> None:
        """Auto-detect output indices: logits, depth, projections."""
        outputs = self.session.get_outputs()
        logits_idx = depth_idx = proj_idx = None

        for i, o in enumerate(outputs):
            name = o.name.lower()
            shape = o.shape

            if "logit" in name or "class" in name:
                logits_idx = i
            elif "depth" in name:
                depth_idx = i
            elif "proj" in name or "feat" in name or "embed" in name:
                proj_idx = i
            elif shape is not None:
                # Fallback by shape
                if len(shape) == 2 and shape[-1] == 2 and logits_idx is None:
                    logits_idx = i
                elif len(shape) == 4 and depth_idx is None:
                    depth_idx = i
                elif len(shape) == 2 and shape[-1] > 2 and proj_idx is None:
                    proj_idx = i

        self._logits_idx = logits_idx if logits_idx is not None else 0
        self._depth_idx = depth_idx
        self._proj_idx = proj_idx

        self._logger.debug(
            "Output map: logits=%d, depth=%s, proj=%s",
            self._logits_idx, self._depth_idx, self._proj_idx,
        )

    def warmup(self, n_runs: int = 3) -> None:
        """Warm up ONNX session."""
        if not self.is_loaded:
            self.load()
        h, w = self.fas_config.input_size
        dummy = np.random.randn(1, 3, h, w).astype(np.float32)
        for _ in range(n_runs):
            self.session.run(self.output_names, {self.input_name: dummy})
        self._logger.info("ONNX warmup done (%d runs)", n_runs)

    def infer(self, blob: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Run ONNX inference.

        Args:
            blob: (1, 3, H, W) float32, da ImageNet normalized.

        Returns:
            Tuple cac raw outputs tu session.
        """
        raw = self.session.run(self.output_names, {self.input_name: blob})
        return tuple(raw)

    def parse_outputs(
        self,
        raw: Tuple[np.ndarray, ...],
        c_live: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """
        Parse ONNX outputs thanh (p_live, depth_var, cosine_sim).

        Args:
            raw: Tuple outputs tu infer()
            c_live: Optional centroid vector cho cosine_similarity

        Returns:
            (p_live, depth_var, cosine_sim)
        """
        logits = raw[self._logits_idx][0]  # (2,)
        probs = _FASMath.softmax(logits)
        p_live = float(probs[self._LIVE_INDEX])

        depth_var = 0.0
        if self._depth_idx is not None:
            depth_var = _FASMath.depth_variance(raw[self._depth_idx][0, 0])

        cosine_sim = 0.0
        if self._proj_idx is not None and c_live is not None:
            cosine_sim = _FASMath.cosine_similarity(
                raw[self._proj_idx][0], c_live,
            )

        return p_live, depth_var, cosine_sim

    def get_depth_map(self, raw: Tuple[np.ndarray, ...]) -> Optional[np.ndarray]:
        """Extract depth map tu raw outputs (neu co)."""
        if self._depth_idx is not None:
            return raw[self._depth_idx][0, 0].astype(np.float32)
        return None

    @staticmethod
    def preprocess(face_bgr: np.ndarray) -> np.ndarray:
        """
        BGR (256,256,3) uint8 -> (1, 3, 256, 256) float32 ImageNet normalized.
        """
        blob = normalize_for_model(face_bgr)           # (3, H, W) float32
        blob = np.expand_dims(blob, 0)                  # (1, 3, H, W)
        return np.ascontiguousarray(blob)


# ============================================================================
# Section 4: CPU Worker Thread (Gatekeeper + Active Defense)
# ============================================================================

class _CPUWorker(threading.Thread):
    """
    LUONG CPU: Doc FaceDetection tu input queue.

    Nhiem vu (KHONG chay MediaPipe — data da co san tu Tram 2):
    1. Doc FaceDetection tu detection_queue
    2. Gatekeeper: kiem tra blur_score, yaw, pitch
       -> Reject frame khong dat chat luong (mo, nghieng qua)
    3. Active Defense: theo doi blink (EAR) hoac head turn (yaw delta)
       -> Cap nhat active_result["passed"] khi phat hien hanh vi thuc
    4. Day (aligned_face_fas, blur_score) vao gpu_task_queue

    Tat ca chi so (blur, yaw, pitch, ear) da duoc Tram 2 tinh san.
    """

    def __init__(
        self,
        detection_queue: queue.Queue[FaceDetection],
        gpu_task_queue: queue.Queue[Tuple[np.ndarray, float]],
        stop_event: threading.Event,
        kill_event: threading.Event,
        active_result: Dict[str, object],
        active_lock: threading.Lock,
        challenge_type: ActiveChallengeType,
        gatekeeper_cfg: GatekeeperConfig,
        active_cfg: ActiveDefenseConfig,
    ) -> None:
        super().__init__(name="FAS-CPUWorker", daemon=True)

        self._det_queue = detection_queue
        self._gpu_queue = gpu_task_queue
        self._stop_ev = stop_event
        self._kill_ev = kill_event
        self._active_result = active_result
        self._active_lock = active_lock
        self._challenge = challenge_type

        # Gatekeeper thresholds (tu config)
        self._blur_thr = gatekeeper_cfg.blur_threshold
        self._yaw_limit = gatekeeper_cfg.yaw_limit
        self._pitch_limit = gatekeeper_cfg.pitch_limit

        # Active Defense thresholds (tu config)
        self._ear_thr = active_cfg.ear_blink_threshold
        self._min_blink = active_cfg.min_blink_frames
        self._yaw_delta_thr = active_cfg.yaw_delta_threshold

        self._logger = get_logger(f"{__name__}._CPUWorker")

        # Active defense state (chi dung trong thread nay — khong can lock)
        self._blink_counter: int = 0
        self._yaw_history: List[float] = []
        self._frames_processed: int = 0
        self._frames_gated: int = 0

    def run(self) -> None:
        """Entry point — chay trong thread rieng."""
        try:
            self._loop()
        except Exception as e:
            self._logger.error("CPUWorker crashed: %s", e, exc_info=True)

    def _loop(self) -> None:
        """Main loop: doc detection_queue cho den khi stop/kill."""
        while not self._stop_ev.is_set() and not self._kill_ev.is_set():
            try:
                det: FaceDetection = self._det_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            try:
                self._process(det)
            except Exception as e:
                self._logger.warning("CPU frame error: %s", e)

    def _process(self, det: FaceDetection) -> None:
        """Gatekeeper + Active Defense + push to GPU queue."""
        self._frames_processed += 1

        # --- Active Defense: LUON cap nhat, ke ca frame bi gatekeeper reject ---
        # Vi blink/head-turn la hanh vi toan phien, khong phu thuoc chat luong frame
        self._update_active(det)

        # --- Gatekeeper: loc frame chat luong thap ---
        if det.blur_score < self._blur_thr:
            self._frames_gated += 1
            return
        if abs(det.yaw) > self._yaw_limit:
            self._frames_gated += 1
            return
        if abs(det.pitch) > self._pitch_limit:
            self._frames_gated += 1
            return

        # --- Push (aligned_face_fas, blur_score) cho GPU thread ---
        item: Tuple[np.ndarray, float] = (det.aligned_face_fas, det.blur_score)
        try:
            if self._gpu_queue.full():
                # Drop frame cu nhat de giu real-time
                try:
                    self._gpu_queue.get_nowait()
                except queue.Empty:
                    pass
            self._gpu_queue.put_nowait(item)
        except queue.Full:
            pass  # Skip frame nay — GPU dang bao hoa

    # ------------------------------------------------------------------
    # Active Defense
    # ------------------------------------------------------------------

    def _update_active(self, det: FaceDetection) -> None:
        """Dispatch active challenge check."""
        if self._challenge == ActiveChallengeType.BLINK:
            self._check_blink(det)
        elif self._challenge == ActiveChallengeType.TURN_HEAD:
            self._check_head_turn(det)

    def _check_blink(self, det: FaceDetection) -> None:
        """
        Phat hien chop mat qua EAR (Eye Aspect Ratio).

        Logic:
          1. EAR < threshold lien tiep >= min_blink_frames → mat dang nhap
          2. Khi EAR hoi phuc (> threshold) sau chuoi nhap → blink confirmed
          3. Chi can 1 blink trong phien la du → Pa = 1.0
        """
        avg_ear = (det.ear_left + det.ear_right) / 2.0

        if avg_ear < self._ear_thr:
            self._blink_counter += 1
        else:
            # EAR hoi phuc — kiem tra co du frame nhap khong
            if self._blink_counter >= self._min_blink:
                with self._active_lock:
                    if not self._active_result.get("passed", False):
                        self._active_result["passed"] = True
                        self._active_result["detail"] = (
                            f"Blink detected (low_frames={self._blink_counter})"
                        )
                        self._logger.info(
                            "Active BLINK passed (frames=%d)", self._blink_counter,
                        )
            self._blink_counter = 0

    def _check_head_turn(self, det: FaceDetection) -> None:
        """
        Phat hien quay dau qua yaw history.

        Logic:
          1. Thu thap yaw moi frame
          2. Khi max(yaw) - min(yaw) > yaw_delta_threshold → da quay dau
          3. Chi can 1 lan quay du la du → Pa = 1.0
        """
        self._yaw_history.append(det.yaw)

        # Can toi thieu 5 frame de tinh range co y nghia
        if len(self._yaw_history) >= 5:
            yaw_range = max(self._yaw_history) - min(self._yaw_history)
            if yaw_range > self._yaw_delta_thr:
                with self._active_lock:
                    if not self._active_result.get("passed", False):
                        self._active_result["passed"] = True
                        self._active_result["detail"] = (
                            f"Head turn detected (range={yaw_range:.1f} deg)"
                        )
                        self._logger.info(
                            "Active HEAD_TURN passed (range=%.1f)", yaw_range,
                        )

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "processed": self._frames_processed,
            "gated": self._frames_gated,
        }


# ============================================================================
# Section 5: GPU Worker Thread (ONNX Inference + Fast-Reject + Meta)
# ============================================================================

class _GPUWorker(threading.Thread):
    """
    LUONG GPU: ONNX Inference -> Fast-Reject -> Meta-Classifier.

    Flow cho moi frame:
      1. Nhan (aligned_face_fas, blur_score) tu gpu_task_queue
      2. Preprocess: BGR -> RGB -> /255 -> ImageNet normalize -> CHW -> batch
      3. ONNX inference: logits, depth_pred, projections
      4. Fast-Reject: p_live < min HOAC depth_var < min → KILL phien
      5. Meta-Classifier: sigmoid(w^T [p_live, depth_var, cos_sim] + b)
      6. Store _PassiveFrameScore vao shared list (thread-safe)
    """

    def __init__(
        self,
        gpu_task_queue: queue.Queue[Tuple[np.ndarray, float]],
        passive_results: List[_PassiveFrameScore],
        results_lock: threading.Lock,
        stop_event: threading.Event,
        kill_event: threading.Event,
        onnx_model: _ONNXModel,
        fast_reject_cfg: FastRejectConfig,
        c_live: Optional[np.ndarray] = None,
        meta_weights: Optional[np.ndarray] = None,
        meta_bias: Optional[float] = None,
    ) -> None:
        super().__init__(name="FAS-GPUWorker", daemon=True)

        self._gpu_queue = gpu_task_queue
        self._passive_results = passive_results
        self._results_lock = results_lock
        self._stop_ev = stop_event
        self._kill_ev = kill_event

        # ONNX model (da load san — share voi DualStreamFASInference)
        self._model = onnx_model

        # Fast-Reject thresholds (tu config)
        self._fr_p_live_min = fast_reject_cfg.p_live_min
        self._fr_depth_var_min = fast_reject_cfg.depth_var_min

        # Centroid & meta-classifier params
        self._c_live = c_live
        self._meta_weights = meta_weights
        self._meta_bias = meta_bias

        self._logger = get_logger(f"{__name__}._GPUWorker")
        self._frames_inferred: int = 0

    def run(self) -> None:
        """Entry point — chay trong thread rieng."""
        try:
            # Dam bao model da load (thuong da load roi vi share)
            if not self._model.is_loaded:
                self._model.load()
            self._loop()
        except Exception as e:
            self._logger.error("GPUWorker crashed: %s", e, exc_info=True)
            self._kill_ev.set()

    def _loop(self) -> None:
        """Main loop: doc gpu_task_queue cho den khi stop/kill."""
        while not self._stop_ev.is_set() and not self._kill_ev.is_set():
            try:
                item = self._gpu_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            try:
                crop, blur_score = item
                self._process(crop, blur_score)
            except Exception as e:
                self._logger.warning("GPU frame error: %s", e)

    def _process(self, crop: np.ndarray, blur_score: float) -> None:
        """Preprocess -> Infer -> Fast-Reject -> Meta -> store."""

        # --- Preprocess: BGR (256,256,3) -> (1,3,256,256) ImageNet ---
        blob = _ONNXModel.preprocess(crop)

        # --- ONNX Inference ---
        raw = self._model.infer(blob)

        # --- Parse outputs ---
        p_live, depth_var, cosine_sim = self._model.parse_outputs(
            raw, c_live=self._c_live,
        )

        # --- Fast-Reject: ngat phien ngay neu nghi spoof nang ---
        if p_live < self._fr_p_live_min:
            self._logger.warning(
                "FAST-REJECT: p_live=%.4f < %.4f", p_live, self._fr_p_live_min,
            )
            self._kill_ev.set()
            return

        if (self._model._depth_idx is not None
                and depth_var < self._fr_depth_var_min):
            self._logger.warning(
                "FAST-REJECT: depth_var=%.6f < %.6f",
                depth_var, self._fr_depth_var_min,
            )
            self._kill_ev.set()
            return

        # --- Meta-Classifier: tinh s_passive ---
        s_passive = _FASMath.meta_classifier(
            p_live, depth_var, cosine_sim,
            weights=self._meta_weights, bias=self._meta_bias,
        )

        # --- Store (thread-safe) ---
        score = _PassiveFrameScore(
            s_passive=s_passive,
            blur_score=blur_score,
            p_live=p_live,
            depth_var=depth_var,
            cosine_sim=cosine_sim,
        )
        with self._results_lock:
            self._passive_results.append(score)

        self._frames_inferred += 1

    @property
    def stats(self) -> Dict[str, int]:
        return {"inferred": self._frames_inferred}


# ============================================================================
# Section 6: FASManager (Session Orchestrator)
# ============================================================================

class FASManager:
    """
    Dieu phoi phien xac thuc FAS (default 3 giay).

    API:
        manager.warmup()
        result = manager.authenticate(detection_queue)

    Flow:
        1. Main pipeline day FaceDetection vao detection_queue lien tuc
        2. CPU thread doc FaceDetection -> Gatekeeper -> Active -> push crop
        3. GPU thread doc crop -> ONNX -> Fast-Reject / Meta-Classifier
        4. Sau timeout (hoac KILL): Quality-Aware Fusion -> FASResult

    Fusion formula:
        Pp = sum(blur_i * s_passive_i) / sum(blur_i)   (quality-aware)
        Pa = 1.0 neu active challenge passed, else 0.0
        Score_final = alpha * Pp + (1 - alpha) * Pa
        Decision = LIVE neu Score_final >= tau_final, else SPOOF
    """

    def __init__(
        self,
        fas_config: FASConfig,
        device_config: DeviceConfig,
        onnx_model: _ONNXModel,
        c_live: Optional[np.ndarray] = None,
        meta_weights: Optional[np.ndarray] = None,
        meta_bias: Optional[float] = None,
        max_queue_size: int = 30,
    ) -> None:
        self._fas_cfg = fas_config
        self._device_cfg = device_config
        self._model = onnx_model

        # Fusion params (doc tu config)
        self._alpha = fas_config.alpha
        self._timeout = fas_config.session_timeout
        self._tau_final = fas_config.tau_final

        # Sub-configs (truyen truc tiep cho workers)
        self._gk_cfg = fas_config.gatekeeper
        self._active_cfg = fas_config.active
        self._fr_cfg = fas_config.fast_reject

        # Centroid & meta-classifier (optional, train rieng)
        self._c_live = c_live
        self._meta_weights = meta_weights
        self._meta_bias = meta_bias
        self._max_queue = max_queue_size

        self._logger = get_logger(f"{__name__}.FASManager")

    def warmup(self) -> None:
        """Warm up ONNX (neu chua load)."""
        self._model.warmup(n_runs=3)
        self._logger.info("FASManager warmup done")

    # ------------------------------------------------------------------
    # Main API: authenticate()
    # ------------------------------------------------------------------

    def authenticate(
        self,
        detection_queue: queue.Queue[FaceDetection],
        timeout: Optional[float] = None,
    ) -> FASResult:
        """
        Chay phien xac thuc (blocking).

        CACH SU DUNG (tu main pipeline):
            det_queue = queue.Queue()
            # Main pipeline thread lien tuc day FaceDetection vao det_queue
            # Song song, goi:
            result = fas_manager.authenticate(det_queue)

        Args:
            detection_queue: Queue[FaceDetection] — lien tuc nhan tu Tram 2.
                Main pipeline PHAI tiep tuc day data vao day trong 3 giay.
            timeout: Override session_timeout (None = dung config default).

        Returns:
            FASResult voi quyet dinh LIVE/SPOOF va diem so.
        """
        t_start = time.monotonic()
        dt = timeout if timeout is not None else self._timeout

        # --- Shared resources cho phien nay ---
        gpu_queue: queue.Queue[Tuple[np.ndarray, float]] = queue.Queue(
            maxsize=self._max_queue,
        )
        stop_event = threading.Event()
        kill_event = threading.Event()

        active_result: Dict[str, object] = {"passed": False, "detail": ""}
        active_lock = threading.Lock()

        passive_results: List[_PassiveFrameScore] = []
        results_lock = threading.Lock()

        # --- Random active challenge ---
        challenge = random.choice(list(ActiveChallengeType))
        self._logger.info(
            "Session started — challenge=%s, timeout=%.1fs, "
            "alpha=%.2f, tau=%.2f",
            challenge.value, dt, self._alpha, self._tau_final,
        )

        # --- Spawn worker threads ---
        cpu_worker = _CPUWorker(
            detection_queue=detection_queue,
            gpu_task_queue=gpu_queue,
            stop_event=stop_event,
            kill_event=kill_event,
            active_result=active_result,
            active_lock=active_lock,
            challenge_type=challenge,
            gatekeeper_cfg=self._gk_cfg,
            active_cfg=self._active_cfg,
        )
        gpu_worker = _GPUWorker(
            gpu_task_queue=gpu_queue,
            passive_results=passive_results,
            results_lock=results_lock,
            stop_event=stop_event,
            kill_event=kill_event,
            onnx_model=self._model,
            fast_reject_cfg=self._fr_cfg,
            c_live=self._c_live,
            meta_weights=self._meta_weights,
            meta_bias=self._meta_bias,
        )

        cpu_worker.start()
        gpu_worker.start()

        # --- Wait: timeout hoac kill_event ---
        deadline = t_start + dt
        while time.monotonic() < deadline:
            if kill_event.is_set():
                break
            time.sleep(0.025)

        # --- Signal stop va cho threads ket thuc ---
        stop_event.set()
        cpu_worker.join(timeout=2.0)
        gpu_worker.join(timeout=2.0)

        elapsed_ms = (time.monotonic() - t_start) * 1000.0

        # --- Build result ---
        if kill_event.is_set():
            # Fast-Reject da fire — spoof ngay
            result = FASResult(
                decision=FASDecision.SPOOF,
                live_score=0.0,
                score_passive=0.0,
                score_active=0.0,
                num_frames=len(passive_results),
                fast_rejected=True,
                challenge_type=challenge,
                latency_ms=elapsed_ms,
                details={
                    "reason": "fast_reject",
                    "cpu_stats": cpu_worker.stats,
                    "gpu_stats": gpu_worker.stats,
                },
            )
        else:
            result = self._fusion(
                passive_results, results_lock,
                active_result, active_lock,
                challenge, elapsed_ms,
                cpu_stats=cpu_worker.stats,
                gpu_stats=gpu_worker.stats,
            )

        self._logger.info(
            "Session done: %s score=%.3f frames=%d %.0fms "
            "(cpu: %d processed/%d gated, gpu: %d inferred)",
            result.decision.value, result.live_score,
            result.num_frames, result.latency_ms,
            cpu_worker.stats["processed"], cpu_worker.stats["gated"],
            gpu_worker.stats["inferred"],
        )
        return result

    # ------------------------------------------------------------------
    # Quality-Aware Fusion
    # ------------------------------------------------------------------

    def _fusion(
        self,
        passive_results: List[_PassiveFrameScore],
        results_lock: threading.Lock,
        active_result: Dict[str, object],
        active_lock: threading.Lock,
        challenge: ActiveChallengeType,
        elapsed_ms: float,
        cpu_stats: Optional[Dict] = None,
        gpu_stats: Optional[Dict] = None,
    ) -> FASResult:
        """
        Quality-Aware Soft-Voting Fusion.

        Pp = sum(blur_i * s_passive_i) / sum(blur_i)
            -> Frame net (blur cao) co trong so lon hon frame mo

        Pa = 1.0 neu active challenge passed, 0.0 neu khong

        Score_final = alpha * Pp + (1 - alpha) * Pa
        Decision = LIVE neu Score_final >= tau_final
        """
        # --- Doc Active result ---
        with active_lock:
            pa = 1.0 if active_result.get("passed", False) else 0.0
            active_detail = str(active_result.get("detail", ""))

        # --- Doc Passive results ---
        with results_lock:
            scores = list(passive_results)

        n = len(scores)

        if n == 0:
            return FASResult(
                decision=FASDecision.SPOOF,
                live_score=0.0,
                score_passive=0.0,
                score_active=pa,
                num_frames=0,
                challenge_type=challenge,
                latency_ms=elapsed_ms,
                details={
                    "reason": "no_valid_frames",
                    "active_detail": active_detail,
                    "cpu_stats": cpu_stats,
                    "gpu_stats": gpu_stats,
                },
            )

        # --- Quality-Aware Weighted Average ---
        # Trong so = blur_score (frame net → tin cay hon)
        w_sum = 0.0
        ws_sum = 0.0
        for s in scores:
            w_sum += s.blur_score
            ws_sum += s.blur_score * s.s_passive

        pp = ws_sum / w_sum if w_sum > 1e-8 else 0.0

        # --- Final fusion ---
        score_final = self._alpha * pp + (1.0 - self._alpha) * pa

        decision = (
            FASDecision.LIVE if score_final >= self._tau_final
            else FASDecision.SPOOF
        )

        # --- Depth map tu frame cuoi cung (optional visualization) ---
        depth_map = None
        if self._fas_cfg.use_depth and n > 0:
            # Depth tu frame cuoi khong luu trong _PassiveFrameScore
            # Chi available qua single-frame predict
            pass

        return FASResult(
            decision=decision,
            live_score=score_final,
            score_passive=pp,
            score_active=pa,
            num_frames=n,
            challenge_type=challenge,
            latency_ms=elapsed_ms,
            depth_map=depth_map,
            details={
                "alpha": self._alpha,
                "tau_final": self._tau_final,
                "active_passed": pa > 0.5,
                "active_detail": active_detail,
                "avg_p_live": float(np.mean([s.p_live for s in scores])),
                "avg_depth_var": float(np.mean([s.depth_var for s in scores])),
                "avg_cosine_sim": float(np.mean([s.cosine_sim for s in scores])),
                "avg_s_passive": float(np.mean([s.s_passive for s in scores])),
                "cpu_stats": cpu_stats,
                "gpu_stats": gpu_stats,
            },
        )


# ============================================================================
# Section 7: DualStreamFASInference (Public API)
# ============================================================================

class DualStreamFASInference:
    """
    Public API cho Anti-Spoofing, cung cap 2 che do:

      1. Session-based (day du Active Defense):
         result = fas.authenticate(detection_queue)

      2. Single-frame (legacy, khong Active):
         result = fas.predict(face_bgr_256)

    ONNX session duoc share giua single-frame predict va FASManager
    (khong load 2 lan).
    """

    def __init__(
        self,
        config: FASConfig,
        device_config: DeviceConfig,
        c_live: Optional[np.ndarray] = None,
        meta_weights: Optional[np.ndarray] = None,
        meta_bias: Optional[float] = None,
        max_queue_size: int = 30,
    ) -> None:
        self.config = config
        self.device_config = device_config
        self._logger = get_logger(f"{__name__}.DualStreamFAS")

        # Shared ONNX model
        self._model = _ONNXModel(config, device_config)
        self._model.load()

        # FASManager (session-based) — dung chung _model
        self.manager = FASManager(
            fas_config=config,
            device_config=device_config,
            onnx_model=self._model,
            c_live=c_live,
            meta_weights=meta_weights,
            meta_bias=meta_bias,
            max_queue_size=max_queue_size,
        )

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def warmup(self) -> None:
        """Warm up ONNX session (shared)."""
        self._model.warmup(n_runs=3)
        self._logger.info("DualStreamFAS warmup done")

    # ------------------------------------------------------------------
    # Session-based API (day du pipeline)
    # ------------------------------------------------------------------

    def authenticate(
        self,
        detection_queue: queue.Queue[FaceDetection],
        timeout: Optional[float] = None,
    ) -> FASResult:
        """
        Chay phien xac thuc FAS day du (3 giay, dual-thread).

        Shortcut cho self.manager.authenticate().

        Args:
            detection_queue: Queue[FaceDetection] tu Tram 2
            timeout: Override session timeout

        Returns:
            FASResult
        """
        return self.manager.authenticate(detection_queue, timeout)

    # ------------------------------------------------------------------
    # Single-frame API (legacy)
    # ------------------------------------------------------------------

    def predict(self, face: np.ndarray) -> FASResult:
        """
        Single-frame prediction (khong co Active Defense).

        Dung cho:
          - Quick test / debug
          - Pipeline don gian khong can session
          - Batch processing offline

        Args:
            face: BGR (256, 256, 3) uint8 — aligned_face_fas tu Tram 2

        Returns:
            FASResult(decision, live_score, depth_map)
        """
        with Timer("fas_single_predict") as t:
            blob = _ONNXModel.preprocess(face)
            raw = self._model.infer(blob)

            p_live, depth_var, cosine_sim = self._model.parse_outputs(raw)

            decision = (
                FASDecision.LIVE if p_live >= self.config.threshold
                else FASDecision.SPOOF
            )

            depth_map = None
            if self.config.use_depth:
                depth_map = self._model.get_depth_map(raw)

        return FASResult(
            decision=decision,
            live_score=p_live,
            score_passive=p_live,
            latency_ms=t.elapsed_ms,
            num_frames=1,
            depth_map=depth_map,
            details={
                "p_live": p_live,
                "depth_var": depth_var,
                "cosine_sim": cosine_sim,
                "mode": "single_frame",
            },
        )

    def predict_batch(self, faces: List[np.ndarray]) -> List[FASResult]:
        """Batch single-frame prediction."""
        return [self.predict(f) for f in faces]


# ============================================================================
# Section 8: Factory
# ============================================================================

def create_anti_spoof(
    config: FASConfig,
    device_config: DeviceConfig,
    **kwargs,
) -> DualStreamFASInference:
    """
    Factory: tao anti-spoof module.

    Returns DualStreamFASInference co ca:
      - .predict(face)                — single-frame (legacy)
      - .authenticate(queue)          — full session (3 giay)
      - .manager.authenticate(queue)  — equivalent

    Usage:
        fas = create_anti_spoof(cfg.fas, cfg.device)
        fas.warmup()

        # Single-frame
        result = fas.predict(face_256)

        # Full session
        result = fas.authenticate(detection_queue)
    """
    return DualStreamFASInference(config, device_config, **kwargs)
