"""
Face Recognition — Embedding Extraction (Trạm 4)
===================================================
ArcFace ResNet-18 ONNX inference: trích xuất 512-dim embedding vector.

Quy tắc ArcFace (InsightFace):
    - Input:  112x112 RGB, aligned bằng 5-point landmarks + affine warp
    - Normalize: (pixel - 127.5) / 127.5 → dải [-1, 1] (KHÔNG PHẢI ImageNet)
    - Output:  embedding (512,) → BẮT BUỘC L2 normalize trước khi so sánh

Pipeline:
    aligned_face_fr (112x112 BGR) → [-1,1] normalize → ONNX → L2 norm → embedding (512,)

Usage:
    from config.settings import load_config
    from core.recognizer import create_recognizer

    cfg = load_config()
    recognizer = create_recognizer(cfg.recognition, cfg.device)
    recognizer.warmup()
    result = recognizer.extract(aligned_face_fr)
    # → RecognitionResult(embedding=np.array shape (512,))
"""

from __future__ import annotations

import abc
from typing import List, Optional, Tuple

import numpy as np

from config.settings import RecognitionConfig, DeviceConfig
from utils.data_models import RecognitionResult
from utils.logger import get_logger
from utils.onnx_runtime import create_session
from utils.preprocessing import normalize_arcface, normalize_embedding
from utils.timer import Timer, LatencyTracker


# ============================================================================
# Abstract Base Class
# ============================================================================

class BaseRecognizer(abc.ABC):
    """
    Abstract base class cho Face Recognition.
    Mọi FR implementation kế thừa class này.
    """

    def __init__(
        self,
        config: RecognitionConfig,
        device_config: DeviceConfig,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        self.config = config
        self.device_config = device_config
        self.latency_tracker = latency_tracker

    @abc.abstractmethod
    def _load_model(self) -> None:
        """Load ONNX model vào memory."""
        ...

    @abc.abstractmethod
    def extract(self, face: np.ndarray) -> RecognitionResult:
        """
        Trích xuất embedding từ 1 aligned face.

        Args:
            face: BGR aligned face (112, 112, 3) uint8

        Returns:
            RecognitionResult với embedding (512,) đã L2 normalized
        """
        ...

    def extract_batch(self, faces: List[np.ndarray]) -> List[RecognitionResult]:
        """
        Trích xuất embeddings cho nhiều faces. Default: gọi extract() từng cái.
        Subclass có thể override để batch inference.

        Args:
            faces: List of BGR aligned faces (112, 112, 3) uint8

        Returns:
            List[RecognitionResult]
        """
        return [self.extract(face) for face in faces]

    @abc.abstractmethod
    def warmup(self, input_shape: Optional[Tuple[int, ...]] = None) -> None:
        """Warmup model bằng dummy input."""
        ...


# ============================================================================
# ArcFace ResNet-18 — ONNX Inference
# ============================================================================

class ArcFaceRecognizer(BaseRecognizer):
    """
    ArcFace (ResNet-18 / GlintR18) qua ONNX Runtime.

    ONNX model:
        Input:  (1, 3, 112, 112) float32, dải [-1, 1]
        Output: (1, 512) float32 embedding

    QUAN TRỌNG:
        - Preprocessing: (pixel - 127.5) / 127.5 → [-1, 1]
          KHÔNG dùng ImageNet mean/std!
        - Output BẮT BUỘC L2 normalize trước khi lưu/so sánh
    """

    def __init__(
        self,
        config: RecognitionConfig,
        device_config: DeviceConfig,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        super().__init__(config, device_config, latency_tracker)
        self.logger = get_logger(__name__)
        self.session = None
        self.input_name: str = ""
        self.output_names: List[str] = []
        self._input_h, self._input_w = config.input_size  # (112, 112)
        self._embedding_dim = config.embedding_dim         # 512

        self._load_model()

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load ONNX session qua shared factory."""
        self.session = create_session(
            model_path=self.config.model_path,
            target=self.device_config.target,
            gpu_id=self.device_config.gpu_id,
            num_threads=self.device_config.num_threads,
            cache=True,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Validate output shape
        out_shape = self.session.get_outputs()[0].shape
        if out_shape is not None and len(out_shape) == 2:
            actual_dim = out_shape[1]
            if actual_dim is not None and actual_dim != self._embedding_dim:
                self.logger.warning(
                    "Config embedding_dim=%d nhung model output dim=%d. "
                    "Su dung model dim.",
                    self._embedding_dim, actual_dim,
                )
                self._embedding_dim = actual_dim

        self.logger.info(
            "ArcFace loaded: input=%s, output=%s, embedding_dim=%d",
            self.session.get_inputs()[0].shape,
            self.output_names,
            self._embedding_dim,
        )

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def warmup(self, input_shape: Optional[Tuple[int, ...]] = None) -> None:
        """Chạy 3 lần dummy inference để warm up GPU/TRT."""
        if input_shape is None:
            input_shape = (1, 3, self._input_h, self._input_w)

        self.logger.info("Warming up ArcFace recognizer...")
        dummy = np.random.randn(*input_shape).astype(np.float32)
        for _ in range(3):
            self.session.run(self.output_names, {self.input_name: dummy})
        self.logger.info("Warmup complete.")

    # ------------------------------------------------------------------
    # Extract — Single Face
    # ------------------------------------------------------------------

    def extract(self, face: np.ndarray) -> RecognitionResult:
        """
        Trích xuất embedding từ 1 aligned face.

        Args:
            face: BGR aligned face (112, 112, 3) uint8
                  (đã align bằng 5-point landmarks từ detector)

        Returns:
            RecognitionResult với embedding (512,) đã L2 normalized
        """
        # Stage 1: Preprocess → [-1, 1]
        with Timer("fr_preprocess") as t_pre:
            blob = self._preprocess(face)

        # Stage 2: ONNX Inference
        with Timer("fr_inference") as t_infer:
            raw_output = self.session.run(
                self.output_names, {self.input_name: blob}
            )

        # Stage 3: Postprocess → L2 normalize
        with Timer("fr_postprocess") as t_post:
            embedding = self._postprocess(raw_output)

        # Record latency
        total_ms = t_pre.elapsed_ms + t_infer.elapsed_ms + t_post.elapsed_ms
        if self.latency_tracker:
            self.latency_tracker.record("fr_preprocess", t_pre.elapsed_ms)
            self.latency_tracker.record("fr_inference", t_infer.elapsed_ms)
            self.latency_tracker.record("fr_postprocess", t_post.elapsed_ms)
            self.latency_tracker.record("fr_total", total_ms)

        self.logger.debug(
            "FR: embedding extracted in %.1fms "
            "(pre=%.1f infer=%.1f post=%.1f)",
            total_ms, t_pre.elapsed_ms, t_infer.elapsed_ms, t_post.elapsed_ms,
        )

        return RecognitionResult(embedding=embedding)

    # ------------------------------------------------------------------
    # Extract — Batch (override default)
    # ------------------------------------------------------------------

    def extract_batch(self, faces: List[np.ndarray]) -> List[RecognitionResult]:
        """
        Batch inference: stack N faces → 1 ONNX run → N embeddings.

        Args:
            faces: List of BGR aligned faces (112, 112, 3) uint8

        Returns:
            List[RecognitionResult] — mỗi embedding đã L2 normalized
        """
        if not faces:
            return []

        if len(faces) == 1:
            return [self.extract(faces[0])]

        # Stage 1: Preprocess all → batch
        with Timer("fr_batch_preprocess") as t_pre:
            blobs = [self._preprocess_single(f) for f in faces]
            batch = np.concatenate(blobs, axis=0)  # (N, 3, 112, 112)

        # Stage 2: Batch inference
        with Timer("fr_batch_inference") as t_infer:
            raw_output = self.session.run(
                self.output_names, {self.input_name: batch}
            )

        # Stage 3: Postprocess → L2 normalize each
        with Timer("fr_batch_postprocess") as t_post:
            results = self._postprocess_batch(raw_output, len(faces))

        total_ms = t_pre.elapsed_ms + t_infer.elapsed_ms + t_post.elapsed_ms
        if self.latency_tracker:
            self.latency_tracker.record("fr_batch_total", total_ms)

        self.logger.debug(
            "FR batch (%d faces) in %.1fms (%.1fms/face)",
            len(faces), total_ms, total_ms / len(faces),
        )

        return results

    # ------------------------------------------------------------------
    # Preprocessing — ArcFace [-1, 1]
    # ------------------------------------------------------------------

    def _preprocess(self, face: np.ndarray) -> np.ndarray:
        """Single face → (1, 3, 112, 112) float32 dải [-1, 1]."""
        return self._preprocess_single(face)

    def _preprocess_single(self, face: np.ndarray) -> np.ndarray:
        """
        BGR uint8 (112,112,3) → (1, 3, 112, 112) float32 [-1, 1].

        Dùng normalize_arcface() từ utils/preprocessing.py:
            - BGR → RGB
            - (pixel - 127.5) / 127.5 → dải [-1, 1]
            - HWC → CHW
        """
        normalized = normalize_arcface(face)  # (3, 112, 112) float32
        blob = np.expand_dims(normalized, axis=0)  # (1, 3, 112, 112)
        return np.ascontiguousarray(blob)

    # ------------------------------------------------------------------
    # Postprocessing — L2 Normalize
    # ------------------------------------------------------------------

    def _postprocess(self, raw_output: list) -> np.ndarray:
        """
        Extract embedding và L2 normalize.

        Returns:
            embedding: (512,) float32, L2 normalized (||v|| = 1)
        """
        embedding = raw_output[0][0]  # (1, 512) → (512,)
        return normalize_embedding(embedding)

    def _postprocess_batch(
        self, raw_output: list, batch_size: int
    ) -> List[RecognitionResult]:
        """
        Extract N embeddings, L2 normalize mỗi cái.

        Returns:
            List[RecognitionResult]
        """
        embeddings = raw_output[0]  # (N, 512)
        results: List[RecognitionResult] = []
        for i in range(batch_size):
            emb = normalize_embedding(embeddings[i])
            results.append(RecognitionResult(embedding=emb))
        return results


# ============================================================================
# Factory Function
# ============================================================================

def create_recognizer(
    config: RecognitionConfig,
    device_config: DeviceConfig,
    latency_tracker: Optional[LatencyTracker] = None,
) -> BaseRecognizer:
    """
    Factory — tạo recognizer dựa trên config.model_type.

    Args:
        config: RecognitionConfig từ pipeline_config.yaml
        device_config: DeviceConfig (target, gpu_id, threads)
        latency_tracker: Optional shared tracker

    Returns:
        BaseRecognizer instance

    Raises:
        ValueError: nếu model_type không hỗ trợ
    """
    _RECOGNIZERS = {
        "arcface": ArcFaceRecognizer,
        # "adaface": AdaFaceRecognizer,  # TODO: future
    }

    cls = _RECOGNIZERS.get(config.model_type)
    if cls is None:
        supported = list(_RECOGNIZERS.keys())
        raise ValueError(
            f"Unsupported recognition model_type='{config.model_type}'. "
            f"Supported: {supported}"
        )

    return cls(config, device_config, latency_tracker)
