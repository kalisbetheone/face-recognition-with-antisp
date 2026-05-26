"""
FAS-Attendance Configuration System
====================================
Pydantic BaseModel cho validation + type safety.
Load tu YAML, fail fast neu config sai.

Usage:
    from config.settings import load_config
    cfg = load_config("config/pipeline_config.yaml")
    print(cfg.camera.target_fps)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ============================================================================
# Sub-configs
# ============================================================================

class CameraConfig(BaseModel):
    """Tram 1: Capture & Pre-filter."""
    source: int | str = 0
    width: int = Field(1280, ge=320, le=3840)
    height: int = Field(720, ge=240, le=2160)
    target_fps: int = Field(10, ge=1, le=30)
    blur_threshold: float = Field(100.0, ge=0)
    blur_kernel_size: int = Field(3, ge=1)
    warmup_frames: int = Field(30, ge=0)
    retry_delay: float = Field(5.0, ge=0.1)
    max_retries: int = Field(10, ge=1)


class DetectorConfig(BaseModel):
    """
    Tram 2: Face Tracking & Alignment (MediaPipe Face Mesh).

    Dung MediaPipe Tasks API (FaceLandmarker) voi file .task.

    fas_crop_mode:
      - "align": Similarity transform 5-point (ArcFace template) — chuan cho model
                 train voi alignment (face luon thang truc, vi tri co dinh).
      - "bbox":  Bbox crop tu landmarks + margin, KHONG xoay — chuan cho model
                 train voi RetinaFace bbox crop (face giu orientation goc).
    """
    model_type: Literal["mediapipe_mesh"] = "mediapipe_mesh"
    model_path: str = "models/mediapipe/face_landmarker.task"
    confidence_threshold: float = Field(0.5, ge=0.0, le=1.0)
    max_faces: int = Field(5, ge=1, le=20)
    min_face_size: int = Field(80, ge=20)
    fas_input_size: Tuple[int, int] = (256, 256)
    fr_input_size: Tuple[int, int] = (112, 112)

    # FAS crop strategy
    fas_crop_mode: Literal["align", "bbox"] = "bbox"
    fas_bbox_scale: float = Field(1.1, ge=0.8, le=3.0)


class GatekeeperConfig(BaseModel):
    """Gatekeeper thresholds cho FAS CPU thread."""
    blur_threshold: float = Field(80.0, ge=0)
    yaw_limit: float = Field(15.0, ge=0, le=90)
    pitch_limit: float = Field(15.0, ge=0, le=90)


class ActiveDefenseConfig(BaseModel):
    """Active Defense thresholds cho FAS CPU thread."""
    ear_blink_threshold: float = Field(0.20, ge=0.0, le=1.0)
    min_blink_frames: int = Field(2, ge=1)
    yaw_delta_threshold: float = Field(12.0, ge=0)


class FastRejectConfig(BaseModel):
    """Fast-Reject thresholds cho FAS GPU thread."""
    p_live_min: float = Field(0.1, ge=0.0, le=1.0)
    depth_var_min: float = Field(1e-4, ge=0.0)


class FASConfig(BaseModel):
    """
    Tram 3: Face Anti-Spoofing (Dual-Thread Pipeline).

    ONNX model (DualStreamFAS v2):
      Input:  (1, 3, 256, 256) RGB float32 ImageNet normalized
      Output: logits (1,2), depth_pred (1,1,128,128), projections (1,128)

    Session params:
      alpha:           Trong so passive trong fusion
      session_timeout: Thoi gian phien (giay)
      tau_final:       Nguong quyet dinh cuoi cung
    """
    model_path: str = "models/fas/dualstream_fas_v3.onnx"
    runtime: Literal["onnxruntime", "tensorrt", "openvino"] = "onnxruntime"
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    input_size: Tuple[int, int] = (256, 256)
    use_depth: bool = False

    # Session (dual-thread pipeline)
    alpha: float = Field(0.6, ge=0.0, le=1.0)
    session_timeout: float = Field(3.0, ge=0.5, le=10.0)
    tau_final: float = Field(0.5, ge=0.0, le=1.0)

    # Sub-configs
    gatekeeper: GatekeeperConfig = GatekeeperConfig()
    active: ActiveDefenseConfig = ActiveDefenseConfig()
    fast_reject: FastRejectConfig = FastRejectConfig()


class RecognitionConfig(BaseModel):
    """Tram 4: Face Recognition."""
    model_type: Literal["arcface", "adaface"] = "arcface"
    model_path: str = "models/fr/glintr18.onnx"
    runtime: Literal["onnxruntime", "tensorrt"] = "onnxruntime"
    input_size: Tuple[int, int] = (112, 112)
    embedding_dim: int = Field(512, ge=64)


class EnrollmentConfig(BaseModel):
    """Settings cho dang ky khuon mat moi."""
    num_images: int = Field(5, ge=1, le=20)
    min_quality_score: float = Field(0.8, ge=0.0, le=1.0)
    augment_embeddings: bool = True
    normalize: bool = True


class MatcherConfig(BaseModel):
    """Tram 5: Vector Matching."""
    backend: Literal["numpy", "faiss"] = "numpy"
    similarity_metric: Literal["cosine", "l2"] = "cosine"
    threshold: float = Field(0.45, ge=0.0, le=1.0)
    top_k: int = Field(1, ge=1, le=10)
    database_path: str = "database/embeddings/face_db.pkl"
    enrollment: EnrollmentConfig = EnrollmentConfig()


class PipelineConfig(BaseModel):
    """Pipeline orchestrator settings."""
    mode: Literal["attendance", "register", "verify"] = "attendance"
    cooldown_seconds: int = Field(300, ge=0)
    max_queue_size: int = Field(30, ge=1)
    enable_multi_face: bool = True
    save_crops: bool = False
    crop_save_dir: str = "logs/crops"


class AttendanceConfig(BaseModel):
    """Attendance logging settings."""
    backend: Literal["csv", "sqlite", "api"] = "csv"
    csv_path: str = "logs/attendance.csv"
    sqlite_path: str = "database/attendance.db"
    fields: List[str] = [
        "timestamp", "person_id", "person_name",
        "confidence", "fas_score", "camera_id"
    ]


class LoggingConfig(BaseModel):
    """Logging settings."""
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: str = "logs/pipeline.log"
    max_bytes: int = Field(10_485_760, ge=1024)
    backup_count: int = Field(5, ge=0)
    console: bool = True
    format: str = "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s"


class DeviceConfig(BaseModel):
    """Device & runtime settings."""
    target: Literal["pc_gpu", "jetson", "rk3588", "cpu_only"] = "pc_gpu"
    gpu_id: int = Field(0, ge=0)
    num_threads: int = Field(4, ge=1)
    enable_amp: bool = False


# ============================================================================
# Root Config
# ============================================================================

class AppConfig(BaseModel):
    """
    Root configuration — gom tat ca sub-configs.
    Validate toan bo khi load, fail fast neu sai.
    """
    camera: CameraConfig = CameraConfig()
    detector: DetectorConfig = DetectorConfig()
    fas: FASConfig = FASConfig()
    recognition: RecognitionConfig = RecognitionConfig()
    matcher: MatcherConfig = MatcherConfig()
    pipeline: PipelineConfig = PipelineConfig()
    attendance: AttendanceConfig = AttendanceConfig()
    logging: LoggingConfig = LoggingConfig()
    device: DeviceConfig = DeviceConfig()

    @model_validator(mode="after")
    def check_fas_detector_consistency(self):
        """FAS input_size phai khop voi detector fas_input_size."""
        if self.fas.input_size != self.detector.fas_input_size:
            raise ValueError(
                f"fas.input_size {self.fas.input_size} != "
                f"detector.fas_input_size {self.detector.fas_input_size}"
            )
        if self.recognition.input_size != self.detector.fr_input_size:
            raise ValueError(
                f"recognition.input_size {self.recognition.input_size} != "
                f"detector.fr_input_size {self.detector.fr_input_size}"
            )
        return self


# ============================================================================
# Loader
# ============================================================================

def load_config(config_path: str | Path = "config/pipeline_config.yaml") -> AppConfig:
    """
    Load config tu YAML file, validate bang Pydantic.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return AppConfig(**raw)


def save_config(cfg: AppConfig, path: str | Path) -> None:
    """Export config ra YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = cfg.model_dump()
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


# ============================================================================
# Quick test
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        cfg = load_config(sys.argv[1])
    else:
        cfg = AppConfig()

    print("=" * 60)
    print("FAS-Attendance Config Loaded Successfully!")
    print("=" * 60)
    print(f"  Camera FPS:         {cfg.camera.target_fps}")
    print(f"  Detector:           {cfg.detector.model_type}")
    print(f"  FAS threshold:      {cfg.fas.threshold}")
    print(f"  FAS alpha:          {cfg.fas.alpha}")
    print(f"  FAS timeout:        {cfg.fas.session_timeout}s")
    print(f"  FAS tau_final:      {cfg.fas.tau_final}")
    print(f"  FR model:           {cfg.recognition.model_type}")
    print(f"  Match threshold:    {cfg.matcher.threshold}")
    print(f"  Cooldown:           {cfg.pipeline.cooldown_seconds}s")
    print(f"  Device:             {cfg.device.target}")
    print(f"  Log level:          {cfg.logging.level}")
    print("=" * 60)
