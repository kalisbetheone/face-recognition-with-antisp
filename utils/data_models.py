"""
Data Models
===========
Shared data structures cho toan pipeline.
Moi tram nhan/tra ve cac object nay — dam bao interface ro rang.

Tram 2 (Tracker)    -> FaceDetection
Tram 3 (FAS)        -> FASResult
Tram 4 (Recognizer) -> RecognitionResult
Tram 5 (Matcher)    -> MatchingResult
Tong hop            -> PipelineResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import numpy as np


# ============================================================================
# Enums
# ============================================================================

class FASDecision(Enum):
    """Ket qua FAS check."""
    LIVE = "live"
    SPOOF = "spoof"
    UNKNOWN = "unknown"


class MatchResult(Enum):
    """Ket qua matching."""
    MATCHED = "matched"
    NO_MATCH = "no_match"
    BELOW_THRESHOLD = "below_threshold"


class ActiveChallengeType(Enum):
    """Loai thu thach hanh vi cho Active Defense."""
    BLINK = "blink"
    TURN_HEAD = "turn_head"


# ============================================================================
# Tram 2: Tracker Output
# ============================================================================

@dataclass
class BBox:
    """Bounding box cho detected face."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def to_int(self) -> tuple[int, int, int, int]:
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))


@dataclass
class FaceDetection:
    """
    Output cua Tram 2 (Tracker — MediaPipe Face Mesh).

    Chua TAT CA thong tin da so che san de cac tram sau chi viec dung:
      - aligned_face_fas (256x256) cho Tram 3 (FAS)
      - aligned_face_fr  (112x112) cho Tram 4 (Recognizer)
      - blur_score, yaw, pitch, ear cho Gatekeeper & Active Defense
      - landmarks 468 diem cho bat ky phan tich bo sung nao
    """
    # --- Geometry ---
    bbox: BBox
    landmarks_5pt: np.ndarray         # (5, 2) — 5 diem ArcFace-style (pixel coords)
    landmarks_468: np.ndarray         # (468, 3) — full MediaPipe mesh (normalized 0-1)

    # --- Aligned crops (da cat & align san) ---
    aligned_face_fas: np.ndarray      # (256, 256, 3) BGR uint8 — cho FAS model
    aligned_face_fr: np.ndarray       # (112, 112, 3) BGR uint8 — cho ArcFace model

    # --- Chat luong & Pose (tinh san boi Tracker) ---
    blur_score: float = 0.0           # Variance of Laplacian — cao = net
    yaw: float = 0.0                  # Quay trai/phai (do)
    pitch: float = 0.0                # Ngua/cui (do)
    roll: float = 0.0                 # Nghieng (do)
    ear_left: float = 0.0             # Eye Aspect Ratio mat trai
    ear_right: float = 0.0            # Eye Aspect Ratio mat phai

    # --- Metadata ---
    detection_idx: int = 0            # Index trong frame (neu multi-face)
    timestamp: float = 0.0            # time.monotonic() tai thoi diem detect


# ============================================================================
# Tram 3: FAS Output
# ============================================================================

@dataclass
class FASResult:
    """
    Output cua Tram 3 (Anti-Spoofing).

    Gom ca ket qua Passive (GPU ONNX) va Active (blink/head turn)
    sau phien xac thuc 3 giay. Day la ket qua CHUNG CUOC cua FAS.

    Attributes:
        decision:       LIVE / SPOOF / UNKNOWN
        live_score:     Diem dung hop cuoi cung Score_final [0, 1]
        score_passive:  Pp — Quality-Aware weighted avg tu GPU frames
        score_active:   Pa — 1.0 neu active challenge passed, 0.0 neu khong
        num_frames:     So frame GPU da xu ly (trong 3 giay)
        fast_rejected:  True neu bi Fast-Reject som (p_live < 0.1)
        challenge_type: Loai thu thach Active da phat (BLINK / TURN_HEAD)
        latency_ms:     Tong thoi gian phien (ms)
        depth_map:      (128, 128) pseudo-depth (optional, tu frame cuoi)
        details:        Dict chua metrices chi tiet (avg_p_live, avg_depth_var...)
    """
    decision: FASDecision
    live_score: float = 0.0           # = Score_final
    score_passive: float = 0.0        # Pp
    score_active: float = 0.0         # Pa
    num_frames: int = 0
    fast_rejected: bool = False
    challenge_type: Optional[ActiveChallengeType] = None
    latency_ms: float = 0.0
    depth_map: Optional[np.ndarray] = None
    details: Dict = field(default_factory=dict)


# ============================================================================
# Tram 4: Recognition Output
# ============================================================================

@dataclass
class RecognitionResult:
    """Output cua Tram 4 (Face Recognition)."""
    embedding: np.ndarray             # (512,) — L2 normalized feature vector


# ============================================================================
# Tram 5: Matching Output
# ============================================================================

@dataclass
class MatchingResult:
    """Output cua Tram 5 (Matching)."""
    status: MatchResult
    person_id: Optional[str] = None
    person_name: Optional[str] = None
    similarity: float = 0.0
    rank: int = 0


# ============================================================================
# Tong hop Pipeline
# ============================================================================

@dataclass
class PipelineResult:
    """
    Ket qua tong hop cho MOT khuon mat qua toan bo pipeline.
    Gom output tu ca 5 tram.
    """
    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    camera_id: str = "cam_0"
    frame_id: int = 0
    face_idx: int = 0

    # Tram 2
    detection: Optional[FaceDetection] = None

    # Tram 3
    fas_result: Optional[FASResult] = None

    # Tram 4
    recognition_result: Optional[RecognitionResult] = None

    # Tram 5
    matching_result: Optional[MatchingResult] = None

    # Pipeline decision
    is_authenticated: bool = False
    rejection_reason: Optional[str] = None  # "spoof", "no_match", "low_quality"

    @property
    def person_name(self) -> str:
        if self.matching_result and self.matching_result.person_name:
            return self.matching_result.person_name
        return "Unknown"

    @property
    def summary(self) -> str:
        """One-line summary cho logging."""
        fas_score = self.fas_result.live_score if self.fas_result else -1.0
        sim = self.matching_result.similarity if self.matching_result else -1.0
        return (
            f"[Frame {self.frame_id}|Face {self.face_idx}] "
            f"FAS={fas_score:.3f} | "
            f"Match={self.person_name}({sim:.3f}) | "
            f"Auth={self.is_authenticated}"
        )


# ============================================================================
# Database Record
# ============================================================================

@dataclass
class PersonRecord:
    """Record trong face database."""
    person_id: str
    name: str
    embeddings: np.ndarray            # (N, 512) — multi-shot embeddings
    mean_embedding: np.ndarray        # (512,) — averaged & L2 normalized
    registered_at: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
