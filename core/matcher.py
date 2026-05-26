"""
Vector Matching & Decision (Trạm 5)
=====================================
In-memory face database + Numpy Dot Product matching.

Trick tăng tốc:
    Vì cả query embedding (từ Phase 3) và DB embeddings đều đã L2 normalized
    (||A|| = ||B|| = 1), cosine similarity đơn giản thành dot product:
        cos(θ) = A · B    (thay vì A·B / (||A||×||B||))

    Matching N người chỉ là phép nhân ma trận: query @ db_matrix.T → (N,) scores
    → np.argmax → xong. Chạy < 1ms cho database hàng nghìn người.

Database structure (in-memory):
    - _matrix:    np.ndarray (N, 512) float32, L2 normalized
    - _ids:       List[str] — person_id, synced by index
    - _names:     List[str] — person_name, synced by index
    - _records:   Dict[str, PersonRecord] — full metadata
    - Persist:    pickle file (database/embeddings/face_db.pkl)

Usage:
    from config.settings import load_config
    from core.matcher import create_matcher

    cfg = load_config()
    matcher = create_matcher(cfg.matcher, cfg.device)
    result = matcher.match(embedding)
    # → MatchingResult(status=MATCHED, person_name="Nguyen Van A", similarity=0.78)
"""

from __future__ import annotations

import abc
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.settings import MatcherConfig, DeviceConfig
from utils.data_models import (
    MatchingResult,
    MatchResult,
    PersonRecord,
)
from utils.logger import get_logger
from utils.preprocessing import normalize_embedding
from utils.timer import Timer, LatencyTracker


# ============================================================================
# Abstract Base Class
# ============================================================================

class BaseMatcher(abc.ABC):
    """
    Abstract base class cho Face Matcher.
    Quản lý face database + matching logic.
    """

    def __init__(
        self,
        config: MatcherConfig,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        self.config = config
        self.latency_tracker = latency_tracker

    @abc.abstractmethod
    def match(self, embedding: np.ndarray) -> MatchingResult:
        """
        So khớp 1 embedding với database.

        Args:
            embedding: (512,) float32, đã L2 normalized

        Returns:
            MatchingResult
        """
        ...

    @abc.abstractmethod
    def match_batch(
        self, embeddings: np.ndarray
    ) -> List[MatchingResult]:
        """
        So khớp nhiều embeddings cùng lúc.

        Args:
            embeddings: (M, 512) float32, đã L2 normalized

        Returns:
            List[MatchingResult]
        """
        ...

    # --- Database CRUD ---

    @abc.abstractmethod
    def add_person(
        self,
        person_id: str,
        name: str,
        embeddings: np.ndarray,
        metadata: Optional[dict] = None,
    ) -> PersonRecord:
        """Đăng ký người mới vào database."""
        ...

    @abc.abstractmethod
    def remove_person(self, person_id: str) -> bool:
        """Xóa người khỏi database. Returns True nếu tìm thấy và xóa."""
        ...

    @abc.abstractmethod
    def get_person(self, person_id: str) -> Optional[PersonRecord]:
        """Tra cứu thông tin theo person_id."""
        ...

    @abc.abstractmethod
    def list_persons(self) -> List[PersonRecord]:
        """Liệt kê tất cả người trong database."""
        ...

    @property
    @abc.abstractmethod
    def database_size(self) -> int:
        """Số người trong database."""
        ...

    @abc.abstractmethod
    def save(self) -> None:
        """Lưu database ra file."""
        ...

    @abc.abstractmethod
    def load(self) -> None:
        """Load database từ file."""
        ...


# ============================================================================
# Numpy Cosine (Dot Product) Matcher
# ============================================================================

class NumpyCosineMatcher(BaseMatcher):
    """
    In-memory face matcher dùng Numpy dot product.

    Vì embeddings đã L2 normalized → cosine = dot product.
    Matching = query @ matrix.T → argmax.

    Database lưu dưới dạng:
        - _matrix (N, 512) float32 — mean embeddings, L2 normalized
        - _ids    List[str]        — person_id, đồng bộ index
        - _names  List[str]        — person_name, đồng bộ index
        - _records Dict[str, PersonRecord] — full metadata
    """

    def __init__(
        self,
        config: MatcherConfig,
        latency_tracker: Optional[LatencyTracker] = None,
    ):
        super().__init__(config, latency_tracker)
        self.logger = get_logger(__name__)

        # In-memory database
        self._records: Dict[str, PersonRecord] = {}

        # Flat arrays cho matching nhanh (synced với _records)
        self._matrix: Optional[np.ndarray] = None  # (N, 512) float32
        self._ids: List[str] = []
        self._names: List[str] = []

        # Auto-load từ file nếu tồn tại
        self.load()

    # ------------------------------------------------------------------
    # Matching — Single
    # ------------------------------------------------------------------

    def match(self, embedding: np.ndarray) -> MatchingResult:
        """
        So khớp 1 embedding với database bằng dot product.

        Logic:
            1. scores = embedding @ matrix.T → (N,) similarity scores
            2. best_idx = argmax(scores)
            3. best_score = scores[best_idx]
            4. Nếu best_score >= threshold → MATCHED
               Nếu best_score < threshold  → BELOW_THRESHOLD
               Nếu database rỗng            → NO_MATCH

        Args:
            embedding: (512,) float32, đã L2 normalized (||v|| = 1)

        Returns:
            MatchingResult
        """
        # Database rỗng → NO_MATCH
        if self._matrix is None or len(self._ids) == 0:
            return MatchingResult(
                status=MatchResult.NO_MATCH,
                similarity=0.0,
                rank=0,
            )

        with Timer("match_dot_product") as t:
            # Dot product = cosine similarity (vì ||A|| = ||B|| = 1)
            scores = embedding @ self._matrix.T  # (N,)

            if self.config.top_k == 1:
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])

                if best_score >= self.config.threshold:
                    result = MatchingResult(
                        status=MatchResult.MATCHED,
                        person_id=self._ids[best_idx],
                        person_name=self._names[best_idx],
                        similarity=best_score,
                        rank=1,
                    )
                else:
                    result = MatchingResult(
                        status=MatchResult.BELOW_THRESHOLD,
                        person_id=self._ids[best_idx],
                        person_name=self._names[best_idx],
                        similarity=best_score,
                        rank=1,
                    )
            else:
                result = self._top_k_match(scores)

        if self.latency_tracker:
            self.latency_tracker.record("match_dot_product", t.elapsed_ms)

        self.logger.debug(
            "Match: %s → %s (sim=%.3f) in %.2fms",
            result.status.value,
            result.person_name or "N/A",
            result.similarity,
            t.elapsed_ms,
        )

        return result

    # ------------------------------------------------------------------
    # Matching — Batch
    # ------------------------------------------------------------------

    def match_batch(
        self, embeddings: np.ndarray
    ) -> List[MatchingResult]:
        """
        Batch matching: (M, 512) @ (N, 512).T → (M, N) scores.

        Args:
            embeddings: (M, 512) float32, đã L2 normalized

        Returns:
            List[MatchingResult] — M results
        """
        if self._matrix is None or len(self._ids) == 0:
            return [
                MatchingResult(status=MatchResult.NO_MATCH, similarity=0.0)
                for _ in range(len(embeddings))
            ]

        with Timer("match_batch") as t:
            # (M, 512) @ (512, N) → (M, N)
            all_scores = embeddings @ self._matrix.T
            results: List[MatchingResult] = []

            for i in range(len(embeddings)):
                scores = all_scores[i]  # (N,)
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])

                if best_score >= self.config.threshold:
                    results.append(MatchingResult(
                        status=MatchResult.MATCHED,
                        person_id=self._ids[best_idx],
                        person_name=self._names[best_idx],
                        similarity=best_score,
                        rank=1,
                    ))
                else:
                    results.append(MatchingResult(
                        status=MatchResult.BELOW_THRESHOLD,
                        person_id=self._ids[best_idx],
                        person_name=self._names[best_idx],
                        similarity=best_score,
                        rank=1,
                    ))

        if self.latency_tracker:
            self.latency_tracker.record("match_batch", t.elapsed_ms)

        self.logger.debug(
            "Batch match: %d queries x %d DB in %.2fms",
            len(embeddings), len(self._ids), t.elapsed_ms,
        )

        return results

    # ------------------------------------------------------------------
    # Top-K Matching
    # ------------------------------------------------------------------

    def _top_k_match(self, scores: np.ndarray) -> MatchingResult:
        """
        Tìm top-k candidates.
        Trả MatchingResult cho candidate tốt nhất.
        """
        k = min(self.config.top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:k]
        best_idx = int(top_indices[0])
        best_score = float(scores[best_idx])

        if best_score >= self.config.threshold:
            return MatchingResult(
                status=MatchResult.MATCHED,
                person_id=self._ids[best_idx],
                person_name=self._names[best_idx],
                similarity=best_score,
                rank=1,
            )
        else:
            return MatchingResult(
                status=MatchResult.BELOW_THRESHOLD,
                person_id=self._ids[best_idx],
                person_name=self._names[best_idx],
                similarity=best_score,
                rank=1,
            )

    # ------------------------------------------------------------------
    # Database CRUD
    # ------------------------------------------------------------------

    def add_person(
        self,
        person_id: str,
        name: str,
        embeddings: np.ndarray,
        metadata: Optional[dict] = None,
    ) -> PersonRecord:
        """
        Đăng ký người mới vào database.

        Args:
            person_id: ID duy nhất (VD: "NV001")
            name: Tên hiển thị (VD: "Nguyen Van A")
            embeddings: (K, 512) float32 — K ảnh đăng ký
                        Sẽ được L2 normalize nếu config.enrollment.normalize=True
            metadata: Dict thông tin phụ

        Returns:
            PersonRecord đã tạo

        Raises:
            ValueError: nếu person_id đã tồn tại
        """
        if person_id in self._records:
            raise ValueError(
                f"person_id='{person_id}' da ton tai. "
                f"Dung remove_person() truoc hoac update_person()."
            )

        # Ensure 2D
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        # L2 normalize từng embedding nếu config yêu cầu
        if self.config.enrollment.normalize:
            embeddings = np.array(
                [normalize_embedding(e) for e in embeddings],
                dtype=np.float32,
            )

        # Tính mean embedding và L2 normalize
        mean_emb = embeddings.mean(axis=0)
        mean_emb = normalize_embedding(mean_emb)

        record = PersonRecord(
            person_id=person_id,
            name=name,
            embeddings=embeddings,
            mean_embedding=mean_emb,
            registered_at=datetime.now(),
            metadata=metadata or {},
        )

        self._records[person_id] = record
        self._rebuild_index()

        self.logger.info(
            "Added person: %s (%s) with %d embeddings",
            person_id, name, len(embeddings),
        )

        return record

    def remove_person(self, person_id: str) -> bool:
        """Xóa người khỏi database."""
        if person_id not in self._records:
            self.logger.warning("remove_person: '%s' khong ton tai", person_id)
            return False

        name = self._records[person_id].name
        del self._records[person_id]
        self._rebuild_index()

        self.logger.info("Removed person: %s (%s)", person_id, name)
        return True

    def update_person(
        self,
        person_id: str,
        embeddings: np.ndarray,
        name: Optional[str] = None,
    ) -> PersonRecord:
        """
        Cập nhật embeddings cho người đã có.

        Args:
            person_id: ID cần update
            embeddings: (K, 512) embeddings mới (thay thế hoàn toàn)
            name: Tên mới (None = giữ nguyên)

        Returns:
            PersonRecord đã cập nhật
        """
        if person_id not in self._records:
            raise ValueError(f"person_id='{person_id}' khong ton tai")

        old = self._records[person_id]
        self.remove_person(person_id)
        return self.add_person(
            person_id,
            name or old.name,
            embeddings,
            old.metadata,
        )

    def get_person(self, person_id: str) -> Optional[PersonRecord]:
        """Tra cứu thông tin theo person_id."""
        return self._records.get(person_id)

    def list_persons(self) -> List[PersonRecord]:
        """Liệt kê tất cả người trong database."""
        return list(self._records.values())

    @property
    def database_size(self) -> int:
        """Số người trong database."""
        return len(self._records)

    # ------------------------------------------------------------------
    # Index Rebuild
    # ------------------------------------------------------------------

    def _rebuild_index(self) -> None:
        """
        Rebuild flat arrays từ _records dict.
        Gọi sau mỗi add/remove/update.
        """
        if not self._records:
            self._matrix = None
            self._ids = []
            self._names = []
            return

        self._ids = []
        self._names = []
        vectors = []

        for pid, record in self._records.items():
            self._ids.append(pid)
            self._names.append(record.name)
            vectors.append(record.mean_embedding)

        self._matrix = np.array(vectors, dtype=np.float32)  # (N, 512)

        self.logger.debug(
            "Index rebuilt: %d persons, matrix shape %s",
            len(self._ids), self._matrix.shape,
        )

    # ------------------------------------------------------------------
    # Persistence — Pickle
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Lưu database ra pickle file."""
        db_path = Path(self.config.database_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "records": self._records,
            "version": "1.0",
        }

        with open(db_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

        self.logger.info(
            "Database saved: %s (%d persons)",
            db_path, len(self._records),
        )

    def load(self) -> None:
        """
        Load database từ pickle file.
        Nếu file không tồn tại → bắt đầu với DB rỗng.
        """
        db_path = Path(self.config.database_path)

        if not db_path.exists():
            self.logger.info(
                "Database file not found: %s. Starting with empty DB.",
                db_path,
            )
            self._records = {}
            self._rebuild_index()
            return

        try:
            with open(db_path, "rb") as f:
                data = pickle.load(f)

            self._records = data.get("records", {})
            self._rebuild_index()

            self.logger.info(
                "Database loaded: %s (%d persons)",
                db_path, len(self._records),
            )
        except Exception as e:
            self.logger.error(
                "Failed to load database %s: %s. Starting fresh.",
                db_path, e,
            )
            self._records = {}
            self._rebuild_index()


# ============================================================================
# Factory Function
# ============================================================================

def create_matcher(
    config: MatcherConfig,
    device_config: Optional[DeviceConfig] = None,
    latency_tracker: Optional[LatencyTracker] = None,
) -> BaseMatcher:
    """
    Factory — tạo matcher dựa trên config.backend.

    Args:
        config: MatcherConfig từ pipeline_config.yaml
        device_config: DeviceConfig (không dùng cho numpy, reserved cho faiss-gpu)
        latency_tracker: Optional shared tracker

    Returns:
        BaseMatcher instance

    Raises:
        ValueError: nếu backend không hỗ trợ
    """
    _MATCHERS = {
        "numpy": NumpyCosineMatcher,
        # "faiss": FAISSMatcher,  # TODO: future
    }

    cls = _MATCHERS.get(config.backend)
    if cls is None:
        supported = list(_MATCHERS.keys())
        raise ValueError(
            f"Unsupported matcher backend='{config.backend}'. "
            f"Supported: {supported}"
        )

    return cls(config, latency_tracker)
