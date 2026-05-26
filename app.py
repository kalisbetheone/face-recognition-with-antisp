"""
FAS-Attendance — FastAPI WebSocket Server
============================================
Production-ready web API wrapping the 5-Station pipeline:

  Station 1: Frame Decode (client binary → cv2.imdecode)
  Station 2: Face Detection & Alignment (MediaPipe)
  Station 3: Face Anti-Spoofing (ONNX GPU — async offload)
  Station 4: Face Recognition (ArcFace ONNX — async offload)
  Station 5: Identity Matching (Cosine vs Pickle VectorDB)

Architecture:
  ┌─────────┐  binary frames   ┌──────────────────────────────────────────┐
  │  Client  │ ──── WS ─────► │  FastAPI  (uvicorn, single event loop)    │
  │ (Kiosk)  │ ◄─── JSON ──── │                                           │
  └─────────┘                  │  Per-connection KioskStateMachine         │
                               │    ├─ MediaPipe detect (sync, fast)       │
                               │    ├─ FAS ONNX    → ThreadPoolExecutor   │
                               │    ├─ ArcFace ONNX → ThreadPoolExecutor  │
                               │    └─ Matcher      (sync, fast)           │
                               │                                           │
                               │  Shared global state (app.state):         │
                               │    tracker, fas, recognizer, matcher      │
                               └──────────────────────────────────────────┘

Endpoints:
  WS  /ws/stream/{client_id}    — Real-time video pipeline
  GET /health                    — Health check
  GET /config                    — Current pipeline config
  GET /db/persons                — List enrolled persons
  POST /db/enroll                — Enroll new person (multipart)
  DELETE /db/persons/{person_id} — Remove person

Usage:
  uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Project imports ──
from config.settings import AppConfig, load_config
from utils.data_models import (
    FaceDetection,
    FASDecision,
    FASResult,
    MatchResult,
    MatchingResult,
    RecognitionResult,
)
from utils.logger import get_logger, setup_logging
from utils.preprocessing import normalize_embedding

logger = get_logger(__name__)


# ============================================================================
# Section 1: Response Schemas
# ============================================================================

class KioskState(str, Enum):
    """Trang thai Kiosk — gui ve client qua WS."""
    IDLE = "idle"
    DETECTING = "detecting"
    FAS_PROCESSING = "fas_processing"
    RECOGNIZING = "recognizing"
    COOLDOWN = "cooldown"
    ERROR = "error"


class WSResponse(BaseModel):
    """JSON response gui ve client qua WebSocket."""
    state: KioskState
    faces_detected: int = 0
    bbox: Optional[List[int]] = None          # [x1, y1, x2, y2]
    fas_decision: Optional[str] = None        # "live" | "spoof" | "unknown"
    fas_score: Optional[float] = None
    person_name: Optional[str] = None
    person_id: Optional[str] = None
    similarity: Optional[float] = None
    message: str = ""
    cooldown_remaining: float = 0.0
    latency_ms: float = 0.0
    timestamp: float = 0.0


class PersonOut(BaseModel):
    person_id: str
    name: str
    registered_at: Optional[str] = None
    num_embeddings: int = 0


class EnrollResponse(BaseModel):
    success: bool
    person_id: str = ""
    name: str = ""
    message: str = ""


class HealthResponse(BaseModel):
    status: str
    tracker_loaded: bool
    fas_loaded: bool
    recognizer_loaded: bool
    matcher_loaded: bool
    db_size: int
    uptime_seconds: float


# ============================================================================
# Section 2: Global Model Loader
# ============================================================================

class PipelineModels:
    """
    Container cho tat ca ML models — load 1 lan, share across connections.
    Thread-safe: models chi doc (infer), khong ghi.
    Matcher co lock rieng khi enroll/remove.
    """

    def __init__(self):
        self.cfg: Optional[AppConfig] = None
        self.tracker = None       # MediaPipeFaceTracker
        self.fas = None           # DualStreamFASInference
        self.recognizer = None    # ArcFaceRecognizer
        self.matcher = None       # NumpyCosineMatcher
        self.matcher_lock = threading.Lock()  # Protect DB writes
        self._start_time = time.monotonic()

    def load_all(self, config_path: str = "config/pipeline_config.yaml") -> None:
        """Load toan bo pipeline modules. Goi 1 lan tai startup."""
        self.cfg = load_config(config_path)
        setup_logging(
            level=self.cfg.logging.level,
            log_file=self.cfg.logging.log_file,
            console=self.cfg.logging.console,
        )

        logger.info("=" * 60)
        logger.info("  LOADING PIPELINE MODELS (one-time)")
        logger.info("=" * 60)

        # Station 2: Tracker
        try:
            from core.tracker import create_tracker
            self.tracker = create_tracker(self.cfg.detector)
            self.tracker.warmup()
            logger.info("[OK] Tracker (MediaPipe) loaded")
        except Exception as e:
            logger.error("[FAIL] Tracker: %s", e)

        # Station 3: FAS
        try:
            from core.anti_spoof import create_anti_spoof
            self.fas = create_anti_spoof(self.cfg.fas, self.cfg.device)
            self.fas.warmup()
            logger.info("[OK] FAS (ONNX) loaded")
        except Exception as e:
            logger.error("[FAIL] FAS: %s", e)

        # Station 4: Recognizer
        try:
            from core.recognizer import create_recognizer
            self.recognizer = create_recognizer(self.cfg.recognition, self.cfg.device)
            self.recognizer.warmup()
            logger.info("[OK] Recognizer (ArcFace) loaded")
        except Exception as e:
            logger.error("[FAIL] Recognizer: %s", e)

        # Station 5: Matcher + VectorDB
        try:
            from core.matcher import create_matcher
            self.matcher = create_matcher(self.cfg.matcher, self.cfg.device)
            logger.info("[OK] Matcher loaded (DB: %d persons)", self.matcher.database_size)
        except Exception as e:
            logger.error("[FAIL] Matcher: %s", e)

        logger.info("=" * 60)

    def save_db(self) -> None:
        """Atomic save VectorDB on shutdown."""
        if self.matcher is not None:
            with self.matcher_lock:
                try:
                    self.matcher.save()
                    logger.info("VectorDB saved successfully")
                except Exception as e:
                    logger.error("VectorDB save failed: %s", e)

    @property
    def uptime(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def can_authenticate(self) -> bool:
        return all([self.tracker, self.fas, self.recognizer, self.matcher])

    @property
    def can_enroll(self) -> bool:
        return all([self.tracker, self.recognizer, self.matcher])


# Global singleton — populated in lifespan
models = PipelineModels()

# ThreadPool cho heavy ONNX inference (khong block event loop)
# workers=2: 1 cho FAS, 1 cho ArcFace (co the chay song song)
executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="onnx")


# ============================================================================
# Section 3: Kiosk State Machine (Per-Connection, Isolated)
# ============================================================================

class KioskStateMachine:
    """
    State machine cho MOI WebSocket connection.
    State KHONG chay giua cac kiosk khac nhau.

    Flow:
      IDLE ──► DETECTING ──► FAS_PROCESSING ──► RECOGNIZING ──► COOLDOWN ──► IDLE
               (face?)        (3s async)          (FR+match)     (3s pause)

    Heavy inference (FAS, ArcFace) duoc offload sang ThreadPoolExecutor
    thong qua asyncio.get_event_loop().run_in_executor() — KHONG block WS.
    """

    COOLDOWN_SEC = 3.0
    FAS_SESSION_TIMEOUT = 3.0   # Seconds to collect frames for FAS
    FAS_COLLECT_FPS = 10        # Target FPS during FAS collection

    def __init__(self, client_id: str, m: PipelineModels):
        self.client_id = client_id
        self.m = m

        self.state = KioskState.IDLE
        self._cooldown_start: float = 0.0
        self._cooldown_text: str = ""

        # FAS session buffers
        self._fas_frames: List[np.ndarray] = []       # aligned_face_fas crops
        self._best_det: Optional[FaceDetection] = None
        self._best_blur: float = 0.0
        self._fas_start: float = 0.0

        # Results
        self._fas_result: Optional[FASResult] = None
        self._match_result: Optional[MatchingResult] = None

        logger.info("Kiosk[%s] created", client_id)

    # ------------------------------------------------------------------
    # Main entry: process 1 frame → WSResponse
    # ------------------------------------------------------------------

    async def process_frame(self, frame: np.ndarray) -> WSResponse:
        """
        Process 1 frame through state machine.
        Returns JSON-serializable response for client.
        """
        t0 = time.perf_counter()

        if self.state == KioskState.IDLE:
            resp = await self._handle_idle(frame)
        elif self.state == KioskState.DETECTING:
            resp = await self._handle_detecting(frame)
        elif self.state == KioskState.FAS_PROCESSING:
            resp = await self._handle_fas(frame)
        elif self.state == KioskState.RECOGNIZING:
            resp = await self._handle_recognizing(frame)
        elif self.state == KioskState.COOLDOWN:
            resp = await self._handle_cooldown(frame)
        else:
            resp = WSResponse(state=KioskState.ERROR, message="Unknown state")

        resp.latency_ms = (time.perf_counter() - t0) * 1000.0
        resp.timestamp = time.time()
        return resp

    # ------------------------------------------------------------------
    # State: IDLE — cho face
    # ------------------------------------------------------------------

    async def _handle_idle(self, frame: np.ndarray) -> WSResponse:
        if self.m.tracker is None:
            return WSResponse(
                state=KioskState.ERROR,
                message="Tracker not loaded — check server logs",
            )
        detections = self.m.tracker.detect(frame)

        if not detections:
            return WSResponse(
                state=KioskState.IDLE,
                message="Waiting for face...",
            )

        # Face detected → start FAS collection
        self.state = KioskState.FAS_PROCESSING
        self._fas_frames = []
        self._best_det = None
        self._best_blur = 0.0
        self._fas_start = time.monotonic()

        # Process first detection
        det = detections[0]
        self._collect_fas_frame(det)

        return WSResponse(
            state=KioskState.FAS_PROCESSING,
            faces_detected=len(detections),
            bbox=list(det.bbox.to_int()),
            message="Face detected — starting anti-spoof check...",
        )

    # ------------------------------------------------------------------
    # State: DETECTING — detect face quality (skipped for speed, merged into FAS)
    # ------------------------------------------------------------------

    async def _handle_detecting(self, frame: np.ndarray) -> WSResponse:
        # This state is optional — redirect to IDLE logic
        self.state = KioskState.IDLE
        return await self._handle_idle(frame)

    # ------------------------------------------------------------------
    # State: FAS_PROCESSING — collect frames, then run FAS inference
    # ------------------------------------------------------------------

    async def _handle_fas(self, frame: np.ndarray) -> WSResponse:
        elapsed = time.monotonic() - self._fas_start

        # Still collecting frames
        if elapsed < self.FAS_SESSION_TIMEOUT:
            detections = self.m.tracker.detect(frame)
            if detections:
                det = detections[0]
                self._collect_fas_frame(det)

                return WSResponse(
                    state=KioskState.FAS_PROCESSING,
                    faces_detected=len(detections),
                    bbox=list(det.bbox.to_int()),
                    message=f"Checking liveness... ({elapsed:.1f}s / {self.FAS_SESSION_TIMEOUT:.1f}s)",
                )
            else:
                return WSResponse(
                    state=KioskState.FAS_PROCESSING,
                    message=f"Face lost during check... ({elapsed:.1f}s)",
                )

        # ── Collection done — run FAS inference on best frame ──
        if not self._fas_frames or self._best_det is None:
            self._start_cooldown("No valid frames collected")
            return WSResponse(
                state=KioskState.COOLDOWN,
                message="No valid frames — please try again",
            )

        # Offload FAS ONNX to thread pool (NON-BLOCKING)
        loop = asyncio.get_event_loop()
        fas_result = await loop.run_in_executor(
            executor,
            self._run_fas_inference,   # sync function
        )
        self._fas_result = fas_result

        if fas_result.decision == FASDecision.LIVE:
            # LIVE → move to recognition
            self.state = KioskState.RECOGNIZING
            return WSResponse(
                state=KioskState.RECOGNIZING,
                fas_decision="live",
                fas_score=fas_result.live_score,
                message="Live face confirmed — recognizing...",
            )
        else:
            # SPOOF → cooldown
            self._start_cooldown("Spoof detected")
            return WSResponse(
                state=KioskState.COOLDOWN,
                fas_decision="spoof",
                fas_score=fas_result.live_score,
                message="Spoof detected!",
            )

    def _collect_fas_frame(self, det: FaceDetection) -> None:
        """Buffer aligned FAS face + track best frame."""
        self._fas_frames.append(det.aligned_face_fas.copy())
        if det.blur_score > self._best_blur:
            self._best_blur = det.blur_score
            self._best_det = det

    def _run_fas_inference(self) -> FASResult:
        """
        Sync FAS inference — chay trong ThreadPoolExecutor.
        Dung single-frame predict tren best frame + voting tren nhieu frames.
        """
        try:
            # Multi-frame voting: predict tren nhieu frame, lay median score
            scores = []
            for crop in self._fas_frames:
                result = self.m.fas.predict(crop)
                scores.append(result.live_score)

            if not scores:
                return FASResult(decision=FASDecision.UNKNOWN, live_score=0.0)

            median_score = float(np.median(scores))
            threshold = self.m.cfg.fas.threshold

            decision = FASDecision.LIVE if median_score >= threshold else FASDecision.SPOOF

            # Get depth map from best frame
            best_result = self.m.fas.predict(self._best_det.aligned_face_fas)

            return FASResult(
                decision=decision,
                live_score=median_score,
                score_passive=median_score,
                num_frames=len(scores),
                depth_map=best_result.depth_map,
                details={
                    "scores": scores,
                    "median": median_score,
                    "threshold": threshold,
                    "mode": "multi_frame_voting",
                },
            )
        except Exception as e:
            logger.error("FAS inference error: %s", e, exc_info=True)
            return FASResult(
                decision=FASDecision.UNKNOWN,
                live_score=0.0,
                details={"error": str(e)},
            )

    # ------------------------------------------------------------------
    # State: RECOGNIZING — ArcFace + Matcher (offloaded)
    # ------------------------------------------------------------------

    async def _handle_recognizing(self, frame: np.ndarray) -> WSResponse:
        if self._best_det is None:
            self._start_cooldown("No valid frame for recognition")
            return WSResponse(
                state=KioskState.COOLDOWN,
                message="Recognition failed — no valid frame",
            )

        # Offload ArcFace ONNX to thread pool
        loop = asyncio.get_event_loop()
        match_result = await loop.run_in_executor(
            executor,
            self._run_recognition,
        )
        self._match_result = match_result

        fas_score = self._fas_result.live_score if self._fas_result else 0.0

        if match_result.status == MatchResult.MATCHED:
            msg = f"Welcome, {match_result.person_name}!"
            self._start_cooldown(msg)
            return WSResponse(
                state=KioskState.COOLDOWN,
                fas_decision="live",
                fas_score=fas_score,
                person_name=match_result.person_name,
                person_id=match_result.person_id,
                similarity=match_result.similarity,
                message=msg,
            )
        else:
            msg = f"Unknown person (best sim={match_result.similarity:.2f})"
            self._start_cooldown(msg)
            return WSResponse(
                state=KioskState.COOLDOWN,
                fas_decision="live",
                fas_score=fas_score,
                similarity=match_result.similarity,
                message=msg,
            )

    def _run_recognition(self) -> MatchingResult:
        """Sync ArcFace + Matcher — chay trong ThreadPoolExecutor."""
        try:
            face_fr = self._best_det.aligned_face_fr
            rec_result = self.m.recognizer.extract(face_fr)
            match_result = self.m.matcher.match(rec_result.embedding)
            return match_result
        except Exception as e:
            logger.error("Recognition error: %s", e, exc_info=True)
            return MatchingResult(
                status=MatchResult.NO_MATCH,
                similarity=0.0,
            )

    # ------------------------------------------------------------------
    # State: COOLDOWN — hien thi ket qua 3s
    # ------------------------------------------------------------------

    async def _handle_cooldown(self, frame: np.ndarray) -> WSResponse:
        elapsed = time.monotonic() - self._cooldown_start
        remaining = max(0.0, self.COOLDOWN_SEC - elapsed)

        if remaining <= 0:
            # Reset → IDLE
            self._reset()
            return WSResponse(
                state=KioskState.IDLE,
                message="Ready for next person",
            )

        matched = (
            self._match_result is not None
            and self._match_result.status == MatchResult.MATCHED
        )
        return WSResponse(
            state=KioskState.COOLDOWN,
            message=self._cooldown_text,
            cooldown_remaining=remaining,
            fas_decision=self._fas_result.decision.value if self._fas_result else None,
            fas_score=self._fas_result.live_score if self._fas_result else None,
            person_name=self._match_result.person_name if matched else None,
            person_id=self._match_result.person_id if matched else None,
            similarity=self._match_result.similarity if self._match_result else None,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _start_cooldown(self, text: str) -> None:
        self._cooldown_start = time.monotonic()
        self._cooldown_text = text
        self.state = KioskState.COOLDOWN

    def _reset(self) -> None:
        self.state = KioskState.IDLE
        self._fas_frames = []
        self._best_det = None
        self._best_blur = 0.0
        self._fas_result = None
        self._match_result = None
        self._cooldown_text = ""


# ============================================================================
# Section 4: Connection Manager
# ============================================================================

class ConnectionManager:
    """Track active WebSocket connections + their state machines."""

    def __init__(self):
        self._active: Dict[str, Tuple[WebSocket, KioskStateMachine]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, client_id: str, ws: WebSocket) -> KioskStateMachine:
        await ws.accept()
        sm = KioskStateMachine(client_id, models)
        async with self._lock:
            # Disconnect existing connection with same client_id
            if client_id in self._active:
                old_ws, _ = self._active[client_id]
                try:
                    await old_ws.close()
                except Exception:
                    pass
            self._active[client_id] = (ws, sm)
        logger.info("Client connected: %s (total: %d)", client_id, len(self._active))
        return sm

    async def disconnect(self, client_id: str) -> None:
        async with self._lock:
            self._active.pop(client_id, None)
        logger.info("Client disconnected: %s (total: %d)", client_id, len(self._active))

    @property
    def active_count(self) -> int:
        return len(self._active)


manager = ConnectionManager()


# ============================================================================
# Section 5: FastAPI App + Lifespan
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: Load all heavy models ONCE into global state.
    Shutdown: Save VectorDB atomically, cleanup thread pool.
    """
    # ── STARTUP ──
    logger.info("FastAPI server starting...")
    models.load_all("config/pipeline_config.yaml")

    if not models.can_authenticate:
        logger.warning(
            "Not all modules loaded — some features may be unavailable. "
            "Check model files in models/ directory."
        )

    logger.info("Server ready. Models in memory.")
    yield

    # ── SHUTDOWN ──
    logger.info("Server shutting down...")
    models.save_db()
    executor.shutdown(wait=True, cancel_futures=False)
    if models.tracker:
        models.tracker.close()
    logger.info("Cleanup complete.")


app = FastAPI(
    title="FAS-Attendance API",
    description="Real-time Face Anti-Spoofing & Recognition Pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Section 6: Root redirect + WebSocket Endpoint
# ============================================================================

@app.get("/", include_in_schema=False)
async def root():
    """Serve frontend UI."""
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

# Mount static files (CSS, JS, images if any)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.websocket("/ws/stream/{client_id}")
async def websocket_stream(ws: WebSocket, client_id: str):
    """
    Real-time video pipeline qua WebSocket.

    Protocol:
      Client → Server: raw binary bytes (JPEG/PNG encoded frame)
      Server → Client: JSON (WSResponse)

    Client encode frame bang cv2.imencode('.jpg', frame) roi gui bytes.
    Server decode bang cv2.imdecode (tranh Base64 overhead).
    """
    sm = await manager.connect(client_id, ws)

    try:
        # Send initial handshake
        await ws.send_json(WSResponse(
            state=KioskState.IDLE,
            message=f"Connected as {client_id}",
        ).model_dump())

        while True:
            # ── Receive binary frame from client ──
            data = await ws.receive_bytes()

            # ── Decode frame (JPEG/PNG bytes → BGR numpy) ──
            np_arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                await ws.send_json(WSResponse(
                    state=sm.state,
                    message="Invalid frame data",
                ).model_dump())
                continue

            # ── Process through state machine ──
            response = await sm.process_frame(frame)

            # ── Send JSON response back ──
            await ws.send_json(response.model_dump())

    except WebSocketDisconnect:
        logger.info("Client %s disconnected normally", client_id)
    except Exception as e:
        logger.error("WebSocket error [%s]: %s", client_id, e, exc_info=True)
    finally:
        await manager.disconnect(client_id)


# ============================================================================
# Section 7: REST Endpoints — Management & Enrollment
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check — trang thai server + models."""
    return HealthResponse(
        status="ok" if models.can_authenticate else "degraded",
        tracker_loaded=models.tracker is not None,
        fas_loaded=models.fas is not None,
        recognizer_loaded=models.recognizer is not None,
        matcher_loaded=models.matcher is not None,
        db_size=models.matcher.database_size if models.matcher else 0,
        uptime_seconds=models.uptime,
    )


@app.get("/config")
async def get_config():
    """Tra ve pipeline config hien tai."""
    if models.cfg is None:
        raise HTTPException(500, "Config not loaded")
    return models.cfg.model_dump()


@app.get("/db/persons", response_model=List[PersonOut])
async def list_persons():
    """Danh sach nguoi da enroll."""
    if models.matcher is None:
        raise HTTPException(503, "Matcher not loaded")

    persons = models.matcher.list_persons()
    return [
        PersonOut(
            person_id=p.person_id,
            name=p.name,
            registered_at=p.registered_at.isoformat() if p.registered_at else None,
            num_embeddings=len(p.embeddings) if p.embeddings is not None else 0,
        )
        for p in persons
    ]


# PIN bao ve enrollment — chi nguoi co PIN moi them duoc face vao DB
ENROLL_PIN = "0000"


@app.post("/db/enroll", response_model=EnrollResponse)
async def enroll_person(
    name: str = Form(...),
    pin: str = Form(..., description="PIN bao ve enrollment"),
    images: List[UploadFile] = File(..., description="3-5 anh mat, JPEG/PNG"),
):
    """
    Enroll nguoi moi: upload 3-5 anh → detect → extract embedding → save DB.

    Yeu cau PIN dung moi enroll duoc.
    Khong can WebSocket — dung REST multipart upload.
    """
    # PIN gate — chan truoc khi lam bat ky inference nao
    if pin != ENROLL_PIN:
        logger.warning("Enroll rejected: wrong PIN for name=%s", name)
        raise HTTPException(401, "PIN khong dung")

    if not models.can_enroll:
        raise HTTPException(503, "Enrollment modules not loaded")

    if len(images) < 3:
        raise HTTPException(400, "Need at least 3 images")
    if len(images) > 10:
        raise HTTPException(400, "Maximum 10 images")

    loop = asyncio.get_event_loop()

    # ── Decode & detect faces ──
    embeddings = []
    errors = []

    for i, img_file in enumerate(images):
        raw = await img_file.read()
        np_arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            errors.append(f"Image {i}: decode failed")
            continue

        # Detect face (sync — MediaPipe is fast enough)
        detections = models.tracker.detect(frame)
        if not detections:
            errors.append(f"Image {i}: no face detected")
            continue

        det = detections[0]

        # Quality gate
        gk = models.cfg.fas.gatekeeper
        if det.blur_score < gk.blur_threshold:
            errors.append(f"Image {i}: too blurry ({det.blur_score:.0f})")
            continue
        if abs(det.yaw) > gk.yaw_limit:
            errors.append(f"Image {i}: yaw too large ({det.yaw:.1f})")
            continue

        # Extract embedding (offload to thread)
        def _extract(face_fr=det.aligned_face_fr):
            return models.recognizer.extract(face_fr)

        rec_result = await loop.run_in_executor(executor, _extract)
        embeddings.append(rec_result.embedding)

    if len(embeddings) < 3:
        return EnrollResponse(
            success=False,
            message=f"Only {len(embeddings)} valid faces. Need >= 3. Errors: {errors}",
        )

    # ── Save to DB (thread-safe) ──
    person_id = f"{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:6]}"
    emb_matrix = np.array(embeddings, dtype=np.float32)

    with models.matcher_lock:
        try:
            models.matcher.add_person(
                person_id=person_id,
                name=name,
                embeddings=emb_matrix,
                metadata={"enrolled_at": datetime.now().isoformat()},
            )
            models.matcher.save()
        except Exception as e:
            raise HTTPException(500, f"DB save failed: {e}")

    return EnrollResponse(
        success=True,
        person_id=person_id,
        name=name,
        message=f"Enrolled with {len(embeddings)} embeddings. DB: {models.matcher.database_size} persons.",
    )


@app.delete("/db/persons/{person_id}")
async def remove_person(person_id: str):
    """Xoa nguoi khoi DB."""
    if models.matcher is None:
        raise HTTPException(503, "Matcher not loaded")

    with models.matcher_lock:
        removed = models.matcher.remove_person(person_id)
        if not removed:
            raise HTTPException(404, f"Person {person_id} not found")
        models.matcher.save()

    return {"success": True, "message": f"Removed {person_id}"}


# ============================================================================
# Section 8: Run (development only — production dung uvicorn truc tiep)
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        workers=1,           # MUST be 1 — models shared in-process
        log_level="info",
        reload=False,         # True cho dev, False cho prod
    )
