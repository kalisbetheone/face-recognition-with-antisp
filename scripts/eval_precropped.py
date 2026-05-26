"""
FAS Eval — Pre-cropped Dataset (No Face Detection)
=====================================================
Dùng trực tiếp ảnh đã crop bởi RetinaFace, bỏ qua MediaPipe/tracker.
Đo accuracy thực sự của model ONNX trên data đúng distribution training.

Cấu trúc dataset:
    DATASET_DIR/
    ├── train/
    │   ├── live/
    │   │   ├── 001/ (*.jpg)
    │   │   └── 002/
    │   └── spoof/
    │       ├── 001/
    │       └── 002/
    └── test/
        ├── live/
        └── spoof/

Usage:
    python scripts/eval_precropped.py --dataset "C:\\Users\\Admin\\Downloads\\MSU-MSFD\\content\\sample_data\\MSU-MSFD"
    python scripts/eval_precropped.py --dataset "..." --split test --threshold 0.5
    python scripts/eval_precropped.py --dataset "..." --split all
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# --- Project root ---
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============================================================================
# ONNX Session — Lightweight, direct load
# ============================================================================

def create_onnx_session(model_path: str):
    """Load ONNX model với GPU nếu có, fallback CPU."""
    import onnxruntime as ort

    # Inject nvidia DLL paths (Windows pip install)
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        if spec and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                base_p = Path(base)
                for bin_dir in base_p.rglob("bin"):
                    if bin_dir.is_dir():
                        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

    # Try CUDA first, fallback CPU
    providers_to_try = []
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers_to_try.append((
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "cudnn_conv_use_max_workspace": "1",
            }
        ))
    providers_to_try.append("CPUExecutionProvider")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(model_path, sess_opts, providers=providers_to_try)
    active = session.get_providers()
    print(f"  ONNX providers: {active}")
    return session


# ============================================================================
# Preprocessing — Match training pipeline exactly
# ============================================================================

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def preprocess(face_bgr: np.ndarray, target_size: int = 256) -> np.ndarray:
    """
    BGR uint8 (H,W,3) → (1, 3, 256, 256) float32 ImageNet normalized.
    Exact same as training: resize → RGB → /255 → (x-mean)/std → CHW.
    """
    # Resize to model input
    h, w = face_bgr.shape[:2]
    if h != target_size or w != target_size:
        interp = cv2.INTER_AREA if (h > target_size or w > target_size) else cv2.INTER_LINEAR
        face_bgr = cv2.resize(face_bgr, (target_size, target_size), interpolation=interp)

    # BGR → RGB → float32 → normalize
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD

    # HWC → CHW → batch
    blob = rgb.transpose(2, 0, 1)
    blob = np.expand_dims(blob, 0)
    return np.ascontiguousarray(blob)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


# ============================================================================
# Dataset Discovery
# ============================================================================

_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_dataset(
    dataset_dir: Path,
    split: str = "test",
) -> List[Tuple[Path, int, str, str]]:
    """
    Scan dataset. split = "train", "test", or "all".
    Returns: List[(filepath, gt_int, gt_label, subject_id)]
    """
    splits_to_scan = []
    if split == "all":
        splits_to_scan = ["train", "test"]
    else:
        splits_to_scan = [split]

    samples = []
    for s in splits_to_scan:
        split_dir = dataset_dir / s
        if not split_dir.exists():
            # Fallback: dataset might not have train/test split
            split_dir = dataset_dir
            if s != splits_to_scan[0]:
                continue

        for gt_label, gt_int in [("live", 1), ("spoof", 0)]:
            class_dir = split_dir / gt_label
            if not class_dir.exists():
                print(f"  [WARN] Không tìm thấy: {class_dir}")
                continue

            for subject_dir in sorted(class_dir.iterdir()):
                if not subject_dir.is_dir():
                    # Images trực tiếp trong class_dir (không có subject subfolder)
                    if subject_dir.suffix.lower() in _IMAGE_EXT:
                        samples.append((subject_dir, gt_int, gt_label, "unknown"))
                    continue

                subject_id = subject_dir.name
                for img_path in sorted(subject_dir.iterdir()):
                    if img_path.suffix.lower() in _IMAGE_EXT:
                        samples.append((img_path, gt_int, gt_label, subject_id))

    return samples


# ============================================================================
# Evaluation
# ============================================================================

@dataclass
class EvalResult:
    total: int = 0
    live_count: int = 0
    spoof_count: int = 0
    error_count: int = 0

    tp: int = 0  # live → live
    tn: int = 0  # spoof → spoof
    fp: int = 0  # spoof → live
    fn: int = 0  # live → spoof

    live_scores: list = field(default_factory=list)
    spoof_scores: list = field(default_factory=list)

    # Per-subject
    subject_correct: Dict = field(default_factory=lambda: defaultdict(int))
    subject_total: Dict = field(default_factory=lambda: defaultdict(int))


def run_eval(
    session,
    samples: List[Tuple[Path, int, str, str]],
    threshold: float = 0.5,
    live_index: int = 1,
) -> EvalResult:
    """
    Chạy inference trên toàn bộ pre-cropped dataset.
    Không qua face detection — ảnh đã crop sẵn.
    """
    try:
        from tqdm import tqdm
        iterator = tqdm(samples, desc="Eval (no crop)", unit="img", ncols=100)
    except ImportError:
        iterator = samples
        print(f"  Processing {len(samples)} images...")

    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    r = EvalResult()
    batch_times = []

    for img_path, gt_int, gt_label, subject_id in iterator:
        r.total += 1
        if gt_int == 1:
            r.live_count += 1
        else:
            r.spoof_count += 1

        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            r.error_count += 1
            continue

        # Preprocess — direct resize, no face detection
        blob = preprocess(img, target_size=256)

        # Inference
        t0 = time.perf_counter()
        raw = session.run(output_names, {input_name: blob})
        dt = (time.perf_counter() - t0) * 1000.0
        batch_times.append(dt)

        # Parse
        logits = raw[0][0]  # (2,)
        probs = softmax(logits)
        p_live = float(probs[live_index])

        # Classify
        pred_live = p_live >= threshold

        # Confusion matrix
        if gt_int == 1:
            r.live_scores.append(p_live)
            if pred_live:
                r.tp += 1
            else:
                r.fn += 1
        else:
            r.spoof_scores.append(p_live)
            if pred_live:
                r.fp += 1
            else:
                r.tn += 1

        # Per-subject
        r.subject_total[f"{gt_label}/{subject_id}"] += 1
        if (gt_int == 1 and pred_live) or (gt_int == 0 and not pred_live):
            r.subject_correct[f"{gt_label}/{subject_id}"] += 1

    # Timing
    if batch_times:
        print(f"\n  Inference time: mean={np.mean(batch_times):.2f}ms, "
              f"median={np.median(batch_times):.2f}ms, "
              f"p95={np.percentile(batch_times, 95):.2f}ms")

    return r


# ============================================================================
# Reporting
# ============================================================================

def print_report(r: EvalResult, threshold: float):
    """In báo cáo chi tiết."""
    classified = r.tp + r.tn + r.fp + r.fn
    accuracy = (r.tp + r.tn) / classified * 100 if classified > 0 else 0

    # ISO 30107-3
    apcer = r.fp / (r.fp + r.tn) * 100 if (r.fp + r.tn) > 0 else 0
    bpcer = r.fn / (r.fn + r.tp) * 100 if (r.fn + r.tp) > 0 else 0
    acer = (apcer + bpcer) / 2

    print("\n" + "=" * 70)
    print("  FAS EVALUATION — PRE-CROPPED (RetinaFace, no MediaPipe)")
    print("=" * 70)

    print(f"\n  Dataset:     {r.total:,} images ({r.live_count:,} live, {r.spoof_count:,} spoof)")
    print(f"  Errors:      {r.error_count}")
    print(f"  Threshold:   {threshold}")

    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  ACCURACY: {accuracy:6.2f}%               │")
    print(f"  └─────────────────────────────────┘")

    print(f"\n  Confusion Matrix:")
    print(f"  {'':>20} Pred LIVE   Pred SPOOF")
    print(f"  {'GT LIVE':>20}   {r.tp:>7,}     {r.fn:>7,}")
    print(f"  {'GT SPOOF':>20}   {r.fp:>7,}     {r.tn:>7,}")

    print(f"\n  ISO/IEC 30107-3 Metrics:")
    print(f"    APCER  (spoof→live):   {apcer:.2f}%")
    print(f"    BPCER  (live→spoof):   {bpcer:.2f}%")
    print(f"    ACER   (average):      {acer:.2f}%")

    # Score distribution
    if r.live_scores:
        ls = np.array(r.live_scores)
        print(f"\n  Live  scores: mean={ls.mean():.4f}, std={ls.std():.4f}, "
              f"min={ls.min():.4f}, max={ls.max():.4f}")
    if r.spoof_scores:
        ss = np.array(r.spoof_scores)
        print(f"  Spoof scores: mean={ss.mean():.4f}, std={ss.std():.4f}, "
              f"min={ss.min():.4f}, max={ss.max():.4f}")

    if r.live_scores and r.spoof_scores:
        sep = np.mean(r.live_scores) - np.mean(r.spoof_scores)
        print(f"  Separability (live_mean - spoof_mean): {sep:.4f}")

    # Per-subject accuracy
    print(f"\n  Per-subject accuracy:")
    subject_accs = []
    for key in sorted(r.subject_total.keys()):
        total = r.subject_total[key]
        correct = r.subject_correct.get(key, 0)
        acc = correct / total * 100 if total > 0 else 0
        subject_accs.append(acc)
        print(f"    {key:>30s}: {correct:>5}/{total:<5} = {acc:6.2f}%")

    if subject_accs:
        print(f"\n  Subject accuracy: mean={np.mean(subject_accs):.2f}%, "
              f"std={np.std(subject_accs):.2f}%, "
              f"min={np.min(subject_accs):.2f}%, max={np.max(subject_accs):.2f}%")

    print("\n" + "=" * 70)

    return accuracy, apcer, bpcer, acer


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="FAS eval on pre-cropped dataset (bypass face detection)"
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Path to pre-cropped dataset (train/test/live/spoof structure)"
    )
    parser.add_argument(
        "--model", type=str,
        default=str(_PROJECT_ROOT / "models" / "fas" / "dualstream_fas_v3.onnx"),
        help="Path to ONNX model"
    )
    parser.add_argument(
        "--split", type=str, default="all",
        choices=["train", "test", "all"],
        help="Which split to eval (default: all)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Classification threshold (default: 0.5)"
    )
    parser.add_argument(
        "--live-index", type=int, default=1,
        help="Index of 'live' class in softmax output (default: 1)"
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset không tồn tại: {dataset_dir}")
        sys.exit(1)

    # --- Load model ---
    print(f"\n[1/3] Loading ONNX model: {args.model}")
    session = create_onnx_session(args.model)

    # --- Discover dataset ---
    print(f"\n[2/3] Scanning dataset: {dataset_dir} (split={args.split})")
    samples = discover_dataset(dataset_dir, split=args.split)
    print(f"  Found {len(samples):,} images")

    if not samples:
        print("[ERROR] Không tìm thấy ảnh nào!")
        sys.exit(1)

    # Count per split
    live_count = sum(1 for _, gt, _, _ in samples if gt == 1)
    spoof_count = sum(1 for _, gt, _, _ in samples if gt == 0)
    print(f"  Live: {live_count:,}, Spoof: {spoof_count:,}")

    # --- Run eval ---
    print(f"\n[3/3] Running evaluation (threshold={args.threshold}, live_index={args.live_index})...")
    result = run_eval(session, samples, threshold=args.threshold, live_index=args.live_index)

    # --- Report ---
    accuracy, apcer, bpcer, acer = print_report(result, args.threshold)

    # --- Also try with live_index=0 if accuracy < 50% (class might be swapped) ---
    if accuracy < 50.0 and args.live_index == 1:
        print("\n\n⚠️  Accuracy < 50% — thử đảo class index (live_index=0)...")
        result2 = run_eval(session, samples, threshold=args.threshold, live_index=0)
        acc2, _, _, _ = print_report(result2, args.threshold)
        if acc2 > accuracy:
            print(f"\n  ✓ live_index=0 cho kết quả tốt hơn: {acc2:.2f}% vs {accuracy:.2f}%")
            print(f"  → Logits[0] = live, Logits[1] = spoof (ngược với mặc định)")


if __name__ == "__main__":
    main()
