"""
FAS Dataset Evaluator — ISO/IEC 30107-3 Metrics
===================================================
Danh gia hieu nang FAS tren local dataset voi cau truc:

    DATASET_DIR/
    ├── live/
    │   ├── subject_01/  (*.jpg, *.png)
    │   └── subject_02/
    └── spoof/
        ├── subject_01/
        └── subject_03/

Pipeline DONG BO per-image (khong dung camera, khong dung FASManager):
    1. imread → Tram 2 (tracker.detect) → aligned_face_fas
    2. aligned_face_fas → Tram 3 (fas.predict) → p_live score
    3. Thu thap tat ca scores → tinh metrics + ve do thi

Metrics (ISO/IEC 30107-3):
    APCER = FP / (FP + TN)   — Attack bypasses
    BPCER = FN / (FN + TP)   — Bona fide rejected
    ACER  = (APCER + BPCER) / 2

Usage:
    cd fas_attendance
    python scripts/eval_dataset.py --dataset C:/path/to/dataset
    python scripts/eval_dataset.py --dataset D:/FAS_Data --threshold 0.5
    python scripts/eval_dataset.py --dataset D:/FAS_Data --config config/pipeline_config.yaml
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# --- Project root vao sys.path ---
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============================================================================
# Section 1: Data Structures
# ============================================================================

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


@dataclass
class SampleResult:
    """Ket qua xu ly 1 anh."""
    filepath: str
    subject_id: str
    ground_truth: int           # 1 = live, 0 = spoof
    ground_truth_label: str     # "live" / "spoof"
    p_live: float = -1.0       # -1 = chua xu ly
    predicted_label: str = ""   # "live" / "spoof" / "fte"
    face_found: bool = False
    error: str = ""
    latency_ms: float = 0.0


@dataclass
class EvalMetrics:
    """ISO/IEC 30107-3 metrics."""
    total_images: int = 0
    total_live: int = 0
    total_spoof: int = 0
    fte_count: int = 0          # Failure To Enroll (no face)
    error_count: int = 0        # Anh loi khong doc duoc

    # Binary classification (sau khi bo FTE)
    tp: int = 0                 # True Positive  (live classified as live)
    tn: int = 0                 # True Negative  (spoof classified as spoof)
    fp: int = 0                 # False Positive (spoof classified as live)
    fn: int = 0                 # False Negative (live classified as spoof)

    accuracy: float = 0.0
    apcer: float = 0.0          # Attack Presentation Classification Error Rate
    bpcer: float = 0.0          # Bona Fide Presentation Classification Error Rate
    acer: float = 0.0           # Average Classification Error Rate

    threshold: float = 0.5
    mean_live_score: float = 0.0
    mean_spoof_score: float = 0.0
    std_live_score: float = 0.0
    std_spoof_score: float = 0.0


# ============================================================================
# Section 2: Dataset Discovery
# ============================================================================

def discover_dataset(dataset_dir: Path) -> List[Tuple[Path, int, str, str]]:
    """
    Scan dataset directory va tra ve danh sach (filepath, gt, label, subject_id).

    Args:
        dataset_dir: Duong dan goc chua live/ va spoof/

    Returns:
        List of (Path, ground_truth_int, ground_truth_label, subject_id)
    """
    live_dir = dataset_dir / "live"
    spoof_dir = dataset_dir / "spoof"

    if not live_dir.exists() and not spoof_dir.exists():
        print(f"[ERROR] Khong tim thay thu muc live/ hoac spoof/ trong: {dataset_dir}")
        sys.exit(1)

    samples: List[Tuple[Path, int, str, str]] = []

    for class_dir, gt_int, gt_label in [
        (live_dir, 1, "live"),
        (spoof_dir, 0, "spoof"),
    ]:
        if not class_dir.exists():
            print(f"[WARNING] Thu muc khong ton tai: {class_dir}")
            continue

        for subject_dir in sorted(class_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            subject_id = subject_dir.name

            for img_path in sorted(subject_dir.iterdir()):
                if img_path.suffix.lower() in _IMAGE_EXTENSIONS:
                    samples.append((img_path, gt_int, gt_label, subject_id))

    return samples


# ============================================================================
# Section 3: Evaluation Engine
# ============================================================================

def run_evaluation(
    samples: List[Tuple[Path, int, str, str]],
    tracker,
    fas,
    threshold: float,
) -> Tuple[List[SampleResult], EvalMetrics]:
    """
    Chay pipeline dong bo tren toan bo dataset.

    Per-image:
      1. cv2.imread
      2. tracker.detect(frame)  → FaceDetection
      3. fas.predict(aligned_face_fas) → p_live
      4. p_live >= threshold → predicted LIVE, else SPOOF

    Args:
        samples:   List tu discover_dataset()
        tracker:   MediaPipeFaceTracker
        fas:       DualStreamFASInference
        threshold: Nguong phan loai

    Returns:
        (List[SampleResult], EvalMetrics)
    """
    try:
        from tqdm import tqdm
        pbar = tqdm(samples, desc="Evaluating", unit="img", ncols=120)
    except ImportError:
        print("[WARNING] tqdm not installed — no progress bar")
        pbar = None

    results: List[SampleResult] = []
    _correct = 0
    _classified = 0

    for img_path, gt_int, gt_label, subject_id in (pbar if pbar else samples):
        sr = SampleResult(
            filepath=str(img_path),
            subject_id=subject_id,
            ground_truth=gt_int,
            ground_truth_label=gt_label,
        )

        t_start = time.perf_counter()

        try:
            # --- Step 1: Doc anh ---
            frame = cv2.imread(str(img_path))
            if frame is None:
                sr.error = "cv2.imread returned None"
                sr.predicted_label = "error"
                results.append(sr)
                continue

            # --- Step 2: Tram 2 — Tracker ---
            detections = tracker.detect(frame)
            if len(detections) == 0:
                sr.predicted_label = "fte"
                sr.face_found = False
                results.append(sr)
                continue

            det = detections[0]
            sr.face_found = True

            # --- Step 3: Tram 3 — FAS (Direct single-frame) ---
            fas_result = fas.predict(det.aligned_face_fas)
            sr.p_live = fas_result.live_score

            # --- Step 4: Classify ---
            if sr.p_live >= threshold:
                sr.predicted_label = "live"
            else:
                sr.predicted_label = "spoof"

            # --- Live accuracy tracking ---
            _classified += 1
            if sr.predicted_label == sr.ground_truth_label:
                _correct += 1
            if pbar is not None and _classified > 0:
                pbar.set_postfix_str(
                    f"acc={_correct / _classified * 100:.2f}%"
                )

        except Exception as e:
            sr.error = str(e)
            sr.predicted_label = "error"

        sr.latency_ms = (time.perf_counter() - t_start) * 1000.0
        results.append(sr)

    # --- Compute metrics ---
    metrics = compute_metrics(results, threshold)

    return results, metrics


# ============================================================================
# Section 4: Metrics Computation (ISO/IEC 30107-3)
# ============================================================================

def compute_metrics(results: List[SampleResult], threshold: float) -> EvalMetrics:
    """
    Tinh metrics tu danh sach ket qua.

    Quy uoc:
      Positive class = Live  (GT=1)
      Negative class = Spoof (GT=0)

      TP: GT=live,  predicted=live
      TN: GT=spoof, predicted=spoof
      FP: GT=spoof, predicted=live   (attack bypass — APCER)
      FN: GT=live,  predicted=spoof  (bona fide reject — BPCER)
    """
    m = EvalMetrics(threshold=threshold)

    live_scores: List[float] = []
    spoof_scores: List[float] = []

    for sr in results:
        m.total_images += 1
        if sr.ground_truth == 1:
            m.total_live += 1
        else:
            m.total_spoof += 1

        if sr.predicted_label == "error":
            m.error_count += 1
            continue
        if sr.predicted_label == "fte":
            m.fte_count += 1
            continue

        # Thu thap scores cho statistics
        if sr.ground_truth == 1:
            live_scores.append(sr.p_live)
        else:
            spoof_scores.append(sr.p_live)

        # Confusion matrix
        if sr.ground_truth == 1 and sr.predicted_label == "live":
            m.tp += 1
        elif sr.ground_truth == 0 and sr.predicted_label == "spoof":
            m.tn += 1
        elif sr.ground_truth == 0 and sr.predicted_label == "live":
            m.fp += 1
        elif sr.ground_truth == 1 and sr.predicted_label == "spoof":
            m.fn += 1

    # --- Derived metrics ---
    total_classified = m.tp + m.tn + m.fp + m.fn
    if total_classified > 0:
        m.accuracy = (m.tp + m.tn) / total_classified

    # APCER = FP / (FP + TN) — ty le spoof vuot qua
    if (m.fp + m.tn) > 0:
        m.apcer = m.fp / (m.fp + m.tn)

    # BPCER = FN / (FN + TP) — ty le live bi tu choi
    if (m.fn + m.tp) > 0:
        m.bpcer = m.fn / (m.fn + m.tp)

    # ACER = (APCER + BPCER) / 2
    m.acer = (m.apcer + m.bpcer) / 2.0

    # Score statistics
    if live_scores:
        m.mean_live_score = float(np.mean(live_scores))
        m.std_live_score = float(np.std(live_scores))
    if spoof_scores:
        m.mean_spoof_score = float(np.mean(spoof_scores))
        m.std_spoof_score = float(np.std(spoof_scores))

    return m


# ============================================================================
# Section 5: Report Printer (Pretty Console)
# ============================================================================

def print_report(metrics: EvalMetrics, elapsed_total: float) -> None:
    """In bao cao dang bang chuyen nghiep ra console."""

    w = 62  # table width

    print()
    print("=" * w)
    print("  FAS EVALUATION REPORT — ISO/IEC 30107-3")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * w)

    # --- Dataset Summary ---
    print()
    print("  DATASET SUMMARY")
    print("  " + "-" * (w - 4))
    print(f"  {'Total images':<30s} {metrics.total_images:>8d}")
    print(f"  {'  Live (GT=1)':<30s} {metrics.total_live:>8d}")
    print(f"  {'  Spoof (GT=0)':<30s} {metrics.total_spoof:>8d}")
    print(f"  {'  FTE (no face found)':<30s} {metrics.fte_count:>8d}")
    print(f"  {'  Errors (unreadable)':<30s} {metrics.error_count:>8d}")
    evaluated = metrics.tp + metrics.tn + metrics.fp + metrics.fn
    print(f"  {'  Successfully evaluated':<30s} {evaluated:>8d}")

    # --- Confusion Matrix ---
    print()
    print("  CONFUSION MATRIX")
    print("  " + "-" * (w - 4))
    print(f"  {'':>20s} {'Pred LIVE':>12s} {'Pred SPOOF':>12s}")
    print(f"  {'GT LIVE':>20s} {metrics.tp:>12d} {metrics.fn:>12d}")
    print(f"  {'GT SPOOF':>20s} {metrics.fp:>12d} {metrics.tn:>12d}")

    # --- ISO 30107-3 Metrics ---
    print()
    print("  ISO/IEC 30107-3 METRICS")
    print("  " + "-" * (w - 4))
    print(f"  {'Threshold':<30s} {metrics.threshold:>8.4f}")
    print(f"  {'Accuracy':<30s} {metrics.accuracy:>8.4f}   "
          f"({metrics.accuracy * 100:.2f}%)")
    print(f"  {'APCER  (attack bypass)':<30s} {metrics.apcer:>8.4f}   "
          f"({metrics.apcer * 100:.2f}%)")
    print(f"  {'BPCER  (bona fide reject)':<30s} {metrics.bpcer:>8.4f}   "
          f"({metrics.bpcer * 100:.2f}%)")
    print(f"  {'ACER   (average)':<30s} {metrics.acer:>8.4f}   "
          f"({metrics.acer * 100:.2f}%)")

    # --- Score Statistics ---
    print()
    print("  SCORE DISTRIBUTION")
    print("  " + "-" * (w - 4))
    print(f"  {'Live  scores (mean +/- std)':<30s} "
          f"{metrics.mean_live_score:>6.4f} +/- {metrics.std_live_score:.4f}")
    print(f"  {'Spoof scores (mean +/- std)':<30s} "
          f"{metrics.mean_spoof_score:>6.4f} +/- {metrics.std_spoof_score:.4f}")

    sep = metrics.mean_live_score - metrics.mean_spoof_score
    print(f"  {'Separability (live - spoof)':<30s} {sep:>6.4f}")

    # --- Timing ---
    print()
    print("  PERFORMANCE")
    print("  " + "-" * (w - 4))
    print(f"  {'Total time':<30s} {elapsed_total:>8.1f}s")
    if evaluated > 0:
        ms_per = elapsed_total / evaluated * 1000
        print(f"  {'Avg per image':<30s} {ms_per:>8.1f}ms")

    print()
    print("=" * w)


# ============================================================================
# Section 6: CSV Export
# ============================================================================

def export_csv(
    results: List[SampleResult],
    output_path: Path,
) -> None:
    """Xuat ket qua per-image ra CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "filepath", "subject_id",
        "ground_truth", "ground_truth_label",
        "p_live", "predicted_label",
        "face_found", "error", "latency_ms",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sr in results:
            writer.writerow({
                "filepath": sr.filepath,
                "subject_id": sr.subject_id,
                "ground_truth": sr.ground_truth,
                "ground_truth_label": sr.ground_truth_label,
                "p_live": f"{sr.p_live:.6f}" if sr.p_live >= 0 else "",
                "predicted_label": sr.predicted_label,
                "face_found": sr.face_found,
                "error": sr.error,
                "latency_ms": f"{sr.latency_ms:.1f}",
            })

    print(f"\n  CSV exported: {output_path}")
    print(f"  ({len(results)} rows)")


# ============================================================================
# Section 7: Visualization (Score Distribution Plot)
# ============================================================================

def plot_score_distribution(
    results: List[SampleResult],
    metrics: EvalMetrics,
    output_path: Path,
) -> None:
    """
    Ve Score Distribution KDE Plot.

    - Truc X: FAS Score (0.0 - 1.0)
    - Truc Y: Density
    - Xanh: Live scores, Do: Spoof scores
    - Duong gach dut tai threshold
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("\n  [WARNING] matplotlib/seaborn not installed — skip plot")
        print("  Install: pip install matplotlib seaborn")
        return

    # --- Thu thap scores ---
    live_scores = [
        sr.p_live for sr in results
        if sr.ground_truth == 1 and sr.p_live >= 0
    ]
    spoof_scores = [
        sr.p_live for sr in results
        if sr.ground_truth == 0 and sr.p_live >= 0
    ]

    if not live_scores and not spoof_scores:
        print("\n  [WARNING] No valid scores to plot")
        return

    # --- Figure ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=150)

    # KDE / Histogram
    bins = np.linspace(0, 1, 51)

    if live_scores:
        sns.kdeplot(
            live_scores, ax=ax, color="#2196F3", fill=True, alpha=0.3,
            linewidth=2, label=f"Live (n={len(live_scores)})",
            clip=(0, 1), bw_adjust=0.8,
        )
        ax.hist(
            live_scores, bins=bins, density=True,
            color="#2196F3", alpha=0.15, edgecolor="none",
        )

    if spoof_scores:
        sns.kdeplot(
            spoof_scores, ax=ax, color="#F44336", fill=True, alpha=0.3,
            linewidth=2, label=f"Spoof (n={len(spoof_scores)})",
            clip=(0, 1), bw_adjust=0.8,
        )
        ax.hist(
            spoof_scores, bins=bins, density=True,
            color="#F44336", alpha=0.15, edgecolor="none",
        )

    # Threshold line
    ax.axvline(
        x=metrics.threshold, color="#FF9800", linestyle="--",
        linewidth=2, label=f"Threshold = {metrics.threshold:.2f}",
    )

    # --- Annotations ---
    y_max = ax.get_ylim()[1]

    # APCER / BPCER text
    text_lines = [
        f"Accuracy = {metrics.accuracy * 100:.2f}%",
        f"APCER = {metrics.apcer * 100:.2f}%",
        f"BPCER = {metrics.bpcer * 100:.2f}%",
        f"ACER = {metrics.acer * 100:.2f}%",
    ]
    ax.text(
        0.97, 0.95, "\n".join(text_lines),
        transform=ax.transAxes,
        verticalalignment="top", horizontalalignment="right",
        fontsize=10, fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9),
    )

    # --- Styling ---
    ax.set_xlabel("FAS Score (p_live)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title(
        "FAS Score Distribution — Live vs Spoof",
        fontsize=14, fontweight="bold", pad=15,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # --- Save ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Plot saved: {output_path}")


# ============================================================================
# Section 8: Entry Point
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FAS Dataset Evaluator — ISO/IEC 30107-3 Metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/eval_dataset.py --dataset C:/FAS_Data
  python scripts/eval_dataset.py --dataset D:/datasets/fas --threshold 0.4
  python scripts/eval_dataset.py --dataset ./data --config config/pipeline_config.yaml
        """,
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str, required=True,
        help="Path to dataset root (must contain live/ and/or spoof/ subdirs)",
    )
    parser.add_argument(
        "--config", "-c",
        type=str, default="config/pipeline_config.yaml",
        help="Pipeline config YAML (default: config/pipeline_config.yaml)",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float, default=None,
        help="Override classification threshold (default: from config fas.threshold)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str, default=None,
        help="Output directory for CSV and plot (default: dataset_dir parent)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_dir = Path(args.dataset).resolve()
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset path not found: {dataset_dir}")
        sys.exit(1)

    # --- Output directory ---
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    else:
        out_dir = _PROJECT_ROOT

    csv_path = out_dir / "fas_evaluation_results.csv"
    plot_path = out_dir / "fas_evaluation_plot.png"

    # --- Banner ---
    print()
    print("=" * 62)
    print("  FAS DATASET EVALUATOR")
    print("  ISO/IEC 30107-3 Compliance Metrics")
    print("=" * 62)
    print(f"  Dataset:   {dataset_dir}")
    print(f"  Config:    {args.config}")

    # ------------------------------------------------------------------
    # Step 1: Discover dataset
    # ------------------------------------------------------------------
    print()
    print("[1/5] Scanning dataset...")
    samples = discover_dataset(dataset_dir)
    n_live = sum(1 for _, gt, _, _ in samples if gt == 1)
    n_spoof = sum(1 for _, gt, _, _ in samples if gt == 0)
    print(f"  Found {len(samples)} images (live={n_live}, spoof={n_spoof})")

    if len(samples) == 0:
        print("[ERROR] No images found. Check dataset structure.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 2: Load modules (Tracker + FAS only)
    # ------------------------------------------------------------------
    print()
    print("[2/5] Loading pipeline modules...")

    # Change working directory to project root for config paths
    os.chdir(str(_PROJECT_ROOT))

    from config.settings import load_config
    cfg = load_config(args.config)

    # Threshold: CLI override > config default
    threshold = args.threshold if args.threshold is not None else cfg.fas.threshold
    print(f"  Threshold: {threshold}")

    # Load Tracker
    from core.tracker import create_tracker
    try:
        tracker = create_tracker(cfg.detector)
        tracker.warmup()
        print("  [OK] Tracker (MediaPipe) loaded")
    except Exception as e:
        print(f"  [FAIL] Tracker: {e}")
        sys.exit(1)

    # Load FAS
    from core.anti_spoof import create_anti_spoof
    try:
        fas = create_anti_spoof(cfg.fas, cfg.device)
        fas.warmup()
        print("  [OK] FAS (DualStreamFAS ONNX) loaded")
    except Exception as e:
        print(f"  [FAIL] FAS: {e}")
        print(f"  TIP: Dung conda env co onnxruntime-gpu:")
        print(f"       conda activate ai-project")
        print(f"       python scripts/eval_dataset.py ...")
        sys.exit(1)

    # Log ONNX internals + provider
    onnx_model = fas._model
    try:
        active_provider = onnx_model.session.get_providers()[0]
    except Exception:
        active_provider = "unknown"
    print(f"  ONNX provider: {active_provider}")
    print(f"  ONNX outputs: {onnx_model.output_names}")
    print(f"  _depth_idx={onnx_model._depth_idx}, "
          f"_logits_idx={onnx_model._logits_idx}, "
          f"_proj_idx={onnx_model._proj_idx}")

    # ------------------------------------------------------------------
    # Step 3: Run evaluation
    # ------------------------------------------------------------------
    print()
    print("[3/5] Running evaluation pipeline...")
    print()

    t_start = time.monotonic()
    results, metrics = run_evaluation(samples, tracker, fas, threshold)
    elapsed = time.monotonic() - t_start

    # ------------------------------------------------------------------
    # Step 4: Print report
    # ------------------------------------------------------------------
    print()
    print("[4/5] Generating report...")
    print_report(metrics, elapsed)

    # ------------------------------------------------------------------
    # Step 5: Export CSV + Plot
    # ------------------------------------------------------------------
    print()
    print("[5/5] Exporting results...")
    export_csv(results, csv_path)
    plot_score_distribution(results, metrics, plot_path)

    # --- Cleanup ---
    tracker.close()

    print()
    print("  Done!")
    print()


if __name__ == "__main__":
    main()
