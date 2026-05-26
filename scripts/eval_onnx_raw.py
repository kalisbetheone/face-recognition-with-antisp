"""
Raw ONNX FAS Eval — Chỉ CLS head, không pipeline
====================================================
Chạy thẳng file ONNX lên dataset đã crop sẵn (RetinaFace).
Chỉ dùng output logits → softmax → p_live. Không dùng bất kỳ
module nào trong pipeline (tracker, anti_spoof, preprocessing, v.v.).

Usage:
    python scripts/eval_onnx_raw.py --dataset "C:\\path\\to\\MSU-MSFD"
    python scripts/eval_onnx_raw.py --dataset "..." --split test
    python scripts/eval_onnx_raw.py --dataset "..." --threshold 0.45
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ========================= CONFIG =========================
LIVE_INDEX   = 1          # logits[0]=spoof, logits[1]=live
INPUT_SIZE   = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ========================= FUNCTIONS =========================

def load_session(model_path: str) -> ort.InferenceSession:
    """Load ONNX, ưu tiên CUDA."""
    # Inject nvidia pip DLLs vào PATH (Windows)
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        if spec and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                for bin_dir in Path(base).rglob("bin"):
                    if bin_dir.is_dir():
                        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

    providers = []
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.append(("CUDAExecutionProvider", {
            "device_id": 0,
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "cudnn_conv_use_max_workspace": "1",
        }))
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, opts, providers=providers)
    print(f"  Provider: {sess.get_providers()[0]}")
    return sess


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → (1,3,256,256) float32 ImageNet norm."""
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > INPUT_SIZE else cv2.INTER_LINEAR
    img = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=interp)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[np.newaxis])


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def scan_dataset(root: Path, split: str):
    """Trả về list (path, label) — label: 1=live, 0=spoof."""
    splits = ["train", "test"] if split == "all" else [split]
    samples = []
    for s in splits:
        for label_name, label_int in [("live", 1), ("spoof", 0)]:
            class_dir = root / s / label_name
            if not class_dir.exists():
                continue
            for f in sorted(class_dir.rglob("*")):
                if f.suffix.lower() in IMG_EXT and f.is_file():
                    # subject = parent folder name
                    subj = f.parent.name if f.parent != class_dir else "flat"
                    samples.append((f, label_int, label_name, subj))
    return samples


# ========================= MAIN =========================

def main():
    ap = argparse.ArgumentParser(description="Raw ONNX eval — CLS head only")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default=None, help="ONNX path (auto-detect if omitted)")
    ap.add_argument("--split", default="all", choices=["train", "test", "all"])
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    # Auto-detect model
    if args.model is None:
        candidates = [
            Path(__file__).resolve().parent.parent / "models" / "fas" / "dualstream_fas_v3.onnx",
        ]
        for c in candidates:
            if c.exists():
                args.model = str(c)
                break
        if args.model is None:
            print("[ERROR] Không tìm thấy model. Dùng --model <path>")
            sys.exit(1)

    # ---- Load ----
    print(f"\n{'='*60}")
    print(f"  RAW ONNX EVAL — CLS HEAD ONLY")
    print(f"{'='*60}")
    print(f"\n  Model: {args.model}")
    sess = load_session(args.model)

    input_name = sess.get_inputs()[0].name
    print(f"  Input: {input_name} {sess.get_inputs()[0].shape}")

    # ---- Scan dataset ----
    root = Path(args.dataset)
    samples = scan_dataset(root, args.split)
    n_live  = sum(1 for _, l, _, _ in samples if l == 1)
    n_spoof = sum(1 for _, l, _, _ in samples if l == 0)
    print(f"\n  Dataset: {root}")
    print(f"  Split:   {args.split}")
    print(f"  Total:   {len(samples):,}  (live={n_live:,}, spoof={n_spoof:,})")
    print(f"  Threshold: {args.threshold}")

    if len(samples) == 0:
        print("\n  [ERROR] Không tìm thấy ảnh!")
        sys.exit(1)

    # ---- Eval ----
    try:
        from tqdm import tqdm
        it = tqdm(samples, desc="Inference", unit="img", ncols=90)
    except ImportError:
        it = samples

    tp = tn = fp = fn = err = 0
    live_scores, spoof_scores = [], []
    subj_ok, subj_tot = {}, {}
    times = []

    for fpath, gt, gt_name, subj in it:
        img = cv2.imread(str(fpath))
        if img is None:
            err += 1
            continue

        blob = preprocess(img)

        t0 = time.perf_counter()
        logits = sess.run(["logits"], {input_name: blob})[0][0]   # (2,)
        times.append((time.perf_counter() - t0) * 1000)

        p_live = float(softmax(logits)[LIVE_INDEX])
        pred = int(p_live >= args.threshold)

        # scores
        if gt == 1:
            live_scores.append(p_live)
        else:
            spoof_scores.append(p_live)

        # confusion
        if gt == 1 and pred == 1: tp += 1
        elif gt == 0 and pred == 0: tn += 1
        elif gt == 0 and pred == 1: fp += 1
        else: fn += 1

        # per-subject
        key = f"{gt_name}/{subj}"
        subj_tot[key] = subj_tot.get(key, 0) + 1
        if gt == pred:
            subj_ok[key] = subj_ok.get(key, 0) + 1

    # ---- Results ----
    total_cls = tp + tn + fp + fn
    acc   = (tp + tn) / total_cls * 100 if total_cls else 0
    apcer = fp / (fp + tn) * 100 if (fp + tn) else 0
    bpcer = fn / (fn + tp) * 100 if (fn + tp) else 0
    acer  = (apcer + bpcer) / 2

    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"\n  ┌────────────────────────────────────┐")
    print(f"  │  ACCURACY:  {acc:6.2f}%                 │")
    print(f"  │  APCER:     {apcer:6.2f}%  (spoof→live)  │")
    print(f"  │  BPCER:     {bpcer:6.2f}%  (live→spoof)  │")
    print(f"  │  ACER:      {acer:6.2f}%  (average)      │")
    print(f"  └────────────────────────────────────┘")

    print(f"\n  Confusion Matrix:")
    print(f"  {'':>18} Pred LIVE   Pred SPOOF")
    print(f"  {'GT LIVE':>18}   {tp:>7,}     {fn:>7,}")
    print(f"  {'GT SPOOF':>18}   {fp:>7,}     {tn:>7,}")
    print(f"  Errors (imread fail): {err}")

    if live_scores:
        ls = np.array(live_scores)
        print(f"\n  Live  scores: mean={ls.mean():.4f}  std={ls.std():.4f}  "
              f"min={ls.min():.4f}  max={ls.max():.4f}")
    if spoof_scores:
        ss = np.array(spoof_scores)
        print(f"  Spoof scores: mean={ss.mean():.4f}  std={ss.std():.4f}  "
              f"min={ss.min():.4f}  max={ss.max():.4f}")
    if live_scores and spoof_scores:
        print(f"  Separability: {np.mean(live_scores) - np.mean(spoof_scores):.4f}")

    if times:
        t = np.array(times)
        print(f"\n  Latency: mean={t.mean():.2f}ms  median={np.median(t):.2f}ms  "
              f"p95={np.percentile(t,95):.2f}ms")
        print(f"  Throughput: ~{1000/t.mean():.0f} img/s")

    # ---- Per-subject ----
    print(f"\n  Per-subject breakdown:")
    saccs = []
    for key in sorted(subj_tot):
        tot = subj_tot[key]
        ok  = subj_ok.get(key, 0)
        a   = ok / tot * 100
        saccs.append(a)
        flag = " ⚠" if a < 70 else ""
        print(f"    {key:>30s}: {ok:>5}/{tot:<5} = {a:6.2f}%{flag}")

    if saccs:
        sa = np.array(saccs)
        print(f"\n  Subject acc: mean={sa.mean():.2f}%  std={sa.std():.2f}%  "
              f"min={sa.min():.2f}%  max={sa.max():.2f}%")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
