"""
ONNX Runtime Session Factory
==============================
Quan ly tao va cache ONNX sessions.
Ho tro GPU/CPU/TensorRT providers tuy config.

Strategy:
  1. Tu dong inject nvidia pip DLL paths vao os.environ["PATH"]
     (cudnn, cublas, etc. cai qua pip nam ngoai system PATH)
  2. Verify TensorRT DLL truoc khi dung
  3. Fallback chain: TRT → CUDA → CPU
"""

from __future__ import annotations

import ctypes
import glob
import os
import site
import sys
from pathlib import Path
from typing import List

from utils.logger import get_logger

logger = get_logger(__name__)

_session_cache: dict[str, object] = {}
_path_injected: bool = False


# ============================================================================
# PATH injection cho nvidia pip packages (cudnn, cublas, etc.)
# ============================================================================

def _inject_nvidia_dll_paths() -> None:
    """
    Them nvidia pip package DLL dirs vao PATH.

    Khi cai `pip install nvidia-cudnn-cu12`, DLLs nam tai:
      site-packages/nvidia/cudnn/bin/cudnn64_9.dll
      site-packages/nvidia/cublas/bin/cublas64_12.dll
      ...

    ORT can cac DLLs nay trong PATH de load CUDA provider.
    Ham nay tu dong tim va inject vao os.environ["PATH"].
    """
    global _path_injected
    if _path_injected:
        return

    current_path = os.environ.get("PATH", "")
    new_dirs: list[str] = []

    # Tim tat ca nvidia/*/bin/ dirs trong site-packages
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        nvidia_root = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia_root):
            continue

        for subdir in os.listdir(nvidia_root):
            bin_dir = os.path.join(nvidia_root, subdir, "bin")
            if os.path.isdir(bin_dir) and bin_dir not in current_path:
                new_dirs.append(bin_dir)

    if new_dirs:
        os.environ["PATH"] = os.pathsep.join(new_dirs) + os.pathsep + current_path
        logger.info(
            "Injected %d nvidia DLL paths into PATH: %s",
            len(new_dirs),
            [os.path.basename(os.path.dirname(d)) for d in new_dirs],
        )
    else:
        logger.debug("No nvidia pip DLL dirs found to inject")

    _path_injected = True


# ============================================================================
# Provider verification
# ============================================================================

def _is_tensorrt_usable() -> bool:
    """Check TensorRT that su dung duoc (nvinfer DLL loadable)."""
    for dll in ["nvinfer.dll", "nvinfer_10.dll", "nvinfer_8.dll",
                "libnvinfer.so", "libnvinfer.so.10", "libnvinfer.so.8"]:
        try:
            ctypes.CDLL(dll)
            return True
        except OSError:
            continue
    return False


def _is_cudnn_usable() -> bool:
    """
    Check cuDNN DLL ton tai trong PATH (sau khi da inject).
    Dung file search thay vi ctypes.CDLL (ctypes co the fail
    do dependency chain ngay ca khi file ton tai).
    """
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    cudnn_names = ["cudnn64_9.dll", "cudnn64_8.dll"]

    for d in path_dirs:
        for name in cudnn_names:
            if os.path.isfile(os.path.join(d, name)):
                logger.debug("Found %s in %s", name, d)
                return True

    # Linux
    for name in ["libcudnn.so", "libcudnn.so.9", "libcudnn.so.8"]:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue

    return False


def _get_verified_providers(
    target: str = "pc_gpu",
    gpu_id: int = 0,
    num_threads: int = 4,
) -> list:
    """Tra ve provider list da verify kha dung."""
    import onnxruntime as ort

    cpu = ("CPUExecutionProvider", {"intra_op_num_threads": num_threads})

    if target == "cpu_only":
        return [cpu]

    available = set(ort.get_available_providers())
    providers = []

    # --- TensorRT ---
    if (target in ("pc_gpu", "jetson")
            and "TensorrtExecutionProvider" in available
            and _is_tensorrt_usable()):
        providers.append((
            "TensorrtExecutionProvider", {
                "device_id": gpu_id,
                "trt_max_workspace_size": 1 << 30,
                "trt_fp16_enable": True,
            }
        ))
        logger.info("TensorRT: verified usable")
    elif "TensorrtExecutionProvider" in available:
        logger.info("TensorRT: available but nvinfer DLL missing — SKIPPED")

    # --- CUDA (chi them khi cuDNN loadable) ---
    if (target in ("pc_gpu", "jetson")
            and "CUDAExecutionProvider" in available):
        if _is_cudnn_usable():
            providers.append((
                "CUDAExecutionProvider", {
                    "device_id": gpu_id,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "cudnn_conv_use_max_workspace": "1",
                }
            ))
            logger.info("CUDA: verified (cuDNN DLL found)")
        else:
            logger.warning(
                "CUDA: available but cuDNN DLL NOT loadable — SKIPPED. "
                "Install: pip install nvidia-cudnn-cu12"
            )

    # --- CPU fallback ---
    providers.append(cpu)

    return providers


# ============================================================================
# Session factory
# ============================================================================

def create_session(
    model_path: str,
    target: str = "pc_gpu",
    gpu_id: int = 0,
    num_threads: int = 4,
    cache: bool = True,
) -> object:
    """
    Tao ONNX Runtime InferenceSession voi robust provider selection.

    Tu dong:
      1. Inject nvidia pip DLL paths vao PATH
      2. Verify TRT/CUDA DLLs truoc khi dung
      3. Fallback: TRT → CUDA → CPU
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError(
            "onnxruntime chua cai. "
            "pip install onnxruntime-gpu (GPU) hoac pip install onnxruntime (CPU)"
        )

    # Inject nvidia DLL paths TRUOC khi verify providers
    if target != "cpu_only":
        _inject_nvidia_dll_paths()

    model_path = str(Path(model_path).resolve())

    if cache and model_path in _session_cache:
        logger.debug("Using cached session: %s", model_path)
        return _session_cache[model_path]

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    providers = _get_verified_providers(target, gpu_id, num_threads)
    provider_names = [p[0] if isinstance(p, tuple) else p for p in providers]

    logger.info(
        "Loading ONNX: %s (providers: %s)",
        Path(model_path).name, provider_names,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = num_threads

    try:
        session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=providers
        )
    except Exception as e:
        logger.warning("Session failed with %s: %s", provider_names, e)
        logger.warning("Retrying with CPU only...")
        cpu_only = [("CPUExecutionProvider", {"intra_op_num_threads": num_threads})]
        session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=cpu_only
        )

    active = session.get_providers()
    logger.info("  Active providers: %s", active)

    if cache:
        _session_cache[model_path] = session

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    logger.info("  Inputs:  %s", [(i.name, i.shape, i.type) for i in inputs])
    logger.info("  Outputs: %s", [(o.name, o.shape, o.type) for o in outputs])

    return session


def clear_cache() -> None:
    """Xoa tat ca cached sessions."""
    _session_cache.clear()
    logger.info("Session cache cleared")
