"""
Image Preprocessing Utilities
==============================
Các hàm xử lý ảnh dùng chung cho nhiều trạm:
- Blur detection (Trạm 1)
- Face alignment / affine warp (Trạm 2)
- DCT computation (Trạm 3)
- Normalization (Trạm 3, 4)
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Tuple, Optional


# ============================================================================
# Trạm 1: Blur Detection
# ============================================================================

def compute_blur_score(image: np.ndarray, kernel_size: int = 3) -> float:
    """
    Tính Laplacian variance — thước đo độ nét ảnh.
    Giá trị cao = ảnh nét, thấp = ảnh mờ.

    Args:
        image: BGR hoặc grayscale image
        kernel_size: Kích thước kernel Laplacian

    Returns:
        Laplacian variance (float)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=kernel_size)
    return float(laplacian.var())


def is_blurry(image: np.ndarray, threshold: float = 100.0, kernel_size: int = 3) -> bool:
    """Check ảnh có bị mờ không."""
    return compute_blur_score(image, kernel_size) < threshold


# ============================================================================
# Trạm 2: Face Alignment
# ============================================================================

# ArcFace standard template cho 112x112
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],   # Left eye
    [73.5318, 51.5014],   # Right eye
    [56.0252, 71.7366],   # Nose tip
    [41.5493, 92.3655],   # Left mouth corner
    [70.7299, 92.2041],   # Right mouth corner
], dtype=np.float32)


def get_alignment_template(target_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
    """
    Scale template landmarks theo target size.
    Template gốc cho 112x112 (ArcFace standard).
    """
    scale_x = target_size[0] / 112.0
    scale_y = target_size[1] / 112.0
    template = ARCFACE_TEMPLATE_112.copy()
    template[:, 0] *= scale_x
    template[:, 1] *= scale_y
    return template


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    target_size: Tuple[int, int] = (112, 112),
    template: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Affine warp khuôn mặt cho thẳng trục dùng 5-point landmarks.

    Args:
        image: BGR full frame
        landmarks: (5, 2) detected landmarks [left_eye, right_eye, nose, left_mouth, right_mouth]
        target_size: (W, H) output size
        template: Custom template landmarks, None → dùng ArcFace standard (scaled)

    Returns:
        Aligned face image (target_size[1], target_size[0], 3)
    """
    if template is None:
        template = get_alignment_template(target_size)

    # Estimate affine transform (Similarity Transform)
    # Dùng cv2.estimateAffinePartial2D thay vì full Affine
    # để chỉ cho phép rotation, scale, translation (không shear)
    src = landmarks.astype(np.float32)
    dst = template.astype(np.float32)

    # estimateAffinePartial2D = similarity transform (4 DOF)
    M, _ = cv2.estimateAffinePartial2D(
        src.reshape(1, -1, 2),
        dst.reshape(1, -1, 2),
        method=cv2.LMEDS,
    )

    if M is None:
        # Fallback: dùng full affine nếu partial fails
        M = cv2.getAffineTransform(src[:3], dst[:3])

    aligned = cv2.warpAffine(
        image, M, target_size,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


# ============================================================================
# Trạm 3: DCT Preprocessing (cho Frequency Stream)
# ============================================================================

def compute_dct_channels(
    image: np.ndarray,
    bandpass_low: int = 8,
    bandpass_high: int = 120,
) -> np.ndarray:
    """
    Tính 3-channel DCT input cho frequency stream.
    Channel 0: Grayscale
    Channel 1: Full DCT magnitude (log-scaled)
    Channel 2: Mid-High bandpass filtered DCT magnitude

    Args:
        image: BGR image (H, W, 3), đã resize về target size
        bandpass_low: Low freq cutoff
        bandpass_high: High freq cutoff

    Returns:
        (H, W, 3) float32 DCT channels, normalized [0, 1]
    """
    # Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # DCT
    dct = cv2.dct(gray)

    # Full DCT magnitude (log scale)
    dct_mag = np.log1p(np.abs(dct))
    dct_mag_norm = dct_mag / (dct_mag.max() + 1e-8)

    # Bandpass: zero out low & very-high frequencies
    h, w = dct.shape
    mask = np.zeros((h, w), dtype=np.float32)
    # Tạo distance map từ DC component (top-left)
    y_idx, x_idx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(x_idx.astype(np.float32)**2 + y_idx.astype(np.float32)**2)
    mask[(dist >= bandpass_low) & (dist <= bandpass_high)] = 1.0

    dct_filtered = dct * mask
    bp_mag = np.log1p(np.abs(dct_filtered))
    bp_mag_norm = bp_mag / (bp_mag.max() + 1e-8)

    # Stack 3 channels
    result = np.stack([gray, dct_mag_norm, bp_mag_norm], axis=-1)
    return result.astype(np.float32)


# ============================================================================
# General Normalization
# ============================================================================

def normalize_for_model(
    image: np.ndarray,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    ImageNet normalization: (img/255 - mean) / std → CHW float32.

    Args:
        image: BGR uint8 (H, W, 3)
        mean: Per-channel mean
        std: Per-channel std

    Returns:
        (3, H, W) float32 normalized
    """
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    img = (img - mean) / std
    # HWC → CHW
    img = img.transpose(2, 0, 1)
    return img


def normalize_arcface(image: np.ndarray) -> np.ndarray:
    """
    ArcFace normalization: (img - 127.5) / 127.5 → dải [-1, 1], CHW float32.

    Khác với ImageNet mean/std, ArcFace (InsightFace) dùng chuẩn hóa
    đơn giản [-1, 1]. ĐÂY LÀ BẮT BUỘC cho mọi pretrained ArcFace model.

    Args:
        image: BGR uint8 (H, W, 3) — phải đã align 112x112

    Returns:
        (3, H, W) float32 trong dải [-1, 1]
    """
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - 127.5) / 127.5
    # HWC → CHW
    img = img.transpose(2, 0, 1)
    return img


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """L2 normalize embedding vector."""
    norm = np.linalg.norm(embedding)
    if norm < 1e-10:
        return embedding
    return embedding / norm
