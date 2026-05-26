"""
Logging Setup
=============
Centralized logging configuration.
Mỗi module dùng: logger = get_logger(__name__)
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_initialized = False


def setup_logging(
    level: str = "INFO",
    log_file: str = "logs/pipeline.log",
    max_bytes: int = 10_485_760,
    backup_count: int = 5,
    console: bool = True,
    fmt: str = "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
) -> None:
    """
    Khởi tạo logging system. Gọi 1 lần khi start pipeline.
    """
    global _initialized
    if _initialized:
        return

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(fmt)

    # File handler (rotating)
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(
        log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # Console handler
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        root.addHandler(ch)

    # Suppress noisy third-party loggers
    for name in ("onnxruntime", "PIL", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Lấy logger cho module.

    Usage:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Detector loaded in %.1fms", elapsed)
    """
    return logging.getLogger(name)
