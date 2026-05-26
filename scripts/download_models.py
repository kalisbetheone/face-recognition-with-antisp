"""
Download Pretrained ONNX Models
=================================
Tai YOLOv8n-Face (detector) va GlintR18 ArcFace (recognition).
KHONG tai FAS model -- ban se import model tu train vao sau.

Usage:
    python scripts/download_models.py
"""

import hashlib
import sys
import urllib.request
import http.cookiejar
import re
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent

# ============================================================================
# Model Registry
# ============================================================================
MODELS = [
    {
        "name": "YOLOv8n-Face (Detector)",
        "url": "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx",
        "dest": ROOT / "models" / "detector" / "yolov8n_face.onnx",
        "sha256": None,
        "gdrive": False,
    },
    {
        "name": "GlintR18 ArcFace (Recognition)",
        # Google Drive file ID: 1Z0eoO1Wqv32K8TdFHKqrlrxv46_W4390
        # From InsightFace Model Zoo: R18 trained on Glint360K
        "url": "https://drive.google.com/uc?export=download&id=1Z0eoO1Wqv32K8TdFHKqrlrxv46_W4390",
        "dest": ROOT / "models" / "fr" / "glintr18.onnx",
        "sha256": None,
        "gdrive": True,
        "gdrive_id": "1Z0eoO1Wqv32K8TdFHKqrlrxv46_W4390",
    },
]


# ============================================================================
# Download Helpers
# ============================================================================

def download_file(url: str, dest: Path, name: str) -> bool:
    """Download file voi progress bar don gian."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  [SKIP] {name} -- da ton tai ({size_mb:.1f} MB)")
        return True

    print(f"  [DOWN] {name}")
    print(f"         URL:  {url}")
    print(f"         Dest: {dest}")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024  # 1MB

            with open(dest, "wb") as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded / total * 100
                        mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        print(
                            f"\r         {mb:.1f}/{total_mb:.1f} MB ({pct:.0f}%)",
                            end="", flush=True,
                        )

        print()
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"         Done: {size_mb:.1f} MB")
        return True

    except Exception as e:
        print(f"\n  [FAIL] {name}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def download_gdrive(file_id: str, dest: Path, name: str) -> bool:
    """
    Download file tu Google Drive, xu ly confirm page cho file lon.

    Google Drive yeu cau confirm download voi file > 100MB.
    Ham nay tu dong xu ly redirect va confirm token.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  [SKIP] {name} -- da ton tai ({size_mb:.1f} MB)")
        return True

    print(f"  [DOWN] {name}")
    print(f"         GDrive ID: {file_id}")
    print(f"         Dest: {dest}")

    base_url = "https://drive.google.com/uc?export=download"

    try:
        # Step 1: Initial request — may get confirm page or direct download
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

        url = f"{base_url}&id={file_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        response = opener.open(req, timeout=60)
        content_type = response.headers.get("Content-Type", "")

        # If response is HTML (confirm page), extract confirm token
        if "text/html" in content_type:
            html = response.read().decode("utf-8", errors="ignore")
            response.close()

            # Look for confirm token in various formats
            confirm = None

            # Pattern 1: confirm=XXXX in URL
            match = re.search(r'confirm=([0-9A-Za-z_-]+)', html)
            if match:
                confirm = match.group(1)

            # Pattern 2: uuid parameter
            if confirm is None:
                match = re.search(r'name="uuid"\s+value="([^"]+)"', html)
                if match:
                    confirm = match.group(1)

            if confirm:
                url = f"{base_url}&confirm={confirm}&id={file_id}"
            else:
                # Try direct download with confirm=t (works for many files)
                url = f"{base_url}&confirm=t&id={file_id}"

            print(f"         (Confirm page detected, retrying...)")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            response = opener.open(req, timeout=300)

        # Step 2: Download the actual file
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB

        with open(dest, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    mb = downloaded / (1024 * 1024)
                    total_mb = total / (1024 * 1024)
                    print(
                        f"\r         {mb:.1f}/{total_mb:.1f} MB ({pct:.0f}%)",
                        end="", flush=True,
                    )

        response.close()
        print()

        # Verify: check file is not HTML error page
        size = dest.stat().st_size
        size_mb = size / (1024 * 1024)

        if size < 1024 * 100:  # < 100KB = probably error page
            with open(dest, "rb") as f:
                head = f.read(512)
            if b"<html" in head.lower() or b"<!doctype" in head.lower():
                print(f"  [FAIL] {name}: Google Drive returned error page")
                print(f"         Manual download needed:")
                print(f"         https://drive.google.com/file/d/{file_id}/view")
                dest.unlink()
                return False

        print(f"         Done: {size_mb:.1f} MB")
        return True

    except Exception as e:
        print(f"\n  [FAIL] {name}: {e}")
        print(f"         Manual download:")
        print(f"         https://drive.google.com/file/d/{file_id}/view")
        print(f"         Save to: {dest}")
        if dest.exists():
            dest.unlink()
        return False


def verify_sha256(filepath: Path, expected: str) -> bool:
    """Verify SHA256 checksum."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        print(f"  [WARN] SHA256 mismatch!")
        print(f"         Expected: {expected}")
        print(f"         Actual:   {actual}")
        return False
    print(f"  [OK]   SHA256 verified")
    return True


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("  FAS-Attendance: Download Pretrained Models")
    print("  (FAS model KHONG duoc tai -- ban tu import)")
    print("=" * 60)
    print()

    success = 0
    failed = 0

    for model in MODELS:
        print(f"[{model['name']}]")

        if model.get("gdrive"):
            ok = download_gdrive(model["gdrive_id"], model["dest"], model["name"])
        else:
            ok = download_file(model["url"], model["dest"], model["name"])

        if ok and model["sha256"]:
            verify_sha256(model["dest"], model["sha256"])
        if ok:
            success += 1
        else:
            failed += 1
        print()

    # Summary
    print("=" * 60)
    print(f"  Result: {success} downloaded, {failed} failed")
    print()
    print("  Models directory:")
    models_dir = ROOT / "models"
    for onnx in sorted(models_dir.rglob("*.onnx")):
        rel = onnx.relative_to(ROOT)
        size_mb = onnx.stat().st_size / (1024 * 1024)
        print(f"    {rel} ({size_mb:.1f} MB)")

    fas_path = ROOT / "models" / "fas" / "dual_stream_fas.onnx"
    if not fas_path.exists():
        print()
        print("  [NOTE] FAS model chua co:")
        print(f"    {fas_path.relative_to(ROOT)}")
        print("    -> Hay copy file ONNX FAS cua ban vao day.")

    print("=" * 60)

    if failed > 0:
        print()
        print("  Neu Google Drive download that bai, ban co the tai thu cong:")
        print("  1. Mo link Google Drive trong browser")
        print("  2. Tai file ONNX ve")
        print("  3. Copy vao thu muc models/fr/glintr18.onnx")
        sys.exit(1)


if __name__ == "__main__":
    main()
