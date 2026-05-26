"""
WebSocket Client Test — Gui webcam frames qua WS, nhan JSON response.

Usage:
    pip install websockets opencv-python
    python scripts/ws_client_test.py
    python scripts/ws_client_test.py --url ws://192.168.1.100:8000/ws/stream/kiosk_01
"""

import argparse
import asyncio
import json
import time

import cv2
import websockets


async def stream_webcam(url: str, cam_source: int = 0, fps: int = 10):
    """Gui webcam frames qua WebSocket, in response."""
    cap = cv2.VideoCapture(cam_source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {cam_source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    frame_interval = 1.0 / fps

    print(f"\nConnecting to {url} ...")
    async with websockets.connect(url) as ws:
        # Read handshake
        handshake = await ws.recv()
        print(f"  Handshake: {handshake}\n")

        print("Streaming webcam. Press Ctrl+C to stop.\n")

        try:
            while True:
                t0 = time.monotonic()

                ret, frame = cap.read()
                if not ret:
                    await asyncio.sleep(0.01)
                    continue

                # Encode frame as JPEG bytes (no Base64)
                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue

                # Send binary
                await ws.send(buf.tobytes())

                # Receive JSON response
                resp_raw = await ws.recv()
                resp = json.loads(resp_raw)

                # Display
                state = resp.get("state", "?")
                msg = resp.get("message", "")
                lat = resp.get("latency_ms", 0)
                fas_score = resp.get("fas_score")
                person = resp.get("person_name")

                line = f"  [{state:>16s}] {msg}"
                if fas_score is not None:
                    line += f"  | FAS={fas_score:.3f}"
                if person:
                    line += f"  | Person={person}"
                line += f"  | {lat:.0f}ms"
                print(line)

                # Show local preview
                cv2.putText(
                    frame, f"{state}: {msg}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.imshow("WS Client", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                # Throttle
                elapsed = time.monotonic() - t0
                if elapsed < frame_interval:
                    await asyncio.sleep(frame_interval - elapsed)

        except KeyboardInterrupt:
            print("\nStopped by user.")

    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="WS Client Test")
    ap.add_argument(
        "--url", default="ws://localhost:8000/ws/stream/kiosk_test_01",
        help="WebSocket URL",
    )
    ap.add_argument("--cam", type=int, default=0, help="Camera index")
    ap.add_argument("--fps", type=int, default=10, help="Target FPS")
    args = ap.parse_args()

    asyncio.run(stream_webcam(args.url, args.cam, args.fps))


if __name__ == "__main__":
    main()
