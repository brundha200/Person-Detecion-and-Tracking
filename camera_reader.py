"""
Camera Reader
Connects to RTSP stream, reads frames continuously, and puts
them into a shared queue. Handles reconnection automatically.
"""

import time
import queue
import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger("EntranceMonitor.Camera")


class CameraReader:
    """
    Threaded RTSP camera reader with auto-reconnect.

    Reads frames in a tight loop and places them in a shared queue.
    If the camera disconnects, it waits and retries automatically.
    """

    def __init__(self, settings, frame_queue: queue.Queue):
        self.settings    = settings
        self.frame_queue = frame_queue
        self.running     = False
        self.cap         = None
        self._lock       = threading.Lock()

    def start(self):
        """Start reading frames. Runs until stop() is called."""
        self.running = True
        logger.info(f"Camera reader starting...")

        while self.running:
            if not self._connect():
                logger.warning(
                    f"Camera connection failed. "
                    f"Retrying in {self.settings.RECONNECT_DELAY}s..."
                )
                time.sleep(self.settings.RECONNECT_DELAY)
                continue

            logger.info("✅ Camera connected successfully")
            self._read_loop()

            if self.running:
                logger.warning("Camera disconnected. Reconnecting...")
                time.sleep(self.settings.RECONNECT_DELAY)

        logger.info("Camera reader stopped")

    def _connect(self) -> bool:
        """Attempt to connect to the RTSP stream."""
        if self.cap:
            self.cap.release()

        url = self.settings.RTSP_URL

        # OpenCV backend options for better RTSP performance
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        # Configure buffer size (low = lower latency)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        if not self.cap.isOpened():
            logger.error(f"Cannot open stream: {url}")
            return False

        # Read and discard first frame to verify stream
        ret, frame = self.cap.read()
        if not ret or frame is None:
            logger.error("Stream opened but no frames received")
            self.cap.release()
            return False

        # Log actual stream properties
        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Stream: {actual_w}x{actual_h} @ {actual_fps:.1f}fps")

        return True

    def _read_loop(self):
        """Continuous frame reading loop."""
        consecutive_failures = 0
        max_failures         = 30   # 30 consecutive failures = reconnect

        while self.running:
            ret, frame = self.cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                logger.warning(f"Frame read failed ({consecutive_failures}/{max_failures})")

                if consecutive_failures >= max_failures:
                    logger.error("Too many consecutive failures. Reconnecting...")
                    break

                time.sleep(0.05)
                continue

            consecutive_failures = 0

            # Skip frame if queue is full (don't block, drop oldest)
            frame_data = {
                "frame":     frame,
                "timestamp": time.time()
            }

            try:
                self.frame_queue.put_nowait(frame_data)
            except queue.Full:
                # Queue full: discard oldest frame, add new one
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(frame_data)
                except (queue.Empty, queue.Full):
                    pass  # Race condition, skip this frame

        if self.cap:
            self.cap.release()

    def stop(self):
        """Signal the reader to stop."""
        self.running = False
        if self.cap:
            self.cap.release()
        logger.info("Camera reader stopped")

    def test_connection(self) -> dict:
        """Test the camera connection and return metadata."""
        result = {"success": False, "error": None, "info": {}}

        try:
            cap = cv2.VideoCapture(self.settings.RTSP_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                result["error"] = "Cannot open stream"
                return result

            ret, frame = cap.read()
            if not ret:
                result["error"] = "Stream opened but no frames"
                cap.release()
                return result

            result["success"] = True
            result["info"] = {
                "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps":    cap.get(cv2.CAP_PROP_FPS),
                "codec":  int(cap.get(cv2.CAP_PROP_FOURCC))
            }
            cap.release()

        except Exception as e:
            result["error"] = str(e)

        return result
