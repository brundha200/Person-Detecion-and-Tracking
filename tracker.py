"""
Person Tracker
Wraps YOLOv8's built-in ByteTrack/BoTSORT tracker.
Assigns persistent track IDs to each detected person so we can
follow them across frames without re-running face recognition
every single frame.
"""

import logging
from collections import defaultdict

import numpy as np
import torch

logger = logging.getLogger("EntranceMonitor.Tracker")
logger.setLevel(logging.DEBUG)


class PersonTracker:

    def __init__(self, settings):
        self.settings = settings
        self.tracker  = self._init_tracker()

        self.track_history = defaultdict(list)
        self.MAX_HISTORY   = 60

        logger.info(f"Tracker initialized: {settings.TRACKER_TYPE}")

    def _init_tracker(self):
        try:
            from ultralytics.trackers import BYTETracker
            from types import SimpleNamespace

            args = SimpleNamespace(
                tracker_type       = "bytetrack",
                track_high_thresh  = self.settings.TRACK_HIGH_THRESH,
                track_low_thresh   = self.settings.TRACK_LOW_THRESH,
                new_track_thresh   = self.settings.TRACK_HIGH_THRESH,
                track_buffer       = self.settings.MAX_TRACK_LOST,
                match_thresh       = self.settings.TRACK_MATCH_THRESH,
                fuse_score         = True,
            )

            # ✅ FIXED: Test BYTETracker with a dummy call first.
            # Some versions return numpy arrays with no .conf attribute
            # which causes 'numpy.ndarray has no attribute conf' error.
            tracker = BYTETracker(args, frame_rate=100)
            dummy_det = np.array([[100, 100, 200, 200, 0.9, 0]], dtype=np.float32)
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            try:
                tracker.update(dummy_det, dummy_img)
                logger.debug("BYTETracker test passed — using BYTETracker")
                return BYTETracker(args, frame_rate=100)  # fresh instance
            except Exception as e:
                logger.warning(f"BYTETracker incompatible ({e}) — falling back to SimpleIoUTracker")
                return SimpleIoUTracker(self.settings)

        except ImportError as e:
            logger.error(f"Tracker import failed: {e}")
            return SimpleIoUTracker(self.settings)

    def update(self, detections: list, frame: np.ndarray) -> list:

        h, w = frame.shape[:2]

        if not detections:
            try:
                self.tracker.update(
                    np.empty((0, 5), dtype=np.float32),
                    frame
                )
            except Exception:
                pass
            return []

        det_array = []
        for d in detections:
            bbox = d["bbox"]
            x1   = bbox[0] * w
            y1   = bbox[1] * h
            x2   = bbox[2] * w
            y2   = bbox[3] * h
            conf = d["confidence"]
            cls  = d["class_id"]
            det_array.append([x1, y1, x2, y2, conf, cls])

        det_np = np.array(det_array, dtype=np.float32)

        try:
            tracked = self.tracker.update(det_np, frame)
        except Exception as e:
            logger.warning(f"Tracker update error: {e}")
            return []

        tracks = []

        for t in tracked:

            # New ultralytics returns STrack objects
            if hasattr(t, "tlbr"):
                x1, y1, x2, y2 = t.tlbr
                track_id = int(t.track_id)
                conf = float(t.score) if hasattr(t, "score") else 1.0

            # Old style (array output)
            else:
                if len(t) < 5:
                    continue
                x1, y1, x2, y2 = t[0], t[1], t[2], t[3]
                track_id = int(t[4])
                conf = float(t[5]) if len(t) > 5 else 1.0

            # Normalize
            x1_n = max(0.0, min(1.0, x1 / w))
            y1_n = max(0.0, min(1.0, y1 / h))
            x2_n = max(0.0, min(1.0, x2 / w))
            y2_n = max(0.0, min(1.0, y2 / h))

            track = {
                "id":   track_id,
                "bbox": [x1_n, y1_n, x2_n, y2_n],
                "conf": conf
            }
            tracks.append(track)

            cx = (x1_n + x2_n) / 2
            cy = (y1_n + y2_n) / 2
            self.track_history[track_id].append((cx, cy))

            if len(self.track_history[track_id]) > self.MAX_HISTORY:
                self.track_history[track_id].pop(0)

        return tracks

    def get_trajectory(self, track_id: int) -> list:
        return self.track_history.get(track_id, [])

    def clear_old_tracks(self, active_ids: set):
        stale = [tid for tid in self.track_history if tid not in active_ids]
        for tid in stale:
            del self.track_history[tid]


class SimpleIoUTracker:

    def __init__(self, settings):
        self.settings    = settings
        self.tracks      = {}
        self.next_id     = 1
        logger.warning("Using SimpleIoUTracker fallback (ByteTrack not available)")

    def update(self, det_np: np.ndarray, frame: np.ndarray) -> list:
        if len(det_np) == 0:
            return []

        new_tracks = {}
        matched_ids = set()
        result = []

        for det in det_np:
            x1, y1, x2, y2, conf, cls = det[:6]
            best_iou  = 0.3
            best_id   = None

            for tid, tbbox in self.tracks.items():
                if tid in matched_ids:
                    continue
                iou = self._iou([x1,y1,x2,y2], tbbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id  = tid

            if best_id is not None:
                new_tracks[best_id] = [x1,y1,x2,y2]
                matched_ids.add(best_id)
                result.append([x1, y1, x2, y2, best_id, conf])
            else:
                tid = self.next_id
                self.next_id += 1
                new_tracks[tid] = [x1,y1,x2,y2]
                result.append([x1, y1, x2, y2, tid, conf])

        self.tracks = new_tracks
        return result

    def _iou(self, box1, box2):
        ix1 = max(box1[0], box2[0])
        iy1 = max(box1[1], box2[1])
        ix2 = min(box1[2], box2[2])
        iy2 = min(box1[3], box2[3])

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        return inter / (area1 + area2 - inter + 1e-6)



# """
# Person Tracker
# Wraps YOLOv8's built-in ByteTrack/BoTSORT tracker.
# Assigns persistent track IDs to each detected person so we can
# follow them across frames without re-running face recognition
# every single frame.
# """

# import logging
# from collections import defaultdict

# import numpy as np
# import torch

# logger = logging.getLogger("EntranceMonitor.Tracker")
# logger.setLevel(logging.DEBUG)  # ✅ FIXED: was swallowing errors silently


# class PersonTracker:

#     def __init__(self, settings):
#         self.settings = settings
#         self.tracker  = self._init_tracker()

#         self.track_history = defaultdict(list)
#         self.MAX_HISTORY   = 60

#         logger.info(f"Tracker initialized: {settings.TRACKER_TYPE}")

#     def _init_tracker(self):
#         try:
#             from ultralytics.trackers import BYTETracker
#             from types import SimpleNamespace

#             args = SimpleNamespace(
#                 tracker_type       = "bytetrack",
#                 track_high_thresh  = self.settings.TRACK_HIGH_THRESH,
#                 track_low_thresh   = self.settings.TRACK_LOW_THRESH,
#                 new_track_thresh   = self.settings.TRACK_HIGH_THRESH,
#                 track_buffer       = self.settings.MAX_TRACK_LOST,
#                 match_thresh       = self.settings.TRACK_MATCH_THRESH,
#                 fuse_score         = True,
#             )

#             tracker = BYTETracker(args, frame_rate=100)
#             logger.debug("ByteTracker created")
#             return tracker

#         except ImportError as e:
#             logger.error(f"Tracker import failed: {e}")
#             return SimpleIoUTracker(self.settings)

#     def update(self, detections: list, frame: np.ndarray) -> list:

#         h, w = frame.shape[:2]

#         if not detections:
#             try:
#                 # ✅ FIXED: correct 2-arg signature, correct empty shape (0,5)
#                 self.tracker.update(
#                     np.empty((0, 5), dtype=np.float32),
#                     frame
#                 )
#             except Exception:
#                 pass
#             return []

#         det_array = []
#         for d in detections:
#             bbox = d["bbox"]
#             x1   = bbox[0] * w
#             y1   = bbox[1] * h
#             x2   = bbox[2] * w
#             y2   = bbox[3] * h
#             conf = d["confidence"]
#             cls  = d["class_id"]
#             det_array.append([x1, y1, x2, y2, conf, cls])

#         det_np = np.array(det_array, dtype=np.float32)

#         try:
#             # ✅ FIXED: was update(det_np, (h,w), (h,w)) — wrong 3-arg signature
#             # Modern ultralytics BYTETracker.update() takes (detections, img)
#             tracked = self.tracker.update(det_np, frame)
#         except Exception as e:
#             logger.warning(f"Tracker update error: {e}")  # ✅ FIXED: was debug, now warning
#             return []

#         # ─────────────────────────────────────────────
#         # ✅ FIXED: Handle modern ByteTrack output
#         # ─────────────────────────────────────────────
#         tracks = []

#         for t in tracked:

#             # New ultralytics returns STrack objects
#             if hasattr(t, "tlbr"):
#                 x1, y1, x2, y2 = t.tlbr
#                 track_id = int(t.track_id)
#                 conf = float(t.score) if hasattr(t, "score") else 1.0

#             # Old style (array output)
#             else:
#                 if len(t) < 5:
#                     continue
#                 x1, y1, x2, y2 = t[0], t[1], t[2], t[3]
#                 track_id = int(t[4])
#                 conf = float(t[5]) if len(t) > 5 else 1.0

#             # Normalize
#             x1_n = max(0.0, min(1.0, x1 / w))
#             y1_n = max(0.0, min(1.0, y1 / h))
#             x2_n = max(0.0, min(1.0, x2 / w))
#             y2_n = max(0.0, min(1.0, y2 / h))

#             track = {
#                 "id":   track_id,
#                 "bbox": [x1_n, y1_n, x2_n, y2_n],
#                 "conf": conf
#             }
#             tracks.append(track)

#             cx = (x1_n + x2_n) / 2
#             cy = (y1_n + y2_n) / 2
#             self.track_history[track_id].append((cx, cy))

#             if len(self.track_history[track_id]) > self.MAX_HISTORY:
#                 self.track_history[track_id].pop(0)

#         return tracks

#     def get_trajectory(self, track_id: int) -> list:
#         return self.track_history.get(track_id, [])

#     def clear_old_tracks(self, active_ids: set):
#         stale = [tid for tid in self.track_history if tid not in active_ids]
#         for tid in stale:
#             del self.track_history[tid]


# class SimpleIoUTracker:

#     def __init__(self, settings):
#         self.settings    = settings
#         self.tracks      = {}
#         self.next_id     = 1
#         logger.warning("Using SimpleIoUTracker fallback (ByteTrack not available)")

#     def update(self, det_np: np.ndarray, frame: np.ndarray) -> list:
#         if len(det_np) == 0:
#             return []

#         new_tracks = {}
#         matched_ids = set()
#         result = []

#         for det in det_np:
#             x1, y1, x2, y2, conf, cls = det[:6]
#             best_iou  = 0.3
#             best_id   = None

#             for tid, tbbox in self.tracks.items():
#                 if tid in matched_ids:
#                     continue
#                 iou = self._iou([x1,y1,x2,y2], tbbox)
#                 if iou > best_iou:
#                     best_iou = iou
#                     best_id  = tid

#             if best_id is not None:
#                 new_tracks[best_id] = [x1,y1,x2,y2]
#                 matched_ids.add(best_id)
#                 result.append([x1, y1, x2, y2, best_id, conf])
#             else:
#                 tid = self.next_id
#                 self.next_id += 1
#                 new_tracks[tid] = [x1,y1,x2,y2]
#                 result.append([x1, y1, x2, y2, tid, conf])

#         self.tracks = new_tracks
#         return result

#     def _iou(self, box1, box2):
#         ix1 = max(box1[0], box2[0])
#         iy1 = max(box1[1], box2[1])
#         ix2 = min(box1[2], box2[2])
#         iy2 = min(box1[3], box2[3])

#         inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
#         if inter == 0:
#             return 0

#         area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
#         area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

#         return inter / (area1 + area2 - inter + 1e-6)