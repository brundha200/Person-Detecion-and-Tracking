# """
"""
Monitor Service
The main orchestration loop:
  Camera → Frame Queue → Person Detection → Tracker →
  Face Recognition → Entry Detection → CSV Log
"""

import time
import queue
import logging
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from core.camera_reader    import CameraReader
from core.person_detector  import PersonDetector
from core.face_recognizer  import FaceRecognizer
from core.tracker          import PersonTracker
from core.entry_detector   import EntryDetector
from utils.entry_logger    import EntryLogger


logger = logging.getLogger("EntranceMonitor.Service")


class MonitorService:

    def __init__(self, settings):
        self.settings = settings
        self.running  = False

        self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

        logger.info("Initializing components...")

        self._setup_gpu()

        self.camera     = CameraReader(settings, self.frame_queue)
        self.detector   = PersonDetector(settings)
        self.tracker    = PersonTracker(settings)
        self.recognizer = FaceRecognizer(settings)
        self.entry_det  = EntryDetector(settings)
        self.log        = EntryLogger(settings)

        self.frame_count             = 0
        self.target_track_id         = None
        self.target_confirmed_frames = 0

        # ✅ NEW: Remember all confirmed Brundha track IDs
        self.confirmed_brundha_tracks = set()

        # Track last seen time for each track (for cleanup)
        self.track_last_seen = {}
        self.TRACK_CLEANUP_TIMEOUT = 60.0  # Clean up after 60 seconds

        # Minimum confidence threshold
        self.MIN_CONFIDENCE = 0.45  # Lower to 0.45 (was 0.6)

        # Video recording
        self.video_writer   = None
        self.recording_path = f"logs/output_{time.strftime('%Y%m%d_%H%M%S')}.avi"

        logger.info("All components initialized")
        logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

        enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
        embeddings = list(enrolled_dir.glob("*.npy"))
        if not embeddings:
            logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
        else:
            logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

    def _setup_gpu(self):
        if self.settings.USE_GPU and torch.cuda.is_available():
            device_id = self.settings.GPU_DEVICE_ID
            torch.cuda.set_device(device_id)

            gpu_name = torch.cuda.get_device_name(device_id)
            gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
            logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

            torch.cuda.set_per_process_memory_fraction(
                self.settings.CUDA_MEMORY_FRACTION,
                device_id
            )
        else:
            if self.settings.USE_GPU:
                logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
            else:
                logger.info("Running on CPU")

    def run(self):
        self.running = True
        logger.info("🚀 Monitoring service started")
        logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

        camera_thread = threading.Thread(
            target=self.camera.start,
            name="CameraReader",
            daemon=True
        )
        camera_thread.start()

        try:
            self._processing_loop()
        except Exception as e:
            logger.exception(f"Fatal error in processing loop: {e}")
        finally:
            self.stop()

    def _processing_loop(self):
        stats_interval   = 30
        last_stats_time  = time.time()
        frames_processed = 0
        detections_count = 0
        recorder_started = False

        while self.running:
            try:
                frame_data = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            frame     = frame_data["frame"]
            timestamp = frame_data["timestamp"]
            self.frame_count += 1
            frames_processed += 1

            # Start recorder on first frame
            if not recorder_started:
                frame_h, frame_w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                self.video_writer = cv2.VideoWriter(
                    self.recording_path, fourcc, 10.0, (frame_w, frame_h)
                )
                logger.info(f"🎥 Recording to: {self.recording_path}")
                recorder_started = True

            if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
                if self.video_writer:
                    self.video_writer.write(frame)
                continue

            persons = self.detector.detect(frame)

            if persons:
                detections_count += len(persons)

            tracks = self.tracker.update(persons, frame)

            # ✅ Update last seen time for all active tracks
            now = time.time()
            active_ids = {t["id"] for t in tracks}
            for track_id in active_ids:
                self.track_last_seen[track_id] = now

            # ✅ Clean up old tracks (not seen for 60+ seconds)
            stale_ids = [
                tid for tid, last_seen in self.track_last_seen.items()
                if (now - last_seen) > self.TRACK_CLEANUP_TIMEOUT
            ]
            for tid in stale_ids:
                if tid in self.confirmed_brundha_tracks:
                    logger.info(f"🗑️ Removing stale track {tid} from confirmed set")
                    self.confirmed_brundha_tracks.discard(tid)
                del self.track_last_seen[tid]

            # ✅ Update current target (most recent Brundha track)
            brundha_tracks_active = [t for t in tracks if t["id"] in self.confirmed_brundha_tracks]
            if brundha_tracks_active:
                # Use the most recently seen Brundha track
                self.target_track_id = brundha_tracks_active[-1]["id"]
            elif self.target_track_id not in active_ids:
                # Current target not in frame anymore
                self.target_track_id = None

            # ─────────────────────────────────────────────
            # ✅ DRAW RED BOX FOR ALL CONFIRMED BRUNDHA TRACKS
            # ─────────────────────────────────────────────
            frame_h, frame_w = frame.shape[:2]

            for track in tracks:
                bbox     = track["bbox"]
                track_id = track["id"]

                x1 = int(bbox[0] * frame_w)
                y1 = int(bbox[1] * frame_h)
                x2 = int(bbox[2] * frame_w)
                y2 = int(bbox[3] * frame_h)

                # ✅ RED box for any track confirmed as Brundha
                if track_id in self.confirmed_brundha_tracks:
                    color = (0, 0, 255)  # Red
                    label = f"{self.settings.TARGET_EMPLOYEE_NAME} #{track_id}"
                    thickness = 3
                else:
                    color = (0, 255, 0)  # Green
                    label = f"Person #{track_id}"
                    thickness = 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Label background
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            # Draw entry line
            entry_y = int(self.settings.ENTRY_LINE_Y * frame_h)
            cv2.line(frame, (0, entry_y), (frame_w, entry_y), (0, 255, 255), 2)
            cv2.putText(frame, "ENTRY LINE", (10, entry_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Info panel
            info_text = [
                f"TARGET: {self.settings.TARGET_EMPLOYEE_NAME}",
                f"FPS: {frames_processed / max(1, now - last_stats_time):.1f}",
                f"TRACKS: {len(tracks)}",
                f"BRUNDHA TRACKS: {len(self.confirmed_brundha_tracks)}",
                f"STATUS: {'LOCKED' if self.target_track_id else 'MONITORING'}",
            ]
            
            y_pos = 30
            for line in info_text:
                cv2.putText(frame, line, (10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 25

            # ─────────────────────────────────────────────

            run_face_recog = (
                self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
            )

            if tracks and run_face_recog:
                self._run_face_recognition(frame, tracks, timestamp)

            if self.target_track_id is not None:
                self._check_entry(tracks, timestamp)

            # Write processed frame with boxes to video
            if self.video_writer:
                self.video_writer.write(frame)

            cv2.imshow("Entrance Monitor", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("🛑 'Q' pressed — stopping service...")
                self.running = False
                break

            now = time.time()
            if now - last_stats_time >= stats_interval:
                fps = frames_processed / (now - last_stats_time)
                logger.info(
                    f"📊 Stats | FPS: {fps:.1f} | "
                    f"Active tracks: {len(tracks)} | "
                    f"Brundha tracks: {len(self.confirmed_brundha_tracks)} | "
                    f"Detections/30s: {detections_count} | "
                    f"Target tracked: {self.target_track_id is not None}"
                )
                frames_processed = 0
                detections_count = 0
                last_stats_time  = now

    def _run_face_recognition(self, frame, tracks, timestamp):
        frame_h, frame_w = frame.shape[:2]

        for track in tracks:
            track_id = track["id"]
            bbox     = track["bbox"]

            # ✅ Skip if already confirmed as Brundha
            if track_id in self.confirmed_brundha_tracks:
                continue

            x1 = int(bbox[0] * frame_w)
            y1 = int(bbox[1] * frame_h)
            x2 = int(bbox[2] * frame_w)
            y2 = int(bbox[3] * frame_h)

            person_crop = frame[max(0, y1):y2, max(0, x1):x2]
            if person_crop.size == 0:
                continue

            match_result = self.recognizer.recognize(person_crop)

            # ✅ If recognized as Brundha, add to confirmed set
            if match_result["is_target"] and match_result["confidence"] >= self.MIN_CONFIDENCE:
                confidence = match_result["confidence"]
                
                logger.info(
                    f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
                    f"Confidence: {confidence:.3f} | "
                    f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
                )
                
                # ✅ Add to confirmed set - stays RED forever (until track cleanup)
                self.confirmed_brundha_tracks.add(track_id)
                self.target_track_id = track_id
                self.target_confirmed_frames = 1

    def _check_entry(self, tracks, timestamp):
        for track in tracks:
            if track["id"] != self.target_track_id:
                continue

            entry_event = self.entry_det.check_crossing(
                track_id  = track["id"],
                bbox      = track["bbox"],
                timestamp = timestamp
            )

            if entry_event:
                logger.info(
                    f"🚪 ENTRY LOGGED | "
                    f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
                    f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
                )
                self.log.log_entry(
                    employee_name = self.settings.TARGET_EMPLOYEE_NAME,
                    employee_id   = self.settings.TARGET_EMPLOYEE_ID,
                    timestamp     = timestamp,
                    track_id      = track["id"],
                    confidence    = self.target_confirmed_frames
                )
            break

    def stop(self):
        logger.info("Stopping monitoring service...")
        self.running = False
        self.camera.stop()

        # Save recording
        if self.video_writer:
            self.video_writer.release()
            logger.info(f"✅ Recording saved: {self.recording_path}")

        cv2.destroyAllWindows()
        logger.info("✅ Service stopped cleanly")


# """
# Monitor Service
# The main orchestration loop:
#   Camera → Frame Queue → Person Detection → Tracker →
#   Face Recognition → Entry Detection → CSV Log
# """

# import time
# import queue
# import logging
# import threading
# from datetime import datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from core.camera_reader    import CameraReader
# from core.person_detector  import PersonDetector
# from core.face_recognizer  import FaceRecognizer
# from core.tracker          import PersonTracker
# from core.entry_detector   import EntryDetector
# from utils.entry_logger    import EntryLogger


# logger = logging.getLogger("EntranceMonitor.Service")


# class MonitorService:

#     def __init__(self, settings):
#         self.settings = settings
#         self.running  = False

#         self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

#         logger.info("Initializing components...")

#         self._setup_gpu()

#         self.camera     = CameraReader(settings, self.frame_queue)
#         self.detector   = PersonDetector(settings)
#         self.tracker    = PersonTracker(settings)
#         self.recognizer = FaceRecognizer(settings)
#         self.entry_det  = EntryDetector(settings)
#         self.log        = EntryLogger(settings)

#         self.frame_count             = 0
#         self.target_track_id         = None
#         self.target_confirmed_frames = 0

#         # ✅ Track ID timeout: keep target label for 30 seconds after losing sight
#         self.target_last_seen_time   = None
#         self.TARGET_LOST_TIMEOUT     = 10.0  # ✅ Changed from 30 to 10 seconds

#         # ✅ Minimum confidence threshold for face recognition
#         self.MIN_CONFIDENCE = 0.6

#         # Video recording
#         self.video_writer   = None
#         self.recording_path = f"logs/output_{time.strftime('%Y%m%d_%H%M%S')}.avi"

#         logger.info("All components initialized")
#         logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

#         enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
#         embeddings = list(enrolled_dir.glob("*.npy"))
#         if not embeddings:
#             logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
#         else:
#             logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

#     def _setup_gpu(self):
#         if self.settings.USE_GPU and torch.cuda.is_available():
#             device_id = self.settings.GPU_DEVICE_ID
#             torch.cuda.set_device(device_id)

#             gpu_name = torch.cuda.get_device_name(device_id)
#             gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
#             logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

#             torch.cuda.set_per_process_memory_fraction(
#                 self.settings.CUDA_MEMORY_FRACTION,
#                 device_id
#             )
#         else:
#             if self.settings.USE_GPU:
#                 logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
#             else:
#                 logger.info("Running on CPU")

#     def run(self):
#         self.running = True
#         logger.info("🚀 Monitoring service started")
#         logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

#         camera_thread = threading.Thread(
#             target=self.camera.start,
#             name="CameraReader",
#             daemon=True
#         )
#         camera_thread.start()

#         try:
#             self._processing_loop()
#         except Exception as e:
#             logger.exception(f"Fatal error in processing loop: {e}")
#         finally:
#             self.stop()

#     def _processing_loop(self):
#         stats_interval   = 30
#         last_stats_time  = time.time()
#         frames_processed = 0
#         detections_count = 0
#         recorder_started = False

#         while self.running:
#             try:
#                 frame_data = self.frame_queue.get(timeout=1.0)
#             except queue.Empty:
#                 continue

#             frame     = frame_data["frame"]
#             timestamp = frame_data["timestamp"]
#             self.frame_count += 1
#             frames_processed += 1

#             # Start recorder on first frame so we know frame size
#             if not recorder_started:
#                 frame_h, frame_w = frame.shape[:2]
#                 fourcc = cv2.VideoWriter_fourcc(*'XVID')
#                 self.video_writer = cv2.VideoWriter(
#                     self.recording_path, fourcc, 10.0, (frame_w, frame_h)
#                 )
#                 logger.info(f"🎥 Recording to: {self.recording_path}")
#                 recorder_started = True

#             if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
#                 if self.video_writer:
#                     self.video_writer.write(frame)
#                 continue

#             persons = self.detector.detect(frame)

#             if persons:
#                 detections_count += len(persons)

#             tracks = self.tracker.update(persons, frame)
#             print("Persons detected:", len(persons) if persons else 0)
#             print("Tracks:", len(tracks))

#             # ✅ Check if target track ID is still active in current tracks
#             active_ids = {t["id"] for t in tracks}
#             now = time.time()

#             if self.target_track_id is not None:
#                 if self.target_track_id in active_ids:
#                     # Target still visible — update last seen time
#                     self.target_last_seen_time = now
#                 else:
#                     # Target not in current tracks — check timeout
#                     if self.target_last_seen_time is not None:
#                         lost_for = now - self.target_last_seen_time
#                         if lost_for > self.TARGET_LOST_TIMEOUT:
#                             logger.info(
#                                 f"⏱️ Target lost for {lost_for:.1f}s — resetting. "
#                                 f"Will re-identify on next face match."
#                             )
#                             self.target_track_id         = None
#                             self.target_confirmed_frames = 0
#                             self.target_last_seen_time   = None

#             # ─────────────────────────────────────────────
#             # ✅ DRAW ONLY TARGET WITH RED BOX, OTHERS WITH GREEN
#             # ─────────────────────────────────────────────
#             frame_h, frame_w = frame.shape[:2]

#             for track in tracks:
#                 bbox     = track["bbox"]
#                 track_id = track["id"]

#                 x1 = int(bbox[0] * frame_w)
#                 y1 = int(bbox[1] * frame_h)
#                 x2 = int(bbox[2] * frame_w)
#                 y2 = int(bbox[3] * frame_h)

#                 # ✅ Only show RED box for target (Brundha), GREEN for others
#                 if track_id == self.target_track_id:
#                     color = (0, 0, 255)                         # Red for target
#                     label = self.settings.TARGET_EMPLOYEE_NAME  # Show name
                    
#                     # Draw red box for target
#                     cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                     cv2.putText(
#                         frame,
#                         label,
#                         (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         color,
#                         2
#                     )
#                 else:
#                     # ✅ Green box for other persons
#                     color = (0, 255, 0)                         # Green for unknown
#                     label = f"Unknown"
                    
#                     # Draw green box for others
#                     cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                     cv2.putText(
#                         frame,
#                         label,
#                         (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.6,
#                         color,
#                         2
#                     )
#             # ─────────────────────────────────────────────

#             run_face_recog = (
#                 self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
#             )

#             # ✅ Always run face recog if target_track_id is None (re-identify after track loss)
#             if tracks and (run_face_recog or self.target_track_id is None):
#                 self._run_face_recognition(frame, tracks, timestamp)

#             if self.target_track_id is not None:
#                 self._check_entry(tracks, timestamp)

#             # Write processed frame with boxes to video
#             if self.video_writer:
#                 self.video_writer.write(frame)

#             cv2.imshow("Entrance Monitor", frame)

#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 logger.info("🛑 'Q' pressed — stopping service...")
#                 self.running = False
#                 break

#             now = time.time()
#             if now - last_stats_time >= stats_interval:
#                 fps = frames_processed / (now - last_stats_time)
#                 logger.info(
#                     f"📊 Stats | FPS: {fps:.1f} | "
#                     f"Active tracks: {len(tracks)} | "
#                     f"Detections/30s: {detections_count} | "
#                     f"Target tracked: {self.target_track_id is not None}"
#                 )
#                 frames_processed = 0
#                 detections_count = 0
#                 last_stats_time  = now

#     def _run_face_recognition(self, frame, tracks, timestamp):
#         frame_h, frame_w = frame.shape[:2]

#         for track in tracks:
#             track_id = track["id"]
#             bbox     = track["bbox"]

#             # ✅ Skip checking other tracks if we already have a target
#             if self.target_track_id is not None and track_id != self.target_track_id:
#                 continue

#             x1 = int(bbox[0] * frame_w)
#             y1 = int(bbox[1] * frame_h)
#             x2 = int(bbox[2] * frame_w)
#             y2 = int(bbox[3] * frame_h)

#             person_crop = frame[max(0, y1):y2, max(0, x1):x2]
#             if person_crop.size == 0:
#                 continue

#             match_result = self.recognizer.recognize(person_crop)

#             # ✅ Check both is_target AND confidence threshold
#             if match_result["is_target"] and match_result["confidence"] >= self.MIN_CONFIDENCE:
#                 confidence = match_result["confidence"]

#                 if self.target_track_id != track_id:
#                     logger.info(
#                         f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
#                         f"Confidence: {confidence:.3f} | "
#                         f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
#                     )
#                     self.target_track_id         = track_id
#                     self.target_confirmed_frames = 1
#                     self.target_last_seen_time   = time.time()
#                 else:
#                     self.target_confirmed_frames += 1
#                     self.target_last_seen_time   = time.time()

#             # ✅ REMOVED the problematic elif block that was resetting target too quickly

#     def _check_entry(self, tracks, timestamp):
#         for track in tracks:
#             if track["id"] != self.target_track_id:
#                 continue

#             entry_event = self.entry_det.check_crossing(
#                 track_id  = track["id"],
#                 bbox      = track["bbox"],
#                 timestamp = timestamp
#             )

#             if entry_event:
#                 logger.info(
#                     f"🚪 ENTRY LOGGED | "
#                     f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
#                     f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
#                 )
#                 self.log.log_entry(
#                     employee_name = self.settings.TARGET_EMPLOYEE_NAME,
#                     employee_id   = self.settings.TARGET_EMPLOYEE_ID,
#                     timestamp     = timestamp,
#                     track_id      = track["id"],
#                     confidence    = self.target_confirmed_frames
#                 )
#             break

#     def stop(self):
#         logger.info("Stopping monitoring service...")
#         self.running = False
#         self.camera.stop()

#         # Save recording
#         if self.video_writer:
#             self.video_writer.release()
#             logger.info(f"✅ Recording saved: {self.recording_path}")

#         cv2.destroyAllWindows()
#         logger.info("✅ Service stopped cleanly")



# Monitor Service
# The main orchestration loop:
#   Camera → Frame Queue → Person Detection → Tracker →
#   Face Recognition → Entry Detection → CSV Log
# """

# import time
# import queue
# import logging
# import threading
# from datetime import datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from core.camera_reader    import CameraReader
# from core.person_detector  import PersonDetector
# from core.face_recognizer  import FaceRecognizer
# from core.tracker          import PersonTracker
# from core.entry_detector   import EntryDetector
# from utils.entry_logger    import EntryLogger


# logger = logging.getLogger("EntranceMonitor.Service")


# class MonitorService:

#     def __init__(self, settings):
#         self.settings = settings
#         self.running  = False

#         self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

#         logger.info("Initializing components...")

#         self._setup_gpu()

#         self.camera     = CameraReader(settings, self.frame_queue)
#         self.detector   = PersonDetector(settings)
#         self.tracker    = PersonTracker(settings)
#         self.recognizer = FaceRecognizer(settings)
#         self.entry_det  = EntryDetector(settings)
#         self.log        = EntryLogger(settings)

#         self.frame_count             = 0
#         self.target_track_id         = None
#         self.target_confirmed_frames = 0

#         # ✅ Track ID timeout: keep target label for 30 seconds after losing sight
#         self.target_last_seen_time   = None
#         self.TARGET_LOST_TIMEOUT     = 30.0  # seconds before resetting to unknown

#         # Video recording
#         self.video_writer   = None
#         self.recording_path = f"logs/output_{time.strftime('%Y%m%d_%H%M%S')}.avi"

#         logger.info("All components initialized")
#         logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

#         enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
#         embeddings = list(enrolled_dir.glob("*.npy"))
#         if not embeddings:
#             logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
#         else:
#             logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

#     def _setup_gpu(self):
#         if self.settings.USE_GPU and torch.cuda.is_available():
#             device_id = self.settings.GPU_DEVICE_ID
#             torch.cuda.set_device(device_id)

#             gpu_name = torch.cuda.get_device_name(device_id)
#             gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
#             logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

#             torch.cuda.set_per_process_memory_fraction(
#                 self.settings.CUDA_MEMORY_FRACTION,
#                 device_id
#             )
#         else:
#             if self.settings.USE_GPU:
#                 logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
#             else:
#                 logger.info("Running on CPU")

#     def run(self):
#         self.running = True
#         logger.info("🚀 Monitoring service started")
#         logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

#         camera_thread = threading.Thread(
#             target=self.camera.start,
#             name="CameraReader",
#             daemon=True
#         )
#         camera_thread.start()

#         try:
#             self._processing_loop()
#         except Exception as e:
#             logger.exception(f"Fatal error in processing loop: {e}")
#         finally:
#             self.stop()

#     def _processing_loop(self):
#         stats_interval   = 30
#         last_stats_time  = time.time()
#         frames_processed = 0
#         detections_count = 0
#         recorder_started = False

#         while self.running:
#             try:
#                 frame_data = self.frame_queue.get(timeout=1.0)
#             except queue.Empty:
#                 continue

#             frame     = frame_data["frame"]
#             timestamp = frame_data["timestamp"]
#             self.frame_count += 1
#             frames_processed += 1

#             # Start recorder on first frame so we know frame size
#             if not recorder_started:
#                 frame_h, frame_w = frame.shape[:2]
#                 fourcc = cv2.VideoWriter_fourcc(*'XVID')
#                 self.video_writer = cv2.VideoWriter(
#                     self.recording_path, fourcc, 10.0, (frame_w, frame_h)
#                 )
#                 logger.info(f"🎥 Recording to: {self.recording_path}")
#                 recorder_started = True

#             if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
#                 if self.video_writer:
#                     self.video_writer.write(frame)
#                 continue

#             persons = self.detector.detect(frame)

#             if persons:
#                 detections_count += len(persons)

#             tracks = self.tracker.update(persons, frame)
#             print("Persons detected:", len(persons) if persons else 0)
#             print("Tracks:", len(tracks))

#             # ✅ Check if target track ID is still active in current tracks
#             active_ids = {t["id"] for t in tracks}
#             now = time.time()

#             if self.target_track_id is not None:
#                 if self.target_track_id in active_ids:
#                     # Target still visible — update last seen time
#                     self.target_last_seen_time = now
#                 else:
#                     # Target not in current tracks — check timeout
#                     if self.target_last_seen_time is not None:
#                         lost_for = now - self.target_last_seen_time
#                         if lost_for > self.TARGET_LOST_TIMEOUT:
#                             logger.info(
#                                 f"⏱️ Target lost for {lost_for:.1f}s — resetting. "
#                                 f"Will re-identify on next face match."
#                             )
#                             self.target_track_id         = None
#                             self.target_confirmed_frames = 0
#                             self.target_last_seen_time   = None

#             # ─────────────────────────────────────────────
#             # DRAW BOUNDING BOXES WITH NAME LABEL
#             # ─────────────────────────────────────────────
#             frame_h, frame_w = frame.shape[:2]

#             for track in tracks:
#                 bbox     = track["bbox"]
#                 track_id = track["id"]

#                 x1 = int(bbox[0] * frame_w)
#                 y1 = int(bbox[1] * frame_h)
#                 x2 = int(bbox[2] * frame_w)
#                 y2 = int(bbox[3] * frame_h)

#                 if track_id == self.target_track_id:
#                     color = (0, 0, 255)                         # Red for target
#                     label = self.settings.TARGET_EMPLOYEE_NAME  # Show name
#                 else:
#                     color = (0, 255, 0)                         # Green for unknown
#                     label = f"ID: {track_id}"

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(
#                     frame,
#                     label,
#                     (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     color,
#                     2
#                 )
#             # ─────────────────────────────────────────────

#             run_face_recog = (
#                 self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
#             )

#             # ✅ Always run face recog if target_track_id is None (re-identify after track loss)
#             if tracks and (run_face_recog or self.target_track_id is None):
#                 self._run_face_recognition(frame, tracks, timestamp)

#             if self.target_track_id is not None:
#                 self._check_entry(tracks, timestamp)

#             # Write processed frame with boxes to video
#             if self.video_writer:
#                 self.video_writer.write(frame)

#             cv2.imshow("Entrance Monitor", frame)

#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 logger.info("🛑 'Q' pressed — stopping service...")
#                 self.running = False
#                 break

#             now = time.time()
#             if now - last_stats_time >= stats_interval:
#                 fps = frames_processed / (now - last_stats_time)
#                 logger.info(
#                     f"📊 Stats | FPS: {fps:.1f} | "
#                     f"Active tracks: {len(tracks)} | "
#                     f"Detections/30s: {detections_count} | "
#                     f"Target tracked: {self.target_track_id is not None}"
#                 )
#                 frames_processed = 0
#                 detections_count = 0
#                 last_stats_time  = now

#     def _run_face_recognition(self, frame, tracks, timestamp):
#         frame_h, frame_w = frame.shape[:2]

#         for track in tracks:
#             track_id = track["id"]
#             bbox     = track["bbox"]

#             x1 = int(bbox[0] * frame_w)
#             y1 = int(bbox[1] * frame_h)
#             x2 = int(bbox[2] * frame_w)
#             y2 = int(bbox[3] * frame_h)

#             person_crop = frame[max(0, y1):y2, max(0, x1):x2]
#             if person_crop.size == 0:
#                 continue

#             match_result = self.recognizer.recognize(person_crop)

#             if match_result["is_target"]:
#                 confidence = match_result["confidence"]

#                 if self.target_track_id != track_id:
#                     logger.info(
#                         f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
#                         f"Confidence: {confidence:.3f} | "
#                         f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
#                     )
#                     self.target_track_id         = track_id
#                     self.target_confirmed_frames = 1
#                     self.target_last_seen_time   = time.time()
#                 else:
#                     self.target_confirmed_frames += 1
#                     self.target_last_seen_time   = time.time()

#             elif track_id == self.target_track_id:
#                 # Lose confidence slowly — needs 5 consecutive misses to lose red label
#                 self.target_confirmed_frames -= 0.2
#                 if self.target_confirmed_frames <= 0:
#                     logger.debug(f"Lost visual confirmation of target (track {track_id})")
#                     self.target_track_id         = None
#                     self.target_confirmed_frames = 0
#                     self.target_last_seen_time   = None

#     def _check_entry(self, tracks, timestamp):
#         for track in tracks:
#             if track["id"] != self.target_track_id:
#                 continue

#             entry_event = self.entry_det.check_crossing(
#                 track_id  = track["id"],
#                 bbox      = track["bbox"],
#                 timestamp = timestamp
#             )

#             if entry_event:
#                 logger.info(
#                     f"🚪 ENTRY LOGGED | "
#                     f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
#                     f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
#                 )
#                 self.log.log_entry(
#                     employee_name = self.settings.TARGET_EMPLOYEE_NAME,
#                     employee_id   = self.settings.TARGET_EMPLOYEE_ID,
#                     timestamp     = timestamp,
#                     track_id      = track["id"],
#                     confidence    = self.target_confirmed_frames
#                 )
#             break

#     def stop(self):
#         logger.info("Stopping monitoring service...")
#         self.running = False
#         self.camera.stop()

#         # Save recording
#         if self.video_writer:
#             self.video_writer.release()
#             logger.info(f"✅ Recording saved: {self.recording_path}")

#         cv2.destroyAllWindows()
#         logger.info("✅ Service stopped cleanly")


# """
# Monitor Service
# The main orchestration loop:
#   Camera → Frame Queue → Person Detection → Tracker →
#   Face Recognition → Entry Detection → CSV Log
# """

# import time
# import queue
# import logging
# import threading
# from datetime import datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from core.camera_reader    import CameraReader
# from core.person_detector  import PersonDetector
# from core.face_recognizer  import FaceRecognizer
# from core.tracker          import PersonTracker
# from core.entry_detector   import EntryDetector
# from utils.entry_logger    import EntryLogger


# logger = logging.getLogger("EntranceMonitor.Service")


# class MonitorService:

    def __init__(self, settings):
        self.settings = settings
        self.running  = False

        self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

        logger.info("Initializing components...")

        self._setup_gpu()

        self.camera     = CameraReader(settings, self.frame_queue)
        self.detector   = PersonDetector(settings)
        self.tracker    = PersonTracker(settings)
        self.recognizer = FaceRecognizer(settings)
        self.entry_det  = EntryDetector(settings)
        self.log        = EntryLogger(settings)

        self.frame_count             = 0
        self.target_track_id         = None
        self.target_confirmed_frames = 0

        # ✅ Track ID timeout: keep target label for 10 seconds after losing sight
        self.target_last_seen_time   = None
        self.TARGET_LOST_TIMEOUT     = 10.0  # seconds before resetting to unknown

        # Video recording
        self.video_writer   = None
        self.recording_path = f"logs/output_{time.strftime('%Y%m%d_%H%M%S')}.avi"

        logger.info("All components initialized")
        logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

        enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
        embeddings = list(enrolled_dir.glob("*.npy"))
        if not embeddings:
            logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
        else:
            logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

    def _setup_gpu(self):
        if self.settings.USE_GPU and torch.cuda.is_available():
            device_id = self.settings.GPU_DEVICE_ID
            torch.cuda.set_device(device_id)

            gpu_name = torch.cuda.get_device_name(device_id)
            gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
            logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

            torch.cuda.set_per_process_memory_fraction(
                self.settings.CUDA_MEMORY_FRACTION,
                device_id
            )
        else:
            if self.settings.USE_GPU:
                logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
            else:
                logger.info("Running on CPU")

    def run(self):
        self.running = True
        logger.info("🚀 Monitoring service started")
        logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

        camera_thread = threading.Thread(
            target=self.camera.start,
            name="CameraReader",
            daemon=True
        )
        camera_thread.start()

        try:
            self._processing_loop()
        except Exception as e:
            logger.exception(f"Fatal error in processing loop: {e}")
        finally:
            self.stop()

    def _processing_loop(self):
        stats_interval   = 30
        last_stats_time  = time.time()
        frames_processed = 0
        detections_count = 0
        recorder_started = False

        while self.running:
            try:
                frame_data = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            frame     = frame_data["frame"]
            timestamp = frame_data["timestamp"]
            self.frame_count += 1
            frames_processed += 1

            # Start recorder on first frame so we know frame size
            if not recorder_started:
                frame_h, frame_w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                self.video_writer = cv2.VideoWriter(
                    self.recording_path, fourcc, 10.0, (frame_w, frame_h)
                )
                logger.info(f"🎥 Recording to: {self.recording_path}")
                recorder_started = True

            if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
                if self.video_writer:
                    self.video_writer.write(frame)
                continue

            persons = self.detector.detect(frame)

            if persons:
                detections_count += len(persons)

            tracks = self.tracker.update(persons, frame)
            print("Persons detected:", len(persons) if persons else 0)
            print("Tracks:", len(tracks))

            # ✅ Check if target track ID is still active in current tracks
            active_ids = {t["id"] for t in tracks}
            now = time.time()

            if self.target_track_id is not None:
                if self.target_track_id in active_ids:
                    # Target still visible — update last seen time
                    self.target_last_seen_time = now
                else:
                    # Target not in current tracks — check timeout
                    if self.target_last_seen_time is not None:
                        lost_for = now - self.target_last_seen_time
                        if lost_for > self.TARGET_LOST_TIMEOUT:
                            logger.info(
                                f"⏱️ Target lost for {lost_for:.1f}s — resetting. "
                                f"Will re-identify on next face match."
                            )
                            self.target_track_id         = None
                            self.target_confirmed_frames = 0
                            self.target_last_seen_time   = None

            # ─────────────────────────────────────────────
            # DRAW BOUNDING BOXES WITH NAME LABEL
            # ─────────────────────────────────────────────
            frame_h, frame_w = frame.shape[:2]

            for track in tracks:
                bbox     = track["bbox"]
                track_id = track["id"]

                x1 = int(bbox[0] * frame_w)
                y1 = int(bbox[1] * frame_h)
                x2 = int(bbox[2] * frame_w)
                y2 = int(bbox[3] * frame_h)

                if track_id == self.target_track_id:
                    color = (0, 0, 255)                         # Red for target
                    label = self.settings.TARGET_EMPLOYEE_NAME  # Show name
                else:
                    color = (0, 255, 0)                         # Green for unknown
                    label = f"ID: {track_id}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )
            # ─────────────────────────────────────────────

            run_face_recog = (
                self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
            )

            # ✅ Always run face recog if target_track_id is None (re-identify after track loss)
            if tracks and (run_face_recog or self.target_track_id is None):
                self._run_face_recognition(frame, tracks, timestamp)

            if self.target_track_id is not None:
                self._check_entry(tracks, timestamp)

            # Write processed frame with boxes to video
            if self.video_writer:
                self.video_writer.write(frame)

            cv2.imshow("Entrance Monitor", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("🛑 'Q' pressed — stopping service...")
                self.running = False
                break

            now = time.time()
            if now - last_stats_time >= stats_interval:
                fps = frames_processed / (now - last_stats_time)
                logger.info(
                    f"📊 Stats | FPS: {fps:.1f} | "
                    f"Active tracks: {len(tracks)} | "
                    f"Detections/30s: {detections_count} | "
                    f"Target tracked: {self.target_track_id is not None}"
                )
                frames_processed = 0
                detections_count = 0
                last_stats_time  = now

    def _run_face_recognition(self, frame, tracks, timestamp):
        frame_h, frame_w = frame.shape[:2]

        for track in tracks:
            track_id = track["id"]
            bbox     = track["bbox"]

            x1 = int(bbox[0] * frame_w)
            y1 = int(bbox[1] * frame_h)
            x2 = int(bbox[2] * frame_w)
            y2 = int(bbox[3] * frame_h)

            person_crop = frame[max(0, y1):y2, max(0, x1):x2]
            if person_crop.size == 0:
                continue

            match_result = self.recognizer.recognize(person_crop)

            if match_result["is_target"]:
                confidence = match_result["confidence"]

                if self.target_track_id != track_id:
                    logger.info(
                        f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
                        f"Confidence: {confidence:.3f} | "
                        f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
                    )
                    self.target_track_id         = track_id
                    self.target_confirmed_frames = 1
                    self.target_last_seen_time   = time.time()
                else:
                    self.target_confirmed_frames += 1
                    self.target_last_seen_time   = time.time()

            elif track_id == self.target_track_id:
                # Lose confidence slowly — needs 5 consecutive misses to lose red label
                self.target_confirmed_frames -= 0.2
                if self.target_confirmed_frames <= 0:
                    logger.debug(f"Lost visual confirmation of target (track {track_id})")
                    self.target_track_id         = None
                    self.target_confirmed_frames = 0
                    self.target_last_seen_time   = None

    def _check_entry(self, tracks, timestamp):
        for track in tracks:
            if track["id"] != self.target_track_id:
                continue

            entry_event = self.entry_det.check_crossing(
                track_id  = track["id"],
                bbox      = track["bbox"],
                timestamp = timestamp
            )

            if entry_event:
                logger.info(
                    f"🚪 ENTRY LOGGED | "
                    f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
                    f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
                )
                self.log.log_entry(
                    employee_name = self.settings.TARGET_EMPLOYEE_NAME,
                    employee_id   = self.settings.TARGET_EMPLOYEE_ID,
                    timestamp     = timestamp,
                    track_id      = track["id"],
                    confidence    = self.target_confirmed_frames
                )
            break

    def stop(self):
        logger.info("Stopping monitoring service...")
        self.running = False
        self.camera.stop()

        # Save recording
        if self.video_writer:
            self.video_writer.release()
            logger.info(f"✅ Recording saved: {self.recording_path}")

        cv2.destroyAllWindows()
        logger.info("✅ Service stopped cleanly")


# """
# Monitor Service
# The main orchestration loop:
#   Camera → Frame Queue → Person Detection → Tracker →
#   Face Recognition → Entry Detection → CSV Log
# """

# import time
# import queue
# import logging
# import threading
# from datetime import datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from core.camera_reader    import CameraReader
# from core.person_detector  import PersonDetector
# from core.face_recognizer  import FaceRecognizer
# from core.tracker          import PersonTracker
# from core.entry_detector   import EntryDetector
# from utils.entry_logger    import EntryLogger


# logger = logging.getLogger("EntranceMonitor.Service")


# class MonitorService:

#     def __init__(self, settings):
#         self.settings = settings
#         self.running  = False

#         self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

#         logger.info("Initializing components...")

#         self._setup_gpu()

#         self.camera    = CameraReader(settings, self.frame_queue)
#         self.detector  = PersonDetector(settings)
#         self.tracker   = PersonTracker(settings)
#         self.recognizer = FaceRecognizer(settings)
#         self.entry_det = EntryDetector(settings)
#         self.log       = EntryLogger(settings)

#         self.frame_count     = 0
#         self.target_track_id = None
#         self.target_confirmed_frames = 0

#         # ✅ Video recording
#         self.video_writer   = None
#         self.recording_path = f"logs/output_{time.strftime('%Y%m%d_%H%M%S')}.avi"

#         logger.info("All components initialized")
#         logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

#         enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
#         embeddings = list(enrolled_dir.glob("*.npy"))
#         if not embeddings:
#             logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
#         else:
#             logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

#     def _setup_gpu(self):
#         if self.settings.USE_GPU and torch.cuda.is_available():
#             device_id = self.settings.GPU_DEVICE_ID
#             torch.cuda.set_device(device_id)

#             gpu_name = torch.cuda.get_device_name(device_id)
#             gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
#             logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

#             torch.cuda.set_per_process_memory_fraction(
#                 self.settings.CUDA_MEMORY_FRACTION,
#                 device_id
#             )
#         else:
#             if self.settings.USE_GPU:
#                 logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
#             else:
#                 logger.info("Running on CPU")

#     def run(self):
#         self.running = True
#         logger.info("🚀 Monitoring service started")
#         logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

#         camera_thread = threading.Thread(
#             target=self.camera.start,
#             name="CameraReader",
#             daemon=True
#         )
#         camera_thread.start()

#         try:
#             self._processing_loop()
#         except Exception as e:
#             logger.exception(f"Fatal error in processing loop: {e}")
#         finally:
#             self.stop()

#     def _processing_loop(self):
#         stats_interval   = 30
#         last_stats_time  = time.time()
#         frames_processed = 0
#         detections_count = 0
#         recorder_started = False

#         while self.running:
#             try:
#                 frame_data = self.frame_queue.get(timeout=1.0)
#             except queue.Empty:
#                 continue

#             frame     = frame_data["frame"]
#             timestamp = frame_data["timestamp"]
#             self.frame_count += 1
#             frames_processed += 1

#             # ✅ Start recorder on first frame so we know frame size
#             if not recorder_started:
#                 frame_h, frame_w = frame.shape[:2]
#                 fourcc = cv2.VideoWriter_fourcc(*'XVID')
#                 self.video_writer = cv2.VideoWriter(
#                     self.recording_path, fourcc, 10.0, (frame_w, frame_h)
#                 )
#                 logger.info(f"🎥 Recording to: {self.recording_path}")
#                 recorder_started = True

#             if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
#                 # Still write unprocessed frames to video
#                 if self.video_writer:
#                     self.video_writer.write(frame)
#                 continue

#             persons = self.detector.detect(frame)

#             if persons:
#                 detections_count += len(persons)

#             tracks = self.tracker.update(persons, frame)
#             print("Persons detected:", len(persons) if persons else 0)
#             print("Tracks:", len(tracks))

#             # ─────────────────────────────────────────────
#             # ✅ DRAW BOUNDING BOXES WITH NAME LABEL
#             # ─────────────────────────────────────────────
#             frame_h, frame_w = frame.shape[:2]

#             for track in tracks:
#                 bbox     = track["bbox"]
#                 track_id = track["id"]

#                 x1 = int(bbox[0] * frame_w)
#                 y1 = int(bbox[1] * frame_h)
#                 x2 = int(bbox[2] * frame_w)
#                 y2 = int(bbox[3] * frame_h)

#                 if track_id == self.target_track_id:
#                     color = (0, 0, 255)   # Red for target
#                     label = self.settings.TARGET_EMPLOYEE_NAME  # ✅ Show name
#                 else:
#                     color = (0, 255, 0)   # Green for unknown
#                     label = f"ID: {track_id}"

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(
#                     frame,
#                     label,
#                     (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     color,
#                     2
#                 )
#             # ─────────────────────────────────────────────

#             run_face_recog = (
#                 self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
#             )

#             if run_face_recog and tracks:
#                 self._run_face_recognition(frame, tracks, timestamp)

#             if self.target_track_id is not None:
#                 self._check_entry(tracks, timestamp)

#             # ✅ Write processed frame with boxes to video
#             if self.video_writer:
#                 self.video_writer.write(frame)

#             cv2.imshow("Entrance Monitor", frame)

#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 logger.info("🛑 'Q' pressed — stopping service...")
#                 self.running = False
#                 break

#             now = time.time()
#             if now - last_stats_time >= stats_interval:
#                 fps = frames_processed / (now - last_stats_time)
#                 logger.info(
#                     f"📊 Stats | FPS: {fps:.1f} | "
#                     f"Active tracks: {len(tracks)} | "
#                     f"Detections/30s: {detections_count} | "
#                     f"Target tracked: {self.target_track_id is not None}"
#                 )
#                 frames_processed = 0
#                 detections_count = 0
#                 last_stats_time  = now

#     def _run_face_recognition(self, frame, tracks, timestamp):
#         frame_h, frame_w = frame.shape[:2]

#         for track in tracks:
#             track_id = track["id"]
#             bbox     = track["bbox"]

#             x1 = int(bbox[0] * frame_w)
#             y1 = int(bbox[1] * frame_h)
#             x2 = int(bbox[2] * frame_w)
#             y2 = int(bbox[3] * frame_h)

#             person_crop = frame[max(0,y1):y2, max(0,x1):x2]
#             if person_crop.size == 0:
#                 continue

#             match_result = self.recognizer.recognize(person_crop)

#             if match_result["is_target"]:
#                 confidence = match_result["confidence"]

#                 if self.target_track_id != track_id:
#                     logger.info(
#                         f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
#                         f"Confidence: {confidence:.3f} | "
#                         f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
#                     )
#                     self.target_track_id       = track_id
#                     self.target_confirmed_frames = 1
#                 else:
#                     self.target_confirmed_frames += 1

#             elif track_id == self.target_track_id:
#                 self.target_confirmed_frames -= 1
#                 if self.target_confirmed_frames <= 0:
#                     logger.debug(f"Lost visual confirmation of target (track {track_id})")
#                     self.target_track_id = None
#                     self.target_confirmed_frames = 0

#     def _check_entry(self, tracks, timestamp):
#         for track in tracks:
#             if track["id"] != self.target_track_id:
#                 continue

#             entry_event = self.entry_det.check_crossing(
#                 track_id  = track["id"],
#                 bbox      = track["bbox"],
#                 timestamp = timestamp
#             )

#             if entry_event:
#                 logger.info(
#                     f"🚪 ENTRY LOGGED | "
#                     f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
#                     f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
#                 )
#                 self.log.log_entry(
#                     employee_name = self.settings.TARGET_EMPLOYEE_NAME,
#                     employee_id   = self.settings.TARGET_EMPLOYEE_ID,
#                     timestamp     = timestamp,
#                     track_id      = track["id"],
#                     confidence    = self.target_confirmed_frames
#                 )
#             break

#     def stop(self):
#         logger.info("Stopping monitoring service...")
#         self.running = False
#         self.camera.stop()

#         # ✅ Save recording
#         if self.video_writer:
#             self.video_writer.release()
#             logger.info(f"✅ Recording saved: {self.recording_path}")

#         cv2.destroyAllWindows()
#         logger.info("✅ Service stopped cleanly")


# """
# Monitor Service
# The main orchestration loop:
#   Camera → Frame Queue → Person Detection → Tracker →
#   Face Recognition → Entry Detection → CSV Log
# """

# import time
# import queue
# import logging
# import threading
# from datetime import datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import torch

# from core.camera_reader    import CameraReader
# from core.person_detector  import PersonDetector
# from core.face_recognizer  import FaceRecognizer
# from core.tracker          import PersonTracker
# from core.entry_detector   import EntryDetector
# from utils.entry_logger    import EntryLogger


# logger = logging.getLogger("EntranceMonitor.Service")


# class MonitorService:

#     def __init__(self, settings):
#         self.settings = settings
#         self.running  = False

#         self.frame_queue = queue.Queue(maxsize=settings.QUEUE_MAX_SIZE)

#         logger.info("Initializing components...")

#         self._setup_gpu()

#         self.camera    = CameraReader(settings, self.frame_queue)
#         self.detector  = PersonDetector(settings)
#         self.tracker   = PersonTracker(settings)
#         self.recognizer = FaceRecognizer(settings)
#         self.entry_det = EntryDetector(settings)
#         self.log       = EntryLogger(settings)

#         self.frame_count     = 0
#         self.target_track_id = None
#         self.target_confirmed_frames = 0

#         logger.info("All components initialized")
#         logger.info(f"Target employee: {settings.TARGET_EMPLOYEE_NAME}")

#         enrolled_dir = Path(settings.ENROLLED_FACES_DIR)
#         embeddings = list(enrolled_dir.glob("*.npy"))
#         if not embeddings:
#             logger.warning("⚠️  No enrolled faces found! Run --enroll first.")
#         else:
#             logger.info(f"✅ Found {len(embeddings)} enrolled face embedding(s)")

#     def _setup_gpu(self):
#         if self.settings.USE_GPU and torch.cuda.is_available():
#             device_id = self.settings.GPU_DEVICE_ID
#             torch.cuda.set_device(device_id)

#             gpu_name = torch.cuda.get_device_name(device_id)
#             gpu_mem  = torch.cuda.get_device_properties(device_id).total_memory / 1e9
#             logger.info(f"🎮 GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")

#             torch.cuda.set_per_process_memory_fraction(
#                 self.settings.CUDA_MEMORY_FRACTION,
#                 device_id
#             )
#         else:
#             if self.settings.USE_GPU:
#                 logger.warning("GPU requested but CUDA not available. Falling back to CPU.")
#             else:
#                 logger.info("Running on CPU")

#     def run(self):
#         self.running = True
#         logger.info("🚀 Monitoring service started")
#         logger.info(f"📹 Connecting to: {self.settings.RTSP_URL}")

#         camera_thread = threading.Thread(
#             target=self.camera.start,
#             name="CameraReader",
#             daemon=True
#         )
#         camera_thread.start()

#         try:
#             self._processing_loop()
#         except Exception as e:
#             logger.exception(f"Fatal error in processing loop: {e}")
#         finally:
#             self.stop()

#     def _processing_loop(self):
#         stats_interval   = 30
#         last_stats_time  = time.time()
#         frames_processed = 0
#         detections_count = 0

#         while self.running:
#             try:
#                 frame_data = self.frame_queue.get(timeout=1.0)
#             except queue.Empty:
#                 continue

#             frame     = frame_data["frame"]
#             timestamp = frame_data["timestamp"]
#             self.frame_count += 1
#             frames_processed += 1

#             if self.frame_count % self.settings.PROCESS_EVERY_N_FRAMES != 0:
#                 continue

#             persons = self.detector.detect(frame)

#             if persons:
#                 detections_count += len(persons)

#             tracks = self.tracker.update(persons, frame)
#             print("Persons detected:", len(persons) if persons else 0)
#             print("Tracks:", len(tracks))

            
#             # ─────────────────────────────────────────────
#             # ✅ DRAW BOUNDING BOXES (ONLY ADDITION)
#             # ─────────────────────────────────────────────
#             frame_h, frame_w = frame.shape[:2]

#             for track in tracks:
#                 bbox = track["bbox"]
#                 track_id = track["id"]

#                 x1 = int(bbox[0] * frame_w)
#                 y1 = int(bbox[1] * frame_h)
#                 x2 = int(bbox[2] * frame_w)
#                 y2 = int(bbox[3] * frame_h)

#                 color = (0, 255, 0)

#                 if track_id == self.target_track_id:
#                     color = (0, 0, 255)

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                 cv2.putText(
#                     frame,
#                     f"ID: {track_id}",
#                     (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     color,
#                     2
#                 )
#             # ─────────────────────────────────────────────

#             run_face_recog = (
#                 self.frame_count % self.settings.FACE_DETECTION_INTERVAL == 0
#             )

#             if run_face_recog and tracks:
#                 self._run_face_recognition(frame, tracks, timestamp)

#             if self.target_track_id is not None:
#                 self._check_entry(tracks, timestamp)

#             cv2.imshow("Entrance Monitor", frame)

#             if cv2.waitKey(1) & 0xFF == ord('q'):
#                 logger.info("🛑 'Q' pressed — stopping service...")
#                 self.running = False
#                 break

#             now = time.time()
#             if now - last_stats_time >= stats_interval:
#                 fps = frames_processed / (now - last_stats_time)
#                 logger.info(
#                     f"📊 Stats | FPS: {fps:.1f} | "
#                     f"Active tracks: {len(tracks)} | "
#                     f"Detections/30s: {detections_count} | "
#                     f"Target tracked: {self.target_track_id is not None}"
#                 )
#                 frames_processed = 0
#                 detections_count = 0
#                 last_stats_time  = now

#     def _run_face_recognition(self, frame, tracks, timestamp):
#         frame_h, frame_w = frame.shape[:2]

#         for track in tracks:
#             track_id = track["id"]
#             bbox     = track["bbox"]

#             x1 = int(bbox[0] * frame_w)
#             y1 = int(bbox[1] * frame_h)
#             x2 = int(bbox[2] * frame_w)
#             y2 = int(bbox[3] * frame_h)

#             person_crop = frame[max(0,y1):y2, max(0,x1):x2]
#             if person_crop.size == 0:
#                 continue

#             match_result = self.recognizer.recognize(person_crop)

#             if match_result["is_target"]:
#                 confidence = match_result["confidence"]

#                 if self.target_track_id != track_id:
#                     logger.info(
#                         f"🎯 TARGET IDENTIFIED | Track ID: {track_id} | "
#                         f"Confidence: {confidence:.3f} | "
#                         f"Name: {self.settings.TARGET_EMPLOYEE_NAME}"
#                     )
#                     self.target_track_id       = track_id
#                     self.target_confirmed_frames = 1
#                 else:
#                     self.target_confirmed_frames += 1

#             elif track_id == self.target_track_id:
#                 self.target_confirmed_frames -= 1
#                 if self.target_confirmed_frames <= 0:
#                     logger.debug(f"Lost visual confirmation of target (track {track_id})")
#                     self.target_track_id = None
#                     self.target_confirmed_frames = 0

#     def _check_entry(self, tracks, timestamp):
#         for track in tracks:
#             if track["id"] != self.target_track_id:
#                 continue

#             entry_event = self.entry_det.check_crossing(
#                 track_id  = track["id"],
#                 bbox      = track["bbox"],
#                 timestamp = timestamp
#             )

#             if entry_event:
#                 logger.info(
#                     f"🚪 ENTRY LOGGED | "
#                     f"Employee: {self.settings.TARGET_EMPLOYEE_NAME} | "
#                     f"Time: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}"
#                 )
#                 self.log.log_entry(
#                     employee_name = self.settings.TARGET_EMPLOYEE_NAME,
#                     employee_id   = self.settings.TARGET_EMPLOYEE_ID,
#                     timestamp     = timestamp,
#                     track_id      = track["id"],
#                     confidence    = self.target_confirmed_frames
#                 )
#             break

#     def stop(self):
#         logger.info("Stopping monitoring service...")
#         self.running = False
#         self.camera.stop()
#         cv2.destroyAllWindows()
#         logger.info("✅ Service stopped cleanly")
