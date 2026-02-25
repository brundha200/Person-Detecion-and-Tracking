"""
Settings & Configuration
Loads from YAML file with sensible defaults for all parameters.
"""

import os
import yaml
import logging
from pathlib import Path

logger = logging.getLogger("EntranceMonitor.Settings")


class Settings:
    """Central configuration for the Entrance Monitoring System."""

    # ── Camera ──────────────────────────────────────────────────
    # RTSP_URL: str = "rtsp://admin:admin%40123@10.10.10.5:554/cam/realmonitor?channel=5&subtype=0"
    RTSP_URL: str = "rtsp://admin:admin%40123@10.10.10.5:554/cam/realmonitor?channel=5&subtype=0&tcp"
    CAMERA_FPS: int         = 25
    FRAME_WIDTH: int        = 1920
    FRAME_HEIGHT: int       = 1080
    RECONNECT_DELAY: int    = 5        # seconds before reconnecting on disconnect

    # ── Target Employee ─────────────────────────────────────────
    TARGET_EMPLOYEE_NAME: str     = "Brundha"
    TARGET_EMPLOYEE_ID: str       = "EMP001"
    ENROLLED_FACES_DIR: str       = "enrolled_faces"

    # ── Detection ───────────────────────────────────────────────
    PERSON_DETECTION_MODEL: str   = "yolov8n.pt"       # nano=fastest, x=most accurate
    DETECTION_CONFIDENCE: float   = 0.5 #if model predict 0.7 means okay, but it predict .3 means the person was rejected
    DETECTION_IOU: float          = 0.45 #intersection over union, it removes the duplicate overlapping boxes
    PROCESS_EVERY_N_FRAMES: int   = 2  #if vid=30fps, sys process only every 2nd frame                # skip frames for performance

    # ── Face Recognition ────────────────────────────────────────
    FACE_MODEL: str               = "buffalo_l"        # insightface model, extracting face embedding
    FACE_RECOGNITION_THRESHOLD: float = 0.45           # cosine similarity threshold 0.45 same person, <0.45 unknown
    FACE_MIN_SIZE: int            = 40                  # minimum face size in pixels, ignore face smaller then 40pixel, becoz its noisy emd
    FACE_DETECTION_INTERVAL: int  = 5                  # run face detect every N frames if my fps 30 means, its only rint 30/5=6. which means 6 fps the edukum 

    # ── Tracking ────────────────────────────────────────────────
    TRACKER_TYPE: str             = "bytetrack"        # bytetrack or botsort
    TRACK_HIGH_THRESH: float      = 0.5 #person dec confidence <0.5 ah irutha weak
    TRACK_LOW_THRESH: float       = 0.1 #0.1 confidence iruhathlum dec pannum
    TRACK_MATCH_THRESH: float     = 0.8 #>0.8 means same persn, else unknown
    MAX_TRACK_LOST: int           = 30  #visible 1-3 frame but not in 4th frame so it wait 30 frame to check               # frames before track is dropped

    # ── Entry Detection ─────────────────────────────────────────
    # Entry line: horizontal Y coordinate (fraction of frame height)
    # Person triggers entry when they cross from above→below this line
    ENTRY_LINE_Y: float           = 0.5               # 0.0=top, 1.0=bottom
    ENTRY_CONFIRMATION_FRAMES: int = 10               # frames target must be tracked before logging
    ENTRY_COOLDOWN_SECONDS: int   = 30   #bru enter aagiten 30sec varikum wait pannum then only predict bru after 30sec la na in out irutha new id vanthurum             # min seconds between entry logs

    # ── GPU ─────────────────────────────────────────────────────
    USE_GPU: bool                 = True
    GPU_DEVICE_ID: int            = 0
    CUDA_MEMORY_FRACTION: float   = 0.8               # fraction of GPU VRAM to use

    # ── Logging ───────────────────────────────────────────────── auto creaed like storage file
    LOG_DIR: str                  = "logs"
    LOG_FILE: str                 = "logs/entrance_monitor.log"
    LOG_LEVEL: str                = "INFO" # Logging level (DEBUG, INFO, WARNING, ERROR)
    ENTRY_LOG_FILE: str           = "logs/entry_events.csv"
    # LOG_ROTATION_DAYS: int        = 30

    # ── Performance ─────────────────────────────────────────────
    QUEUE_MAX_SIZE: int           = 10                # frame buffer size
    NUM_WORKER_THREADS: int       = 2

    def __init__(self, config_path: str = "config/settings.yaml"):
        self._config_path = config_path
        self._load_from_file()
        self._validate()
        self._create_directories()

    def _load_from_file(self):
        """Load settings from YAML, override class defaults."""
        path = Path(self._config_path)
        if not path.exists():
            logger.warning(f"Config file not found: {path}. Using defaults.")
            return

        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f) or {}

            for key, value in data.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                    logger.debug(f"Setting override: {key} = {value}")
                else:
                    logger.warning(f"Unknown setting ignored: {key}")

            logger.info(f"Loaded config from: {path}")
        except Exception as e:
            logger.error(f"Failed to load config: {e}. Using defaults.")

    def _validate(self):
        """Validate critical settings."""
        errors = []

        if not self.RTSP_URL:
            errors.append("RTSP_URL cannot be empty")

        if not self.TARGET_EMPLOYEE_NAME:
            errors.append("TARGET_EMPLOYEE_NAME cannot be empty")

        if not (0.0 < self.DETECTION_CONFIDENCE < 1.0):
            errors.append("DETECTION_CONFIDENCE must be between 0 and 1")

        if not (0.0 < self.ENTRY_LINE_Y < 1.0):
            errors.append("ENTRY_LINE_Y must be between 0 and 1")

        if errors:
            for err in errors:
                logger.error(f"Config error: {err}")
            raise ValueError(f"Invalid configuration: {'; '.join(errors)}")

    def _create_directories(self):
        """Ensure required directories exist."""
        for d in [self.LOG_DIR, self.ENROLLED_FACES_DIR, "models"]:
            Path(d).mkdir(parents=True, exist_ok=True)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def __repr__(self):
        return f"Settings(target={self.TARGET_EMPLOYEE_NAME}, rtsp={self.RTSP_URL})"





#         """
# Settings & Configuration
# Loads from YAML file with sensible defaults for all parameters.
# """

# import os  # Provides OS-level utilities (file paths, environment access)
# import yaml  # Used to read configuration from YAML file
# import logging  # Used for logging system events, warnings, errors
# from pathlib import Path  # Modern way to handle file system paths

# # Create a dedicated logger for the Settings module
# logger = logging.getLogger("EntranceMonitor.Settings")


# class Settings:
#     """Central configuration for the Entrance Monitoring System."""

#     # ── Camera ──────────────────────────────────────────────────

#     # RTSP stream URL for IP camera (TCP mode enabled for stability)
#     # RTSP_URL: str = "rtsp://admin:admin%40123@10.10.10.5:554/cam/realmonitor?channel=5&subtype=0"
#     RTSP_URL: str = "rtsp://admin:admin%40123@10.10.10.5:554/cam/realmonitor?channel=3&subtype=0&tcp"

#     CAMERA_FPS: int = 25  # Expected camera frames per second
#     FRAME_WIDTH: int = 1920  # Frame width resolution
#     FRAME_HEIGHT: int = 1080  # Frame height resolution
#     RECONNECT_DELAY: int = 5  # Seconds to wait before reconnecting if camera disconnects

#     # ── Target Employee ─────────────────────────────────────────

#     TARGET_EMPLOYEE_NAME: str = "Brundha"  # Name of monitored employee
#     TARGET_EMPLOYEE_ID: str = "EMP001"  # Unique employee ID for logging
#     ENROLLED_FACES_DIR: str = "enrolled_faces"  # Directory storing enrolled face images

#     # ── Detection ───────────────────────────────────────────────

#     PERSON_DETECTION_MODEL: str = "yolov8n.pt"  # YOLOv8 nano model (fastest variant)

#     DETECTION_CONFIDENCE: float = 0.5  
#     # Minimum confidence threshold for detection (reject detections below 0.5)

#     DETECTION_IOU: float = 0.45  
#     # Intersection over Union threshold to remove overlapping duplicate boxes (NMS)

#     PROCESS_EVERY_N_FRAMES: int = 2  
#     # Process only every Nth frame for performance optimization

#     # ── Face Recognition ────────────────────────────────────────

#     FACE_MODEL: str = "buffalo_l"  
#     # InsightFace model name used to extract 512-dimensional face embeddings

#     FACE_RECOGNITION_THRESHOLD: float = 0.45  
#     # Cosine similarity threshold for recognizing the same person

#     FACE_MIN_SIZE: int = 40  
#     # Ignore faces smaller than 40 pixels to avoid noisy embeddings

#     FACE_DETECTION_INTERVAL: int = 5  
#     # Run face detection every N frames instead of every frame

#     # ── Tracking ────────────────────────────────────────────────

#     TRACKER_TYPE: str = "bytetrack"  
#     # Tracking algorithm (options: bytetrack or botsort)

#     TRACK_HIGH_THRESH: float = 0.5  
#     # High confidence threshold for tracking

#     TRACK_LOW_THRESH: float = 0.1  
#     # Low confidence threshold for tracking

#     TRACK_MATCH_THRESH: float = 0.8  
#     # Matching similarity threshold between tracked objects

#     MAX_TRACK_LOST: int = 30  
#     # Maximum frames allowed before a lost track is removed

#     # ── Entry Detection ─────────────────────────────────────────

#     ENTRY_LINE_Y: float = 0.5  
#     # Horizontal line position (fraction of frame height) for entry detection

#     ENTRY_CONFIRMATION_FRAMES: int = 10  
#     # Person must be tracked for these many frames before logging entry

#     ENTRY_COOLDOWN_SECONDS: int = 30  
#     # Minimum seconds between entry logs to avoid duplicate logging

#     # ── GPU ─────────────────────────────────────────────────────

#     USE_GPU: bool = True  
#     # Enable or disable GPU usage

#     GPU_DEVICE_ID: int = 0  
#     # GPU device ID to use (0 = first GPU)

#     CUDA_MEMORY_FRACTION: float = 0.8  
#     # Limit GPU memory usage to 80% to prevent out-of-memory errors

#     # ── Logging ─────────────────────────────────────────────────

#     LOG_DIR: str = "logs"  
#     # Directory for storing log files

#     LOG_FILE: str = "logs/entrance_monitor.log"  
#     # Main system log file

#     LOG_LEVEL: str = "INFO"  
#     # Logging level (DEBUG, INFO, WARNING, ERROR)

#     ENTRY_LOG_FILE: str = "logs/entry_events.csv"  
#     # CSV file for storing entry event logs

#     LOG_ROTATION_DAYS: int = 30  
#     # Number of days before rotating old logs

#     # ── Performance ─────────────────────────────────────────────

#     QUEUE_MAX_SIZE: int = 10  
#     # Maximum frame buffer queue size

#     NUM_WORKER_THREADS: int = 2  
#     # Number of worker threads for parallel processing

#     def __init__(self, config_path: str = "config/settings.yaml"):
#         # Store configuration file path
#         self._config_path = config_path

#         # Load configuration overrides from YAML file
#         self._load_from_file()

#         # Validate critical configuration values
#         self._validate()

#         # Create required directories if they do not exist
#         self._create_directories()

#     def _load_from_file(self):
#         """Load settings from YAML, override class defaults."""
#         path = Path(self._config_path)  # Convert config path to Path object

#         if not path.exists():
#             # If config file does not exist, use default values
#             logger.warning(f"Config file not found: {path}. Using defaults.")
#             return

#         try:
#             with open(path, "r") as f:
#                 data = yaml.safe_load(f) or {}  # Load YAML safely

#             # Override class attributes with YAML values
#             for key, value in data.items():
#                 if hasattr(self, key):
#                     setattr(self, key, value)
#                     logger.debug(f"Setting override: {key} = {value}")
#                 else:
#                     logger.warning(f"Unknown setting ignored: {key}")

#             logger.info(f"Loaded config from: {path}")

#         except Exception as e:
#             logger.error(f"Failed to load config: {e}. Using defaults.")

#     def _validate(self):
#         """Validate critical settings."""
#         errors = []

#         # Ensure RTSP URL is not empty
#         if not self.RTSP_URL:
#             errors.append("RTSP_URL cannot be empty")

#         # Ensure target employee name is not empty
#         if not self.TARGET_EMPLOYEE_NAME:
#             errors.append("TARGET_EMPLOYEE_NAME cannot be empty")

#         # Ensure detection confidence is between 0 and 1
#         if not (0.0 < self.DETECTION_CONFIDENCE < 1.0):
#             errors.append("DETECTION_CONFIDENCE must be between 0 and 1")

#         # Ensure entry line value is valid fraction
#         if not (0.0 < self.ENTRY_LINE_Y < 1.0):
#             errors.append("ENTRY_LINE_Y must be between 0 and 1")

#         # If any validation errors found, raise exception
#         if errors:
#             for err in errors:
#                 logger.error(f"Config error: {err}")
#             raise ValueError(f"Invalid configuration: {'; '.join(errors)}")

#     def _create_directories(self):
#         """Ensure required directories exist."""
#         for d in [self.LOG_DIR, self.ENROLLED_FACES_DIR, "models"]:
#             Path(d).mkdir(parents=True, exist_ok=True)
#             # Creates directory if not exists (safe, no error if already exists)

#     def to_dict(self):
#         # Return settings as dictionary (excluding private variables)
#         return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

#     def __repr__(self):
#         # String representation for debugging
#         return f"Settings(target={self.TARGET_EMPLOYEE_NAME}, rtsp={self.RTSP_URL})"
