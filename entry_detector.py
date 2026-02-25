"""
Entry Detector
Detects when the target employee crosses the virtual entry line.
Uses direction-aware crossing: only triggers when moving from
the "outside" zone (above line) into the "inside" zone (below line).
Includes cooldown to prevent duplicate logs.
"""

import time
import logging
from collections import defaultdict

logger = logging.getLogger("EntranceMonitor.EntryDetector")


class EntryDetector:
    """
    Virtual tripwire system for entrance detection.

    The entry line is a horizontal line at ENTRY_LINE_Y (fraction of frame).
    A crossing is registered when the person's center moves from
    above the line to below the line (entering the building).

    For a top-angle entrance camera:
      - Above line (y < ENTRY_LINE_Y) = outside/approaching
      - Below line (y > ENTRY_LINE_Y) = inside/entered
    """

    ZONE_OUTSIDE = "outside"   # above entry line
    ZONE_INSIDE  = "inside"    # below entry line
    ZONE_ON_LINE = "online"    # straddling the line

    def __init__(self, settings):
        self.settings    = settings
        self.entry_y     = settings.ENTRY_LINE_Y
        self.cooldown    = settings.ENTRY_COOLDOWN_SECONDS

        # Per-track state
        self.track_zones     = {}    # track_id → last known zone
        self.last_entry_time = {}    # track_id → timestamp of last logged entry
        self.global_last_entry = 0.0 # global cooldown (any track)

        logger.info(
            f"Entry detector ready | "
            f"Line Y={self.entry_y:.2f} | "
            f"Cooldown={self.cooldown}s"
        )

    def get_zone(self, bbox: list) -> str:
        """
        Determine which zone a person is in based on their bounding box.

        Uses the center-bottom point of the bbox (feet position)
        which is more stable than bbox center for a top-angle camera.
        """
        # Center-bottom = better for top-angle cameras
        cy = bbox[3]  # bottom of bbox
        # Alternatively use center:
        # cy = (bbox[1] + bbox[3]) / 2

        if cy < self.entry_y - 0.02:
            return self.ZONE_OUTSIDE
        elif cy > self.entry_y + 0.02:
            return self.ZONE_INSIDE
        else:
            return self.ZONE_ON_LINE

    def check_crossing(self, track_id: int, bbox: list, timestamp: float) -> bool:
        """
        Check if the tracked person has crossed the entry line.

        Args:
            track_id:  ByteTrack track ID
            bbox:      [x1,y1,x2,y2] normalized coordinates
            timestamp: Current frame timestamp

        Returns:
            True if an entry event was detected, False otherwise
        """
        current_zone = self.get_zone(bbox)

        # No previous zone recorded yet - just initialize
        if track_id not in self.track_zones:
            self.track_zones[track_id] = current_zone
            return False

        previous_zone = self.track_zones[track_id]
        self.track_zones[track_id] = current_zone

        # Check for outside → inside transition (entry)
        if previous_zone == self.ZONE_OUTSIDE and current_zone == self.ZONE_INSIDE:
            return self._handle_entry(track_id, timestamp)

        # Intermediate: outside → online (still approaching)
        if previous_zone == self.ZONE_OUTSIDE and current_zone == self.ZONE_ON_LINE:
            pass  # Wait for them to fully cross

        return False

    def _handle_entry(self, track_id: int, timestamp: float) -> bool:
        """
        Handle a detected entry crossing.
        Apply cooldown to avoid duplicate logging.

        Returns True if entry should be logged.
        """
        # Check per-track cooldown
        last = self.last_entry_time.get(track_id, 0.0)
        if (timestamp - last) < self.cooldown:
            remaining = self.cooldown - (timestamp - last)
            logger.debug(
                f"Entry suppressed (cooldown): track={track_id}, "
                f"remaining={remaining:.1f}s"
            )
            return False

        # Check global cooldown (same person re-entering after brief exit)
        if (timestamp - self.global_last_entry) < self.cooldown:
            logger.debug("Entry suppressed (global cooldown)")
            return False

        # Log the entry
        self.last_entry_time[track_id]  = timestamp
        self.global_last_entry          = timestamp

        logger.debug(f"Entry crossing confirmed: track={track_id}")
        return True

    def reset_track(self, track_id: int):
        """Clear state for a track (when track is lost)."""
        self.track_zones.pop(track_id, None)

    def get_line_y_pixels(self, frame_height: int) -> int:
        """Return entry line Y position in pixels."""
        return int(self.entry_y * frame_height)
