"""
Enrollment Manager
Processes photos of the target employee and saves face embeddings.
Run once before starting the monitoring service.

Usage:
    python main.py --enroll --name "John Doe" --images ./photos/john/
"""

import logging
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from core.face_recognizer import FaceRecognizer

logger = logging.getLogger("EntranceMonitor.Enrollment")


class EnrollmentManager:
    """
    Enrolls a new employee by extracting face embeddings from photos.

    Best practices for enrollment photos:
    - At least 5-10 photos from different angles
    - Good lighting, clear face
    - Photos from camera angle similar to the entrance camera
    - Different expressions
    - Photos from different times/days (different hair, etc.)
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, settings):
        self.settings   = settings
        self.recognizer = FaceRecognizer(settings)

    def enroll_employee(self, name: str, images_path: str) -> bool:
        """
        Enroll an employee from a folder of their photos.

        Args:
            name:        Employee name (for logging/metadata)
            images_path: Path to folder containing enrollment photos

        Returns:
            True if enrollment succeeded
        """
        logger.info(f"Starting enrollment for: {name}")
        logger.info(f"Image source: {images_path}")

        # Find all image files
        img_dir = Path(images_path)
        if not img_dir.exists():
            logger.error(f"Images directory not found: {img_dir}")
            return False

        image_paths = []
        for ext in self.SUPPORTED_EXTENSIONS:
            image_paths.extend(img_dir.glob(f"*{ext}"))
            image_paths.extend(img_dir.glob(f"*{ext.upper()}"))

        if not image_paths:
            logger.error(f"No images found in: {img_dir}")
            return False

        logger.info(f"Found {len(image_paths)} image(s) for enrollment")

        # Clear existing embeddings
        enrolled_dir = Path(self.settings.ENROLLED_FACES_DIR)
        enrolled_dir.mkdir(parents=True, exist_ok=True)

        existing = list(enrolled_dir.glob("*.npy"))
        if existing:
            logger.warning(f"Removing {len(existing)} existing embedding(s)...")
            for f in existing:
                f.unlink()

        # Process each image
        success_count = 0
        fail_count    = 0
        embeddings    = []

        for img_path in sorted(image_paths):
            logger.info(f"Processing: {img_path.name}")

            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"  ❌ Cannot read image: {img_path.name}")
                fail_count += 1
                continue

            # Check image quality
            quality = self._check_image_quality(img)
            if not quality["ok"]:
                logger.warning(f"  ⚠️  Low quality: {quality['reason']} - {img_path.name}")

            # Extract embedding
            embedding = self.recognizer.extract_embedding(img)

            if embedding is None:
                logger.warning(f"  ❌ No face detected: {img_path.name}")
                fail_count += 1
                continue

            embeddings.append(embedding)
            success_count += 1
            logger.info(f"  ✅ Embedding extracted from: {img_path.name}")

        if not embeddings:
            logger.error("No embeddings extracted. Enrollment failed.")
            return False

        # Save embeddings
        for i, emb in enumerate(embeddings):
            emb_path = enrolled_dir / f"embedding_{i:03d}.npy"
            np.save(str(emb_path), emb)

        # Also save the average (centroid) embedding for faster comparison
        if len(embeddings) > 1:
            avg_emb = np.mean(embeddings, axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb)  # Re-normalize
            np.save(str(enrolled_dir / "embedding_avg.npy"), avg_emb)
            logger.info("Saved average (centroid) embedding")

        # Save enrollment metadata
        self._save_metadata(name, success_count, fail_count, enrolled_dir)

        logger.info("=" * 50)
        logger.info(f"ENROLLMENT COMPLETE")
        logger.info(f"  Employee:     {name}")
        logger.info(f"  Successful:   {success_count} embeddings")
        logger.info(f"  Failed:       {fail_count} images")
        logger.info(f"  Saved to:     {enrolled_dir}")
        logger.info("=" * 50)

        return True

    def _check_image_quality(self, img: np.ndarray) -> dict:
        """Basic image quality checks."""
        h, w = img.shape[:2]
        result = {"ok": True, "reason": ""}

        if w < 100 or h < 100:
            return {"ok": False, "reason": f"Too small ({w}x{h})"}

        # Blur detection (Laplacian variance)
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < 50:
            return {"ok": False, "reason": f"Blurry (score={blur_score:.0f})"}

        # Brightness check
        brightness = gray.mean()
        if brightness < 30:
            return {"ok": False, "reason": f"Too dark (brightness={brightness:.0f})"}
        if brightness > 230:
            return {"ok": False, "reason": f"Too bright (brightness={brightness:.0f})"}

        return result

    def _save_metadata(self, name: str, success: int, fail: int, save_dir: Path):
        """Save enrollment metadata as text file."""
        meta_path = save_dir / "enrollment_info.txt"
        with open(meta_path, "w") as f:
            f.write(f"Employee Name:    {name}\n")
            f.write(f"Employee ID:      {self.settings.TARGET_EMPLOYEE_ID}\n")
            f.write(f"Enrolled At:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Embeddings Saved: {success}\n")
            f.write(f"Failed Images:    {fail}\n")
            f.write(f"Face Model:       {self.settings.FACE_MODEL}\n")
            f.write(f"Threshold:        {self.settings.FACE_RECOGNITION_THRESHOLD}\n")
        logger.info(f"Metadata saved: {meta_path}")

    def verify_enrollment(self, test_image_path: str) -> dict:
        """
        Verify enrollment by testing a new image of the same person.

        Args:
            test_image_path: Path to a test photo

        Returns:
            {"success": bool, "confidence": float, "threshold": float}
        """
        img = cv2.imread(test_image_path)
        if img is None:
            return {"success": False, "confidence": 0.0, "error": "Cannot read image"}

        result = self.recognizer.recognize(img)
        return {
            "success":    result["is_target"],
            "confidence": result["confidence"],
            "threshold":  self.settings.FACE_RECOGNITION_THRESHOLD,
            "face_found": result["face_found"]
        }
