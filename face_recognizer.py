"""
Face Recognizer
Uses InsightFace (buffalo_l model) for face detection + recognition.
Compares face embeddings against enrolled employee's stored embedding.
Works regardless of clothing changes - purely face-based identity.
GPU accelerated.
"""

import logging
import pickle
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("EntranceMonitor.FaceRecog")


class FaceRecognizer:
    """
    InsightFace-based face recognition system.

    Enrollment:  Store 128-D/512-D face embedding as .npy file
    Recognition: Compare cosine similarity against stored embedding
    """

    def __init__(self, settings):
        self.settings        = settings
        self.target_embeddings = []        # List of embeddings for the target employee
        self.model           = self._load_model()
        self._load_target_embeddings()
        logger.info("Face recognizer ready")

    def _load_model(self):
        """Load InsightFace ArcFace model."""
        try:
            import insightface
            from insightface.app import FaceAnalysis
        except ImportError:
            raise ImportError(
                "insightface not installed. Run: pip install insightface onnxruntime-gpu"
            )

        providers = []
        if self.settings.USE_GPU:
            providers.append(
                ("CUDAExecutionProvider", {
                    "device_id": self.settings.GPU_DEVICE_ID,
                })
            )
        providers.append("CPUExecutionProvider")

        app = FaceAnalysis(
            name      = self.settings.FACE_MODEL,
            providers = providers
        )
        app.prepare(ctx_id=0 if self.settings.USE_GPU else -1, det_size=(640, 640))

        logger.info(f"InsightFace model loaded: {self.settings.FACE_MODEL}")
        return app

    def _load_target_embeddings(self):
        """Load stored embeddings for the target employee."""
        enrolled_dir = Path(self.settings.ENROLLED_FACES_DIR)
        emb_files    = list(enrolled_dir.glob("*.npy"))

        if not emb_files:
            logger.warning("No enrolled face embeddings found")
            return

        self.target_embeddings = []
        for f in emb_files:
            try:
                emb = np.load(str(f))
                self.target_embeddings.append(emb)
                logger.debug(f"Loaded embedding: {f.name}")
            except Exception as e:
                logger.error(f"Failed to load embedding {f}: {e}")

        logger.info(f"Loaded {len(self.target_embeddings)} target embedding(s)")

    def extract_embedding(self, image: np.ndarray) -> np.ndarray | None:
        """
        Extract face embedding from an image (person crop or full frame).

        Returns:
            512-D embedding vector, or None if no face detected
        """
        if image is None or image.size == 0:
            return None

        # Resize if too small (InsightFace needs reasonable input)
        h, w = image.shape[:2]
        if h < 80 or w < 60:
            scale = max(80 / h, 60 / w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))

        try:
            faces = self.model.get(image)
        except Exception as e:
            logger.debug(f"Face extraction error: {e}")
            return None

        if not faces:
            return None

        # If multiple faces detected, pick the largest one
        if len(faces) > 1:
            areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces]
            best_idx = np.argmax(areas)
            face = faces[best_idx]
        else:
            face = faces[0]

        # Filter by minimum face size
        bbox    = face.bbox
        face_w  = bbox[2] - bbox[0]
        face_h  = bbox[3] - bbox[1]
        if face_w < self.settings.FACE_MIN_SIZE or face_h < self.settings.FACE_MIN_SIZE:
            return None

        return face.normed_embedding   # Already L2-normalized

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings. Range: [-1, 1]"""
        # Both embeddings should already be L2-normalized by InsightFace
        return float(np.dot(emb1, emb2))

    def recognize(self, person_crop: np.ndarray) -> dict:
        """
        Determine if the person in the crop is the target employee.

        Args:
            person_crop: BGR image of the detected person

        Returns:
            {
                "is_target":   bool,
                "confidence":  float,   # cosine similarity score
                "face_found":  bool
            }
        """
        result = {"is_target": False, "confidence": 0.0, "face_found": False}

        if not self.target_embeddings:
            return result

        # Extract embedding from this person
        embedding = self.extract_embedding(person_crop)
        if embedding is None:
            return result

        result["face_found"] = True

        # Compare against all stored embeddings, take best match
        best_similarity = -1.0
        for stored_emb in self.target_embeddings:
            sim = self.cosine_similarity(embedding, stored_emb)
            if sim > best_similarity:
                best_similarity = sim

        result["confidence"] = best_similarity
        result["is_target"]  = best_similarity >= self.settings.FACE_RECOGNITION_THRESHOLD

        if result["is_target"]:
            logger.debug(f"Target match: similarity={best_similarity:.3f}")

        return result

    def enroll_from_images(self, image_paths: list, save_dir: str) -> bool:
        """
        Extract and save face embeddings from a list of image paths.

        Args:
            image_paths: List of image file paths
            save_dir:    Directory to save .npy embedding files

        Returns:
            True if at least one embedding was successfully extracted
        """
        save_path   = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        saved_count = 0

        for i, img_path in enumerate(image_paths):
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"Cannot read image: {img_path}")
                continue

            embedding = self.extract_embedding(img)
            if embedding is None:
                logger.warning(f"No face detected in: {img_path}")
                continue

            # Save embedding
            emb_file = save_path / f"embedding_{i:03d}.npy"
            np.save(str(emb_file), embedding)
            saved_count += 1
            logger.info(f"Saved embedding from: {Path(img_path).name} → {emb_file.name}")

        logger.info(f"Enrollment complete: {saved_count}/{len(image_paths)} embeddings saved")

        # Reload embeddings
        if saved_count > 0:
            self._load_target_embeddings()

        return saved_count > 0
