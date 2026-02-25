# Person-Detecion-and-Tracking
Real-time person detection, tracking, and face recognition system using YOLOv8, Kalman Filter, and InsightFace integrated with RTSP IP camera streams.

Real-Time Person Detection & Recognition System

This project implements a real-time computer vision pipeline integrating:

YOLOv8 for high-speed person detection

Kalman Filter-based multi-object tracking for stable ID assignment across frames

InsightFace (512D embeddings) for face recognition

Cosine similarity matching with threshold tuning (0.45) for identity verification

Cooldown mechanism to prevent duplicate recognition logs

RTSP IP camera integration for live stream processing

The system is designed with a modular architecture including camera reader, detector, tracker, recognizer, and logger components, enabling scalable and maintainable deployment.
