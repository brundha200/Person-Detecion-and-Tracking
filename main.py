"""
╔══════════════════════════════════════════════════════════════╗
║     TARGETED ENTRANCE MONITORING SYSTEM                     ║
║     Single Employee Recognition - Standalone Service        ║
╚══════════════════════════════════════════════════════════════╝

Author  : Entrance Monitor v1.0
GPU     : NVIDIA (CUDA accelerated)
Purpose : Track ONE specific employee at entrance
"""

import sys
import signal
import logging
import argparse
from pathlib import Path

from core.monitor_service import MonitorService
from utils.logger import setup_logger
from config.settings import Settings


def parse_args():
    parser = argparse.ArgumentParser(
        description="Targeted Entrance Monitoring System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run the monitor service
  python main.py --run

  # Enroll a new employee face
  python main.py --enroll --name "John Doe" --images ./photos/john/

  # Test camera connection
  python main.py --test-camera

  # Run with custom config
  python main.py --run --config config/custom_settings.yaml
        """
    )

    parser.add_argument("--run",          action="store_true",   help="Start the monitoring service")
    parser.add_argument("--enroll",       action="store_true",   help="Enroll a new employee")
    parser.add_argument("--name",         type=str,              help="Employee name for enrollment")
    parser.add_argument("--images",       type=str,              help="Path to enrollment images folder")
    parser.add_argument("--test-camera",  action="store_true",   help="Test RTSP camera connection")
    parser.add_argument("--config",       type=str,              default="config/settings.yaml",
                        help="Path to settings file")
    parser.add_argument("--verbose",      action="store_true",   help="Enable verbose logging")

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logger("EntranceMonitor", log_level)

    logger.info("=" * 60)
    logger.info("  TARGETED ENTRANCE MONITORING SYSTEM  ")
    logger.info("=" * 60)

    # Load settings
    settings = Settings(args.config)

    # Graceful shutdown handler
    service = None

    def shutdown_handler(signum, frame):
        logger.info("Shutdown signal received. Stopping service...")
        if service:
            service.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    # ── Mode: Test Camera ───────────────────────────────────────
    if args.test_camera:
        from utils.camera_test import test_camera_connection
        success = test_camera_connection(settings.RTSP_URL)
        sys.exit(0 if success else 1)

    # ── Mode: Enroll Employee ───────────────────────────────────
    elif args.enroll:
        if not args.name or not args.images:
            logger.error("--name and --images are required for enrollment")
            parser.print_help()
            sys.exit(1)

        from core.enrollment import EnrollmentManager
        enrollor = EnrollmentManager(settings)
        success = enrollor.enroll_employee(args.name, args.images)
        if success:
            logger.info(f"✅ Successfully enrolled: {args.name}")
        else:
            logger.error(f"❌ Enrollment failed for: {args.name}")
        sys.exit(0 if success else 1)

    # ── Mode: Run Monitor ───────────────────────────────────────
    elif args.run:
        logger.info(f"Starting monitoring service...")
        logger.info(f"RTSP URL: {settings.RTSP_URL}")
        logger.info(f"Target: {settings.TARGET_EMPLOYEE_NAME}")
        logger.info(f"GPU Enabled: {settings.USE_GPU}")

        service = MonitorService(settings)
        service.run()  # Blocks until stopped

    else:
        logger.info("No mode specified. Use --run, --enroll, or --test-camera")
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
