import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import cv2
import logging
from src.config import load_config
from src.passenger_counter import PassengerCounter
from src.driver_monitor import DriverMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pipeline_tester")

def test_pipeline():
    logger.info("Initializing system configuration...")
    config = load_config()
    
    # Force mock paths
    config["video_sources"]["passenger_camera"] = "assets/passenger_sample.mp4"
    config["video_sources"]["driver_camera"] = "assets/driver_sample.mp4"
    
    logger.info("Initializing Passenger Counter (YOLOv8 & Supervision)...")
    try:
        passenger_counter = PassengerCounter(config)
    except Exception as e:
        logger.error(f"Failed to load Passenger Counter: {e}")
        return False
        
    logger.info("Initializing Driver Monitor (MediaPipe Face Mesh)...")
    try:
        driver_monitor = DriverMonitor(config)
    except Exception as e:
        logger.error(f"Failed to load Driver Monitor: {e}")
        return False

    # 1. Test Passenger Video Capture
    logger.info("Testing Passenger Counting stream processing...")
    cap_p = cv2.VideoCapture(config["video_sources"]["passenger_camera"])
    if not cap_p.isOpened():
        logger.error("Failed to open passenger sample video file.")
        return False
        
    for i in range(5):
        ret, frame = cap_p.read()
        if not ret:
            logger.error("Failed to read frame from passenger video.")
            return False
        frame_ann, metrics = passenger_counter.process_frame(frame)
        logger.info(f"Frame {i+1} processed: In={metrics['in_count']}, Out={metrics['out_count']}")
    cap_p.release()

    # 2. Test Driver Video Capture
    logger.info("Testing Driver Monitoring stream processing...")
    cap_d = cv2.VideoCapture(config["video_sources"]["driver_camera"])
    if not cap_d.isOpened():
        logger.error("Failed to open driver sample video file.")
        return False
        
    for i in range(5):
        ret, frame = cap_d.read()
        if not ret:
            logger.error("Failed to read frame from driver video.")
            return False
        frame_ann, metrics = driver_monitor.process_frame(frame)
        logger.info(f"Frame {i+1} processed: EAR={metrics['ear']:.2f}, MAR={metrics['mar']:.2f}, Yaw={metrics['yaw']:.1f}°")
    cap_d.release()

    logger.info("Pipeline Verification Successful! All modules loaded and processed frames successfully.")
    return True

if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)
