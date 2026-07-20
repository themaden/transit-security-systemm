import cv2
import numpy as np
import os
import urllib.request
import ssl
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_face_landmarker():
    """
    Downloads the pre-trained Google MediaPipe Face Landmarker model.
    """
    assets_dir = "assets"
    os.makedirs(assets_dir, exist_ok=True)
    
    model_path = os.path.join(assets_dir, "face_landmarker.task")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    
    if not os.path.exists(model_path):
        logger.info(f"Downloading MediaPipe Face Landmarker model to {model_path}...")
        # Create unverified context to avoid SSL errors on some systems
        context = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(url, context=context) as response, open(model_path, 'wb') as out_file:
                out_file.write(response.read())
            logger.info("MediaPipe Face Landmarker model downloaded successfully.")
        except Exception as e:
            logger.error(f"Error downloading face landmarker model: {e}")
    else:
        logger.info("MediaPipe Face Landmarker model already exists.")

def create_mock_videos():
    """
    Programmatically generates sample MP4 videos for passenger counting and driver monitoring.
    This guarantees that the dashboard can run with actual file captures out of the box,
    without requiring internet downloads or external camera inputs.
    """
    assets_dir = "assets"
    os.makedirs(assets_dir, exist_ok=True)
    
    width, height = 640, 480
    fps = 30
    duration_sec = 10
    total_frames = fps * duration_sec
    
    # 1. Generate Passenger Counting Sample Video
    passenger_path = os.path.join(assets_dir, "passenger_sample.mp4")
    if not os.path.exists(passenger_path):
        logger.info(f"Generating mock passenger video at {passenger_path}...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(passenger_path, fourcc, fps, (width, height))
        
        for frame_idx in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 0), (540, height), (40, 40, 45), -1)
            cv2.line(frame, (100, 350), (540, 350), (0, 0, 255), 2)
            
            t = (frame_idx % 150) / 150.0
            
            if (frame_idx // 150) % 2 == 0:
                y = int(50 + t * 380)
                x = int(320 + np.sin(t * 12) * 50)
                cv2.circle(frame, (x, y), 22, (220, 220, 220), -1)
                cv2.circle(frame, (x, y - 28), 10, (180, 180, 180), -1)
            else:
                y = int(430 - t * 380)
                x = int(280 + np.cos(t * 12) * 40)
                cv2.circle(frame, (x, y), 22, (190, 190, 190), -1)
                cv2.circle(frame, (x, y - 28), 10, (160, 160, 160), -1)
                
            cv2.putText(frame, "TEST CANALI 1: YOLCU KABINI", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            out.write(frame)
        out.release()
        logger.info("Passenger mock video generated successfully.")
    else:
        logger.info("Passenger mock video already exists.")

    # 2. Generate Driver Monitoring Sample Video
    driver_path = os.path.join(assets_dir, "driver_sample.mp4")
    if not os.path.exists(driver_path):
        logger.info(f"Generating mock driver video at {driver_path}...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(driver_path, fourcc, fps, (width, height))
        
        for frame_idx in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.rectangle(frame, (0, 0), (width, height), (22, 26, 32), -1)
            cv2.circle(frame, (320, 430), 80, (60, 60, 60), 8)
            
            cycle = frame_idx % 300
            is_sleeping = 80 <= cycle <= 140
            is_distracted = 200 <= cycle <= 260
            
            center_x, center_y = 320, 220
            
            if is_distracted:
                center_x += 70
            else:
                center_x += int(np.sin(frame_idx * 0.05) * 8)
                center_y += int(np.cos(frame_idx * 0.05) * 4)
                
            cv2.ellipse(frame, (center_x, center_y), (50, 75), 0, 0, 360, (200, 200, 200), 2)
            cv2.circle(frame, (center_x, center_y + 8), 3, (0, 0, 255), -1)
            
            eye_h = 2 if is_sleeping else 8
            cv2.ellipse(frame, (center_x - 18, center_y - 12), (10, eye_h), 0, 0, 360, (0, 255, 0), 2)
            cv2.ellipse(frame, (center_x + 18, center_y - 12), (10, eye_h), 0, 0, 360, (0, 255, 0), 2)
            
            is_yawning = 145 < cycle < 185
            mouth_h = 16 if is_yawning else 4
            cv2.ellipse(frame, (center_x, center_y + 35), (14, mouth_h), 0, 0, 360, (0, 255, 255), 2)
            
            cv2.putText(frame, "TEST CANALI 2: SURUCU KAMERASI", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            out.write(frame)
        out.release()
        logger.info("Driver mock video generated successfully.")
    else:
        logger.info("Driver mock video already exists.")

if __name__ == "__main__":
    download_face_landmarker()
    create_mock_videos()
