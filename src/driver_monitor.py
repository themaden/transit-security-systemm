import cv2
import time
import numpy as np
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import logging
from src.utils import calculate_ear, calculate_mar, estimate_head_pose

logger = logging.getLogger(__name__)

class DriverMonitor:
    def __init__(self, config: dict):
        """
        Initializes the Driver Monitor with configuration thresholds.
        """
        self.cfg = config["driver_monitor"]
        
        # Thresholds
        self.ear_threshold = self.cfg["ear_threshold"]
        self.ear_time_limit = self.cfg["ear_time_threshold_seconds"]
        self.mar_threshold = self.cfg["mar_threshold"]
        self.mar_time_limit = self.cfg["mar_time_threshold_seconds"]
        
        self.yaw_threshold = self.cfg["head_pose"]["yaw_threshold"]
        self.pitch_threshold = self.cfg["head_pose"]["pitch_threshold"]
        self.pose_time_limit = self.cfg["head_pose"]["time_threshold_seconds"]
        
        # State tracking (start timestamps)
        self.eye_closed_start = None
        self.mouth_open_start = None
        self.distracted_start = None
        
        # Alert flags
        self.is_drowsy = False
        self.is_yawning = False
        self.is_distracted = False
        
        # MediaPipe Face Mesh (Tasks API) Initialization
        model_path = os.path.join("assets", "face_landmarker.task")
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # MediaPipe Landmark Index Mapping
        # Left Eye (anatomical right, viewer's left)
        self.LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
        # Right Eye (anatomical left, viewer's right)
        self.RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
        # Mouth: [left_corner, right_corner, top_lip, bottom_lip]
        self.MOUTH_IDX = [61, 291, 13, 14]
        
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Processes a single video frame. Detects face, monitors state, and returns annotated frame.
        
        Returns:
            annotated_frame: np.ndarray
            metrics: dict of current status and raw metrics (EAR, MAR, Pitch, Yaw)
        """
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to MediaPipe Image and detect
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)
        
        # Default metrics
        metrics = {
            "ear": 0.30,
            "mar": 0.15,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_drowsy": False,
            "is_yawning": False,
            "is_distracted": False,
            "eye_closed_duration": 0.0,
            "yawn_duration": 0.0,
            "distraction_duration": 0.0
        }
        
        annotated_frame = frame.copy()
        
        if not results.face_landmarks:
            # If no face is found, gradually reset timers to avoid sudden jumps when face is re-acquired
            self.eye_closed_start = None
            self.mouth_open_start = None
            self.distracted_start = None
            self.is_drowsy = False
            self.is_yawning = False
            self.is_distracted = False
            
            # Visual warning
            cv2.putText(annotated_frame, "SURUCU TESPIT EDILEMEDI", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return annotated_frame, metrics

        landmarks = results.face_landmarks[0]
        
        # Convert landmarks to pixel coordinates
        coords = np.array([[int(l.x * w), int(l.y * h), l.z] for l in landmarks])
        
        # 1. EAR (Eye Aspect Ratio) Calculation
        left_eye = coords[self.LEFT_EYE_IDX][:, :2]
        right_eye = coords[self.RIGHT_EYE_IDX][:, :2]
        
        ear_left = calculate_ear(left_eye)
        ear_right = calculate_ear(right_eye)
        avg_ear = (ear_left + ear_right) / 2.0
        
        # 2. MAR (Mouth Aspect Ratio) Calculation
        mouth = coords[self.MOUTH_IDX][:, :2]
        mar = calculate_mar(mouth)
        
        # 3. Head Pose Estimation
        pitch, yaw, roll = estimate_head_pose(coords, w, h)
        
        current_time = time.time()
        
        # State Machine & Temporal Filters
        # Fatigue monitoring (EAR)
        if avg_ear < self.ear_threshold:
            if self.eye_closed_start is None:
                self.eye_closed_start = current_time
            eye_closed_duration = current_time - self.eye_closed_start
            if eye_closed_duration >= self.ear_time_limit:
                self.is_drowsy = True
        else:
            self.eye_closed_start = None
            eye_closed_duration = 0.0
            self.is_drowsy = False
            
        # Yawning monitoring (MAR)
        if mar > self.mar_threshold:
            if self.mouth_open_start is None:
                self.mouth_open_start = current_time
            yawn_duration = current_time - self.mouth_open_start
            if yawn_duration >= self.mar_time_limit:
                self.is_yawning = True
        else:
            self.mouth_open_start = None
            yawn_duration = 0.0
            self.is_yawning = False

        # Distraction monitoring (Head Pose)
        is_turned = abs(yaw) > self.yaw_threshold or abs(pitch) > self.pitch_threshold
        if is_turned:
            if self.distracted_start is None:
                self.distracted_start = current_time
            distraction_duration = current_time - self.distracted_start
            if distraction_duration >= self.pose_time_limit:
                self.is_distracted = True
        else:
            self.distracted_start = None
            distraction_duration = 0.0
            self.is_distracted = False
            
        # Pack metrics
        metrics.update({
            "ear": avg_ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "is_drowsy": self.is_drowsy,
            "is_yawning": self.is_yawning,
            "is_distracted": self.is_distracted,
            "eye_closed_duration": eye_closed_duration,
            "yawn_duration": yawn_duration,
            "distraction_duration": distraction_duration
        })
        
        # --- Draw Overlays on Frame ---
        # 1. Eyes Contour
        for idx in self.LEFT_EYE_IDX:
            cv2.circle(annotated_frame, (coords[idx][0], coords[idx][1]), 2, (0, 255, 0), -1)
        for idx in self.RIGHT_EYE_IDX:
            cv2.circle(annotated_frame, (coords[idx][0], coords[idx][1]), 2, (0, 255, 0), -1)
            
        # 2. Mouth Contour
        for idx in self.MOUTH_IDX:
            cv2.circle(annotated_frame, (coords[idx][0], coords[idx][1]), 3, (255, 255, 0), -1)
            
        # 3. Head Pose Vector (3D Gaze direction project representation)
        nose_tip = coords[1][:2]
        # Project line based on yaw and pitch
        dx = int(-yaw * 2.5)
        dy = int(-pitch * 2.5)
        gaze_target = (nose_tip[0] + dx, nose_tip[1] + dy)
        cv2.arrowedLine(annotated_frame, (nose_tip[0], nose_tip[1]), gaze_target, (0, 0, 255), 3, tipLength=0.3)
        
        # 4. Status HUD Overlay
        cv2.putText(annotated_frame, f"EAR: {avg_ear:.2f}", (20, h - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"MAR: {mar:.2f}", (20, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(annotated_frame, f"Y: {yaw:.1f} P: {pitch:.1f}", (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                    
        # Alert Overlays
        alert_y = 40
        if self.is_drowsy:
            cv2.rectangle(annotated_frame, (10, alert_y - 25), (320, alert_y + 10), (0, 0, 255), -1)
            cv2.putText(annotated_frame, "UYARI: UYKULU SURUCU!", (15, alert_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            alert_y += 45
            
        if self.is_yawning:
            cv2.rectangle(annotated_frame, (10, alert_y - 25), (320, alert_y + 10), (0, 165, 255), -1)
            cv2.putText(annotated_frame, "UYARI: SURUCU ESNIYOR!", (15, alert_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            alert_y += 45
            
        if self.is_distracted:
            cv2.rectangle(annotated_frame, (10, alert_y - 25), (320, alert_y + 10), (0, 75, 255), -1)
            cv2.putText(annotated_frame, "UYARI: DIKKAT DAGINIKLIGI!", (15, alert_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
        return annotated_frame, metrics
    
    def close(self):
        """
        Releases MediaPipe resources.
        """
        self.detector.close()
