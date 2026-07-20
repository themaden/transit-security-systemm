import cv2
import numpy as np
import math

def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Calculates the Eye Aspect Ratio (EAR) to detect eye closure.
    Formula: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    
    eye_landmarks: np.ndarray of shape (6, 2) containing 2D pixel coordinates of eye.
    """
    # Vertical distances
    dist_v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    dist_v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    
    # Horizontal distance
    dist_h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    
    ear = (dist_v1 + dist_v2) / (2.0 * dist_h + 1e-6)
    return float(ear)

def calculate_mar(mouth_landmarks: np.ndarray) -> float:
    """
    Calculates the Mouth Aspect Ratio (MAR) to detect yawning.
    Formula: MAR = ||p_top - p_bottom|| / ||p_left - p_right||
    
    mouth_landmarks: np.ndarray of shape (4, 2) containing coordinates in order:
                     [left_corner, right_corner, top_lip, bottom_lip]
    """
    # Vertical distance between upper and lower lips
    dist_v = np.linalg.norm(mouth_landmarks[2] - mouth_landmarks[3])
    
    # Horizontal distance between left and right corners
    dist_h = np.linalg.norm(mouth_landmarks[0] - mouth_landmarks[1])
    
    mar = dist_v / (dist_h + 1e-6)
    return float(mar)

def estimate_head_pose(face_landmarks: np.ndarray, img_w: int, img_h: int) -> tuple:
    """
    Estimates the head pose (Pitch, Yaw, Roll) using 2D face mesh coordinates
    projected against a standard 3D anthropometric facial model via cv2.solvePnP.
    
    face_landmarks: np.ndarray of shape (N, 2) or (N, 3) landmarks.
                    We will extract indices:
                    - Nose tip: index 1
                    - Chin: index 152
                    - Left eye outer corner: index 33
                    - Right eye outer corner: index 263
                    - Left mouth corner: index 61
                    - Right mouth corner: index 291
    Returns:
        (pitch, yaw, roll) in degrees.
    """
    # 3D model points in world coordinates (standard face model)
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye outer corner
        (225.0, 170.0, -135.0),      # Right eye outer corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ], dtype=np.float32)
    
    # Map corresponding landmarks from MediaPipe (using 2D coordinates)
    # The landmarks array indices:
    p_nose = face_landmarks[1][:2]
    p_chin = face_landmarks[152][:2]
    p_left_eye = face_landmarks[33][:2]
    p_right_eye = face_landmarks[263][:2]
    p_left_mouth = face_landmarks[61][:2]
    p_right_mouth = face_landmarks[291][:2]
    
    image_points = np.array([
        p_nose,
        p_chin,
        p_left_eye,
        p_right_eye,
        p_left_mouth,
        p_right_mouth
    ], dtype=np.float32)
    
    # Camera intrinsic parameters approximation (no calibration needed)
    focal_length = img_w
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0.0, center[0]],
        [0.0, focal_length, center[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    
    # Zero lens distortion coefficients
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)
    
    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success:
        return 0.0, 0.0, 0.0
        
    # Get 3x3 rotation matrix from rotation vector
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Calculate Euler angles in radians, then convert to degrees
    sy = math.sqrt(rotation_matrix[0, 0]**2 + rotation_matrix[1, 0]**2)
    singular = sy < 1e-6
    
    if not singular:
        x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        y = math.atan2(-rotation_matrix[2, 0], sy)
        z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        x = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        y = math.atan2(-rotation_matrix[2, 0], sy)
        z = 0.0
        
    # Convert to degrees
    pitch = x * (180.0 / math.pi)
    yaw = y * (180.0 / math.pi)
    roll = z * (180.0 / math.pi)
    
    # Normalize/Shift orientations depending on camera setup if necessary.
    # Standard perspective maps:
    # Pitch: nose down (negative) / nose up (positive)
    # Yaw: look left (positive) / look right (negative)
    return float(pitch), float(yaw), float(roll)
