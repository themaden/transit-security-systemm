import os
import yaml
import logging

logger = logging.getLogger(__name__)

def load_config(config_path: str = "config.yaml") -> dict:
    """
    Loads application configuration from a YAML file.
    Provides robust default values if the configuration file is missing or malformed.
    """
    default_config = {
        "system": {
            "target_fps": 30,
            "width": 640,
            "height": 480
        },
        "passenger_counter": {
            "yolo_model": "yolov8n.pt",
            "conf_threshold": 0.30,
            "iou_threshold": 0.45,
            "class_id": 0,
            "line_start": [100, 350],
            "line_end": [540, 350]
        },
        "driver_monitor": {
            "ear_threshold": 0.22,
            "ear_time_threshold_seconds": 2.0,
            "mar_threshold": 0.55,
            "mar_time_threshold_seconds": 3.0,
            "head_pose": {
                "yaw_threshold": 25.0,
                "pitch_threshold": 18.0,
                "time_threshold_seconds": 3.0
            }
        },
        "video_sources": {
            "passenger_camera": 0,
            "driver_camera": 0
        }
    }

    if not os.path.exists(config_path):
        logger.warning(f"Configuration file {config_path} not found. Using default configurations.")
        return default_config

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f)
            if not user_config:
                return default_config
            
            # Recursively merge user_config into default_config
            _deep_merge(default_config, user_config)
            return default_config
    except Exception as e:
        logger.error(f"Error reading configuration file: {e}. Falling back to default values.")
        return default_config

def _deep_merge(base_dict: dict, update_dict: dict):
    """
    Helper function to recursively merge dictionaries.
    """
    for key, value in update_dict.items():
        if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
            _deep_merge(base_dict[key], value)
        else:
            base_dict[key] = value
