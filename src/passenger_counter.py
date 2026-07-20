import cv2
import warnings
import numpy as np
import logging
from ultralytics import YOLO
import supervision as sv
from supervision.tracker.byte_tracker.core import ByteTrack

logger = logging.getLogger(__name__)

class PassengerCounter:
    def __init__(self, config: dict):
        """
        Initializes the Passenger Counter module.
        Loads YOLOv8 model and initializes ByteTrack and LineZone.
        """
        self.cfg = config["passenger_counter"]
        
        # Load YOLO model
        model_name = self.cfg["yolo_model"]
        logger.info(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        
        # Hyperparameters
        self.conf_threshold = self.cfg["conf_threshold"]
        self.iou_threshold = self.cfg["iou_threshold"]
        self.class_id = self.cfg["class_id"]
        
        # Line Coordinates
        self.line_start = self.cfg["line_start"]
        self.line_end = self.cfg["line_end"]
        
        # Initialize tracker (ByteTrack via direct import to avoid deprecation warning)
        # ByteTrack assigns stable IDs across frames using Kalman filtering,
        # preventing double-counting when a person temporarily leaves the detection zone.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.tracker = ByteTrack()
        
        # Initialize LineZone
        start_point = sv.Point(self.line_start[0], self.line_start[1])
        end_point = sv.Point(self.line_end[0], self.line_end[1])
        self.line_zone = sv.LineZone(start=start_point, end=end_point)
        
        # Initialize Annotators
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.5, 
            text_thickness=1, 
            text_padding=3
        )
        self.line_annotator = sv.LineZoneAnnotator(
            thickness=3, 
            text_thickness=2, 
            text_scale=0.7
        )
        
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Processes a single video frame: detects people, tracks them, triggers line-cross counting,
        and annotates the frame.
        
        Returns:
            annotated_frame: np.ndarray
            metrics: dict containing 'in_count' and 'out_count'
        """
        # Run YOLO detection
        results = self.model(
            frame, 
            conf=self.conf_threshold, 
            iou=self.iou_threshold, 
            verbose=False
        )[0]
        
        # Convert to supervision detections
        detections = sv.Detections.from_ultralytics(results)
        
        # Filter detections to keep only target class (e.g. Person, class_id = 0)
        detections = detections[detections.class_id == self.class_id]
        
        # Update tracker
        detections = self.tracker.update_with_detections(detections)
        
        # Trigger line zone
        self.line_zone.trigger(detections)
        
        # Draw annotations
        annotated_frame = frame.copy()
        
        if len(detections) > 0:
            # Draw bounding boxes
            annotated_frame = self.box_annotator.annotate(
                scene=annotated_frame, 
                detections=detections
            )
            
            # Format labels with tracking IDs
            labels = []
            if detections.tracker_id is not None:
                for tracker_id, confidence in zip(detections.tracker_id, detections.confidence):
                    labels.append(f"ID: {int(tracker_id)} ({confidence:.2f})")
            else:
                for confidence in detections.confidence:
                    labels.append(f"Person ({confidence:.2f})")
                    
            annotated_frame = self.label_annotator.annotate(
                scene=annotated_frame, 
                detections=detections, 
                labels=labels
            )
            
        # Draw counting line zone
        self.line_annotator.annotate(
            frame=annotated_frame, 
            line_counter=self.line_zone
        )
        
        # Assemble metrics
        metrics = {
            "in_count": self.line_zone.in_count,
            "out_count": self.line_zone.out_count,
            "current_occupancy": max(0, self.line_zone.in_count - self.line_zone.out_count),
            "passenger_density": len(detections)
        }
        
        return annotated_frame, metrics
    
    def reset(self):
        """
        Resets passenger counts and tracker state.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.tracker = ByteTrack()
        start_point = sv.Point(self.line_start[0], self.line_start[1])
        end_point = sv.Point(self.line_end[0], self.line_end[1])
        self.line_zone = sv.LineZone(start=start_point, end=end_point)

