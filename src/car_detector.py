"""
Car detection module using YOLOv8
"""
from typing import List, Tuple, Optional
import numpy as np
from ultralytics import YOLO
import cv2


class CarDetector:
    """Detect cars in images using YOLOv8"""
    
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.5):
        """
        Initialize car detector
        
        Args:
            model_name: YOLO model checkpoint name
            confidence: Confidence threshold for detections
        """
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.car_class_id = 2  # COCO class ID for car
        
    def detect_cars(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect cars in an image
        
        Args:
            image: Input image as numpy array (BGR)
            
        Returns:
            List of bounding boxes [(x1, y1, x2, y2), ...]
        """
        results = self.model(image, verbose=False)
        boxes = []
        
        for result in results:
            for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                if int(cls) == self.car_class_id and conf >= self.confidence:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    boxes.append((x1, y1, x2, y2))
                    
        return boxes
    
    def visualize_detections(self, image: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        Visualize detected cars with bounding boxes
        
        Args:
            image: Input image
            boxes: List of bounding boxes
            
        Returns:
            Image with drawn bounding boxes
        """
        vis_image = image.copy()
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis_image, "Car", (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return vis_image