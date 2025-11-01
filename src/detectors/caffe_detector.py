"""Caffe SSD face detector implementation."""

import cv2
import numpy as np
from typing import List, Dict
from .base import FaceDetector, Detection


class CaffeSSDDetector(FaceDetector):
    """Caffe SSD face detector."""
    
    def __init__(self):
        """Initialize Caffe SSD detector."""
        self.net = None
    
    def load_model(self, model_paths: Dict[str, str]) -> None:
        """Load the Caffe SSD model.
        
        Args:
            model_paths: Dictionary with 'prototxt' and 'caffemodel' keys
        """
        prototxt_path = model_paths.get('prototxt')
        caffemodel_path = model_paths.get('caffemodel')
        
        if not prototxt_path or not caffemodel_path:
            raise ValueError("Caffe SSD requires 'prototxt' and 'caffemodel' paths")
        
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
        
        # Prefer optimized CPU backends/targets where available
        try:
            # Default to OpenCV backend on CPU
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:
            # Safe fallback if OpenCV version lacks these APIs
            pass
        
        # Opportunistically use OpenVINO (Inference Engine) if available for better CPU perf
        try:
            if hasattr(cv2.dnn, 'DNN_BACKEND_INFERENCE_ENGINE'):
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:
            # If OpenVINO isn't available or errors, stay on default backend
            pass
        
        if self.net is None or self.net.empty():
            raise RuntimeError("Failed to load Caffe SSD model")
    
    def detect_faces(self, frame, frame_number: int) -> List[Detection]:
        """Detect faces using Caffe SSD.
        
        Args:
            frame: Input frame (numpy array)
            frame_number: Frame number for tracking
            
        Returns:
            List of Detection objects
        """
        if self.net is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        h, w = frame.shape[:2]
        
        # Create 300x300 blob with mean subtraction
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False
        )
        
        # Set input and perform forward pass
        self.net.setInput(blob)
        detections_raw = self.net.forward()
        
        detections = []
        
        # Parse detections (shape: [1, 1, N, 7])
        for i in range(detections_raw.shape[2]):
            confidence = detections_raw[0, 0, i, 2]
            
            # Apply confidence threshold to filter out low-confidence detections
            # Extremely low threshold (0.1) to aggressively minimize False Negatives (PRD goal)
            # This will increase False Positives but ensures we don't miss real faces in challenging conditions
            if confidence < 0.1:
                continue
            
            # Get bounding box coordinates (normalized)
            box = detections_raw[0, 0, i, 3:7]
            x1, y1, x2, y2 = box
            
            # Convert to pixel coordinates
            x1 = int(x1 * w)
            y1 = int(y1 * h)
            x2 = int(x2 * w)
            y2 = int(y2 * h)
            
            # Calculate width and height
            box_w = x2 - x1
            box_h = y2 - y1
            
            # Skip invalid detections
            if box_w <= 0 or box_h <= 0:
                continue
            
            detections.append(Detection(
                x=x1,
                y=y1,
                width=box_w,
                height=box_h,
                confidence=float(confidence),
                frame_number=frame_number
            ))
        
        return detections
    
    def get_model_name(self) -> str:
        """Return the model identifier.
        
        Returns:
            Model name string
        """
        return "caffe"
