"""Haar Cascade face detector implementation."""

import cv2
from typing import List, Dict
from .base import FaceDetector, Detection


class HaarCascadeDetector(FaceDetector):
    """Haar Cascade face detector."""
    
    def __init__(self):
        """Initialize Haar Cascade detector."""
        self.cascade = None
    
    def load_model(self, model_paths: Dict[str, str]) -> None:
        """Load the Haar Cascade model.
        
        Args:
            model_paths: Dictionary with 'xml' key pointing to cascade file
        """
        xml_path = model_paths.get('xml')
        if not xml_path:
            raise ValueError("Haar Cascade requires 'xml' path")
        
        self.cascade = cv2.CascadeClassifier(xml_path)
        
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar Cascade from {xml_path}")
    
    def detect_faces(self, frame, frame_number: int) -> List[Detection]:
        """Detect faces using Haar Cascade.
        
        Args:
            frame: Input frame (numpy array)
            frame_number: Frame number for tracking
            
        Returns:
            List of Detection objects
        """
        if self.cascade is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert to grayscale for Haar Cascade
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with stricter parameters for better accuracy
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,  # Increased for fewer false positives
            minSize=(40, 40),  # Larger minimum size for better quality
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        detections = []
        for (x, y, w, h) in faces:
            # Haar Cascade doesn't provide confidence scores
            # Use a normalized scale-based proxy (larger faces = higher confidence)
            # Normalize based on typical face sizes (30-300 pixels)
            size = max(w, h)
            confidence = min(0.5 + (size - 30) / 540, 1.0)  # Scale from 0.5 to 1.0
            
            detections.append(Detection(
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                confidence=float(confidence),
                frame_number=frame_number
            ))
        
        return detections
    
    def get_model_name(self) -> str:
        """Return the model identifier.
        
        Returns:
            Model name string
        """
        return "haar"
