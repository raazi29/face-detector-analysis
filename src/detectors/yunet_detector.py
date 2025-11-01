"""YuNet face detector implementation."""

import cv2
from typing import List, Dict
from .base import FaceDetector, Detection


class YuNetDetector(FaceDetector):
    """YuNet face detector."""
    
    def __init__(self):
        """Initialize YuNet detector."""
        self.detector = None
    
    def load_model(self, model_paths: Dict[str, str]) -> None:
        """Load the YuNet model.
        
        Args:
            model_paths: Dictionary with 'onnx' key pointing to model file
        """
        onnx_path = model_paths.get('onnx')
        if not onnx_path:
            raise ValueError("YuNet requires 'onnx' path")
        
        # Create YuNet detector with default input size (will be updated per frame)
        self.detector = cv2.FaceDetectorYN.create(
            model=onnx_path,
            config="",
            input_size=(1280, 720),
            score_threshold=0.1,  # Extremely low threshold to aggressively minimize False Negatives (PRD goal)
            nms_threshold=0.3,
            top_k=5000
        )
        
        if self.detector is None:
            raise RuntimeError(f"Failed to load YuNet model from {onnx_path}")
    
    def detect_faces(self, frame, frame_number: int) -> List[Detection]:
        """Detect faces using YuNet.
        
        Args:
            frame: Input frame (numpy array)
            frame_number: Frame number for tracking
            
        Returns:
            List of Detection objects
        """
        if self.detector is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        h, w = frame.shape[:2]
        
        # Set input size to match frame
        self.detector.setInputSize((w, h))
        
        # Detect faces
        _, faces = self.detector.detect(frame)
        
        detections = []
        
        if faces is not None:
            for face in faces:
                # YuNet output format: [x, y, w, h, ...landmarks..., confidence]
                x, y, w, h = face[:4].astype(int)
                confidence = face[-1]
                
                # Skip invalid detections
                if w <= 0 or h <= 0:
                    continue
                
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
        return "yunet"
