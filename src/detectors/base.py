"""Base detector interface and data models for face detection."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict


@dataclass
class Detection:
    """Represents a single face detection."""
    x: int
    y: int
    width: int
    height: int
    confidence: float
    frame_number: int


@dataclass
class ProcessingResult:
    """Results from processing a video through a detector."""
    model_name: str
    video_name: str
    total_frames: int
    average_fps: float
    detections: List[Detection]
    processing_time: float
    implementation_notes: str


@dataclass
class FailureAnalysis:
    """Analysis of false positives and false negatives."""
    false_positive_frames: List[int]
    false_negative_frames: List[int]
    fp_screenshots: List[str]
    fn_screenshots: List[str]
    behavioral_notes: str


@dataclass
class Recommendation:
    """Final recommendation for model selection."""
    chosen_model: str
    justification: str
    proposed_threshold: float
    expected_fp_increase: str
    supporting_data: Dict


class FaceDetector(ABC):
    """Abstract base class for face detectors."""
    
    @abstractmethod
    def load_model(self, model_paths: Dict[str, str]) -> None:
        """Load the model files.
        
        Args:
            model_paths: Dictionary mapping file types to file paths
        """
        pass
    
    @abstractmethod
    def detect_faces(self, frame, frame_number: int) -> List[Detection]:
        """Detect faces in a frame.
        
        Args:
            frame: Input frame (numpy array)
            frame_number: Frame number for tracking
            
        Returns:
            List of Detection objects
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier.
        
        Returns:
            Model name string
        """
        pass
