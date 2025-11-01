"""Detection pipeline for processing videos through face detectors."""

import cv2
import time
import os
from typing import List, Optional
from detectors.base import FaceDetector, Detection, ProcessingResult


class DetectionPipeline:
    """Pipeline for processing videos through face detectors."""
    
    def __init__(self, detector: FaceDetector, realtime_display: bool = False, max_fps: Optional[float] = None, num_threads: Optional[int] = None):
        """Initialize detection pipeline.
        
        Args:
            detector: Face detector instance
            realtime_display: Whether to show real-time video output
            max_fps: Optional cap on processing FPS to reduce CPU usage (does not change outputs)
            num_threads: Optional cap on OpenCV internal thread pool to reduce CPU spikes
        """
        self.detector = detector
        self.realtime_display = realtime_display
        self.paused = False
        self.max_fps = max_fps
        self.num_threads = num_threads

        # Enable OpenCV internal optimizations when available (SIMD, TBB, etc.)
        try:
            cv2.setUseOptimized(True)
        except Exception:
            pass

        # Optionally limit thread usage to lower CPU utilization peaks
        if isinstance(self.num_threads, int) and self.num_threads > 0:
            try:
                cv2.setNumThreads(self.num_threads)
            except Exception:
                pass
    
    def process_video(self, video_path: str, output_dir: str = "output") -> ProcessingResult:
        """Process entire video through detector.
        
        Args:
            video_path: Path to input video
            output_dir: Directory for output files
            
        Returns:
            ProcessingResult with metrics and detections
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.basename(video_path)
        
        detections = []
        frame_count = 0
        start_time = time.time()
        implementation_notes = []
        
        print(f"\nProcessing {video_name} with {self.detector.get_model_name()} detector...")
        print(f"Total frames: {total_frames}")
        
        try:
            while True:
                frame_start_time = time.time()
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                
                try:
                    # Process frame
                    frame_detections = self._process_frame(frame, frame_count)
                    detections.extend(frame_detections)
                    
                    # Real-time display
                    if self.realtime_display:
                        display_frame = self._draw_detections(frame.copy(), frame_detections)
                        
                        # Add FPS and frame info
                        elapsed = time.time() - start_time
                        current_fps = frame_count / elapsed if elapsed > 0 else 0
                        cv2.putText(display_frame, f"FPS: {current_fps:.1f}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", 
                                   (display_frame.shape[1] - 200, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        cv2.imshow(f"{self.detector.get_model_name()} - {video_name}", display_frame)
                        
                        # Handle keyboard input
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            print("User quit")
                            break
                        elif key == ord('p'):
                            self.paused = not self.paused
                            print("Paused" if self.paused else "Resumed")
                        
                        while self.paused:
                            key = cv2.waitKey(100) & 0xFF
                            if key == ord('p'):
                                self.paused = False
                                print("Resumed")
                            elif key == ord('q'):
                                print("User quit")
                                cap.release()
                                cv2.destroyAllWindows()
                                break
                    
                    # Progress indicator
                    if frame_count % 100 == 0:
                        elapsed = time.time() - start_time
                        current_fps = frame_count / elapsed if elapsed > 0 else 0
                        print(f"Processed {frame_count}/{total_frames} frames ({current_fps:.1f} FPS)")
                    
                    # Optional FPS cap to reduce CPU usage without affecting results
                    if self.max_fps and self.max_fps > 0:
                        target_frame_time = 1.0 / self.max_fps
                        elapsed_frame = time.time() - frame_start_time
                        if elapsed_frame < target_frame_time:
                            time.sleep(target_frame_time - elapsed_frame)
                
                except Exception as e:
                    note = f"Error processing frame {frame_count}: {str(e)}"
                    implementation_notes.append(note)
                    print(note)
                    continue
        
        finally:
            cap.release()
            if self.realtime_display:
                cv2.destroyAllWindows()
        
        # Calculate final metrics
        processing_time = time.time() - start_time
        average_fps = self._calculate_fps(start_time, frame_count)
        
        print(f"Completed: {frame_count} frames in {processing_time:.2f}s ({average_fps:.2f} FPS)")
        print(f"Total detections: {len(detections)}")
        
        # Add model-specific implementation notes
        model_name = self.detector.get_model_name()
        if model_name == "caffe":
            implementation_notes.append("Caffe model required 300x300 blob creation with mean subtraction (104.0, 177.0, 123.0)")
        elif model_name == "yunet":
            implementation_notes.append("YuNet required frame size specification via setInputSize()")
        elif model_name == "haar":
            implementation_notes.append("Haar Cascade used grayscale conversion and scale-based confidence proxy")
        
        return ProcessingResult(
            model_name=model_name,
            video_name=video_name,
            total_frames=frame_count,
            average_fps=average_fps,
            detections=detections,
            processing_time=processing_time,
            implementation_notes="; ".join(implementation_notes)
        )
    
    def _process_frame(self, frame, frame_num: int) -> List[Detection]:
        """Process single frame through detector.
        
        Args:
            frame: Input frame
            frame_num: Frame number
            
        Returns:
            List of detections
        """
        return self.detector.detect_faces(frame, frame_num)
    
    def _draw_detections(self, frame, detections: List[Detection]):
        """Draw bounding boxes and confidence scores on frame.
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Frame with drawn detections
        """
        for det in detections:
            # Draw bounding box in green
            cv2.rectangle(frame, (det.x, det.y), 
                         (det.x + det.width, det.y + det.height),
                         (0, 255, 0), 2)
            
            # Draw confidence score
            label = f"{det.confidence:.2f}"
            cv2.putText(frame, label, (det.x, det.y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def _calculate_fps(self, start_time: float, frame_count: int) -> float:
        """Calculate average FPS.
        
        Args:
            start_time: Processing start time
            frame_count: Number of frames processed
            
        Returns:
            Average FPS
        """
        elapsed = time.time() - start_time
        return frame_count / elapsed if elapsed > 0 else 0.0
