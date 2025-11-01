"""Analysis engine for processing detection results."""

import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
from detectors.base import Detection, ProcessingResult, FailureAnalysis


class AnalysisEngine:
    """Engine for analyzing detection results and generating visualizations."""
    
    def __init__(self, output_dir: str = "output"):
        """Initialize analysis engine.
        
        Args:
            output_dir: Base directory for output files
        """
        self.output_dir = output_dir
        self.logs_dir = os.path.join(output_dir, "logs")
        self.viz_dir = os.path.join(output_dir, "visualizations")
        self.failures_dir = os.path.join(output_dir, "failures")
        
        # Create directories
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)
        os.makedirs(self.failures_dir, exist_ok=True)
    
    def log_confidences_to_csv(self, detections: List[Detection], 
                                model_name: str, video_name: str) -> str:
        """Save all confidence scores to CSV.
        
        Args:
            detections: List of detections
            model_name: Name of the model
            video_name: Name of the video
            
        Returns:
            Path to CSV file
        """
        # Create filename
        video_base = os.path.splitext(video_name)[0]
        csv_filename = f"{model_name}_{video_base}_detections.csv"
        csv_path = os.path.join(self.logs_dir, csv_filename)
        
        if not detections:
            print(f"Warning: No detections to log for {model_name} on {video_name}")
            # Create empty CSV with headers
            df = pd.DataFrame(columns=['frame_number', 'x', 'y', 'width', 'height', 'confidence'])
            df.to_csv(csv_path, index=False)
            return csv_path
        
        # Convert detections to DataFrame
        data = []
        for det in detections:
            data.append({
                'frame_number': det.frame_number,
                'x': det.x,
                'y': det.y,
                'width': det.width,
                'height': det.height,
                'confidence': det.confidence
            })
        
        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)
        
        print(f"Logged {len(detections)} detections to {csv_path}")
        return csv_path
    
    def generate_confidence_histogram(self, csv_path: str, model_name: str) -> str:
        """Create histogram visualization of confidence scores.
        
        Args:
            csv_path: Path to CSV file with detections
            model_name: Name of the model
            
        Returns:
            Path to histogram image
        """
        # Read CSV
        df = pd.read_csv(csv_path)
        
        if df.empty or len(df) == 0:
            print(f"Warning: No data in {csv_path}, skipping histogram")
            return ""
        
        # Create histogram
        plt.figure(figsize=(10, 6))
        plt.hist(df['confidence'], bins=20, range=(0, 1), edgecolor='black', alpha=0.7)
        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title(f'Confidence Score Distribution - {model_name.upper()}', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        mean_conf = df['confidence'].mean()
        median_conf = df['confidence'].median()
        plt.axvline(mean_conf, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_conf:.3f}')
        plt.axvline(median_conf, color='g', linestyle='--', linewidth=2, label=f'Median: {median_conf:.3f}')
        plt.legend()
        
        # Save
        hist_filename = f"{model_name}_confidence_histogram.png"
        hist_path = os.path.join(self.viz_dir, hist_filename)
        plt.savefig(hist_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Generated histogram: {hist_path}")
        return hist_path
    
    def identify_failure_frames(self, video_path: str, 
                                  detections: List[Detection],
                                  model_name: str,
                                  video_name: str,
                                  manual_review: bool = True) -> FailureAnalysis:
        """Identify and save frames with potential false positives and negatives.
        
        Args:
            video_path: Path to video file
            detections: List of detections
            model_name: Name of the model
            video_name: Name of the video
            manual_review: Whether to use manual review (simplified for automation)
            
        Returns:
            FailureAnalysis object
        """
        print(f"\nAnalyzing failures for {model_name} on {video_name}...")
        
        # Group detections by frame
        frame_detections = {}
        for det in detections:
            if det.frame_number not in frame_detections:
                frame_detections[det.frame_number] = []
            frame_detections[det.frame_number].append(det)
        
        # Identify potential FP frames (unusually high detection count)
        detection_counts = [len(dets) for dets in frame_detections.values()]
        if detection_counts:
            mean_count = np.mean(detection_counts)
            std_count = np.std(detection_counts)
            fp_threshold = mean_count + 2 * std_count  # 2 standard deviations above mean
        else:
            fp_threshold = 10
        
        fp_frames = [frame_num for frame_num, dets in frame_detections.items() 
                     if len(dets) > fp_threshold]
        
        # Identify potential FN frames (zero detections in middle of video)
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # Sample frames without detections (skip first/last 10% of video)
        start_frame = int(total_frames * 0.1)
        end_frame = int(total_frames * 0.9)
        fn_frames = []
        
        for frame_num in range(start_frame, end_frame, max(1, (end_frame - start_frame) // 20)):
            if frame_num not in frame_detections:
                fn_frames.append(frame_num)
        
        # Limit to 5 examples each
        fp_frames = fp_frames[:5]
        fn_frames = fn_frames[:5]
        
        # Save screenshots
        fp_screenshots = self._save_failure_screenshots(
            video_path, fp_frames, frame_detections, model_name, video_name, "fp"
        )
        fn_screenshots = self._save_failure_screenshots(
            video_path, fn_frames, frame_detections, model_name, video_name, "fn"
        )
        
        behavioral_notes = f"Analyzed {len(frame_detections)} frames with detections. " \
                          f"Identified {len(fp_frames)} potential FP frames and {len(fn_frames)} potential FN frames."
        
        return FailureAnalysis(
            false_positive_frames=fp_frames,
            false_negative_frames=fn_frames,
            fp_screenshots=fp_screenshots,
            fn_screenshots=fn_screenshots,
            behavioral_notes=behavioral_notes
        )
    
    def _save_failure_screenshots(self, video_path: str, frame_numbers: List[int],
                                   frame_detections: Dict, model_name: str, 
                                   video_name: str, failure_type: str) -> List[str]:
        """Save screenshots of failure frames.
        
        Args:
            video_path: Path to video
            frame_numbers: List of frame numbers to capture
            frame_detections: Dictionary of detections by frame
            model_name: Model name
            video_name: Video name
            failure_type: 'fp' or 'fn'
            
        Returns:
            List of screenshot paths
        """
        if not frame_numbers:
            return []
        
        cap = cv2.VideoCapture(video_path)
        screenshots = []
        video_base = os.path.splitext(video_name)[0]
        
        for frame_num in frame_numbers:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num - 1)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # Draw detections if any
            if frame_num in frame_detections:
                for det in frame_detections[frame_num]:
                    cv2.rectangle(frame, (det.x, det.y),
                                (det.x + det.width, det.y + det.height),
                                (0, 255, 0), 2)
                    cv2.putText(frame, f"{det.confidence:.2f}", (det.x, det.y - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add frame info
            cv2.putText(frame, f"Frame: {frame_num}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Save
            filename = f"{model_name}_{video_base}_{failure_type}_frame_{frame_num}.png"
            filepath = os.path.join(self.failures_dir, filename)
            cv2.imwrite(filepath, frame)
            screenshots.append(filepath)
        
        cap.release()
        print(f"Saved {len(screenshots)} {failure_type.upper()} screenshots")
        return screenshots
    
    def compare_model_performance(self, results: List[ProcessingResult]) -> Dict:
        """Generate comparative statistics for models.
        
        Args:
            results: List of processing results
            
        Returns:
            Dictionary with comparative metrics
        """
        comparison = {
            'models': {},
            'summary': {}
        }
        
        for result in results:
            key = f"{result.model_name}_{result.video_name}"
            comparison['models'][key] = {
                'model': result.model_name,
                'video': result.video_name,
                'fps': result.average_fps,
                'total_detections': len(result.detections),
                'avg_confidence': np.mean([d.confidence for d in result.detections]) if result.detections else 0,
                'processing_time': result.processing_time
            }
        
        # Group by video for comparison
        videos = set(r.video_name for r in results)
        for video in videos:
            video_results = [r for r in results if r.video_name == video]
            comparison['summary'][video] = {
                r.model_name: {
                    'fps': r.average_fps,
                    'detections': len(r.detections)
                }
                for r in video_results
            }
        
        return comparison
