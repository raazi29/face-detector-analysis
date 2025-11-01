"""Report generator for compiling analysis results."""

import os
from typing import List, Dict
from detectors.base import ProcessingResult, FailureAnalysis, Recommendation


class ReportGenerator:
    """Generates comprehensive markdown reports."""
    
    def __init__(self, output_path: str = "output/report.md"):
        """Initialize report generator.
        
        Args:
            output_path: Path for output report
        """
        self.output_path = output_path
        self.sections = []
    
    def add_model_justification(self, selected_models: List[str], 
                                 excluded_model: str, 
                                 justification: str) -> None:
        """Add model selection justification section.
        
        Args:
            selected_models: List of selected model names
            excluded_model: Name of excluded model
            justification: Justification text
        """
        section = f"""# Face Detector Analysis Report

## 1. Model Selection Justification

**Selected Models:** {', '.join([m.upper() for m in selected_models])}

**Excluded Model:** {excluded_model.upper()}

**Justification:** {justification}

---

"""
        self.sections.append(section)
    
    def add_performance_analysis(self, results: List[ProcessingResult]) -> None:
        """Add performance analysis section with FPS data.
        
        Args:
            results: List of processing results
        """
        section = "## 2. Performance Analysis (FPS)\n\n"
        
        # Group by video
        videos = {}
        for result in results:
            if result.video_name not in videos:
                videos[result.video_name] = []
            videos[result.video_name].append(result)
        
        # Create tables for each video
        for video_name, video_results in videos.items():
            section += f"### {video_name}\n\n"
            section += "| Model | Average FPS | Total Frames | Processing Time | Total Detections |\n"
            section += "|-------|-------------|--------------|-----------------|------------------|\n"
            
            for result in video_results:
                section += f"| {result.model_name.upper()} | {result.average_fps:.2f} | "
                section += f"{result.total_frames} | {result.processing_time:.2f}s | "
                section += f"{len(result.detections)} |\n"
            
            section += "\n"
        
        # Implementation notes
        section += "### Implementation Challenges\n\n"
        for result in results:
            if result.implementation_notes:
                section += f"**{result.model_name.upper()}:** {result.implementation_notes}\n\n"
        
        section += "---\n\n"
        self.sections.append(section)
    
    def add_visual_failure_analysis(self, failures: Dict[str, Dict[str, FailureAnalysis]]) -> None:
        """Add visual failure analysis section.
        
        Args:
            failures: Dictionary mapping model_name -> video_name -> FailureAnalysis
        """
        section = "## 3. Visual Failure Analysis\n\n"
        
        for model_name, video_failures in failures.items():
            section += f"### {model_name.upper()} Model\n\n"
            
            for video_name, analysis in video_failures.items():
                section += f"#### {video_name}\n\n"
                section += f"{analysis.behavioral_notes}\n\n"
                
                # False Positives
                if analysis.fp_screenshots:
                    section += "**False Positive Examples:**\n\n"
                    for screenshot in analysis.fp_screenshots[:3]:  # Limit to 3
                        rel_path = os.path.relpath(screenshot, os.path.dirname(self.output_path))
                        section += f"![FP Example]({rel_path})\n\n"
                
                # False Negatives
                if analysis.fn_screenshots:
                    section += "**False Negative Examples:**\n\n"
                    for screenshot in analysis.fn_screenshots[:3]:  # Limit to 3
                        rel_path = os.path.relpath(screenshot, os.path.dirname(self.output_path))
                        section += f"![FN Example]({rel_path})\n\n"
        
        section += "---\n\n"
        self.sections.append(section)
    
    def add_confidence_analysis(self, histogram_paths: Dict[str, str], 
                                 csv_stats: Dict[str, Dict]) -> None:
        """Add confidence analysis section with histograms.
        
        Args:
            histogram_paths: Dictionary mapping model_name to histogram path
            csv_stats: Dictionary with confidence statistics per model
        """
        section = "## 4. Confidence Analysis\n\n"
        section += "Analysis of confidence score distributions from the benchmark video.\n\n"
        
        for model_name, hist_path in histogram_paths.items():
            section += f"### {model_name.upper()} Model\n\n"
            
            if hist_path and os.path.exists(hist_path):
                rel_path = os.path.relpath(hist_path, os.path.dirname(self.output_path))
                section += f"![Confidence Distribution]({rel_path})\n\n"
            
            # Add statistics if available
            if model_name in csv_stats:
                stats = csv_stats[model_name]
                section += f"**Statistics:**\n"
                section += f"- Mean Confidence: {stats.get('mean', 0):.3f}\n"
                section += f"- Median Confidence: {stats.get('median', 0):.3f}\n"
                section += f"- Std Deviation: {stats.get('std', 0):.3f}\n"
                section += f"- Min: {stats.get('min', 0):.3f}, Max: {stats.get('max', 0):.3f}\n\n"
        
        section += "---\n\n"
        self.sections.append(section)
    
    def add_final_recommendation(self, recommendation: Recommendation) -> None:
        """Add final recommendation section.
        
        Args:
            recommendation: Recommendation object
        """
        section = "## 5. Final Recommendation\n\n"
        
        section += f"### Chosen Model: {recommendation.chosen_model.upper()}\n\n"
        section += f"**Justification:** {recommendation.justification}\n\n"
        
        section += "### Proposed Confidence Threshold\n\n"
        section += f"**Threshold:** {recommendation.proposed_threshold}\n\n"
        section += f"**Trade-off:** {recommendation.expected_fp_increase}\n\n"
        
        # Supporting data
        if recommendation.supporting_data:
            section += "### Supporting Data\n\n"
            for key, value in recommendation.supporting_data.items():
                section += f"- **{key}:** {value}\n"
            section += "\n"
        
        section += "---\n\n"
        self.sections.append(section)
    
    def generate_report(self) -> str:
        """Compile and write final report.
        
        Returns:
            Path to generated report
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        # Compile all sections
        report_content = "".join(self.sections)
        
        # Add footer
        report_content += "\n---\n\n"
        report_content += "*Report generated by Face Detector Analysis System*\n"
        
        # Write to file
        with open(self.output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"\nReport generated: {self.output_path}")
        return self.output_path
