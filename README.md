# Face Detector Analysis

> Comparative analysis of face detection models optimized for minimizing false negatives in production environments.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.5+-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

A production-ready analysis framework for evaluating face detection models with emphasis on recall optimization. Compares Caffe SSD, YuNet, and Haar Cascade detectors across standard and challenging scenarios.

**Key Features:**
- Automated FPS benchmarking on 720p video
- Confidence score analysis with CSV logging
- Visual failure detection (FP/FN identification)
- Comprehensive reporting with data visualizations

## Quick Start

```bash
# Clone and install
git clone https://github.com/yourusername/face-detector-analysis.git
cd face-detector-analysis
pip install -r requirements.txt

# Add test videos to assets/videos/
# - video_benchmark.mp4 (720p)
# - video_stress_test.mp4 (720p)

# Run analysis
python src/main.py
```

## Results

Analysis with threshold 0.1 (optimized for recall):

| Model | Benchmark FPS | Stress FPS | Benchmark Detections | Stress Detections |
|-------|---------------|------------|---------------------|-------------------|
| Caffe SSD | 52 | 53 | 4,952 | 209 |
| YuNet | 25 | 13 | 4,599 | **2,638** |

**Recommendation:** YuNet demonstrates 12.6× superior performance in challenging conditions while maintaining real-time capability.

## Project Structure

```
├── src/
│   ├── main.py              # Entry point
│   ├── detectors/           # Model implementations
│   ├── analysis.py          # Analysis utilities
│   └── report_generator.py  # Report generation
├── output/
│   ├── report.md            # Analysis report
│   ├── logs/                # Detection CSV logs
│   ├── visualizations/      # Confidence histograms
│   └── failures/            # FP/FN screenshots
└── assets/
    ├── models/              # Model files (auto-downloaded)
    └── videos/              # Test videos (user-provided)
```

## Requirements

- Python 3.8+
- OpenCV 4.5+
- NumPy
- Matplotlib

See `requirements.txt` for complete dependencies.

## Configuration

Confidence thresholds can be adjusted in detector implementations:
- `src/detectors/caffe_detector.py` (line 88)
- `src/detectors/yunet_detector.py` (line 30)

Default: 0.1 (aggressive recall optimization)

## Output

Analysis generates:
- **report.md** - Comprehensive analysis with recommendations
- **CSV logs** - Frame-by-frame detection data with confidence scores
- **Histograms** - Confidence distribution visualizations
- **Screenshots** - Visual examples of false positives/negatives

## License

MIT License - see LICENSE file for details.

## Citation

```bibtex
@software{face_detector_analysis,
  title = {Face Detector Analysis Framework},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/face-detector-analysis}
}
```

## Acknowledgments

- OpenCV for model implementations
- Model sources: [OpenCV](https://github.com/opencv/opencv), [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
