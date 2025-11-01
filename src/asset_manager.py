"""Asset manager for handling video and model files."""

import os
import urllib.request
from typing import Dict, List, Tuple
import cv2


class AssetManager:
    """Manages acquisition and validation of test videos and model files."""
    
    MODEL_URLS = {
        'haar': {
            'xml': 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
        },
        'caffe': {
            'prototxt': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
            'caffemodel': 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'
        },
        'yunet': {
            'onnx': 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
        }
    }
    
    def __init__(self, assets_dir: str = "assets"):
        """Initialize AssetManager.
        
        Args:
            assets_dir: Base directory for assets
        """
        self.assets_dir = assets_dir
        self.models_dir = os.path.join(assets_dir, "models")
        self.videos_dir = os.path.join(assets_dir, "videos")
        
        # Create directories if they don't exist
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.videos_dir, exist_ok=True)
    
    def list_available_models(self) -> List[str]:
        """Return list of supported models.
        
        Returns:
            List of model names
        """
        return ["haar", "caffe", "yunet"]
    
    def get_model_paths(self, model_name: str) -> Dict[str, str]:
        """Return paths to model files.
        
        Args:
            model_name: Name of the model (haar, caffe, yunet)
            
        Returns:
            Dictionary mapping file types to paths
        """
        if model_name == 'haar':
            return {
                'xml': os.path.join(self.models_dir, 'haarcascade_frontalface_default.xml')
            }
        elif model_name == 'caffe':
            return {
                'prototxt': os.path.join(self.models_dir, 'deploy.prototxt.txt'),
                'caffemodel': os.path.join(self.models_dir, 'res10_300x300_ssd_iter_140000.caffemodel')
            }
        elif model_name == 'yunet':
            return {
                'onnx': os.path.join(self.models_dir, 'face_detection_yunet_2023mar.onnx')
            }
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def download_model_files(self, model_name: str) -> Dict[str, str]:
        """Download required files for specified model.
        
        Args:
            model_name: Name of the model to download
            
        Returns:
            Dictionary of downloaded file paths
        """
        if model_name not in self.MODEL_URLS:
            raise ValueError(f"Unknown model: {model_name}")
        
        model_paths = self.get_model_paths(model_name)
        urls = self.MODEL_URLS[model_name]
        
        for file_type, url in urls.items():
            file_path = model_paths[file_type]
            
            # Skip if file already exists
            if os.path.exists(file_path):
                print(f"Model file already exists: {file_path}")
                continue
            
            print(f"Downloading {model_name} {file_type} from {url}...")
            try:
                urllib.request.urlretrieve(url, file_path)
                print(f"Downloaded to {file_path}")
            except Exception as e:
                print(f"Error downloading {file_path}: {e}")
                raise
        
        return model_paths
    
    def validate_video(self, video_path: str) -> Tuple[bool, Dict]:
        """Validate video exists and is 720p (1280x720).
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tuple of (is_valid, metadata_dict)
        """
        if not os.path.exists(video_path):
            return False, {"error": "Video file not found"}
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                return False, {"error": "Could not open video file"}
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            cap.release()
            
            metadata = {
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": frame_count
            }
            
            # Check if resolution is 720p
            if width == 1280 and height == 720:
                return True, metadata
            else:
                metadata["error"] = f"Invalid resolution: {width}x{height}. Expected 1280x720"
                return False, metadata
                
        except Exception as e:
            return False, {"error": f"Error reading video: {str(e)}"}
