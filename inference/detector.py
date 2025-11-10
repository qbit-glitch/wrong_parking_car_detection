"""Unified detection interface for wrong parking vehicle detection."""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Union
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from training.train import get_model


class Detector:
    """
    Unified detector interface for wrong parking vehicle detection.
    """
    
    def __init__(
        self,
        model_type: str,
        checkpoint_path: str,
        config: Optional[Dict] = None,
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize detector.
        
        Args:
            model_type: Type of model ('yolo', 'faster_rcnn', 'retinanet', 'efficientdet')
            checkpoint_path: Path to model checkpoint
            config: Model configuration
            device: Device to run inference on
            confidence_threshold: Confidence threshold for detections
        """
        self.model_type = model_type
        self.checkpoint_path = checkpoint_path
        self.config = config or {}
        self.confidence_threshold = confidence_threshold
        
        # Set device
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # Load model
        self.model = get_model(model_type, self.config.get('model', {}))
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model = self.model.to(device)
        self.model.eval()
    
    def predict(self, images: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """
        Predict detections for images.
        
        Args:
            images: Batch of images (B, C, H, W)
            
        Returns:
            List of detection dictionaries with 'boxes', 'labels', 'scores'
        """
        with torch.no_grad():
            images = images.to(self.device)
            predictions = self.model.predict(images, confidence_threshold=self.confidence_threshold)
        
        return predictions
    
    def predict_single(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict detections for a single image.
        
        Args:
            image: Single image (C, H, W) or (1, C, H, W)
            
        Returns:
            Detection dictionary with 'boxes', 'labels', 'scores'
        """
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        predictions = self.predict(image)
        return predictions[0] if len(predictions) > 0 else {
            'boxes': torch.zeros((0, 4)),
            'labels': torch.zeros((0,), dtype=torch.long),
            'scores': torch.zeros((0,))
        }

