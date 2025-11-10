"""Base model class for all detection models."""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any


class BaseDetectionModel(nn.Module, ABC):
    """
    Base class for all object detection models.
    Provides common interface for training and inference.
    """
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        """
        Initialize base model.
        
        Args:
            num_classes: Number of classes (including background)
            pretrained: Whether to use pretrained weights
        """
        super(BaseDetectionModel, self).__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
    
    @abstractmethod
    def forward(self, images: torch.Tensor, targets: Optional[List[Dict[str, torch.Tensor]]] = None) -> Dict[str, Any]:
        """
        Forward pass.
        
        Args:
            images: Batch of images (B, C, H, W)
            targets: Optional list of target dictionaries with 'boxes' and 'labels'
            
        Returns:
            Dictionary with 'losses' (during training) or 'detections' (during inference)
        """
        pass
    
    @abstractmethod
    def predict(self, images: torch.Tensor, confidence_threshold: float = 0.5) -> List[Dict[str, torch.Tensor]]:
        """
        Predict detections for images.
        
        Args:
            images: Batch of images (B, C, H, W)
            confidence_threshold: Confidence threshold for detections
            
        Returns:
            List of detection dictionaries with 'boxes', 'labels', 'scores'
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dictionary with model metadata
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'num_classes': self.num_classes,
            'pretrained': self.pretrained,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        }
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters for transfer learning."""
        raise NotImplementedError("Subclasses must implement freeze_backbone")
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters."""
        raise NotImplementedError("Subclasses must implement unfreeze_backbone")

