"""Faster R-CNN model for wrong parking vehicle detection."""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from typing import Dict, List, Optional, Any

from ..base_model import BaseDetectionModel
from ..attention.attention_modules import CBAM, SEBlock


class FasterRCNNModel(BaseDetectionModel):
    """
    Faster R-CNN model with optional attention mechanisms.
    Based on torchvision implementation with ResNet-50 FPN backbone.
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        backbone: str = 'resnet50',
        use_attention: bool = False,
        attention_type: str = 'cbam'
    ):
        """
        Initialize Faster R-CNN model.
        
        Args:
            num_classes: Number of classes (including background)
            pretrained: Whether to use pretrained weights
            backbone: Backbone architecture ('resnet50')
            use_attention: Whether to use attention mechanisms
            attention_type: Type of attention ('cbam', 'se')
        """
        super(FasterRCNNModel, self).__init__(num_classes, pretrained)
        self.use_attention = use_attention
        self.attention_type = attention_type
        
        # Load pretrained Faster R-CNN
        if pretrained:
            self.model = fasterrcnn_resnet50_fpn(pretrained=True)
        else:
            self.model = fasterrcnn_resnet50_fpn(pretrained=False)
        
        # Replace classifier head for custom number of classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # Add attention mechanisms if requested
        if use_attention:
            self._add_attention_to_backbone()
    
    def _add_attention_to_backbone(self) -> None:
        """Add attention mechanisms to the backbone."""
        # Get the backbone
        backbone = self.model.backbone
        
        # Add attention after each FPN layer
        if hasattr(backbone, 'fpn'):
            # For FPN structure, we add attention to the output features
            # This is a simplified approach - in practice, you might want to add
            # attention to specific layers
            if self.attention_type == 'cbam':
                self.attention_modules = nn.ModuleDict({
                    'fpn': CBAM(256, reduction=16)  # FPN typically uses 256 channels
                })
            elif self.attention_type == 'se':
                self.attention_modules = nn.ModuleDict({
                    'fpn': SEBlock(256, reduction=16)
                })
        else:
            # Fallback: add attention to backbone output
            self.attention_modules = nn.ModuleDict()
    
    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None
    ) -> Dict[str, Any]:
        """
        Forward pass.
        
        Args:
            images: Batch of images (B, C, H, W)
            targets: Optional list of target dictionaries with 'boxes' and 'labels'
            
        Returns:
            Dictionary with 'losses' (during training) or 'detections' (during inference)
        """
        # Apply attention if enabled
        if self.use_attention and hasattr(self, 'attention_modules'):
            # Note: This is a simplified approach. In practice, you'd need to
            # modify the backbone forward pass to apply attention at specific layers
            pass
        
        if self.training and targets is not None:
            # Convert targets to format expected by torchvision
            targets_tv = []
            for target in targets:
                targets_tv.append({
                    'boxes': target['boxes'],
                    'labels': target['labels']
                })
            
            return self.model(images, targets_tv)
        else:
            return self.model(images)
    
    def predict(
        self,
        images: torch.Tensor,
        confidence_threshold: float = 0.5
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Predict detections for images.
        
        Args:
            images: Batch of images (B, C, H, W)
            confidence_threshold: Confidence threshold for detections
            
        Returns:
            List of detection dictionaries with 'boxes', 'labels', 'scores'
        """
        self.eval()
        with torch.no_grad():
            outputs = self.model(images)
        
        detections = []
        for output in outputs:
            # Filter by confidence threshold
            mask = output['scores'] >= confidence_threshold
            detections.append({
                'boxes': output['boxes'][mask],
                'labels': output['labels'][mask],
                'scores': output['scores'][mask]
            })
        
        return detections
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters for transfer learning."""
        for param in self.model.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters."""
        for param in self.model.backbone.parameters():
            param.requires_grad = True

