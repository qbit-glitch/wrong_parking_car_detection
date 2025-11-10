"""RetinaNet model for wrong parking vehicle detection."""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.detection.retinanet import RetinaNetHead
from typing import Dict, List, Optional, Any

from ..base_model import BaseDetectionModel
from ..attention.attention_modules import CBAM, SEBlock


class RetinaNetModel(BaseDetectionModel):
    """
    RetinaNet model with optional attention mechanisms.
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
        Initialize RetinaNet model.
        
        Args:
            num_classes: Number of classes (including background)
            pretrained: Whether to use pretrained weights
            backbone: Backbone architecture ('resnet50')
            use_attention: Whether to use attention mechanisms
            attention_type: Type of attention ('cbam', 'se')
        """
        super(RetinaNetModel, self).__init__(num_classes, pretrained)
        self.use_attention = use_attention
        self.attention_type = attention_type
        
        # Load pretrained RetinaNet
        if pretrained:
            self.model = retinanet_resnet50_fpn(pretrained=True)
        else:
            self.model = retinanet_resnet50_fpn(pretrained=False)
        
        # Replace head for custom number of classes
        # RetinaNet uses a different head structure
        in_channels = self.model.head.classification_head.cls_logits[0].in_channels
        num_anchors = self.model.head.classification_head.num_anchors
        
        # Replace classification head
        self.model.head.classification_head.num_classes = num_classes
        cls_logits = nn.Conv2d(in_channels, num_anchors * num_classes, kernel_size=3, stride=1, padding=1)
        nn.init.normal_(cls_logits.weight, std=0.01)
        nn.init.constant_(cls_logits.bias, -4.595)  # -log((1 - 0.01) / 0.01)
        self.model.head.classification_head.cls_logits = cls_logits
        
        # Add attention mechanisms if requested
        if use_attention:
            self._add_attention_to_backbone()
    
    def _add_attention_to_backbone(self) -> None:
        """Add attention mechanisms to the backbone."""
        # Get the backbone
        backbone = self.model.backbone
        
        # Add attention after FPN layers
        if hasattr(backbone, 'fpn'):
            if self.attention_type == 'cbam':
                self.attention_modules = nn.ModuleDict({
                    'fpn': CBAM(256, reduction=16)
                })
            elif self.attention_type == 'se':
                self.attention_modules = nn.ModuleDict({
                    'fpn': SEBlock(256, reduction=16)
                })
        else:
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

