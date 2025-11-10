"""YOLOv8 model for wrong parking vehicle detection."""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any
import sys

# Try to import ultralytics YOLOv8
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("Warning: ultralytics not available. YOLOv8 will use a simplified implementation.")

from ..base_model import BaseDetectionModel
from ..attention.attention_modules import CBAM, SEBlock


class YOLOModel(BaseDetectionModel):
    """
    YOLOv8 model with optional attention mechanisms.
    Uses ultralytics YOLOv8 if available, otherwise falls back to a custom implementation.
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        model_size: str = 'n',  # 'n', 's', 'm', 'l', 'x'
        use_attention: bool = False,
        attention_type: str = 'cbam'
    ):
        """
        Initialize YOLOv8 model.
        
        Args:
            num_classes: Number of classes (including background)
            pretrained: Whether to use pretrained weights
            model_size: Model size ('nano', 'small', 'medium', 'large', 'xlarge')
            use_attention: Whether to use attention mechanisms
            attention_type: Type of attention ('cbam', 'se')
        """
        super(YOLOModel, self).__init__(num_classes, pretrained)
        self.use_attention = use_attention
        self.attention_type = attention_type
        self.model_size = model_size
        
        if ULTRALYTICS_AVAILABLE:
            # Use ultralytics YOLOv8
            model_name = f'yolov8{model_size}.pt' if pretrained else f'yolov8{model_size}'
            self.model = YOLO(model_name)
            self.use_ultralytics = True
        else:
            # Fallback: create a simplified YOLO-like model
            self.model = self._create_custom_yolo(num_classes)
            self.use_ultralytics = False
        
        # Add attention mechanisms if requested
        if use_attention and not self.use_ultralytics:
            self._add_attention_to_backbone()
    
    def _create_custom_yolo(self, num_classes: int) -> nn.Module:
        """
        Create a simplified YOLO-like model.
        This is a placeholder - in practice, you'd implement a full YOLO architecture.
        """
        # This is a simplified implementation
        # For production, you'd want to implement the full YOLOv8 architecture
        class SimpleYOLO(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                # Simplified backbone
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                )
                # Detection head
                self.head = nn.Conv2d(256, (num_classes + 5) * 3, 1)  # 3 anchors, 5 bbox params + num_classes
            
            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)
        
        return SimpleYOLO(num_classes)
    
    def _add_attention_to_backbone(self) -> None:
        """Add attention mechanisms to the backbone."""
        if hasattr(self.model, 'backbone'):
            if self.attention_type == 'cbam':
                # Add CBAM after backbone layers
                self.attention_modules = CBAM(256, reduction=16)
            elif self.attention_type == 'se':
                self.attention_modules = SEBlock(256, reduction=16)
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
        if self.use_ultralytics:
            # ultralytics YOLO has different API
            if self.training and targets is not None:
                # Convert to ultralytics format
                # Note: ultralytics expects different input format
                results = self.model(images, augment=False)
                # Convert results to standard format
                return self._convert_ultralytics_results(results, images)
            else:
                results = self.model(images)
                return self._convert_ultralytics_results(results, images)
        else:
            # Custom YOLO implementation
            if self.use_attention and hasattr(self, 'attention_modules'):
                # Apply attention (simplified)
                pass
            
            if self.training and targets is not None:
                # Training mode - compute losses
                outputs = self.model(images)
                # Convert outputs to detection format
                # This is simplified - full implementation would compute YOLO losses
                return {'loss': torch.tensor(0.0, device=images.device)}  # Placeholder
            else:
                outputs = self.model(images)
                return self._parse_yolo_outputs(outputs, images)
    
    def _convert_ultralytics_results(self, results, images: torch.Tensor) -> Dict[str, Any]:
        """Convert ultralytics results to standard format."""
        if self.training:
            # During training, return losses
            return {'loss': torch.tensor(0.0, device=images.device)}  # Placeholder
        else:
            # During inference, return detections
            detections = []
            for result in results:
                boxes = result.boxes.xyxy.cpu() if hasattr(result.boxes, 'xyxy') else torch.zeros((0, 4))
                scores = result.boxes.conf.cpu() if hasattr(result.boxes, 'conf') else torch.zeros((0,))
                labels = result.boxes.cls.cpu().long() if hasattr(result.boxes, 'cls') else torch.zeros((0,)).long()
                
                detections.append({
                    'boxes': boxes,
                    'labels': labels,
                    'scores': scores
                })
            
            return {'detections': detections}
    
    def _parse_yolo_outputs(self, outputs: torch.Tensor, images: torch.Tensor) -> Dict[str, Any]:
        """Parse YOLO outputs to detection format."""
        # Simplified parsing - full implementation would decode YOLO format
        batch_size = images.size(0)
        detections = []
        
        for i in range(batch_size):
            detections.append({
                'boxes': torch.zeros((0, 4)),
                'labels': torch.zeros((0,), dtype=torch.long),
                'scores': torch.zeros((0,))
            })
        
        return {'detections': detections}
    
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
            if self.use_ultralytics:
                results = self.model(images, conf=confidence_threshold)
                detections = []
                for result in results:
                    boxes = result.boxes.xyxy.cpu() if hasattr(result.boxes, 'xyxy') else torch.zeros((0, 4))
                    scores = result.boxes.conf.cpu() if hasattr(result.boxes, 'conf') else torch.zeros((0,))
                    labels = result.boxes.cls.cpu().long() if hasattr(result.boxes, 'cls') else torch.zeros((0,)).long()
                    
                    detections.append({
                        'boxes': boxes,
                        'labels': labels,
                        'scores': scores
                    })
                return detections
            else:
                outputs = self.model(images)
                parsed = self._parse_yolo_outputs(outputs, images)
                return parsed.get('detections', [])
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters for transfer learning."""
        if hasattr(self.model, 'model'):
            for param in self.model.model.parameters():
                param.requires_grad = False
        elif hasattr(self.model, 'backbone'):
            for param in self.model.backbone.parameters():
                param.requires_grad = False
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters."""
        if hasattr(self.model, 'model'):
            for param in self.model.model.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'backbone'):
            for param in self.model.backbone.parameters():
                param.requires_grad = True

