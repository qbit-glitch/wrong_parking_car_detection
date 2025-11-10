"""Loss function implementations for object detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


def calculate_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Calculate Intersection over Union (IoU) between two sets of boxes.
    
    Args:
        boxes1: Boxes tensor (N, 4) in format [x_min, y_min, x_max, y_max]
        boxes2: Boxes tensor (M, 4) in format [x_min, y_min, x_max, y_max]
        
    Returns:
        IoU tensor (N, M)
    """
    # Calculate intersection
    x1_min = torch.max(boxes1[:, 0].unsqueeze(1), boxes2[:, 0].unsqueeze(0))
    y1_min = torch.max(boxes1[:, 1].unsqueeze(1), boxes2[:, 1].unsqueeze(0))
    x1_max = torch.min(boxes1[:, 2].unsqueeze(1), boxes2[:, 2].unsqueeze(0))
    y1_max = torch.min(boxes1[:, 3].unsqueeze(1), boxes2[:, 3].unsqueeze(0))
    
    intersection = torch.clamp(x1_max - x1_min, min=0) * torch.clamp(y1_max - y1_min, min=0)
    
    # Calculate union
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1.unsqueeze(1) + area2.unsqueeze(0) - intersection
    
    # Calculate IoU
    iou = intersection / (union + 1e-6)
    
    return iou


class IoULoss(nn.Module):
    """
    IoU Loss for bounding box regression.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize IoU Loss.
        
        Args:
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super(IoULoss, self).__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        Calculate IoU loss.
        
        Args:
            pred_boxes: Predicted boxes (N, 4) in format [x_min, y_min, x_max, y_max]
            target_boxes: Target boxes (N, 4) in format [x_min, y_min, x_max, y_max]
            
        Returns:
            IoU loss value
        """
        iou = calculate_iou(pred_boxes, target_boxes)
        # Get diagonal (matching boxes)
        iou_diag = torch.diag(iou)
        
        # IoU loss = 1 - IoU
        loss = 1.0 - iou_diag
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for classification.
    Paper: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for rare class
            gamma: Focusing parameter
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate Focal Loss.
        
        Args:
            inputs: Predicted logits (N, C)
            targets: Target labels (N,)
            
        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class SmoothL1Loss(nn.Module):
    """
    Smooth L1 Loss for bounding box regression.
    """
    
    def __init__(self, beta: float = 1.0, reduction: str = 'mean'):
        """
        Initialize Smooth L1 Loss.
        
        Args:
            beta: Threshold for switching between L1 and L2 loss
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super(SmoothL1Loss, self).__init__()
        self.beta = beta
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate Smooth L1 Loss.
        
        Args:
            pred: Predicted values (N, 4)
            target: Target values (N, 4)
            
        Returns:
            Smooth L1 loss value
        """
        diff = torch.abs(pred - target)
        loss = torch.where(diff < self.beta, 0.5 * diff ** 2 / self.beta, diff - 0.5 * self.beta)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combined loss function for object detection.
    Combines classification loss and bounding box regression loss.
    """
    
    def __init__(
        self,
        classification_loss: nn.Module = None,
        regression_loss: nn.Module = None,
        classification_weight: float = 1.0,
        regression_weight: float = 1.0
    ):
        """
        Initialize Combined Loss.
        
        Args:
            classification_loss: Classification loss function
            regression_loss: Regression loss function
            classification_weight: Weight for classification loss
            regression_weight: Weight for regression loss
        """
        super(CombinedLoss, self).__init__()
        self.classification_loss = classification_loss or FocalLoss()
        self.regression_loss = regression_loss or IoULoss()
        self.classification_weight = classification_weight
        self.regression_weight = regression_weight
    
    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_labels: torch.Tensor,
        target_boxes: torch.Tensor,
        target_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculate combined loss.
        
        Args:
            pred_boxes: Predicted boxes (N, 4)
            pred_labels: Predicted labels (N, C)
            target_boxes: Target boxes (N, 4)
            target_labels: Target labels (N,)
            
        Returns:
            Tuple of (total_loss, classification_loss, regression_loss)
        """
        # Classification loss
        cls_loss = self.classification_loss(pred_labels, target_labels)
        
        # Regression loss (only for positive samples)
        pos_mask = target_labels > 0
        if pos_mask.sum() > 0:
            reg_loss = self.regression_loss(pred_boxes[pos_mask], target_boxes[pos_mask])
        else:
            reg_loss = torch.tensor(0.0, device=pred_boxes.device)
        
        # Combined loss
        total_loss = (
            self.classification_weight * cls_loss +
            self.regression_weight * reg_loss
        )
        
        return total_loss, cls_loss, reg_loss

