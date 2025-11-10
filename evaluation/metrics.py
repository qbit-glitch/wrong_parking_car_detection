"""Evaluation metrics for object detection."""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import torchvision.ops.boxes as box_ops


def calculate_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Calculate Intersection over Union (IoU) between two sets of boxes.
    
    Args:
        boxes1: Boxes tensor (N, 4) in format [x_min, y_min, x_max, y_max]
        boxes2: Boxes tensor (M, 4) in format [x_min, y_min, x_max, y_max]
        
    Returns:
        IoU tensor (N, M)
    """
    return box_ops.box_iou(boxes1, boxes2)


def calculate_ap(
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    target_boxes: torch.Tensor,
    target_labels: torch.Tensor,
    iou_threshold: float = 0.5
) -> float:
    """
    Calculate Average Precision (AP) for a single class.
    
    Args:
        pred_boxes: Predicted boxes (N, 4)
        pred_labels: Predicted labels (N,)
        pred_scores: Predicted scores (N,)
        target_boxes: Target boxes (M, 4)
        target_labels: Target labels (M,)
        iou_threshold: IoU threshold for matching
        
    Returns:
        Average Precision value
    """
    if len(pred_boxes) == 0 and len(target_boxes) == 0:
        return 1.0
    
    if len(pred_boxes) == 0:
        return 0.0
    
    if len(target_boxes) == 0:
        return 0.0
    
    # Sort predictions by score (descending)
    sorted_indices = torch.argsort(pred_scores, descending=True)
    pred_boxes = pred_boxes[sorted_indices]
    pred_labels = pred_labels[sorted_indices]
    pred_scores = pred_scores[sorted_indices]
    
    # Calculate IoU
    iou = calculate_iou(pred_boxes, target_boxes)
    
    # Match predictions to targets
    matched_targets = set()
    tp = torch.zeros(len(pred_boxes), dtype=torch.bool)
    fp = torch.zeros(len(pred_boxes), dtype=torch.bool)
    
    for i in range(len(pred_boxes)):
        if len(target_boxes) == 0:
            fp[i] = True
            continue
        
        # Find best matching target
        ious = iou[i]
        best_iou, best_idx = torch.max(ious, dim=0)
        
        if best_iou >= iou_threshold and best_idx.item() not in matched_targets:
            tp[i] = True
            matched_targets.add(best_idx.item())
        else:
            fp[i] = True
    
    # Calculate precision and recall
    tp_cumsum = torch.cumsum(tp.float(), dim=0)
    fp_cumsum = torch.cumsum(fp.float(), dim=0)
    
    num_targets = len(target_boxes)
    recalls = tp_cumsum / num_targets if num_targets > 0 else torch.zeros_like(tp_cumsum)
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
    
    # Calculate AP using 11-point interpolation
    ap = 0.0
    for t in torch.arange(0, 1.1, 0.1):
        mask = recalls >= t
        if mask.any():
            p = precisions[mask].max()
            ap += p / 11.0
    
    return ap.item()


def calculate_map(
    all_pred_boxes: List[torch.Tensor],
    all_pred_labels: List[torch.Tensor],
    all_pred_scores: List[torch.Tensor],
    all_target_boxes: List[torch.Tensor],
    all_target_labels: List[torch.Tensor],
    num_classes: int,
    iou_threshold: float = 0.5
) -> Tuple[float, Dict[int, float]]:
    """
    Calculate mean Average Precision (mAP).
    
    Args:
        all_pred_boxes: List of predicted boxes for each image
        all_pred_labels: List of predicted labels for each image
        all_pred_scores: List of predicted scores for each image
        all_target_boxes: List of target boxes for each image
        all_target_labels: List of target labels for each image
        num_classes: Number of classes
        iou_threshold: IoU threshold for matching
        
    Returns:
        Tuple of (mAP, per-class AP dictionary)
    """
    per_class_ap = {}
    
    for class_id in range(num_classes):
        # Collect predictions and targets for this class
        class_pred_boxes = []
        class_pred_labels = []
        class_pred_scores = []
        class_target_boxes = []
        class_target_labels = []
        
        for i in range(len(all_pred_boxes)):
            # Filter predictions for this class
            pred_mask = all_pred_labels[i] == class_id
            if pred_mask.any():
                class_pred_boxes.append(all_pred_boxes[i][pred_mask])
                class_pred_labels.append(all_pred_labels[i][pred_mask])
                class_pred_scores.append(all_pred_scores[i][pred_mask])
            else:
                class_pred_boxes.append(torch.zeros((0, 4)))
                class_pred_labels.append(torch.zeros((0,), dtype=torch.long))
                class_pred_scores.append(torch.zeros((0,)))
            
            # Filter targets for this class
            target_mask = all_target_labels[i] == class_id
            if target_mask.any():
                class_target_boxes.append(all_target_boxes[i][target_mask])
                class_target_labels.append(all_target_labels[i][target_mask])
            else:
                class_target_boxes.append(torch.zeros((0, 4)))
                class_target_labels.append(torch.zeros((0,), dtype=torch.long))
        
        # Calculate AP for this class
        if len(class_pred_boxes) > 0:
            # Flatten predictions and targets
            pred_boxes = torch.cat(class_pred_boxes, dim=0) if any(len(b) > 0 for b in class_pred_boxes) else torch.zeros((0, 4))
            pred_labels = torch.cat(class_pred_labels, dim=0) if any(len(l) > 0 for l in class_pred_labels) else torch.zeros((0,), dtype=torch.long)
            pred_scores = torch.cat(class_pred_scores, dim=0) if any(len(s) > 0 for s in class_pred_scores) else torch.zeros((0,))
            target_boxes = torch.cat(class_target_boxes, dim=0) if any(len(b) > 0 for b in class_target_boxes) else torch.zeros((0, 4))
            target_labels = torch.cat(class_target_labels, dim=0) if any(len(l) > 0 for l in class_target_labels) else torch.zeros((0,), dtype=torch.long)
            
            ap = calculate_ap(
                pred_boxes, pred_labels, pred_scores,
                target_boxes, target_labels,
                iou_threshold
            )
        else:
            ap = 0.0
        
        per_class_ap[class_id] = ap
    
    # Calculate mAP
    map_value = sum(per_class_ap.values()) / len(per_class_ap) if per_class_ap else 0.0
    
    return map_value, per_class_ap


def calculate_precision_recall_f1(
    all_pred_boxes: List[torch.Tensor],
    all_pred_labels: List[torch.Tensor],
    all_pred_scores: List[torch.Tensor],
    all_target_boxes: List[torch.Tensor],
    all_target_labels: List[torch.Tensor],
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate precision, recall, and F1-score.
    
    Args:
        all_pred_boxes: List of predicted boxes for each image
        all_pred_labels: List of predicted labels for each image
        all_pred_scores: List of predicted scores for each image
        all_target_boxes: List of target boxes for each image
        all_target_labels: List of target labels for each image
        iou_threshold: IoU threshold for matching
        confidence_threshold: Confidence threshold for predictions
        
    Returns:
        Dictionary with precision, recall, and F1-score
    """
    tp = 0
    fp = 0
    fn = 0
    
    for i in range(len(all_pred_boxes)):
        pred_boxes = all_pred_boxes[i]
        pred_labels = all_pred_labels[i]
        pred_scores = all_pred_scores[i]
        target_boxes = all_target_boxes[i]
        target_labels = all_target_labels[i]
        
        # Filter by confidence threshold
        conf_mask = pred_scores >= confidence_threshold
        pred_boxes = pred_boxes[conf_mask]
        pred_labels = pred_labels[conf_mask]
        pred_scores = pred_scores[conf_mask]
        
        if len(pred_boxes) == 0 and len(target_boxes) == 0:
            continue
        
        if len(pred_boxes) == 0:
            fn += len(target_boxes)
            continue
        
        if len(target_boxes) == 0:
            fp += len(pred_boxes)
            continue
        
        # Calculate IoU
        iou = calculate_iou(pred_boxes, target_boxes)
        
        # Match predictions to targets
        matched_targets = set()
        for j in range(len(pred_boxes)):
            best_iou, best_idx = torch.max(iou[j], dim=0)
            
            if best_iou >= iou_threshold and best_idx.item() not in matched_targets:
                tp += 1
                matched_targets.add(best_idx.item())
            else:
                fp += 1
        
        # Count unmatched targets as false negatives
        fn += len(target_boxes) - len(matched_targets)
    
    # Calculate metrics
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }

