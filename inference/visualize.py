"""Visualization utilities for detection results."""

import cv2
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from pathlib import Path


# Color palette for different classes
COLORS = [
    (0, 255, 0),    # Green - correctly parked
    (0, 0, 255),    # Red - wrongly parked
    (255, 0, 0),    # Blue - vehicle
    (255, 255, 0),  # Cyan - other
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
]


def draw_boxes(
    image: np.ndarray,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: Optional[torch.Tensor] = None,
    class_names: Optional[List[str]] = None,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    thickness: int = 2,
    font_scale: float = 0.5
) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Input image (H, W, C) in BGR format
        boxes: Bounding boxes (N, 4) in format [x_min, y_min, x_max, y_max]
        labels: Class labels (N,)
        scores: Confidence scores (N,)
        class_names: List of class names
        color_map: Dictionary mapping class IDs to colors
        thickness: Line thickness
        font_scale: Font scale for text
        
    Returns:
        Image with drawn boxes
    """
    image = image.copy()
    
    if len(boxes) == 0:
        return image
    
    # Convert to numpy if needed
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    
    # Default class names
    if class_names is None:
        class_names = ['Background', 'Wrongly Parked', 'Vehicle']
    
    # Default color map
    if color_map is None:
        color_map = {i: COLORS[i % len(COLORS)] for i in range(len(class_names))}
    
    for i in range(len(boxes)):
        box = boxes[i].astype(int)
        label = int(labels[i])
        score = float(scores[i]) if scores is not None else 1.0
        
        # Get color
        color = color_map.get(label, (255, 255, 255))
        
        # Draw box
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, thickness)
        
        # Draw label
        label_text = class_names[label] if label < len(class_names) else f'Class {label}'
        if scores is not None:
            label_text += f': {score:.2f}'
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        
        # Draw text background
        cv2.rectangle(
            image,
            (box[0], box[1] - text_height - baseline - 5),
            (box[0] + text_width, box[1]),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            label_text,
            (box[0], box[1] - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1
        )
    
    return image


def highlight_wrong_parking(
    image: np.ndarray,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: Optional[torch.Tensor] = None,
    wrong_parking_class_id: int = 1,
    highlight_color: Tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.3
) -> np.ndarray:
    """
    Highlight wrongly parked vehicles on image.
    
    Args:
        image: Input image (H, W, C) in BGR format
        boxes: Bounding boxes (N, 4)
        labels: Class labels (N,)
        scores: Confidence scores (N,)
        wrong_parking_class_id: Class ID for wrongly parked vehicles
        highlight_color: Color for highlighting (B, G, R)
        alpha: Transparency for highlight overlay
        
    Returns:
        Image with highlighted wrong parking
    """
    image = image.copy()
    
    if len(boxes) == 0:
        return image
    
    # Convert to numpy if needed
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # Create overlay
    overlay = image.copy()
    
    # Draw boxes for wrongly parked vehicles
    for i in range(len(boxes)):
        if labels[i] == wrong_parking_class_id:
            box = boxes[i].astype(int)
            cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), highlight_color, -1)
    
    # Blend overlay
    image = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    
    # Draw box outlines
    for i in range(len(boxes)):
        if labels[i] == wrong_parking_class_id:
            box = boxes[i].astype(int)
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), highlight_color, 3)
            
            # Add warning text
            cv2.putText(
                image,
                'WRONG PARKING',
                (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                highlight_color,
                2
            )
    
    return image


def draw_fps(image: np.ndarray, fps: float, position: Tuple[int, int] = (10, 30)) -> np.ndarray:
    """
    Draw FPS on image.
    
    Args:
        image: Input image
        fps: FPS value
        position: Position to draw FPS (x, y)
        
    Returns:
        Image with FPS text
    """
    image = image.copy()
    fps_text = f'FPS: {fps:.2f}'
    
    # Draw background
    (text_width, text_height), baseline = cv2.getTextSize(
        fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    )
    cv2.rectangle(
        image,
        (position[0] - 5, position[1] - text_height - 5),
        (position[0] + text_width + 5, position[1] + 5),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        image,
        fps_text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    
    return image


def save_detection_image(
    image: np.ndarray,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: Optional[torch.Tensor],
    save_path: Path,
    class_names: Optional[List[str]] = None,
    highlight_wrong: bool = True
) -> None:
    """
    Save image with detections.
    
    Args:
        image: Input image
        boxes: Bounding boxes
        labels: Class labels
        scores: Confidence scores
        save_path: Path to save image
        class_names: List of class names
        highlight_wrong: Whether to highlight wrong parking
    """
    if highlight_wrong:
        result_image = highlight_wrong_parking(image, boxes, labels, scores)
    else:
        result_image = draw_boxes(image, boxes, labels, scores, class_names)
    
    cv2.imwrite(str(save_path), result_image)

