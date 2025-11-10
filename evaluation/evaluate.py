"""Evaluation script for wrong parking vehicle detection models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any, List, Optional
import argparse
import json
import sys
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.dataset import WrongParkingDataset, create_dataloader
from utils.augmentation import get_val_augmentation
from evaluation.metrics import calculate_map, calculate_precision_recall_f1
from training.train import get_model


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluate model on dataset.
    
    Args:
        model: Model to evaluate
        dataloader: Evaluation dataloader
        device: Device to evaluate on
        confidence_threshold: Confidence threshold for predictions
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_pred_boxes = []
    all_pred_labels = []
    all_pred_scores = []
    all_target_boxes = []
    all_target_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        for batch in pbar:
            images = batch['images'].to(device)
            boxes = batch['boxes']
            labels = batch['labels']
            
            # Get predictions
            predictions = model.predict(images, confidence_threshold=confidence_threshold)
            
            # Store predictions and targets
            for i in range(len(images)):
                pred = predictions[i]
                all_pred_boxes.append(pred['boxes'].cpu())
                all_pred_labels.append(pred['labels'].cpu())
                all_pred_scores.append(pred['scores'].cpu())
                
                all_target_boxes.append(boxes[i].cpu())
                all_target_labels.append(labels[i].cpu())
    
    # Calculate metrics
    num_classes = model.num_classes if hasattr(model, 'num_classes') else 2
    
    # mAP at different IoU thresholds
    map_50, per_class_ap_50 = calculate_map(
        all_pred_boxes, all_pred_labels, all_pred_scores,
        all_target_boxes, all_target_labels,
        num_classes=num_classes,
        iou_threshold=0.5
    )
    
    map_75, per_class_ap_75 = calculate_map(
        all_pred_boxes, all_pred_labels, all_pred_scores,
        all_target_boxes, all_target_labels,
        num_classes=num_classes,
        iou_threshold=0.75
    )
    
    # Precision, Recall, F1
    prf1 = calculate_precision_recall_f1(
        all_pred_boxes, all_pred_labels, all_pred_scores,
        all_target_boxes, all_target_labels,
        iou_threshold=0.5,
        confidence_threshold=confidence_threshold
    )
    
    metrics = {
        'mAP@0.5': map_50,
        'mAP@0.75': map_75,
        'per_class_AP@0.5': {str(k): v for k, v in per_class_ap_50.items()},
        'per_class_AP@0.75': {str(k): v for k, v in per_class_ap_75.items()},
        'precision': prf1['precision'],
        'recall': prf1['recall'],
        'f1_score': prf1['f1_score'],
        'tp': prf1['tp'],
        'fp': prf1['fp'],
        'fn': prf1['fn']
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate wrong parking vehicle detection model')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                       required=True, help='Type of model to evaluate')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing test dataset')
    parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                       default='coco', help='Type of dataset')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to evaluate on')
    parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config = dict(config)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create dataset
    val_transform = get_val_augmentation(
        image_size=config.get('image_size', (640, 640))
    )
    
    test_dataset = WrongParkingDataset(
        data_dir=Path(args.data_dir),
        annotations_file=config.get('annotations_file'),
        image_size=config.get('image_size', (640, 640)),
        transform=val_transform,
        dataset_type=args.dataset_type,
        split='test'
    )
    
    # Create dataloader
    test_loader = create_dataloader(
        test_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=False,
        num_workers=config.get('num_workers', 4)
    )
    
    # Create model
    model = get_model(args.model_type, config.get('model', {}))
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    print(f"Loaded checkpoint: {args.checkpoint}")
    
    # Evaluate
    print("Evaluating model...")
    metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        confidence_threshold=args.confidence_threshold
    )
    
    # Print metrics
    print("\nEvaluation Results:")
    print(f"  mAP@0.5: {metrics['mAP@0.5']:.4f}")
    print(f"  mAP@0.75: {metrics['mAP@0.75']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")
    
    # Save metrics
    metrics_file = output_dir / 'metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nMetrics saved to: {metrics_file}")


if __name__ == '__main__':
    main()

