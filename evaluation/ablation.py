"""Ablation study scripts for analyzing different components."""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List
import argparse
import json
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.config import load_config
from evaluation.evaluate import evaluate_model
from training.train import get_model
from utils.dataset import WrongParkingDataset, create_dataloader
from utils.augmentation import get_val_augmentation


def ablation_study(
    model_configs: List[Dict[str, Any]],
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Perform ablation study on different model configurations.
    
    Args:
        model_configs: List of model configurations to test
        test_loader: Test dataloader
        device: Device to evaluate on
        confidence_threshold: Confidence threshold
        
    Returns:
        Dictionary with ablation study results
    """
    results = {}
    
    for model_config in model_configs:
        model_name = model_config['name']
        model_type = model_config['type']
        checkpoint_path = model_config['checkpoint']
        config = model_config.get('config', {})
        
        print(f"\nEvaluating {model_name}...")
        
        # Create model
        model = get_model(model_type, config.get('model', {}))
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        
        # Evaluate
        metrics = evaluate_model(
            model=model,
            dataloader=test_loader,
            device=device,
            confidence_threshold=confidence_threshold
        )
        
        results[model_name] = {
            'config': config,
            'metrics': metrics
        }
        
        print(f"  mAP@0.5: {metrics['mAP@0.5']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Ablation study for wrong parking vehicle detection')
    parser.add_argument('--config', type=str, required=True, help='Path to base configuration file')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing test dataset')
    parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                       default='coco', help='Type of dataset')
    parser.add_argument('--models-config', type=str, required=True, help='Path to models configuration JSON')
    parser.add_argument('--output-dir', type=str, default='ablation_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to evaluate on')
    parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config = dict(config)
    
    # Load models configuration
    with open(args.models_config, 'r') as f:
        models_config = json.load(f)
    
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
    
    # Perform ablation study
    print("Performing ablation study...")
    results = ablation_study(
        model_configs=models_config['models'],
        test_loader=test_loader,
        device=device,
        confidence_threshold=args.confidence_threshold
    )
    
    # Save results
    results_file = output_dir / 'ablation_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAblation study results saved to: {results_file}")
    
    # Print summary
    print("\nAblation Study Summary:")
    print("-" * 80)
    print(f"{'Model':<30} {'mAP@0.5':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)
    
    for model_name, result in results.items():
        metrics = result['metrics']
        print(f"{model_name:<30} {metrics['mAP@0.5']:<12.4f} {metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} {metrics['f1_score']:<12.4f}")


if __name__ == '__main__':
    main()

