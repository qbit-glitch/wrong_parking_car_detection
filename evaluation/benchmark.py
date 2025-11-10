"""Benchmarking script to compare different models."""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List
import argparse
import json
import sys
import time
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.config import load_config
from evaluation.evaluate import evaluate_model
from training.train import get_model
from utils.dataset import WrongParkingDataset, create_dataloader
from utils.augmentation import get_val_augmentation


def benchmark_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_warmup: int = 10,
    num_runs: int = 100
) -> Dict[str, float]:
    """
    Benchmark model inference speed.
    
    Args:
        model: Model to benchmark
        dataloader: Dataloader for benchmarking
        device: Device to benchmark on
        num_warmup: Number of warmup runs
        num_runs: Number of benchmark runs
        
    Returns:
        Dictionary with FPS and latency metrics
    """
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_warmup:
                break
            images = batch['images'].to(device)
            _ = model.predict(images)
    
    # Benchmark
    times = []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_runs:
                break
            
            images = batch['images'].to(device)
            
            # Synchronize GPU
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.time()
            _ = model.predict(images)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.time()
            times.append(end_time - start_time)
    
    if len(times) == 0:
        return {'fps': 0.0, 'latency_ms': 0.0}
    
    avg_time = sum(times) / len(times)
    fps = 1.0 / avg_time
    latency_ms = avg_time * 1000
    
    return {
        'fps': fps,
        'latency_ms': latency_ms,
        'avg_time': avg_time,
        'min_time': min(times),
        'max_time': max(times)
    }


def compare_models(
    model_configs: List[Dict[str, Any]],
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Compare multiple models.
    
    Args:
        model_configs: List of model configurations
        test_loader: Test dataloader
        device: Device to evaluate on
        confidence_threshold: Confidence threshold
        
    Returns:
        Dictionary with comparison results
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
        
        # Evaluate metrics
        metrics = evaluate_model(
            model=model,
            dataloader=test_loader,
            device=device,
            confidence_threshold=confidence_threshold
        )
        
        # Benchmark speed
        speed_metrics = benchmark_model(
            model=model,
            dataloader=test_loader,
            device=device
        )
        
        # Get model info
        model_info = model.get_model_info() if hasattr(model, 'get_model_info') else {}
        
        results[model_name] = {
            'metrics': metrics,
            'speed': speed_metrics,
            'model_info': model_info
        }
        
        print(f"  mAP@0.5: {metrics['mAP@0.5']:.4f}")
        print(f"  FPS: {speed_metrics['fps']:.2f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Benchmark wrong parking vehicle detection models')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing test dataset')
    parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                       default='coco', help='Type of dataset')
    parser.add_argument('--models-config', type=str, required=True, help='Path to models configuration JSON')
    parser.add_argument('--output-dir', type=str, default='benchmark_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to benchmark on')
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
    
    # Compare models
    print("Benchmarking models...")
    results = compare_models(
        model_configs=models_config['models'],
        test_loader=test_loader,
        device=device,
        confidence_threshold=args.confidence_threshold
    )
    
    # Save results
    results_file = output_dir / 'benchmark_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nBenchmark results saved to: {results_file}")
    
    # Print summary
    print("\nBenchmark Summary:")
    print("-" * 80)
    print(f"{'Model':<20} {'mAP@0.5':<12} {'FPS':<12} {'Latency (ms)':<15} {'Params':<15}")
    print("-" * 80)
    
    for model_name, result in results.items():
        metrics = result['metrics']
        speed = result['speed']
        model_info = result.get('model_info', {})
        params = model_info.get('total_parameters', 0)
        
        print(f"{model_name:<20} {metrics['mAP@0.5']:<12.4f} {speed['fps']:<12.2f} "
              f"{speed['latency_ms']:<15.2f} {params:<15}")


if __name__ == '__main__':
    main()

