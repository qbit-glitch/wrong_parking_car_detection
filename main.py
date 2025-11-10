"""Main entry point for wrong parking vehicle detection system."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Wrong Parking Vehicle Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python main.py train --config configs/yolo_config.yaml --model-type yolo --data-dir data/processed

  # Evaluate a model
  python main.py evaluate --config configs/yolo_config.yaml --model-type yolo --checkpoint outputs/yolo/checkpoints/best_model.pth

  # Run real-time detection
  python main.py inference --config configs/yolo_config.yaml --model-type yolo --checkpoint outputs/yolo/checkpoints/best_model.pth --input 0
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    train_parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                             required=True, help='Type of model to train')
    train_parser.add_argument('--data-dir', type=str, required=True, help='Directory containing dataset')
    train_parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                             default='coco', help='Type of dataset')
    train_parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    train_parser.add_argument('--device', type=str, default='cuda', help='Device to train on')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a model')
    eval_parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    eval_parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                             required=True, help='Type of model to evaluate')
    eval_parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    eval_parser.add_argument('--data-dir', type=str, required=True, help='Directory containing test dataset')
    eval_parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                             default='coco', help='Type of dataset')
    eval_parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    eval_parser.add_argument('--device', type=str, default='cuda', help='Device to evaluate on')
    eval_parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    
    # Inference command
    inference_parser = subparsers.add_parser('inference', help='Run real-time inference')
    inference_parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    inference_parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                                 required=True, help='Type of model')
    inference_parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    inference_parser.add_argument('--input', type=str, default='0', help='Input source (camera index, video file, or RTSP URL)')
    inference_parser.add_argument('--output', type=str, default=None, help='Output video path (optional)')
    inference_parser.add_argument('--no-display', action='store_true', help='Disable display window')
    inference_parser.add_argument('--no-highlight', action='store_true', help='Disable wrong parking highlight')
    inference_parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    inference_parser.add_argument('--device', type=str, default='cuda', help='Device to run inference on')
    
    # Benchmark command
    benchmark_parser = subparsers.add_parser('benchmark', help='Benchmark multiple models')
    benchmark_parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    benchmark_parser.add_argument('--data-dir', type=str, required=True, help='Directory containing test dataset')
    benchmark_parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                                 default='coco', help='Type of dataset')
    benchmark_parser.add_argument('--models-config', type=str, required=True, help='Path to models configuration JSON')
    benchmark_parser.add_argument('--output-dir', type=str, default='benchmark_results', help='Output directory')
    benchmark_parser.add_argument('--device', type=str, default='cuda', help='Device to benchmark on')
    benchmark_parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        from training.train import main as train_main
        sys.argv = [
            'train.py',
            '--config', args.config,
            '--model-type', args.model_type,
            '--data-dir', args.data_dir,
            '--dataset-type', args.dataset_type,
            '--output-dir', args.output_dir,
            '--device', args.device
        ]
        train_main()
    
    elif args.command == 'evaluate':
        from evaluation.evaluate import main as eval_main
        sys.argv = [
            'evaluate.py',
            '--config', args.config,
            '--model-type', args.model_type,
            '--checkpoint', args.checkpoint,
            '--data-dir', args.data_dir,
            '--dataset-type', args.dataset_type,
            '--output-dir', args.output_dir,
            '--device', args.device,
            '--confidence-threshold', str(args.confidence_threshold)
        ]
        eval_main()
    
    elif args.command == 'inference':
        from inference.real_time import main as inference_main
        sys.argv = [
            'real_time.py',
            '--config', args.config,
            '--model-type', args.model_type,
            '--checkpoint', args.checkpoint,
            '--input', args.input,
            '--device', args.device,
            '--confidence-threshold', str(args.confidence_threshold)
        ]
        if args.output:
            sys.argv.extend(['--output', args.output])
        if args.no_display:
            sys.argv.append('--no-display')
        if args.no_highlight:
            sys.argv.append('--no-highlight')
        inference_main()
    
    elif args.command == 'benchmark':
        from evaluation.benchmark import main as benchmark_main
        sys.argv = [
            'benchmark.py',
            '--config', args.config,
            '--data-dir', args.data_dir,
            '--dataset-type', args.dataset_type,
            '--models-config', args.models_config,
            '--output-dir', args.output_dir,
            '--device', args.device,
            '--confidence-threshold', str(args.confidence_threshold)
        ]
        benchmark_main()
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

