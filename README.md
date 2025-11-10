# Wrong Parking Vehicle Detection System

A comprehensive deep learning system for detecting wrongly parked vehicles in urban environments using state-of-the-art object detection architectures.

## Overview

This project implements an end-to-end deep learning framework for detecting wrongly parked vehicles using four different object detection architectures:
- **YOLOv8**: Fast and accurate single-stage detector
- **Faster R-CNN**: Two-stage detector with high accuracy
- **RetinaNet**: Single-stage detector with focal loss
- **EfficientDet**: Efficient and scalable detector

All models support:
- Transfer learning with pretrained weights
- Attention mechanisms (CBAM, SE-Net, Self-Attention)
- Real-time inference on video streams
- Comprehensive evaluation metrics

## Features

- **Multiple Dataset Support**: PKLot, CNRPark-EXT, COCO formats
- **Data Augmentation**: Advanced augmentation pipeline using Albumentations
- **Training Infrastructure**: Early stopping, checkpointing, TensorBoard logging
- **Evaluation Metrics**: mAP, precision, recall, F1-score
- **Real-time Inference**: Video stream processing with visualization
- **Modular Design**: Easy to extend and customize

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- PyTorch 2.0+

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd research_wrong_parking_vehicle_detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install YOLOv8 support:
```bash
pip install ultralytics
```

4. (Optional) Install EfficientDet support:
```bash
pip install timm
```

## Project Structure

```
research_wrong_parking_vehicle_detection/
├── data/
│   ├── raw/                    # Raw datasets
│   ├── processed/              # Preprocessed data
│   └── splits/                 # Train/val/test splits
├── models/
│   ├── yolo/                   # YOLOv8 implementation
│   ├── faster_rcnn/            # Faster R-CNN implementation
│   ├── retinanet/              # RetinaNet implementation
│   ├── efficientdet/           # EfficientDet implementation
│   └── attention/              # Attention mechanism modules
├── training/
│   ├── train.py                # Main training script
│   ├── losses.py               # Loss function implementations
│   ├── optimizers.py          # Optimizer configurations
│   └── callbacks.py           # Callback system
├── evaluation/
│   ├── evaluate.py            # Evaluation script
│   ├── metrics.py             # Metric calculations
│   └── benchmark.py           # Benchmarking tools
├── inference/
│   ├── real_time.py           # Real-time video inference
│   ├── visualize.py           # Visualization utilities
│   └── detector.py            # Unified detection interface
├── utils/
│   ├── dataset.py             # Dataset classes and loaders
│   ├── preprocessing.py       # Data preprocessing functions
│   ├── augmentation.py        # Data augmentation transforms
│   └── config.py              # Configuration management
├── configs/
│   ├── yolo_config.yaml
│   ├── faster_rcnn_config.yaml
│   ├── retinanet_config.yaml
│   └── efficientdet_config.yaml
├── scripts/
│   ├── download_datasets.py   # Dataset download script
│   └── preprocess_data.py     # Data preprocessing script
├── requirements.txt
├── README.md
└── main.py                     # Entry point
```

## Quick Start

### 1. Dataset Preparation

Download and preprocess datasets:

```bash
# Download datasets
python scripts/download_datasets.py --dataset coco --data-dir data/raw

# Preprocess and split datasets
python scripts/preprocess_data.py \
    --data-dir data/raw/coco \
    --output-dir data/processed \
    --dataset-type coco \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15
```

### 2. Training

Train a model:

```bash
# Train YOLOv8
python training/train.py \
    --config configs/yolo_config.yaml \
    --model-type yolo \
    --data-dir data/processed \
    --dataset-type coco \
    --output-dir outputs/yolo

# Train Faster R-CNN
python training/train.py \
    --config configs/faster_rcnn_config.yaml \
    --model-type faster_rcnn \
    --data-dir data/processed \
    --dataset-type coco \
    --output-dir outputs/faster_rcnn
```

### 3. Evaluation

Evaluate a trained model:

```bash
python evaluation/evaluate.py \
    --config configs/yolo_config.yaml \
    --model-type yolo \
    --checkpoint outputs/yolo/checkpoints/best_model.pth \
    --data-dir data/processed/test \
    --dataset-type coco \
    --output-dir evaluation_results
```

### 4. Real-time Inference

Run real-time detection on video stream:

```bash
# From webcam
python inference/real_time.py \
    --config configs/yolo_config.yaml \
    --model-type yolo \
    --checkpoint outputs/yolo/checkpoints/best_model.pth \
    --input 0

# From video file
python inference/real_time.py \
    --config configs/yolo_config.yaml \
    --model-type yolo \
    --checkpoint outputs/yolo/checkpoints/best_model.pth \
    --input path/to/video.mp4 \
    --output output_video.mp4
```

## Configuration

Configuration files are in YAML format. Key parameters:

- **Model**: Architecture, pretrained weights, attention mechanisms
- **Training**: Epochs, batch size, learning rate, optimizer
- **Data**: Image size, augmentation settings
- **Evaluation**: Metrics, thresholds

Example configuration:

```yaml
model:
  num_classes: 2
  pretrained: true
  use_attention: true
  attention_type: 'cbam'

num_epochs: 100
batch_size: 8
image_size: [640, 640]

optimizer:
  type: 'adam'
  learning_rate: 0.001
  weight_decay: 0.0001
```

## Model Architectures

### YOLOv8
- Fast inference speed
- Good balance between accuracy and speed
- Supports multiple model sizes (nano to xlarge)

### Faster R-CNN
- High accuracy
- Two-stage detection
- Good for complex scenes

### RetinaNet
- Single-stage with focal loss
- Handles class imbalance well
- Good accuracy-speed tradeoff

### EfficientDet
- Efficient architecture
- Scalable (D0-D7)
- Good for resource-constrained environments

## Attention Mechanisms

Three attention mechanisms are supported:

1. **CBAM (Convolutional Block Attention Module)**: Channel and spatial attention
2. **SE-Net (Squeeze-and-Excitation)**: Channel attention
3. **Self-Attention**: Spatial attention

Enable attention in config:
```yaml
model:
  use_attention: true
  attention_type: 'cbam'  # or 'se', 'self'
```

## Evaluation Metrics

The system calculates:
- **mAP@0.5**: Mean Average Precision at IoU 0.5
- **mAP@0.75**: Mean Average Precision at IoU 0.75
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

## Benchmarking

Compare multiple models:

```bash
python evaluation/benchmark.py \
    --config configs/yolo_config.yaml \
    --data-dir data/processed/test \
    --dataset-type coco \
    --models-config models_config.json \
    --output-dir benchmark_results
```

Create `models_config.json`:
```json
{
  "models": [
    {
      "name": "YOLOv8",
      "type": "yolo",
      "checkpoint": "outputs/yolo/checkpoints/best_model.pth",
      "config": {}
    },
    {
      "name": "Faster R-CNN",
      "type": "faster_rcnn",
      "checkpoint": "outputs/faster_rcnn/checkpoints/best_model.pth",
      "config": {}
    }
  ]
}
```

## API Usage

### Python API

```python
from inference.detector import Detector
import torch
from PIL import Image

# Initialize detector
detector = Detector(
    model_type='yolo',
    checkpoint_path='outputs/yolo/checkpoints/best_model.pth',
    confidence_threshold=0.5
)

# Load image
image = Image.open('test_image.jpg')
image_tensor = torch.tensor(image).permute(2, 0, 1).float() / 255.0

# Predict
detections = detector.predict_single(image_tensor)

# Process results
for box, label, score in zip(detections['boxes'], detections['labels'], detections['scores']):
    print(f"Box: {box}, Label: {label}, Score: {score}")
```

## Performance Optimization

### For Real-time Inference:
1. Use YOLOv8 with smaller model size (nano or small)
2. Reduce image size in config
3. Use GPU acceleration
4. Optimize batch size

### For High Accuracy:
1. Use Faster R-CNN or RetinaNet
2. Enable attention mechanisms
3. Use larger image sizes
4. Train for more epochs

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or image size
2. **Slow inference**: Use smaller model or reduce image size
3. **Low accuracy**: Check dataset quality, increase training epochs
4. **Import errors**: Install missing dependencies from requirements.txt

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{wrong_parking_detection,
  title={Wrong Parking Vehicle Detection System},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/wrong-parking-detection}}
}
```

## Acknowledgments

- PyTorch and torchvision teams
- Ultralytics for YOLOv8
- Albumentations for data augmentation
- COCO, PKLot, and CNRPark-EXT dataset creators

## Contact

For questions or issues, please open an issue on GitHub.

