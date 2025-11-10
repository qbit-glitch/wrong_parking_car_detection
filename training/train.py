"""Main training script for wrong parking vehicle detection."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any, Optional, List
import argparse
import sys
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.dataset import WrongParkingDataset, create_dataloader
from utils.augmentation import get_train_augmentation, get_val_augmentation
from training.optimizers import get_optimizer, get_scheduler
from training.callbacks import EarlyStopping, ModelCheckpoint, TensorBoardLogger, MetricsLogger
from training.losses import CombinedLoss, FocalLoss, IoULoss


def get_model(model_type: str, config: Dict[str, Any]):
    """
    Get model instance based on type.
    
    Args:
        model_type: Type of model ('yolo', 'faster_rcnn', 'retinanet', 'efficientdet')
        config: Model configuration
        
    Returns:
        Model instance
    """
    if model_type == 'yolo':
        from models.yolo import YOLOModel
        return YOLOModel(
            num_classes=config.get('num_classes', 2),
            pretrained=config.get('pretrained', True),
            model_size=config.get('model_size', 'n'),
            use_attention=config.get('use_attention', False),
            attention_type=config.get('attention_type', 'cbam')
        )
    elif model_type == 'faster_rcnn':
        from models.faster_rcnn import FasterRCNNModel
        return FasterRCNNModel(
            num_classes=config.get('num_classes', 2),
            pretrained=config.get('pretrained', True),
            use_attention=config.get('use_attention', False),
            attention_type=config.get('attention_type', 'cbam')
        )
    elif model_type == 'retinanet':
        from models.retinanet import RetinaNetModel
        return RetinaNetModel(
            num_classes=config.get('num_classes', 2),
            pretrained=config.get('pretrained', True),
            use_attention=config.get('use_attention', False),
            attention_type=config.get('attention_type', 'cbam')
        )
    elif model_type == 'efficientdet':
        from models.efficientdet import EfficientDetModel
        return EfficientDetModel(
            num_classes=config.get('num_classes', 2),
            pretrained=config.get('pretrained', True),
            model_size=config.get('model_size', 'd0'),
            use_attention=config.get('use_attention', False),
            attention_type=config.get('attention_type', 'cbam')
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    callbacks: List
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device to train on
        callbacks: List of callbacks
        
    Returns:
        Dictionary of training metrics
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        # Callback: batch begin
        for callback in callbacks:
            callback.on_batch_begin(batch_idx, {})
        
        images = batch['images'].to(device)
        boxes = batch['boxes']
        labels = batch['labels']
        
        # Convert to format expected by model
        targets = []
        for i in range(len(images)):
            targets.append({
                'boxes': boxes[i].to(device),
                'labels': labels[i].to(device)
            })
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, targets)
        
        # Calculate loss
        if isinstance(outputs, dict):
            if 'loss' in outputs:
                loss = outputs['loss']
            elif 'losses' in outputs:
                # Sum all losses
                loss = sum(outputs['losses'].values())
            else:
                # Fallback: use a dummy loss
                loss = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
        
        # Callback: batch end
        for callback in callbacks:
            callback.on_batch_end(batch_idx, {'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return {'loss': avg_loss}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    Validate model.
    
    Args:
        model: Model to validate
        dataloader: Validation dataloader
        device: Device to validate on
        
    Returns:
        Dictionary of validation metrics
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch in pbar:
            images = batch['images'].to(device)
            boxes = batch['boxes']
            labels = batch['labels']
            
            # Convert to format expected by model
            targets = []
            for i in range(len(images)):
                targets.append({
                    'boxes': boxes[i].to(device),
                    'labels': labels[i].to(device)
                })
            
            # Forward pass
            outputs = model(images, targets)
            
            # Calculate loss
            if isinstance(outputs, dict):
                if 'loss' in outputs:
                    loss = outputs['loss']
                elif 'losses' in outputs:
                    loss = sum(outputs['losses'].values())
                else:
                    loss = torch.tensor(0.0, device=device)
            else:
                loss = torch.tensor(0.0, device=device)
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return {'val_loss': avg_loss}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,
    num_epochs: int,
    callbacks: List,
    config: Dict[str, Any]
) -> None:
    """
    Main training loop.
    
    Args:
        model: Model to train
        train_loader: Training dataloader
        val_loader: Validation dataloader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        num_epochs: Number of epochs
        callbacks: List of callbacks
        config: Training configuration
    """
    # Callback: train begin
    for callback in callbacks:
        callback.on_train_begin({})
    
    for epoch in range(num_epochs):
        # Callback: epoch begin
        for callback in callbacks:
            callback.on_epoch_begin(epoch, {})
        
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device, callbacks)
        
        # Validate
        val_metrics = validate(model, val_loader, device)
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['val_loss'])
            else:
                scheduler.step()
        
        # Prepare logs
        logs = {
            'epoch': epoch,
            'learning_rate': optimizer.param_groups[0]['lr'],
            **train_metrics,
            **val_metrics,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None
        }
        
        # Callback: epoch end
        should_stop = False
        for callback in callbacks:
            callback.on_epoch_end(epoch, logs)
            if isinstance(callback, EarlyStopping):
                if callback.on_epoch_end(epoch, logs):
                    should_stop = True
        
        # Print metrics
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_metrics['loss']:.4f}")
        print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        if should_stop:
            print("Early stopping triggered!")
            break
    
    # Callback: train end
    for callback in callbacks:
        callback.on_train_end({})


def main():
    parser = argparse.ArgumentParser(description='Train wrong parking vehicle detection model')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                       required=True, help='Type of model to train')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing dataset')
    parser.add_argument('--dataset-type', type=str, choices=['coco', 'pklot', 'cnrpark'],
                       default='coco', help='Type of dataset')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to train on')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config = dict(config)  # Convert to dict
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create datasets
    train_transform = get_train_augmentation(
        image_size=config.get('image_size', (640, 640)),
        **config.get('augmentation', {})
    )
    val_transform = get_val_augmentation(
        image_size=config.get('image_size', (640, 640))
    )
    
    train_dataset = WrongParkingDataset(
        data_dir=Path(args.data_dir) / 'train',
        annotations_file=config.get('annotations_file'),
        image_size=config.get('image_size', (640, 640)),
        transform=train_transform,
        dataset_type=args.dataset_type,
        split='train'
    )
    
    val_dataset = WrongParkingDataset(
        data_dir=Path(args.data_dir) / 'val',
        annotations_file=config.get('annotations_file'),
        image_size=config.get('image_size', (640, 640)),
        transform=val_transform,
        dataset_type=args.dataset_type,
        split='val'
    )
    
    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=True,
        num_workers=config.get('num_workers', 4)
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.get('batch_size', 8),
        shuffle=False,
        num_workers=config.get('num_workers', 4)
    )
    
    # Create model
    model = get_model(args.model_type, config.get('model', {}))
    model = model.to(device)
    
    print(f"Model: {args.model_type}")
    print(f"Model info: {model.get_model_info()}")
    
    # Create optimizer
    optimizer = get_optimizer(
        model,
        optimizer_type=config.get('optimizer', {}).get('type', 'adam'),
        learning_rate=config.get('optimizer', {}).get('learning_rate', 0.001),
        weight_decay=config.get('optimizer', {}).get('weight_decay', 0.0001),
        **config.get('optimizer', {}).get('kwargs', {})
    )
    
    # Create scheduler
    scheduler = get_scheduler(
        optimizer,
        scheduler_type=config.get('scheduler', {}).get('type', 'cosine'),
        **config.get('scheduler', {}).get('kwargs', {})
    )
    
    # Create callbacks
    callbacks = []
    
    # Early stopping
    if config.get('early_stopping', {}).get('enabled', True):
        callbacks.append(EarlyStopping(
            monitor=config.get('early_stopping', {}).get('monitor', 'val_loss'),
            patience=config.get('early_stopping', {}).get('patience', 10),
            mode=config.get('early_stopping', {}).get('mode', 'min')
        ))
    
    # Model checkpoint
    checkpoint_dir = output_dir / 'checkpoints'
    callbacks.append(ModelCheckpoint(
        checkpoint_dir=str(checkpoint_dir),
        monitor=config.get('checkpoint', {}).get('monitor', 'val_loss'),
        mode=config.get('checkpoint', {}).get('mode', 'min'),
        save_best_only=config.get('checkpoint', {}).get('save_best_only', True)
    ))
    
    # TensorBoard logger
    if config.get('tensorboard', {}).get('enabled', True):
        log_dir = output_dir / 'logs'
        callbacks.append(TensorBoardLogger(log_dir=str(log_dir)))
    
    # Metrics logger
    metrics_file = output_dir / 'metrics.json'
    callbacks.append(MetricsLogger(log_file=str(metrics_file)))
    
    # Train
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=config.get('num_epochs', 100),
        callbacks=callbacks,
        config=config
    )
    
    print("Training completed!")


if __name__ == '__main__':
    main()

