"""Callback system for training."""

import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
import json


class Callback(ABC):
    """Base callback class."""
    
    def on_train_begin(self, logs: Dict[str, Any]) -> None:
        """Called at the beginning of training."""
        pass
    
    def on_train_end(self, logs: Dict[str, Any]) -> None:
        """Called at the end of training."""
        pass
    
    def on_epoch_begin(self, epoch: int, logs: Dict[str, Any]) -> None:
        """Called at the beginning of an epoch."""
        pass
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> None:
        """Called at the end of an epoch."""
        pass
    
    def on_batch_begin(self, batch: int, logs: Dict[str, Any]) -> None:
        """Called at the beginning of a batch."""
        pass
    
    def on_batch_end(self, batch: int, logs: Dict[str, Any]) -> None:
        """Called at the end of a batch."""
        pass


class EarlyStopping(Callback):
    """Early stopping callback."""
    
    def __init__(
        self,
        monitor: str = 'val_loss',
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
        restore_best_weights: bool = True
    ):
        """
        Initialize Early Stopping.
        
        Args:
            monitor: Metric to monitor
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max' - whether to minimize or maximize the metric
            restore_best_weights: Whether to restore best weights at the end
        """
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.wait = 0
        self.best_weights = None
        self.stopped_epoch = 0
    
    def on_train_begin(self, logs: Dict[str, Any]) -> None:
        """Initialize at training start."""
        self.wait = 0
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')
        self.best_weights = None
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> bool:
        """
        Check if training should stop.
        
        Args:
            epoch: Current epoch
            logs: Training logs
            
        Returns:
            True if training should stop, False otherwise
        """
        if self.monitor not in logs:
            return False
        
        current_value = logs[self.monitor]
        
        if self.mode == 'min':
            is_better = current_value < (self.best_value - self.min_delta)
        else:
            is_better = current_value > (self.best_value + self.min_delta)
        
        if is_better:
            self.best_value = current_value
            self.wait = 0
            # Save best weights
            if self.restore_best_weights:
                self.best_weights = logs.get('model_state_dict', None)
        else:
            self.wait += 1
        
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            return True
        
        return False


class ModelCheckpoint(Callback):
    """Model checkpoint callback."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True,
        save_freq: int = 1,
        filename: str = 'checkpoint_{epoch:03d}_{val_loss:.4f}.pth'
    ):
        """
        Initialize Model Checkpoint.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_best_only: Whether to save only best model
            save_freq: Frequency of saving (every N epochs)
            filename: Checkpoint filename template
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.filename = filename
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
    
    def on_train_begin(self, logs: Dict[str, Any]) -> None:
        """Initialize at training start."""
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> None:
        """
        Save checkpoint if needed.
        
        Args:
            epoch: Current epoch
            logs: Training logs
        """
        if epoch % self.save_freq != 0:
            return
        
        should_save = False
        
        if self.save_best_only:
            if self.monitor in logs:
                current_value = logs[self.monitor]
                if self.mode == 'min':
                    if current_value < self.best_value:
                        self.best_value = current_value
                        should_save = True
                else:
                    if current_value > self.best_value:
                        self.best_value = current_value
                        should_save = True
        else:
            should_save = True
        
        if should_save:
            filename = self.filename.format(**logs, epoch=epoch)
            checkpoint_path = self.checkpoint_dir / filename
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': logs.get('model_state_dict'),
                'optimizer_state_dict': logs.get('optimizer_state_dict'),
                'scheduler_state_dict': logs.get('scheduler_state_dict'),
                'metrics': logs
            }
            
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")


class TensorBoardLogger(Callback):
    """TensorBoard logging callback."""
    
    def __init__(self, log_dir: str):
        """
        Initialize TensorBoard Logger.
        
        Args:
            log_dir: Directory to save logs
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.available = True
        except ImportError:
            print("Warning: TensorBoard not available. Install with: pip install tensorboard")
            self.available = False
            self.writer = None
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> None:
        """
        Log metrics to TensorBoard.
        
        Args:
            epoch: Current epoch
            logs: Training logs
        """
        if not self.available or self.writer is None:
            return
        
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, epoch)
    
    def on_train_end(self, logs: Dict[str, Any]) -> None:
        """Close TensorBoard writer."""
        if self.writer is not None:
            self.writer.close()


class MetricsLogger(Callback):
    """Metrics logging callback."""
    
    def __init__(self, log_file: str):
        """
        Initialize Metrics Logger.
        
        Args:
            log_file: Path to log file (JSON)
        """
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_history: List[Dict[str, Any]] = []
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> None:
        """
        Log metrics to file.
        
        Args:
            epoch: Current epoch
            logs: Training logs
        """
        log_entry = {
            'epoch': epoch,
            **{k: float(v) if isinstance(v, torch.Tensor) else v for k, v in logs.items() if isinstance(v, (int, float, torch.Tensor))}
        }
        self.metrics_history.append(log_entry)
        
        # Save to file
        with open(self.log_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)

