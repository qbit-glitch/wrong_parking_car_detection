"""Image preprocessing utilities."""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import Tuple, Optional


def get_preprocessing_transform(
    image_size: Tuple[int, int] = (640, 640),
    normalize: bool = True,
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None
) -> transforms.Compose:
    """
    Get preprocessing transform pipeline.
    
    Args:
        image_size: Target image size (height, width)
        normalize: Whether to normalize images
        mean: Mean values for normalization (default: ImageNet mean)
        std: Std values for normalization (default: ImageNet std)
        
    Returns:
        transforms.Compose: Preprocessing transform
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet mean
    if std is None:
        std = [0.229, 0.224, 0.225]  # ImageNet std
    
    transform_list = [
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ]
    
    if normalize:
        transform_list.append(transforms.Normalize(mean=mean, std=std))
    
    return transforms.Compose(transform_list)


def resize_image(image: Image.Image, size: Tuple[int, int], keep_aspect_ratio: bool = False) -> Image.Image:
    """
    Resize image to target size.
    
    Args:
        image: PIL Image
        size: Target size (width, height)
        keep_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        PIL Image: Resized image
    """
    if keep_aspect_ratio:
        image.thumbnail(size, Image.Resampling.LANCZOS)
        # Create new image with target size and paste resized image
        new_image = Image.new('RGB', size, (0, 0, 0))
        new_image.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
        return new_image
    else:
        return image.resize(size, Image.Resampling.LANCZOS)


def normalize_image(image: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    Normalize image array.
    
    Args:
        image: Image array (H, W, C) or (C, H, W)
        mean: Mean values
        std: Std values
        
    Returns:
        np.ndarray: Normalized image
    """
    if image.dtype != np.float32:
        image = image.astype(np.float32) / 255.0
    
    if len(image.shape) == 3:
        if image.shape[2] == 3:  # (H, W, C)
            mean = mean.reshape(1, 1, 3)
            std = std.reshape(1, 1, 3)
        else:  # (C, H, W)
            mean = mean.reshape(3, 1, 1)
            std = std.reshape(3, 1, 1)
    
    return (image - mean) / std


def denormalize_image(image: torch.Tensor, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> torch.Tensor:
    """
    Denormalize image tensor for visualization.
    
    Args:
        image: Normalized image tensor (C, H, W)
        mean: Mean values used for normalization
        std: Std values used for normalization
        
    Returns:
        torch.Tensor: Denormalized image tensor
    """
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return image * std + mean

