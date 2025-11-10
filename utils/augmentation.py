"""Data augmentation utilities."""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, Optional, Dict, Any
import torchvision.transforms as transforms


def get_train_augmentation(
    image_size: Tuple[int, int] = (640, 640),
    horizontal_flip_prob: float = 0.5,
    rotation_limit: int = 15,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    saturation_limit: float = 0.2,
    hue_shift_limit: int = 10,
    blur_limit: int = 3,
    noise_std_limit: float = 0.1,
    normalize: bool = True
) -> A.Compose:
    """
    Get training augmentation pipeline using Albumentations.
    
    Args:
        image_size: Target image size (height, width)
        horizontal_flip_prob: Probability of horizontal flip
        rotation_limit: Maximum rotation angle in degrees
        brightness_limit: Brightness adjustment range
        contrast_limit: Contrast adjustment range
        saturation_limit: Saturation adjustment range
        hue_shift_limit: Hue shift range in degrees
        blur_limit: Maximum blur kernel size
        noise_std_limit: Maximum standard deviation for noise
        normalize: Whether to normalize images
        
    Returns:
        A.Compose: Augmentation pipeline
    """
    transform_list = [
        A.LongestMaxSize(max_size=max(image_size)),
        A.PadIfNeeded(
            min_height=image_size[0],
            min_width=image_size[1],
            border_mode=0,
            value=(0, 0, 0)
        ),
        A.HorizontalFlip(p=horizontal_flip_prob),
        A.Rotate(limit=rotation_limit, border_mode=0, value=(0, 0, 0), p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=brightness_limit,
            contrast_limit=contrast_limit,
            p=0.5
        ),
        A.ColorJitter(
            brightness=brightness_limit,
            contrast=contrast_limit,
            saturation=saturation_limit,
            hue=hue_shift_limit / 360.0,
            p=0.5
        ),
        A.GaussianBlur(blur_limit=blur_limit, p=0.3),
        A.GaussNoise(var_limit=(0, noise_std_limit * 255), p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
    ]
    
    if normalize:
        transform_list.extend([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        transform_list.append(ToTensorV2())
    
    return A.Compose(
        transform_list,
        bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['class_labels'],
            min_visibility=0.3
        ) if normalize else None
    )


def get_val_augmentation(
    image_size: Tuple[int, int] = (640, 640),
    normalize: bool = True
) -> A.Compose:
    """
    Get validation augmentation pipeline (minimal augmentation).
    
    Args:
        image_size: Target image size (height, width)
        normalize: Whether to normalize images
        
    Returns:
        A.Compose: Augmentation pipeline
    """
    transform_list = [
        A.LongestMaxSize(max_size=max(image_size)),
        A.PadIfNeeded(
            min_height=image_size[0],
            min_width=image_size[1],
            border_mode=0,
            value=(0, 0, 0)
        ),
    ]
    
    if normalize:
        transform_list.extend([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        transform_list.append(ToTensorV2())
    
    return A.Compose(
        transform_list,
        bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['class_labels']
        ) if normalize else None
    )


def get_torchvision_augmentation(
    image_size: Tuple[int, int] = (640, 640),
    normalize: bool = True
) -> transforms.Compose:
    """
    Get augmentation pipeline using torchvision (alternative to Albumentations).
    
    Args:
        image_size: Target image size (height, width)
        normalize: Whether to normalize images
        
    Returns:
        transforms.Compose: Augmentation pipeline
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
    ]
    
    if normalize:
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )
    
    return transforms.Compose(transform_list)

